# Copyright 2026 The swirl_fem Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mesh PyTree representation and sharding helpers for finite elements."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import inspect
from typing import Any, Self, TypeVar, overload

import jax
from jax import lax
from jax import sharding
from jax import vmap
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import AxisName
from swirl_fem.communication.jit_distributed import device_put_sharded
from swirl_fem.communication.jit_distributed import DeviceMesh
from swirl_fem.communication.jit_distributed import jit_distributed
from swirl_fem.communication.jit_distributed import SpecTree
from swirl_fem.core import gather_scatter
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType

_T = TypeVar('_T')
_INT32_MAX = int(np.iinfo(np.int32).max)


class _StaticIndexTuple(tuple[int, ...]):
  """Immutable ``tuple[int, ...]`` subclass with O(1) cached hash and eq.

  Avoids O(N) re-hashing and elementwise comparison of large
  ``exchange_unique_indices`` tables on every ``jax.jit`` dispatch while
  remaining a genuine ``tuple[int, ...]``.
  """

  _cached_hash: int

  def __new__(cls, values: Sequence[int]) -> Self:
    inst = super().__new__(cls, values)
    inst._cached_hash = tuple.__hash__(inst)
    return inst

  def __hash__(self) -> int:
    return self._cached_hash

  def __eq__(self, other: object) -> bool:
    if self is other:
      return True
    if (
        isinstance(other, _StaticIndexTuple)
        and self._cached_hash != other._cached_hash
    ):
      return False
    return super().__eq__(other)

  def __ne__(self, other: object) -> bool:
    eq = self.__eq__(other)
    return NotImplemented if eq is NotImplemented else not eq


def _as_jax_array(x: ArrayLike, *, dtype: DTypeLike | None = None) -> jax.Array:
  """Converts ``x`` to a ``jax.Array`` while preserving existing shardings."""
  if isinstance(x, jax.Array):
    if dtype is None or x.dtype == jnp.dtype(dtype):
      return x
    return x.astype(dtype)
  return jnp.asarray(x, dtype=dtype)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Mesh:
  """N-dimensional tensor-product finite-element mesh registered as a PyTree.

  All elements share a uniform tensor-product topology (segments in 1D,
  quadrilaterals in 2D, hexahedra in 3D) and polynomial ``order``, with
  ``(order + 1) ** ndim`` lexicographically ordered nodes per element.

  On an unpartitioned mesh (and inside per-partition ``jax.shard_map`` /
  ``Mesh.jit`` contexts), dynamic fields have local shapes ``(num_nodes, ...)``
  and ``(num_elements, ...)``. On a partitioned mesh outside ``shard_map``,
  every dynamic leaf carries a leading ``num_partitions`` dimension sharded via
  ``NamedSharding(jax_mesh, PartitionSpec(axis_name))``, and uneven partitions
  are padded with ``gather_scatter.SENTINEL`` (``-1``) in ``elements`` and
  ``node_indices``. All static metadata fields are immutable and hashable so any
  ``Mesh`` (including periodic and distributed meshes) passes cleanly through
  ``jax.jit``, ``jax.shard_map``, and ``jax.grad``.

  Attributes:
    node_coords: Floating-point array of nodal coordinates with shape
      ``(num_nodes, ndim)`` locally or ``(num_partitions, num_nodes, ndim)``
      when sharded.
    elements: Integer connectivity array with shape ``(num_elements,
      num_nodes_per_element)`` locally or ``(num_partitions, num_elements,
      num_nodes_per_element)`` when sharded. Padded elements contain
      ``SENTINEL`` (``-1``).
    node_indices: Integer array of canonical global DOF IDs matching
      ``node_coords.shape[:-1]``, with ``SENTINEL`` on padded node slots.
    order: Polynomial order of intra-element nodes (static metadata).
    gridpoints_1d: 1D reference-element nodes of length ``order + 1`` (static
      metadata).
    physical_masks: Mapping from physical-group label (e.g. ``'boundary'``) to
      boolean nodal mask matching ``node_indices.shape``.
    exchange_gather_indices: Optional integer indices encoding participating
      local nodes for ``gather_scatter.exchange``; ``None`` if no exchange table
      is configured.
    exchange_unique_indices: Optional immutable tuple of dense exchange DOF
      ranks handling intra-partition periodicity (static metadata with cached
      hash and O(1) identity comparison); ``None`` if no intra-partition
      periodicity is present.
    axis_name: Optional hashable mesh axis name when partitioned (static
      metadata); ``None`` for an unpartitioned mesh.
    jax_mesh: Optional ``jax.sharding.Mesh`` across which dynamic leaves are
      sharded (static metadata); ``None`` when unpartitioned or if no explicit
      device mesh was attached.
  """

  node_coords: jax.Array
  elements: jax.Array
  node_indices: jax.Array
  order: int = dataclasses.field(metadata={'static': True})
  gridpoints_1d: Nodes1D = dataclasses.field(metadata={'static': True})
  physical_masks: Mapping[str, jax.Array] = dataclasses.field(
      default_factory=dict
  )
  exchange_gather_indices: jax.Array | None = None
  exchange_unique_indices: tuple[int, ...] | None = dataclasses.field(
      default=None, metadata={'static': True}
  )
  axis_name: AxisName | None = dataclasses.field(
      default=None, metadata={'static': True}
  )
  jax_mesh: sharding.Mesh | None = dataclasses.field(
      default=None, metadata={'static': True}
  )

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``Mesh`` with specified fields updated.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``Mesh`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(
      cls,
      node_coords: ArrayLike,
      elements: ArrayLike,
      node_indices: ArrayLike | None = None,
      gridpoints_1d: Nodes1D | None = None,
      physical_masks: Mapping[str, ArrayLike] | None = None,
      exchange_gather_indices: ArrayLike | None = None,
      exchange_unique_indices: np.ndarray | Sequence[int] | None = None,
      axis_name: AxisName | None = None,
      *,
      jax_mesh: sharding.Mesh | None = None,
  ) -> Self:
    """Constructs a validated ``Mesh`` instance.

    Args:
      node_coords: Nodal coordinates of shape ``(num_nodes, ndim)`` or
        ``(num_partitions, num_nodes, ndim)``.
      elements: Integer element-to-node connectivity of shape ``(num_elements,
        num_nodes_per_element)`` or ``(num_partitions, num_elements,
        num_nodes_per_element)``.
      node_indices: Optional canonical global node indices matching
        ``node_coords.shape[:-1]``. If ``None``, defaults to ``0..num_nodes -
        1`` (for an unpartitioned mesh).
      gridpoints_1d: Optional 1D reference-element nodes. If ``None``, defaults
        to uniformly spaced ``NodeType.NEWTON_COTES`` nodes inferred from
        ``elements.shape[-1]`` and ``ndim``.
      physical_masks: Optional mapping from group name to boolean nodal mask. If
        ``None``, uses an empty mapping.
      exchange_gather_indices: Optional gather indices for nodal exchange. If
        ``None``, ``exchange`` is a no-op.
      exchange_unique_indices: Optional static sequence or 1D array of dense
        exchange DOF ranks for intra-partition periodicity. Converted to a
        hashable ``tuple[int, ...]`` when provided, or kept ``None``.
      axis_name: Optional hashable partition axis name; ``None`` for an
        unpartitioned mesh.
      jax_mesh: Optional ``jax.sharding.Mesh`` containing ``axis_name``;
        ``None`` for an unpartitioned mesh.

    Returns:
      A ``Mesh`` PyTree instance.

    Raises:
      ValueError: If array ranks/shapes are inconsistent, if
        ``num_nodes_per_element != gridpoints_1d.num_points ** ndim``, or if
        ``jax_mesh`` and ``axis_name`` are inconsistent.
    """
    coords_arr = _as_jax_array(node_coords)
    elems_arr = _as_jax_array(elements)
    if coords_arr.ndim not in (2, 3):
      raise ValueError(
          f'node_coords must have rank 2 or 3; got shape {coords_arr.shape!r}.'
      )
    if elems_arr.ndim != coords_arr.ndim:
      raise ValueError(
          f'elements shape {elems_arr.shape!r} must match node_coords rank'
          f' {coords_arr.ndim}.'
      )
    if coords_arr.ndim == 3 and elems_arr.shape[0] != coords_arr.shape[0]:
      raise ValueError(
          f'elements leading partition size {elems_arr.shape[0]} must match'
          f' node_coords leading size {coords_arr.shape[0]}.'
      )
    if not jnp.issubdtype(elems_arr.dtype, jnp.signedinteger):
      raise ValueError(
          f'elements must have signed integer dtype; got {elems_arr.dtype}.'
      )
    if coords_arr.ndim == 3 and axis_name is None:
      raise ValueError(
          'axis_name must be provided for rank-3 partitioned node_coords.'
      )

    if jax_mesh is not None:
      if axis_name is None:
        raise ValueError('axis_name must be provided when jax_mesh is set.')
      if axis_name not in jax_mesh.axis_names:
        raise ValueError(
            f'axis_name {axis_name!r} not found in jax_mesh axes'
            f' {jax_mesh.axis_names!r}.'
        )
      if (
          coords_arr.ndim == 3
          and coords_arr.shape[0] != jax_mesh.shape[axis_name]
      ):
        raise ValueError(
            f'Leading partition size {coords_arr.shape[0]} does not match'
            f' jax_mesh.shape[{axis_name!r}] = {jax_mesh.shape[axis_name]}.'
        )

    ndim = coords_arr.shape[-1]
    if ndim < 1:
      raise ValueError(
          f'node_coords spatial dimension must be >= 1; got {ndim}.'
      )
    num_nodes_per_element = elems_arr.shape[-1]
    if gridpoints_1d is None:
      num_points = int(round(num_nodes_per_element ** (1.0 / ndim)))
      if num_points**ndim != num_nodes_per_element:
        raise ValueError(
            f'Cannot infer 1D gridpoint count from {num_nodes_per_element}'
            f' nodes per element in {ndim}D.'
        )
      gridpoints_1d = Nodes1D.create(
          num_points=num_points, node_type=NodeType.NEWTON_COTES
      )

    if num_nodes_per_element != gridpoints_1d.num_points**ndim:
      raise ValueError(
          'Expected the number of nodes in each element of `mesh` to be equal '
          f'to the number of gridpoints in {ndim} dimensions, but got '
          f'{num_nodes_per_element} != {gridpoints_1d.num_points} ** {ndim}.'
      )

    if node_indices is None:
      if coords_arr.ndim == 3:
        raise ValueError(
            'node_indices must be provided explicitly for partitioned meshes.'
        )
      indices_arr = jnp.arange(coords_arr.shape[0], dtype=jnp.int32)
    else:
      indices_arr = _as_jax_array(node_indices)
      if not jnp.issubdtype(indices_arr.dtype, jnp.signedinteger):
        raise ValueError(
            'node_indices must have signed integer dtype; got'
            f' {indices_arr.dtype}.'
        )
      if indices_arr.shape != coords_arr.shape[:-1]:
        raise ValueError(
            f'node_indices shape {indices_arr.shape!r} must match'
            f' node_coords.shape[:-1] = {coords_arr.shape[:-1]!r}.'
        )

    masks_dict: dict[str, jax.Array] = {}
    if physical_masks is not None:
      for label, mask in physical_masks.items():
        mask_arr = _as_jax_array(mask, dtype=jnp.bool_)
        if mask_arr.shape != indices_arr.shape:
          raise ValueError(
              f'physical_masks[{label!r}] shape {mask_arr.shape!r} must match'
              f' node_indices shape {indices_arr.shape!r}.'
          )
        masks_dict[label] = mask_arr

    gather_arr: jax.Array | None = None
    if exchange_gather_indices is not None:
      gather_arr = _as_jax_array(exchange_gather_indices)
      if not jnp.issubdtype(gather_arr.dtype, jnp.signedinteger):
        raise ValueError(
            'exchange_gather_indices must have signed integer dtype; got'
            f' {gather_arr.dtype}.'
        )
      if gather_arr.ndim != indices_arr.ndim:
        raise ValueError(
            f'exchange_gather_indices rank {gather_arr.ndim} must match'
            f' node_indices rank {indices_arr.ndim}.'
        )
      if coords_arr.ndim == 3 and gather_arr.shape[0] != coords_arr.shape[0]:
        raise ValueError(
            f'exchange_gather_indices leading size {gather_arr.shape[0]} must'
            f' match num_partitions {coords_arr.shape[0]}.'
        )

    unique_seq: _StaticIndexTuple | None = None
    if exchange_unique_indices is not None:
      raw_unique = np.asarray(exchange_unique_indices)
      if raw_unique.ndim != 1:
        raise ValueError(
            'exchange_unique_indices must be 1D; got shape'
            f' {raw_unique.shape!r}.'
        )
      if raw_unique.size > 0 and not np.issubdtype(
          raw_unique.dtype, np.integer
      ):
        raise ValueError(
            'exchange_unique_indices must have integer dtype; got'
            f' {raw_unique.dtype}.'
        )
      if raw_unique.size > 0:
        u_min = int(raw_unique.min())
        u_max = int(raw_unique.max())
        if u_min < 0:
          raise ValueError(
              f'exchange_unique_indices must be non-negative; got min {u_min}.'
          )
        if u_max > _INT32_MAX:
          raise ValueError(
              f'exchange_unique_indices must fit in int32 (<= {_INT32_MAX});'
              f' got max {u_max}.'
          )
      if gather_arr is not None and raw_unique.shape[0] != gather_arr.shape[-1]:
        raise ValueError(
            f'exchange_unique_indices length {raw_unique.shape[0]} must match'
            f' exchange_gather_indices.shape[-1] = {gather_arr.shape[-1]}.'
        )
      unique_seq = _StaticIndexTuple(
          tuple(int(v) for v in raw_unique.tolist())
      )

    return cls(
        node_coords=coords_arr,
        elements=elems_arr,
        order=gridpoints_1d.num_points - 1,
        gridpoints_1d=gridpoints_1d,
        physical_masks=masks_dict,
        node_indices=indices_arr,
        exchange_gather_indices=gather_arr,
        exchange_unique_indices=unique_seq,
        axis_name=axis_name,
        jax_mesh=jax_mesh,
    )

  @property
  def ndim(self) -> int:
    """Spatial dimension of the mesh."""
    return self.node_coords.shape[-1]

  @property
  def num_nodes(self) -> int:
    """Number of nodes in the mesh (per partition if partitioned)."""
    return self.node_coords.shape[-2]

  @property
  def num_elements(self) -> int:
    """Number of elements in the mesh (per partition if partitioned)."""
    return self.elements.shape[-2]

  @property
  def num_nodes_per_element(self) -> int:
    """Number of collocation nodes in each element."""
    return self.elements.shape[-1]

  @property
  def device_mesh(self) -> DeviceMesh | None:
    """Attached or inferred device mesh (``Mesh`` or ``AbstractMesh``)."""
    if self.jax_mesh is not None:
      return self.jax_mesh
    if self.axis_name is None:
      return None
    coord_sharding = (
        getattr(jax.typeof(self.node_coords), 'sharding', None)
        if isinstance(self.node_coords, jax.core.Tracer)
        else getattr(self.node_coords, 'sharding', None)
    )
    if (
        isinstance(coord_sharding, sharding.NamedSharding)
        and self.axis_name in coord_sharding.mesh.axis_names
    ):
      return coord_sharding.mesh
    return None

  @property
  def num_partitions(self) -> int:
    """Number of domain partitions (``1`` when unpartitioned)."""
    if self.axis_name is None:
      return 1
    dev_mesh = self.device_mesh
    if dev_mesh is not None:
      return int(dev_mesh.shape[self.axis_name])
    if self.node_coords.ndim == 3:
      return self.node_coords.shape[0]
    return int(lax.axis_size(self.axis_name))

  @property
  def sharding(self) -> sharding.NamedSharding | None:
    """Per-partition ``NamedSharding``, or ``None`` if unsharded."""
    dev_mesh = self.device_mesh
    if dev_mesh is None or self.axis_name is None:
      return None
    return sharding.NamedSharding(
        dev_mesh, sharding.PartitionSpec(self.axis_name)
    )

  @property
  def replicated_sharding(self) -> sharding.NamedSharding | None:
    """Replicated ``NamedSharding`` on ``device_mesh``, or ``None``."""
    dev_mesh = self.device_mesh
    if dev_mesh is None:
      return None
    return sharding.NamedSharding(dev_mesh, sharding.PartitionSpec())

  def is_partitioned(self) -> bool:
    """Checks whether the mesh is partitioned across a named device axis.

    Returns:
      ``True`` if ``self.axis_name`` is not ``None``, ``False`` otherwise.
    """
    return self.axis_name is not None

  def has_partition_dim(self) -> bool:
    """Checks whether dynamic leaves currently carry the leading shard axis.

    Returns:
      ``True`` when ``node_coords.ndim == 3`` (outside ``shard_map``), ``False``
      when unpartitioned or inside ``mesh.jit`` / ``jax.shard_map``.
    """
    return self.node_coords.ndim == 3

  def node_mask(self, *, dtype: DTypeLike = jnp.bool_) -> jax.Array:
    """Returns a mask identifying non-``SENTINEL`` nodes.

    Args:
      dtype: Output dtype of the returned mask. Defaults to ``bool``.

    Returns:
      ``jax.Array`` of shape ``node_indices.shape`` equal to ``1``/``True`` on
      owned nodes and ``0``/``False`` on padded sentinel slots.
    """
    sentinel = vma.ensure_matching_vma(
        jnp.asarray(gather_scatter.SENTINEL, dtype=self.node_indices.dtype),
        self.node_indices,
    )
    return jnp.asarray(self.node_indices != sentinel, dtype=dtype)

  def element_mask(self, *, dtype: DTypeLike = jnp.bool_) -> jax.Array:
    """Returns a mask identifying non-``SENTINEL`` elements.

    Args:
      dtype: Output dtype of the returned mask. Defaults to ``bool``.

    Returns:
      ``jax.Array`` of shape ``elements.shape[:-1]`` equal to ``1``/``True`` on
      real elements and ``0``/``False`` on padded sentinel elements.
    """
    sentinel = vma.ensure_matching_vma(
        jnp.asarray(gather_scatter.SENTINEL, dtype=self.elements.dtype),
        self.elements,
    )
    return jnp.asarray(jnp.all(self.elements != sentinel, axis=-1), dtype=dtype)

  def _require_partitioned(self) -> None:
    """Guards ``has_partition_dim()`` dispatch against ``axis_name=None``."""
    if not self.is_partitioned():
      raise ValueError(
          'Rank-3 Mesh with axis_name=None cannot dispatch partitioned'
          ' operations; set axis_name on the Mesh.'
      )

  def nodal_multiplicity(self, *, dtype: DTypeLike = jnp.int32) -> jax.Array:
    """Returns the global element multiplicity of each node (``0`` on padding).

    Counts how many elements across all partitions and periodic images share
    each nodal slot by scattering element ones and applying ``exchange``.

    Args:
      dtype: Numeric output dtype. Defaults to ``int32``.

    Returns:
      ``jax.Array`` of shape ``node_indices.shape`` and given ``dtype``.
    """
    if self.has_partition_dim():
      self._require_partitioned()
      return self.jit(lambda m: m.nodal_multiplicity(dtype=dtype))(self)
    ones = vma.ensure_matching_vma(
        jnp.ones((self.num_elements, self.num_nodes_per_element), dtype=dtype),
        self.elements,
    )
    return self.exchange(self.scatter(ones))

  def maybe_psum(self, x: _T) -> _T:
    """Applies ``lax.psum`` along ``axis_name`` if partitioned, else no-op.

    Args:
      x: Per-partition PyTree value (e.g. a local integral or inner product).

    Returns:
      Summed PyTree across ``axis_name`` when ``self.axis_name is not None``,
      or ``x`` unchanged on an unpartitioned mesh.
    """
    if self.axis_name is None:
      return x
    return lax.psum(x, axis_name=self.axis_name)

  @overload
  def shard(self, tree: ArrayLike, *, replicated: bool = False) -> jax.Array:
    ...

  @overload
  def shard(self, tree: _T, *, replicated: bool = False) -> _T:
    ...

  def shard(self, tree: Any, *, replicated: bool = False) -> Any:
    """Places a PyTree onto this mesh's partitioned or replicated sharding.

    For an unpartitioned mesh (``axis_name is None``), converts non-``None``
    leaves to ``jax.Array`` on the default device.

    Args:
      tree: PyTree of arrays or scalars to place.
      replicated: If ``True``, places leaves onto ``replicated_sharding``
        (``PartitionSpec()``); otherwise places leaves onto ``sharding``
        (``PartitionSpec(axis_name)``).

    Returns:
      PyTree with matching structure and placed ``jax.Array`` leaves.

    Raises:
      ValueError: If the mesh is partitioned without an attached ``jax_mesh``.
    """
    if not self.is_partitioned():
      return jax.tree.map(_as_jax_array, tree)
    target = self.replicated_sharding if replicated else self.sharding
    if target is None:
      raise ValueError(
          'Partitioned Mesh has no attached jax_mesh; finalize with'
          ' Premesh.finalize or pass jax_mesh to Mesh.create.'
      )
    return device_put_sharded(tree, target)

  def jit(
      self,
      f: Callable[..., Any],
      *,
      in_specs: SpecTree | None = None,
      out_specs: SpecTree | None = None,
      static_argnames: Sequence[str] | None = None,
      donate_argnames: Sequence[str] | None = None,
      check_vma: bool = True,
  ) -> Callable[..., Any]:
    """Compiles ``f`` for unpartitioned or distributed execution on this mesh.

    When ``is_partitioned()`` is ``True``, delegates to ``jit_distributed`` on
    ``(self.jax_mesh, self.axis_name)`` with ``check_vma=check_vma``. When
    unpartitioned, compiles ``f`` with ``jax.jit`` using the same default
    convention of treating keyword-only arguments as static when
    ``static_argnames`` is ``None``.

    Args:
      f: Function operating on local (per-partition) mesh/field views.
      in_specs: Optional input ``PartitionSpec`` specification forwarded to
        ``jit_distributed`` when partitioned (ignored when unpartitioned).
      out_specs: Optional output ``PartitionSpec`` prefix tree forwarded to
        ``jit_distributed`` when partitioned (ignored when unpartitioned).
      static_argnames: Optional parameter names treated as static constants; if
        ``None``, defaults to all keyword-only parameters of ``f``.
      donate_argnames: Optional non-static parameter names eligible for buffer
        donation; if ``None``, no buffers are donated.
      check_vma: Forwarded to ``jit_distributed`` / ``jax.shard_map`` when
        partitioned. Defaults to ``True``.

    Returns:
      Compiled callable with the same signature as ``f``.

    Raises:
      ValueError: If partitioned without an attached ``jax_mesh``.
    """
    if self.is_partitioned():
      dev_mesh = self.device_mesh
      if dev_mesh is None or self.axis_name is None:
        raise ValueError(
            'Mesh.jit requires jax_mesh or NamedSharding on a partitioned Mesh.'
        )
      return jit_distributed(
          f,
          dev_mesh,
          self.axis_name,
          in_specs=in_specs,
          out_specs=out_specs,
          static_argnames=static_argnames,
          donate_argnames=donate_argnames,
          check_vma=check_vma,
      )

    if static_argnames is None:
      sig = inspect.signature(f)
      resolved_static: tuple[str, ...] = tuple(
          name
          for name, param in sig.parameters.items()
          if param.kind == inspect.Parameter.KEYWORD_ONLY
      )
    else:
      resolved_static = tuple(static_argnames)
    return jax.jit(
        f,
        static_argnames=resolved_static,
        donate_argnames=donate_argnames,
    )

  def gather(self, u: jax.Array) -> jax.Array:
    """Gathers scalar nodal values ``u`` onto each element.

    Args:
      u: 1D ``jax.Array`` of shape ``(num_nodes,)``.

    Returns:
      2D ``jax.Array`` of shape ``(num_elements, num_nodes_per_element)`` with
      dtype ``u.dtype`` and zeros on padded ``SENTINEL`` elements.

    Raises:
      ValueError: If ``u.shape != (self.num_nodes,)``.
    """
    if u.shape != (self.num_nodes,):
      raise ValueError(
          f'Expected `u` to have shape ({self.num_nodes},), got {u.shape!r}.'
      )
    zero = jnp.zeros((), dtype=u.dtype)
    return gather_scatter.gather(u, indices=self.elements, fill_value=zero)

  def scatter(self, u_local: jax.Array) -> jax.Array:
    """Scatter-adds elemental values ``u_local`` onto local mesh nodes.

    Args:
      u_local: 2D ``jax.Array`` of shape ``(num_elements,
        num_nodes_per_element)``.

    Returns:
      1D ``jax.Array`` of shape ``(num_nodes,)`` with dtype ``u_local.dtype``.
    """
    return gather_scatter.scatter(
        u_local, indices=self.elements, num_nodes=self.num_nodes
    )

  def element_coords(self) -> jax.Array:
    """Returns nodal coordinates per element.

    Returns:
      ``jax.Array`` of shape ``(num_elements, num_nodes_per_element, ndim)``
      (or with leading ``num_partitions`` when called on a sharded ``Mesh``),
      preserving ``node_coords.dtype``.
    """
    if self.has_partition_dim():
      self._require_partitioned()
      return self.jit(lambda m: m.element_coords())(self)
    return vmap(self.gather, in_axes=-1, out_axes=-1)(self.node_coords)

  def exchange(self, u: jax.Array) -> jax.Array:
    """Applies periodic and inter-partition direct-stiffness summation to ``u``.

    Args:
      u: 1D ``jax.Array`` of shape ``(num_nodes,)`` (or 2D of shape
        ``(num_partitions, num_nodes)`` when called on a top-level sharded
        ``Mesh``).

    Returns:
      Exchanged ``jax.Array`` with the same shape and dtype as ``u``.
    """
    if self.has_partition_dim():
      self._require_partitioned()
      if u.ndim != 2:
        raise ValueError(
            'Expected 2D u of shape (num_partitions, num_nodes) for'
            f' partitioned exchange; got shape {u.shape!r}.'
        )
      return self.jit(lambda m, x: m.exchange(x))(self, u)
    return gather_scatter.exchange(
        u,
        gather_indices=self.exchange_gather_indices,
        unique_indices=self.exchange_unique_indices,
        axis_name=self.axis_name,
    )

  def interpolate_local(
      self, u_local: jax.Array, source_mesh: Mesh
  ) -> jax.Array:
    """Interpolates per-element nodal values from ``source_mesh`` onto ``self``.

    Both meshes must share the same element topology and spatial dimension, and
    may differ in polynomial order or 1D node family. Padded ``SENTINEL``
    elements are zeroed.

    Args:
      u_local: 2D ``jax.Array`` of shape ``(num_elements,
        source_mesh.num_nodes_per_element)``.
      source_mesh: ``Mesh`` sharing ``ndim`` and ``num_elements`` with ``self``.

    Returns:
      2D ``jax.Array`` of shape ``(num_elements, self.num_nodes_per_element)``
      with dtype ``u_local.dtype``.

    Raises:
      ValueError: If ``ndim``, ``num_elements``, or ``u_local.shape`` do not
        match.
    """
    if self.ndim != source_mesh.ndim:
      raise ValueError(
          f'Expected source_mesh with ndim {self.ndim}, got {source_mesh.ndim}.'
      )
    if self.num_elements != source_mesh.num_elements:
      raise ValueError(
          f'Expected {self.num_elements} elements, got'
          f' {source_mesh.num_elements}.'
      )
    expected = (self.num_elements, source_mesh.num_nodes_per_element)
    if u_local.shape != expected:
      raise ValueError(
          f'Expected u_local shape {expected!r}, got {u_local.shape!r}.'
      )
    interpolator = BarycentricInterpolator(
        ndim=self.ndim,
        gridpoints_1d=source_mesh.gridpoints_1d,
        evalpoints_1d=self.gridpoints_1d,
    )
    interpolated = vmap(interpolator.interpolate)(u_local)
    valid_elem = self.element_mask()[:, None]
    zeros = jnp.zeros(interpolated.shape, dtype=interpolated.dtype)
    return vma.safe_where(valid_elem, interpolated, zeros)

  def interpolate(self, u: jax.Array, source_mesh: Mesh) -> jax.Array:
    """Interpolates scalar nodal field ``u`` from ``source_mesh`` onto ``self``.

    Averages elemental contributions across shared, periodic, and
    inter-partition interface nodes via ``exchange`` and masks padded sentinel
    node slots to zero so no ``0 / 0`` NaNs occur in forward or reverse mode.
    Supports both per-partition/unpartitioned ``(source_mesh.num_nodes,)``
    and top-level sharded arrays ``(num_partitions, source_mesh.num_nodes)`` for
    co-partitioned meshes.

    Args:
      u: Scalar nodal values on ``source_mesh`` of shape
        ``(source_mesh.num_nodes,)`` (or ``(num_partitions,
        source_mesh.num_nodes)`` when both meshes carry their leading partition
        dimension).
      source_mesh: ``Mesh`` sharing element topology (and partitioning, if any)
        with ``self``.

    Returns:
      Interpolated nodal ``jax.Array`` on ``self`` of shape
      ``(self.num_nodes,)`` (or ``(num_partitions, self.num_nodes)`` when
      sharded), preserving ``u.dtype``.

    Raises:
      ValueError: If ``self`` and ``source_mesh`` have incompatible dimensions,
        element counts, or partition structures.
    """
    if self.has_partition_dim():
      self._require_partitioned()
      if (
          not source_mesh.has_partition_dim()
          or self.axis_name != source_mesh.axis_name
          or self.num_partitions != source_mesh.num_partitions
      ):
        raise ValueError(
            'Sharded interpolate requires co-partitioned source and target'
            ' meshes with matching axis_name and num_partitions.'
        )
      return self.jit(
          lambda dst, src, field: dst.interpolate(field, source_mesh=src)
      )(self, source_mesh, u)

    u_local = self.interpolate_local(
        source_mesh.gather(u), source_mesh=source_mesh
    )
    multiplicity = self.nodal_multiplicity(dtype=u_local.dtype)
    summed = self.exchange(self.scatter(u_local))
    axes = vma.union_varying_axes(multiplicity, summed)
    mult_v = vma.ensure_varying(multiplicity, axes)
    sum_v = vma.ensure_varying(summed, axes)
    zero_s = vma.ensure_varying(jnp.zeros((), dtype=u_local.dtype), axes)
    ones_m = vma.ensure_varying(
        jnp.ones(multiplicity.shape, dtype=u_local.dtype), axes
    )
    zeros_s = vma.ensure_varying(
        jnp.zeros(summed.shape, dtype=u_local.dtype), axes
    )
    valid = mult_v > zero_s
    safe_mult = vma.safe_where(valid, mult_v, ones_m)
    return vma.safe_where(valid, sum_v * vma.reciprocal_vma(safe_mult), zeros_s)
