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

"""Host-side ``Premesh`` staging structure and sharded ``Mesh`` finalization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, Self

import jax
from jax import sharding
from jax.typing import ArrayLike
import numpy as np
from swirl_fem.communication.jit_distributed import AxisName
from swirl_fem.communication.jit_distributed import device_put_sharded
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import gather_scatter
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.mesh import Mesh

_INT32_MAX = int(np.iinfo(np.int32).max)


def _as_bounded_node_indices_int32(
    arr: ArrayLike, name: str, num_nodes: int
) -> np.ndarray:
  """Validates integer dtype and ``[0, num_nodes)`` before casting to int32."""
  raw = np.asarray(arr)
  if raw.size > 0:
    if not np.issubdtype(raw.dtype, np.integer):
      raise ValueError(f'{name} must have integer dtype; got {raw.dtype}.')
    v_min = int(raw.min())
    v_max = int(raw.max())
    if v_min < 0 or v_max >= num_nodes:
      raise ValueError(
          f'{name} node indices must lie in [0, {num_nodes}); got range'
          f' [{v_min}, {v_max}].'
      )
    if v_max > _INT32_MAX:
      raise ValueError(
          f'{name} node indices must fit in int32 (<= {_INT32_MAX}); got max'
          f' {v_max}.'
      )
  return raw.astype(np.int32, copy=False)


def _mask(
    facets: np.ndarray,
    node_indices: np.ndarray,
    periodic_links: np.ndarray | None = None,
) -> np.ndarray:
  """Returns a boolean mask for ``node_indices`` belonging to ``facets``."""
  raw_facet_nodes = np.asarray(facets).ravel()
  canonical_facet_nodes = gather_scatter.get_unique_node_indices(
      raw_facet_nodes, periodic_links=periodic_links
  )
  valid_facet_nodes = np.unique(
      canonical_facet_nodes[canonical_facet_nodes != gather_scatter.SENTINEL]
  )
  return np.isin(node_indices, valid_facet_nodes)


def _gather_elements_by_partition(
    elements: np.ndarray, element_indices: np.ndarray
) -> np.ndarray:
  """Gathers rows of ``elements`` per partition with ``SENTINEL`` padding."""
  valid = element_indices != gather_scatter.SENTINEL
  safe_indices = np.where(valid, element_indices, 0)
  gathered = elements[safe_indices]
  return np.where(
      valid[..., None], gathered, np.int32(gather_scatter.SENTINEL)
  ).astype(np.int32, copy=False)


@dataclasses.dataclass(frozen=True)
class Premesh:
  """Host-side NumPy mesh representation for staging, refinement, and sharding.

  A ``Premesh`` supports ``p``-refinement (via ``refine_premesh``), graph or
  structured domain partitioning, physical boundary groups, and periodic facet
  links. Calling ``finalize`` materializes a device-resident ``Mesh`` PyTree,
  automatically sharding partitioned meshes across a ``jax.sharding.Mesh`` via
  ``NamedSharding(jax_mesh, PartitionSpec(axis_name))``.

  Attributes:
    order: Polynomial order of the mesh elements (``gridpoints_1d.num_points -
      1``).
    gridpoints_1d: 1D reference-element node distribution.
    node_coords: 2D floating-point ``np.ndarray`` of shape ``(num_nodes, ndim)``
      giving nodal coordinates in ``ndim``-D Euclidean space.
    elements: 2D integer ``np.ndarray`` of shape ``(num_elements,
      num_nodes_per_element)`` containing global node indices for each element.
    physical_groups: Mapping from physical-entity name (e.g. ``'boundary'``,
      ``'wall'``) to integer facet-node array.
    periodic_links: Optional integer ``np.ndarray`` of shape ``(num_facets, 2,
      num_nodes_per_facet)`` pairing periodically identified boundary facets;
      ``None`` when non-periodic.
    partitions: Optional 1D integer ``np.ndarray`` of shape ``(num_elements,)``
      assigning each element to a partition ID in ``[0, num_partitions)``;
      ``None`` when unpartitioned.
  """

  order: int
  gridpoints_1d: Nodes1D
  node_coords: np.ndarray
  elements: np.ndarray
  physical_groups: Mapping[str, np.ndarray]
  periodic_links: np.ndarray | None = None
  partitions: np.ndarray | None = None

  def __post_init__(self) -> None:
    """Normalizes and validates all ``Premesh`` array fields and invariants."""
    coords_np = np.asarray(self.node_coords)
    if not np.issubdtype(coords_np.dtype, np.floating):
      coords_np = coords_np.astype(np.float64)
    if coords_np.ndim != 2:
      raise ValueError(
          f'node_coords must be 2D; got shape {coords_np.shape!r}.'
      )

    ndim = coords_np.shape[-1]
    if ndim < 1:
      raise ValueError(
          f'node_coords spatial dimension must be >= 1; got {ndim}.'
      )
    num_nodes = coords_np.shape[0]

    elems_np = _as_bounded_node_indices_int32(
        self.elements, 'elements', num_nodes
    )
    if elems_np.ndim != 2:
      raise ValueError(f'elements must be 2D; got shape {elems_np.shape!r}.')

    num_nodes_per_element = elems_np.shape[-1]
    if num_nodes_per_element != self.gridpoints_1d.num_points**ndim:
      raise ValueError(
          'Expected the number of nodes in each element to be equal '
          f'to the number of gridpoints in {ndim} dimensions, but got '
          f'{num_nodes_per_element} != {self.gridpoints_1d.num_points} **'
          f' {ndim}.'
      )

    groups_dict: dict[str, np.ndarray] = {}
    for label, facets in self.physical_groups.items():
      groups_dict[label] = _as_bounded_node_indices_int32(
          facets, f'physical_groups[{label!r}]', num_nodes
      )

    links_np: np.ndarray | None = None
    if self.periodic_links is not None:
      links_np = _as_bounded_node_indices_int32(
          self.periodic_links, 'periodic_links', num_nodes
      )
      if links_np.ndim != 3 or links_np.shape[1] != 2:
        raise ValueError(
            'periodic_links must have shape'
            f' (num_facets, 2, num_nodes_per_facet); got {links_np.shape!r}.'
        )

    parts_np: np.ndarray | None = None
    if self.partitions is not None:
      raw_parts = np.asarray(self.partitions)
      if not np.issubdtype(raw_parts.dtype, np.integer):
        raise ValueError(
            f'partitions must have integer dtype; got {raw_parts.dtype}.'
        )
      if raw_parts.shape != (len(elems_np),):
        raise ValueError(
            f'partitions shape {raw_parts.shape!r} must match'
            f' (num_elements,) = ({len(elems_np)},).'
        )
      if raw_parts.size:
        p_min = int(raw_parts.min())
        p_max = int(raw_parts.max())
        if p_min < 0:
          raise ValueError(
              f'partitions must be non-negative; got min {p_min}.'
          )
        if p_max > _INT32_MAX:
          raise ValueError(
              f'partitions must fit in int32 (<= {_INT32_MAX}); got max'
              f' {p_max}.'
          )
      parts_np = raw_parts.astype(np.int32, copy=False)

    object.__setattr__(self, 'node_coords', coords_np)
    object.__setattr__(self, 'elements', elems_np)
    object.__setattr__(self, 'physical_groups', groups_dict)
    object.__setattr__(self, 'periodic_links', links_np)
    object.__setattr__(self, 'partitions', parts_np)

  def replace(self, **changes: Any) -> Self:
    """Returns a validated copy of this ``Premesh`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace`` (re-validated by ``__post_init__``).

    Returns:
      New validated ``Premesh`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  @classmethod
  def create(
      cls,
      node_coords: ArrayLike,
      elements: ArrayLike,
      order: int | None = None,
      gridpoints_1d: Nodes1D | None = None,
      physical_groups: Mapping[str, ArrayLike] | None = None,
      periodic_links: ArrayLike | None = None,
      partitions: ArrayLike | None = None,
  ) -> Self:
    """Creates a validated ``Premesh`` instance.

    Args:
      node_coords: 2D array of shape ``(num_nodes, ndim)`` giving nodal
        coordinates. Floating-point dtype (``float32`` or ``float64``) is
        preserved; integer inputs are converted to ``float64``.
      elements: 2D integer array of shape ``(num_elements,
        num_nodes_per_element)``.
      order: Optional explicit polynomial order. If ``None``, inferred as
        ``gridpoints_1d.num_points - 1``.
      gridpoints_1d: Optional 1D reference node distribution. If ``None``,
        defaults to uniformly spaced ``NodeType.NEWTON_COTES`` nodes.
      physical_groups: Optional mapping from physical-entity name to integer
        facet array. If ``None``, defaults to an empty mapping.
      periodic_links: Optional integer array of shape ``(num_facets, 2,
        num_nodes_per_facet)``. If ``None``, the premesh has no periodic
        identifications.
      partitions: Optional 1D integer array of shape ``(num_elements,)`` giving
        per-element partition assignments. If ``None``, the premesh is
        unpartitioned.

    Returns:
      A ``Premesh`` object.

    Raises:
      ValueError: If array dimensions, element node counts, or partition lengths
        are invalid.
    """
    coords_np = np.asarray(node_coords)
    elems_np = np.asarray(elements)
    if gridpoints_1d is None:
      if coords_np.ndim != 2:
        raise ValueError(
            f'node_coords must be 2D; got shape {coords_np.shape!r}.'
        )
      ndim = coords_np.shape[-1]
      if ndim < 1:
        raise ValueError(
            f'node_coords spatial dimension must be >= 1; got {ndim}.'
        )
      if elems_np.ndim != 2:
        raise ValueError(f'elements must be 2D; got shape {elems_np.shape!r}.')
      num_nodes_per_element = elems_np.shape[-1]
      num_points = int(round(num_nodes_per_element ** (1.0 / ndim)))
      if num_points**ndim != num_nodes_per_element:
        raise ValueError(
            f'Cannot infer 1D gridpoint count from {num_nodes_per_element}'
            f' nodes per element in {ndim}D.'
        )
      gridpoints_1d = Nodes1D.create(
          num_points=num_points, node_type=NodeType.NEWTON_COTES
      )

    resolved_order = gridpoints_1d.num_points - 1 if order is None else order

    return cls(
        order=resolved_order,
        gridpoints_1d=gridpoints_1d,
        node_coords=coords_np,
        elements=elems_np,
        physical_groups=(
            {}
            if physical_groups is None
            else {k: np.asarray(v) for k, v in physical_groups.items()}
        ),
        periodic_links=(
            None if periodic_links is None else np.asarray(periodic_links)
        ),
        partitions=None if partitions is None else np.asarray(partitions),
    )

  @property
  def ndim(self) -> int:
    """Spatial dimension of the premesh."""
    return self.node_coords.shape[-1]

  @property
  def num_nodes(self) -> int:
    """Total number of nodes in the premesh."""
    return self.node_coords.shape[-2]

  @property
  def num_elements(self) -> int:
    """Total number of elements in the premesh."""
    return len(self.elements)

  @property
  def num_nodes_per_element(self) -> int:
    """Number of collocation nodes per element."""
    return self.elements.shape[-1]

  def is_partitioned(self) -> bool:
    """Checks whether per-element partition IDs are attached.

    Returns:
      ``True`` if ``self.partitions`` is not ``None``, ``False`` otherwise.
    """
    return self.partitions is not None

  def finalize(
      self,
      axis_name: AxisName | None = None,
      *,
      jax_mesh: sharding.Mesh | None = None,
      devices: Sequence[jax.Device] | None = None,
      num_partitions: int | None = None,
  ) -> Mesh:
    """Materializes this ``Premesh`` as a device-placed (and sharded) ``Mesh``.

    For an unpartitioned premesh, builds single-device connectivity and periodic
    exchange arrays. For a partitioned premesh, computes per-partition local
    connectivity, boundary masks, and combined intra-/inter-partition exchange
    indices on host NumPy, then places every dynamic field directly onto
    ``NamedSharding(jax_mesh, PartitionSpec(axis_name))`` (compatible with both
    1D and multi-axis ``jax.sharding.Mesh`` instances, and both
    ``AxisType.Auto`` and ``AxisType.Explicit`` axes).

    Args:
      axis_name: Hashable mesh axis name for partitioned finalization. May be
        omitted if ``jax_mesh`` is a 1D mesh (in which case its sole axis name
        is inferred); must be ``None`` for an unpartitioned premesh.
      jax_mesh: Optional ``jax.sharding.Mesh`` whose ``axis_name`` dimension has
        size at least ``1 + max(partitions)`` (any trailing partitions beyond
        ``max(partitions)`` are padded as empty ``SENTINEL`` rows). If ``None``
        when partitioned, a topology-aware 1D ``AxisType.Auto`` mesh of size
        ``num_partitions`` (or ``1 + max(partitions)`` if omitted) is
        constructed from ``devices`` (or ``jax.devices()``). Must be ``None``
        for an unpartitioned premesh.
      devices: Optional explicit device sequence used when constructing a
        default ``jax_mesh`` (or placing an unpartitioned mesh onto
        ``devices[0]``). Cannot be combined with ``jax_mesh``.
      num_partitions: Optional explicit partition count ``>= 1 +
        max(partitions)`` for partitioned finalization (useful when a graph
        partitioner leaves trailing partition IDs empty and ``jax_mesh`` is
        ``None``). When both ``jax_mesh`` and ``num_partitions`` are provided,
        ``jax_mesh.shape[axis_name]`` must equal ``num_partitions``. Must be
        ``None`` for an unpartitioned premesh.

    Returns:
      Finalized ``Mesh`` PyTree preserving ``node_coords.dtype`` (subject to
      ``jax_enable_x64``), with ``axis_name`` and ``jax_mesh`` populated and
      every dynamic array leaf sharded along ``axis_name`` when partitioned.

    Raises:
      ValueError: If sharding arguments conflict with ``is_partitioned()``, if
        ``axis_name`` is missing/empty or absent from ``jax_mesh``, if
        ``num_partitions < 1 + max(partitions)``, or if
        ``jax_mesh.shape[axis_name]`` is smaller than ``1 + max(partitions)``
        (or differs from an explicit ``num_partitions``).
    """
    partitions = self.partitions
    if partitions is None:
      if (
          axis_name is not None
          or jax_mesh is not None
          or num_partitions is not None
      ):
        raise ValueError(
            'axis_name, jax_mesh, and num_partitions must be None for an'
            ' unpartitioned Premesh.'
        )
      node_indices = gather_scatter.get_unique_node_indices(
          node_indices=np.arange(self.num_nodes, dtype=np.int32),
          periodic_links=self.periodic_links,
      )
      physical_masks = {
          name: _mask(
              facets,
              node_indices=node_indices,
              periodic_links=self.periodic_links,
          )
          for name, facets in self.physical_groups.items()
      }
      exchange_gather_indices, exchange_unique_indices = (
          gather_scatter.get_exchange_indices(node_indices)
      )
      mesh = Mesh.create(
          node_coords=self.node_coords,
          elements=self.elements,
          node_indices=node_indices,
          gridpoints_1d=self.gridpoints_1d,
          physical_masks=physical_masks,
          exchange_gather_indices=exchange_gather_indices,
          exchange_unique_indices=exchange_unique_indices,
      )
      if devices is not None:
        device_list = list(devices)
        if not device_list:
          raise ValueError('devices must be non-empty when provided.')
        mesh = jax.device_put(mesh, device_list[0])
      return mesh

    if partitions.ndim != 1 or partitions.size == 0:
      raise ValueError(
          'Cannot finalize a partitioned Premesh with empty partitions; got'
          f' shape {partitions.shape!r}.'
      )
    min_num_partitions = 1 + int(partitions.max())
    if num_partitions is not None:
      if isinstance(num_partitions, (bool, np.bool_)) or not isinstance(
          num_partitions, (int, np.integer)
      ):
        raise ValueError(
            f'num_partitions must be an integer; got {num_partitions!r}.'
        )
      num_partitions_int = int(num_partitions)
      if num_partitions_int < min_num_partitions:
        raise ValueError(
            f'num_partitions ({num_partitions_int}) must be at least'
            f' 1 + max(partitions) = {min_num_partitions}.'
        )
      target_partitions = num_partitions_int
    else:
      target_partitions = min_num_partitions

    resolved_axis, resolved_mesh = _resolve_partition_mesh(
        num_partitions=target_partitions,
        exact_mesh_size=num_partitions is not None,
        axis_name=axis_name,
        jax_mesh=jax_mesh,
        devices=devices,
    )
    element_indices = gather_scatter.group_by_partitions(
        partitions, num_partitions=resolved_mesh.shape[resolved_axis]
    )

    part_elements = _gather_elements_by_partition(
        self.elements, element_indices
    )
    raw_node_indices, local_elements = gather_scatter.get_local_elements(
        part_elements
    )

    # Gather coordinates using raw global node indices, zeroing sentinel slots.
    valid_nodes = raw_node_indices != gather_scatter.SENTINEL
    safe_nodes = np.where(valid_nodes, raw_node_indices, 0)
    part_coords = np.where(
        valid_nodes[..., None],
        self.node_coords[safe_nodes],
        np.zeros((), dtype=self.node_coords.dtype),
    )

    # Deduplicate periodic links and build exchange tables and boundary masks.
    node_indices = gather_scatter.get_unique_node_indices(
        raw_node_indices, periodic_links=self.periodic_links
    )
    exchange_gather_indices, exchange_unique_indices = (
        gather_scatter.get_exchange_indices(node_indices)
    )
    part_sharding = sharding.NamedSharding(
        resolved_mesh, sharding.PartitionSpec(resolved_axis)
    )
    sharded_masks = {
        name: device_put_sharded(
            _mask(
                facets,
                node_indices=node_indices,
                periodic_links=self.periodic_links,
            ),
            part_sharding,
        )
        for name, facets in self.physical_groups.items()
    }

    return Mesh.create(
        node_coords=device_put_sharded(part_coords, part_sharding),
        elements=device_put_sharded(local_elements, part_sharding),
        node_indices=device_put_sharded(node_indices, part_sharding),
        gridpoints_1d=self.gridpoints_1d,
        physical_masks=sharded_masks,
        exchange_gather_indices=device_put_sharded(
            exchange_gather_indices, part_sharding
        ),
        exchange_unique_indices=exchange_unique_indices,
        axis_name=resolved_axis,
        jax_mesh=resolved_mesh,
    )


def _resolve_partition_mesh(
    *,
    num_partitions: int,
    exact_mesh_size: bool = False,
    axis_name: AxisName | None,
    jax_mesh: sharding.Mesh | None,
    devices: Sequence[jax.Device] | None,
) -> tuple[AxisName, sharding.Mesh]:
  """Validates and resolves ``(axis_name, jax_mesh)`` for finalization."""
  if jax_mesh is not None and devices is not None:
    raise ValueError('Cannot specify both jax_mesh and devices in finalize().')

  if jax_mesh is not None:
    if axis_name is None:
      if len(jax_mesh.axis_names) != 1:
        raise ValueError(
            'axis_name must be specified when jax_mesh has'
            f' {len(jax_mesh.axis_names)} axes ({jax_mesh.axis_names!r}).'
        )
      resolved_axis: AxisName = jax_mesh.axis_names[0]
    else:
      if isinstance(axis_name, str) and not axis_name:
        raise ValueError('axis_name must be non-empty.')
      if axis_name not in jax_mesh.axis_names:
        raise ValueError(
            f'axis_name {axis_name!r} not found in jax_mesh axes'
            f' {jax_mesh.axis_names!r}.'
        )
      resolved_axis = axis_name

    mesh_size = jax_mesh.shape[resolved_axis]
    if exact_mesh_size and mesh_size != num_partitions:
      raise ValueError(
          f'Requested num_partitions={num_partitions}, but'
          f' jax_mesh.shape[{resolved_axis!r}] == {mesh_size}.'
      )
    if mesh_size < num_partitions:
      raise ValueError(
          f'Premesh requires at least {num_partitions} partitions, but'
          f' jax_mesh.shape[{resolved_axis!r}] == {mesh_size}.'
      )
    return resolved_axis, jax_mesh

  if axis_name is None or (isinstance(axis_name, str) and not axis_name):
    raise ValueError(
        'A non-empty axis_name is required when finalizing a partitioned'
        ' Premesh.'
    )
  resolved_mesh = make_mesh((num_partitions,), (axis_name,), devices=devices)
  return axis_name, resolved_mesh
