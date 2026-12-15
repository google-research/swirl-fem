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

r"""Gather, scatter, and direct-stiffness exchange across elements & partitions.

Implements the global-to-local continuity operator :math:`u_p = Q u` and its
direct-stiffness summation :math:`Q Q^T` [1, 2] for meshes with arbitrary
combinations of periodic boundary links and multi-device domain partitioning.

The map decomposes as :math:`Q = \mathrm{vstack}(I, Q_p Q_l)`, where :math:`I`
acts on uniquely owned interior degrees of freedom (DOFs), :math:`Q_p` (encoded
by ``gather_indices``) routes participating DOFs between partition-local buffers
and the shared exchange vector, and :math:`Q_l` (encoded by ``unique_indices``)
consolidates multiple intra-partition copies of the same global DOF arising from
periodic identifications.

### Unpartitioned periodicity

For a single partition, ``node_indices`` has shape ``(num_nodes,)`` and stores
each node's canonical global DOF after merging periodic equivalence classes.
Every DOF occurring at least twice is assigned a dense rank in
``[0, num_exchange_dofs)``; ``gather_indices`` lists participating local node
positions and ``unique_indices`` gives their dense DOF ranks.

### Partitioned sharing and periodicity

For ``P`` partitions, ``node_indices`` has shape ``(P, num_local_nodes)`` with
``SENTINEL == -1`` padding uneven partitions. Every global DOF :math:`g_r`
appearing at least twice across all partitions receives multiplicity
:math:`m_r = \max_p \#\{i : \text{node\_indices}[p, i] = g_r\}` columns in
``gather_indices`` (filled with ``SENTINEL`` where a partition owns fewer than
:math:`m_r` copies). When all :math:`m_r = 1` (no intra-partition periodicity),
``unique_indices`` is ``None`` and ``gather_indices`` has shape
``(P, num_exchange_dofs)``. When any :math:`m_r > 1` (combined intra- and
inter-partition periodicity, e.g. 1D slab decompositions of doubly periodic
domains), ``unique_indices`` has length :math:`\sum_r m_r` so local periodic
copies are reduced to ``num_exchange_dofs`` entries before ``lax.psum`` across
``axis_name`` and expanded back to all participating local positions.

References:
  [1] Fischer, P., Kerkemeier, S., Min, M., Lan, Y. H., Phillips, M.,
      Rathnayake, T., Merzari, E., Tomboulides, A., Karakus, A., Chalmers, N.,
      & Warburton, T. (2022). NekRS, a GPU-accelerated spectral element
      Navier-Stokes solver. Parallel Computing, 114, 102982.
  [2] Deville, M. O., Fischer, P. F., & Mund, E. H. (2002). High-order methods
      for incompressible fluid flow (Vol. 9). Cambridge University Press.
"""

from __future__ import annotations

import collections
from collections.abc import Hashable, Sequence
from typing import TypeAlias

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike
import networkx as nx
import numpy as np
from swirl_fem.communication import vma

AxisName: TypeAlias = Hashable

# Sentinel index marking padded / non-participating entries.
SENTINEL = -1
_INT32_MAX = int(np.iinfo(np.int32).max)


def _as_validated_int32(
    arr: ArrayLike, name: str, *, min_value: int
) -> np.ndarray:
  """Validates integer dtype and int32 bounds before casting to ``int32``."""
  raw = np.asarray(arr)
  if not np.issubdtype(raw.dtype, np.integer):
    raise ValueError(f'{name} must have integer dtype; got {raw.dtype}.')
  if raw.size > 0:
    v_min = int(raw.min())
    v_max = int(raw.max())
    if v_min < min_value:
      if min_value == 0:
        raise ValueError(f'{name} must be non-negative; got min {v_min}.')
      raise ValueError(
          f'{name} entries must be >= {min_value}; got min {v_min}.'
      )
    if v_max > _INT32_MAX:
      raise ValueError(
          f'{name} entries must fit in int32 (<= {_INT32_MAX}); got max'
          f' {v_max}.'
      )
  return raw.astype(np.int32, copy=False)


def _safe_index_dtype(idx_dtype: jnp.dtype, oob_index: int) -> jnp.dtype:
  """Returns a signed integer dtype able to hold ``[SENTINEL, oob_index]``."""
  max_signed = int(jnp.iinfo(jax.dtypes.canonicalize_dtype(jnp.int64)).max)
  if oob_index < 0 or oob_index > max_signed:
    raise ValueError(
        f'Index bound {oob_index} exceeds representable signed integer range'
        f' [0, {max_signed}].'
    )
  info = jnp.iinfo(idx_dtype)
  if (
      jnp.issubdtype(idx_dtype, jnp.signedinteger)
      and info.min <= SENTINEL
      and oob_index <= info.max
  ):
    return idx_dtype
  return jnp.dtype(
      jnp.int32
      if oob_index <= _INT32_MAX
      else jax.dtypes.canonicalize_dtype(jnp.int64)
  )


def _normalize_device_indices(
    idx_arr: jax.Array,
    oob_index: int,
    axes: frozenset[AxisName],
) -> tuple[jax.Array, jax.Array]:
  """Maps valid ``[0, oob_index)`` indices as-is and OOB entries to ``oob``.

  Checks bounds in the original unsigned dtype before casting unsigned indices
  to signed integers so large unsigned values never wrap or truncate into valid
  positions.

  Args:
    idx_arr: Integer ``jax.Array`` of raw indices.
    oob_index: Exclusive upper bound (also used as the safe OOB slot index).
    axes: Active varying manual mesh axes to align outputs with.

  Returns:
    Tuple ``(safe_indices, in_bounds)`` with VMA aligned to ``axes``, where
    ``safe_indices`` has signed integer dtype and entries in ``[0, oob_index]``.

  Raises:
    ValueError: If ``idx_arr`` does not have an integer dtype or ``oob_index``
      exceeds the maximum representable signed integer under current x64 mode.
  """
  if not jnp.issubdtype(idx_arr.dtype, jnp.integer):
    raise ValueError(f'indices must have integer dtype; got {idx_arr.dtype}.')
  idx_dtype = _safe_index_dtype(idx_arr.dtype, oob_index)
  oob = vma.ensure_varying(jnp.asarray(oob_index, dtype=idx_dtype), axes)
  if jnp.issubdtype(idx_arr.dtype, jnp.unsignedinteger):
    uinfo = jnp.iinfo(idx_arr.dtype)
    idx_u = vma.ensure_varying(idx_arr, axes)
    if oob_index > uinfo.max:
      in_bounds = vma.ensure_varying(
          jnp.ones(idx_u.shape, dtype=jnp.bool_), axes
      )
      safe_indices = idx_u.astype(idx_dtype)
    else:
      oob_u = vma.ensure_varying(
          jnp.asarray(oob_index, dtype=idx_arr.dtype), axes
      )
      in_bounds = idx_u < oob_u
      safe_indices = jnp.where(in_bounds, idx_u, oob_u).astype(idx_dtype)
    return safe_indices, in_bounds

  idx_cast = (
      idx_arr if idx_arr.dtype == idx_dtype else idx_arr.astype(idx_dtype)
  )
  idx_v = vma.ensure_varying(idx_cast, axes)
  zero_idx = vma.ensure_varying(jnp.zeros((), dtype=idx_dtype), axes)
  in_bounds = (idx_v >= zero_idx) & (idx_v < oob)
  safe_indices = jnp.where(in_bounds, idx_v, oob)
  return safe_indices, in_bounds


def gather(
    u: ArrayLike, indices: ArrayLike, fill_value: ArrayLike = SENTINEL
) -> jax.Array:
  """Gathers entries of 1D array ``u`` at ``indices``, masking OOB entries.

  Indices outside ``[0, len(u))`` (including ``SENTINEL`` and other negative
  indices) are replaced with ``fill_value``, preserving exact adjointness with
  ``scatter`` for all integer indices.

  Args:
    u: 1D array of values to gather from.
    indices: Integer index array of arbitrary shape; positions outside
      ``[0, len(u))`` are replaced by ``fill_value``.
    fill_value: Scalar value (cast to ``u.dtype``) placed at out-of-bounds
      positions. Defaults to ``SENTINEL``.

  Returns:
    ``jax.Array`` with shape ``indices.shape`` and dtype matching ``u``.

  Raises:
    ValueError: If ``u`` is not rank 1 or ``indices`` is not integer-typed.
  """
  u_arr = u if isinstance(u, jax.Array) else jnp.asarray(u)
  if u_arr.ndim != 1:
    raise ValueError(f'Expected a rank-1 array; got shape {u_arr.shape!r}.')
  idx_arr = indices if isinstance(indices, jax.Array) else jnp.asarray(indices)
  if not jnp.issubdtype(idx_arr.dtype, jnp.integer):
    raise ValueError(f'indices must have integer dtype; got {idx_arr.dtype}.')
  axes = vma.union_varying_axes(u_arr, idx_arr, fill_value)
  fill_v = vma.ensure_varying(jnp.asarray(fill_value, dtype=u_arr.dtype), axes)
  length = u_arr.shape[0]
  if length == 0:
    return jnp.broadcast_to(fill_v, idx_arr.shape)
  u_v = vma.ensure_varying(u_arr, axes)
  safe_indices, in_bounds = _normalize_device_indices(idx_arr, length, axes)
  if not axes:
    gathered = u_v.at[safe_indices].get(mode='fill', fill_value=0)
    return jnp.where(in_bounds, gathered, fill_v)
  padded = lax.concatenate((u_v, fill_v[jnp.newaxis]), dimension=0)
  return padded.at[safe_indices].get(mode='promise_in_bounds')


def scatter(u: ArrayLike, indices: ArrayLike, num_nodes: int) -> jax.Array:
  """Scatter-adds entries of ``u`` into a 1D array of length ``num_nodes``.

  Entries whose index lies outside ``[0, num_nodes)`` (including ``SENTINEL``
  and other negative indices) are ignored.

  Args:
    u: Array of elemental values to accumulate.
    indices: Integer index array with the same shape as ``u`` mapping each entry
      to a destination node in ``[0, num_nodes)`` or ``SENTINEL``.
    num_nodes: Non-negative length of the output nodal array.

  Returns:
    1D ``jax.Array`` of shape ``(num_nodes,)`` and dtype matching ``u``.

  Raises:
    ValueError: If ``u`` and ``indices`` have different shapes, if
      ``indices`` is not integer-typed, or if ``num_nodes < 0``.
  """
  u_arr = u if isinstance(u, jax.Array) else jnp.asarray(u)
  idx_arr = indices if isinstance(indices, jax.Array) else jnp.asarray(indices)
  if u_arr.shape != idx_arr.shape:
    raise ValueError(
        f'Expected u and indices to share shape; got {u_arr.shape!r} vs'
        f' {idx_arr.shape!r}.'
    )
  if not jnp.issubdtype(idx_arr.dtype, jnp.integer):
    raise ValueError(f'indices must have integer dtype; got {idx_arr.dtype}.')
  if num_nodes < 0:
    raise ValueError(f'num_nodes must be non-negative; got {num_nodes}.')
  axes = vma.union_varying_axes(u_arr, idx_arr)
  base = vma.ensure_varying(jnp.zeros((num_nodes,), dtype=u_arr.dtype), axes)
  if num_nodes == 0 or u_arr.size == 0:
    return base
  u_v = vma.ensure_varying(u_arr, axes)
  safe_indices, mask = _normalize_device_indices(idx_arr, num_nodes, axes)
  zero_u = vma.ensure_varying(jnp.zeros(u_arr.shape, dtype=u_arr.dtype), axes)
  masked_u = vma.safe_where(mask, u_v, zero_u)
  if not axes:
    return base.at[safe_indices].add(masked_u, mode='drop')
  padded_base = vma.ensure_varying(
      jnp.zeros((num_nodes + 1,), dtype=u_arr.dtype), axes
  )
  out = padded_base.at[safe_indices].add(masked_u, mode='promise_in_bounds')
  if jnp.issubdtype(u_arr.dtype, jnp.inexact):
    return vma.slice_prefix_1d(out, num_nodes)
  return out[:num_nodes]


def get_unique_node_indices(
    node_indices: np.ndarray, periodic_links: np.ndarray | None
) -> np.ndarray:
  """Deduplicates global node indices using periodic facet identifications.

  Connected components of periodically linked nodes are collapsed to their
  minimum global node index. ``SENTINEL`` entries are preserved unchanged.

  Args:
    node_indices: Integer array of shape ``(num_nodes,)`` (unpartitioned) or
      ``(num_partitions, num_local_nodes)`` (partitioned) giving global node
      indices prior to periodic identification.
    periodic_links: Optional integer array of shape ``(num_facets, 2,
      num_nodes_per_facet)`` pairing periodically identified facet nodes. If
      ``None`` or empty, ``node_indices`` is returned as an ``int32`` array
      without modification.

  Returns:
    ``np.ndarray`` of dtype ``int32`` and shape ``node_indices.shape`` holding
    canonical global DOF indices.
  """
  indices = _as_validated_int32(
      node_indices, 'node_indices', min_value=SENTINEL
  )
  if periodic_links is None or periodic_links.size == 0 or indices.size == 0:
    return indices

  periodic_mapping = _get_periodic_mapping(periodic_links)
  if not periodic_mapping:
    return indices

  flat = indices.ravel()
  mapped = np.fromiter(
      (periodic_mapping.get(int(idx), int(idx)) for idx in flat),
      dtype=np.int32,
      count=flat.size,
  )
  return mapped.reshape(indices.shape)


def get_exchange_indices(
    node_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
  """Computes ``(gather_indices, unique_indices)`` for ``exchange``.

  Supports unpartitioned meshes (rank 1) and partitioned meshes (rank 2) with
  inter-partition shared nodes, inter-partition periodic links, intra-partition
  periodic links, and uneven ``SENTINEL`` padding.

  Args:
    node_indices: Integer array of canonical global DOF indices with shape
      ``(num_nodes,)`` (unpartitioned) or ``(num_partitions, num_local_nodes)``
      (partitioned).

  Returns:
    Tuple ``(gather_indices, unique_indices)`` of ``int32`` ``np.ndarray``s. In
    the partitioned case without intra-partition periodicity,
    ``unique_indices`` is ``None``.

  Raises:
    ValueError: If ``node_indices.ndim`` is not 1 or 2, or has invalid dtype or
      out-of-range entries.
  """
  indices = _as_validated_int32(
      node_indices, 'node_indices', min_value=SENTINEL
  )
  if indices.ndim not in (1, 2):
    raise ValueError(f'node_indices must have ndim 1 or 2; got {indices.ndim}.')
  if indices.ndim == 2:
    return _get_exchange_indices_partitioned(indices)
  return _get_exchange_indices_unpartitioned(indices)


def exchange(
    u: jax.Array,
    gather_indices: ArrayLike | None,
    unique_indices: np.ndarray | Sequence[int] | None = None,
    axis_name: AxisName | None = None,
) -> jax.Array:
  """Applies direct-stiffness summation :math:`Q Q^T(u)` across shared nodes.

  Sums contributions at all periodic and inter-partition shared DOFs while
  preserving ``u.dtype`` and leaving ``SENTINEL``-padded node slots untouched.

  When ``axis_name`` is not ``None``, this function executes inside a mapped
  context over ``axis_name`` (such as ``jax.shard_map(..., check_vma=True)`` or
  ``Mesh.jit``), where ``u`` has per-partition shape ``(num_local_nodes,)`` and
  ``gather_indices`` has per-partition shape ``(num_gather_slots,)``.
  ``unique_indices`` is identical across partitions and held as concrete static
  metadata.

  Args:
    u: 1D ``jax.Array`` of nodal values with shape ``(num_nodes,)``.
    gather_indices: Optional 1D integer array of local node positions (with
      ``SENTINEL`` for non-owned slots). If ``None`` or empty, returns ``u``
      unchanged.
    unique_indices: Optional static 1D sequence or ``np.ndarray`` of dense
      exchange DOF ranks in ``[0, num_unique_dofs)`` handling intra-partition
      periodicity. If ``None``, each slot in ``gather_indices`` already maps to
      a distinct global DOF.
    axis_name: Optional hashable mesh axis name for inter-partition
      ``lax.psum``. If ``None``, performs a single-partition exchange.

  Returns:
    1D ``jax.Array`` of shape ``u.shape`` and dtype ``u.dtype`` containing
    :math:`Q Q^T(u)`.
  """
  if u.ndim != 1:
    raise ValueError(f'Expected rank-1 u in exchange; got shape {u.shape!r}.')
  if gather_indices is None:
    return u
  if not isinstance(gather_indices, jax.core.Tracer):
    raw_g = np.asarray(gather_indices)
    if raw_g.ndim != 1:
      raise ValueError(f'gather_indices must be 1D; got shape {raw_g.shape!r}.')
    if not np.issubdtype(raw_g.dtype, np.integer):
      raise ValueError(
          f'gather_indices must have integer dtype; got {raw_g.dtype}.'
      )
    if raw_g.size > 0 and u.shape[0] > 0:
      g_min = int(raw_g.min())
      g_max = int(raw_g.max())
      if g_min < SENTINEL or g_max >= u.shape[0]:
        raise ValueError(
            'gather_indices entries must be SENTINEL (-1) or in'
            f' [0, {u.shape[0]}); got range [{g_min}, {g_max}].'
        )
  gather_idx = jnp.asarray(gather_indices)
  if gather_idx.ndim != 1:
    raise ValueError(
        f'gather_indices must be 1D; got shape {gather_idx.shape!r}.'
    )
  if not jnp.issubdtype(gather_idx.dtype, jnp.integer):
    raise ValueError(
        f'gather_indices must have integer dtype; got {gather_idx.dtype}.'
    )
  if gather_idx.size == 0 or u.size == 0:
    return u

  axes = vma.union_varying_axes(u, gather_idx)
  u_v = vma.ensure_varying(u, axes)
  safe_gather, mask = _normalize_device_indices(gather_idx, u.shape[0], axes)
  zero_pad = vma.ensure_varying(jnp.zeros((1,), dtype=u.dtype), axes)
  padded_u = lax.concatenate((u_v, zero_pad), dimension=0)
  initial_values = padded_u.at[safe_gather].get(mode='promise_in_bounds')

  uniq_idx: jax.Array | None = None
  if unique_indices is not None:
    raw_uniq = np.asarray(unique_indices)
    if raw_uniq.ndim != 1:
      raise ValueError(
          f'unique_indices must be 1D; got shape {raw_uniq.shape!r}.'
      )
    if raw_uniq.shape != gather_idx.shape:
      raise ValueError(
          f'unique_indices shape {raw_uniq.shape!r} must match gather_indices'
          f' shape {gather_idx.shape!r}.'
      )
    uniq_np = _as_validated_int32(raw_uniq, 'unique_indices', min_value=0)
    max_rank = int(uniq_np.max())
    if max_rank >= uniq_np.size:
      raise ValueError(
          'unique_indices must contain dense ranks in'
          f' [0, {uniq_np.size}); got max {max_rank}.'
      )
    num_unique_nodes = 1 + max_rank
    uniq_idx = vma.array_const(uniq_np, jnp.int32, u_v)
    uniq_base = vma.ensure_varying(
        jnp.zeros((num_unique_nodes,), dtype=u.dtype), axes
    )
    updates = uniq_base.at[uniq_idx].add(
        initial_values, mode='promise_in_bounds'
    )
  else:
    updates = initial_values

  if axis_name is not None:
    updates = vma.ensure_varying(lax.psum(updates, axis_name=axis_name), axes)

  if uniq_idx is not None:
    updates = updates.at[uniq_idx].get(mode='promise_in_bounds')

  # Non-sentinel entries in `gather_indices` are distinct within each partition,
  # so adding `updates - initial_values` sets each participating node to its
  # summed value while leaving sentinel slots unmodified.
  zeros = vma.ensure_varying(jnp.zeros(gather_idx.shape, dtype=u.dtype), axes)
  delta = vma.safe_where(mask, updates - initial_values, zeros)
  if not axes:
    return u_v.at[safe_gather].add(delta, mode='drop')
  out = padded_u.at[safe_gather].add(delta, mode='promise_in_bounds')
  if jnp.issubdtype(u.dtype, jnp.inexact):
    return vma.slice_prefix_1d(out, u.shape[0])
  return out[: u.shape[0]]


def _get_periodic_mapping(periodic_links: np.ndarray | None) -> dict[int, int]:
  """Maps periodically connected node IDs to each component's minimum ID."""
  if periodic_links is None or periodic_links.size == 0:
    return {}

  links = _as_validated_int32(periodic_links, 'periodic_links', min_value=0)
  if links.ndim != 3 or links.shape[1] != 2:
    raise ValueError(
        'periodic_links must have shape (num_facets, 2, num_nodes_per_facet);'
        f' got {links.shape!r}.'
    )
  edges = np.transpose(links, axes=(0, 2, 1)).reshape((-1, 2)).tolist()
  periodicity_graph: nx.Graph = nx.Graph(edges)

  periodic_mapping: dict[int, int] = {}
  for component in nx.connected_components(periodicity_graph):
    representative = int(min(component))
    for node in component:
      periodic_mapping[int(node)] = representative
  return periodic_mapping


def _get_exchange_indices_unpartitioned(
    node_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes exchange index arrays for an unpartitioned 1D ``node_indices``."""
  counter = collections.Counter(node_indices.tolist())
  sorted_shared = sorted(
      idx for idx, count in counter.items() if idx != SENTINEL and count > 1
  )
  exchange_mapping = {idx: rank for rank, idx in enumerate(sorted_shared)}

  gather_list: list[int] = []
  unique_list: list[int] = []
  for pos, idx in enumerate(node_indices.tolist()):
    rank = exchange_mapping.get(idx)
    if rank is not None:
      gather_list.append(pos)
      unique_list.append(rank)

  return (
      np.array(gather_list, dtype=np.int32),
      np.array(unique_list, dtype=np.int32),
  )


def _get_exchange_indices_partitioned(
    node_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
  """Computes exchange index arrays for a partitioned 2D ``node_indices``."""
  num_partitions = node_indices.shape[0]
  counter = collections.Counter(node_indices.ravel().tolist())
  sorted_shared = sorted(
      idx for idx, count in counter.items() if idx != SENTINEL and count > 1
  )
  num_shared = len(sorted_shared)
  if num_shared == 0:
    return np.empty((num_partitions, 0), dtype=np.int32), None

  exchange_mapping = {idx: rank for rank, idx in enumerate(sorted_shared)}

  # Collect per-partition local positions for each shared global DOF.
  per_part_positions: list[dict[int, list[int]]] = [
      collections.defaultdict(list) for _ in range(num_partitions)
  ]
  max_multiplicity = np.ones((num_shared,), dtype=np.int32)
  for partition_idx in range(num_partitions):
    part_map = per_part_positions[partition_idx]
    for pos, node_idx in enumerate(node_indices[partition_idx].tolist()):
      rank = exchange_mapping.get(node_idx)
      if rank is None:
        continue
      slots = part_map[rank]
      slots.append(pos)
      if len(slots) > max_multiplicity[rank]:
        max_multiplicity[rank] = len(slots)

  has_intra_periodicity = bool(np.any(max_multiplicity > 1))
  if not has_intra_periodicity:
    gather_indices = np.full(
        shape=(num_partitions, num_shared), fill_value=SENTINEL, dtype=np.int32
    )
    for partition_idx, part_map in enumerate(per_part_positions):
      for rank, slots in part_map.items():
        gather_indices[partition_idx, rank] = slots[0]
    return gather_indices, None

  # Allocate `max_multiplicity[rank]` columns per shared global DOF and record
  # the corresponding dense DOF rank in `unique_indices`.
  col_offsets = np.zeros((num_shared + 1,), dtype=np.int32)
  np.cumsum(max_multiplicity, out=col_offsets[1:])
  total_cols = int(col_offsets[-1])
  gather_indices = np.full(
      shape=(num_partitions, total_cols), fill_value=SENTINEL, dtype=np.int32
  )
  unique_indices = np.repeat(
      np.arange(num_shared, dtype=np.int32), max_multiplicity
  )
  for partition_idx, part_map in enumerate(per_part_positions):
    for rank, slots in part_map.items():
      start = int(col_offsets[rank])
      for offset, pos in enumerate(slots):
        gather_indices[partition_idx, start + offset] = pos

  return gather_indices, unique_indices


def _pad_evenly(indices: Sequence[np.ndarray]) -> list[np.ndarray]:
  """Right-pads 1D arrays with ``SENTINEL`` to match the longest entry."""
  if not indices:
    return []
  max_len = max(len(arr) for arr in indices)
  return [
      np.concatenate([
          np.asarray(arr, dtype=np.int32),
          np.full((max_len - len(arr),), SENTINEL, dtype=np.int32),
      ])
      for arr in indices
  ]


def group_by_partitions(
    partitions: ArrayLike, *, num_partitions: int | None = None
) -> np.ndarray:
  """Groups item indices by partition ID into a ``SENTINEL``-padded 2D array.

  Args:
    partitions: 1D non-empty integer array with entries in ``[0, P)``, where
      ``partitions[i] == p`` assigns index ``i`` to partition ``p``.
    num_partitions: Optional explicit partition count ``P >= 1 +
      max(partitions)``. When provided, trailing empty partitions in ``[1 +
      max(partitions), P)`` are included as all-``SENTINEL`` rows. If ``None``,
      defaults to ``1 + max(partitions)``.

  Returns:
    ``int32`` ``np.ndarray`` of shape ``(P, max_items_per_partition)`` where row
    ``p`` holds the sorted indices assigned to partition ``p``, padded on the
    right with ``SENTINEL``.

  Raises:
    ValueError: If ``partitions`` is not a non-empty 1D array of non-negative
      integers or if ``num_partitions < 1 + max(partitions)``.
  """
  part_arr = _as_validated_int32(partitions, 'partitions', min_value=0)
  if part_arr.ndim != 1 or part_arr.size == 0:
    raise ValueError(
        'partitions must be a non-empty 1D array; got shape'
        f' {part_arr.shape!r}.'
    )
  required = 1 + int(part_arr.max())
  if num_partitions is None:
    resolved_num = required
  else:
    if num_partitions < required:
      raise ValueError(
          f'num_partitions ({num_partitions}) must be at least'
          f' 1 + max(partitions) = {required}.'
      )
    resolved_num = num_partitions
  grouped: list[list[int]] = [[] for _ in range(resolved_num)]
  for idx, part_id in enumerate(part_arr.tolist()):
    grouped[part_id].append(idx)
  padded = _pad_evenly([np.asarray(g, dtype=np.int32) for g in grouped])
  return np.stack(padded, axis=0).astype(np.int32, copy=False)


def get_local_elements(
    elements: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
  """Renumbers partitioned elements from global to partition-local node IDs.

  For each partition ``p``, collects the sorted distinct non-``SENTINEL`` node
  indices appearing in ``elements[p]`` into ``node_indices[p]`` (padded across
  partitions with ``SENTINEL``) and rewrites ``elements[p]`` to use the
  corresponding ``0..K_p - 1`` local indices while preserving ``SENTINEL``
  entries.

  Args:
    elements: Integer array of shape ``(num_partitions, *local_shape)`` (rank at
      least 2) containing global node indices and optional ``SENTINEL`` padding.

  Returns:
    Tuple ``(node_indices, local_elements)`` of ``int32`` ``np.ndarray``s where
    ``node_indices`` has shape ``(num_partitions, max_nodes_per_partition)`` and
    ``local_elements`` has shape ``elements.shape``.

  Raises:
    ValueError: If ``elements`` has rank less than 2 or non-integer dtype.
  """
  elem_i32 = _as_validated_int32(elements, 'elements', min_value=SENTINEL)
  if elem_i32.ndim < 2:
    raise ValueError(
        f'elements must have rank at least 2; got shape {elem_i32.shape!r}.'
    )

  per_part_unique = [np.unique(part[part != SENTINEL]) for part in elem_i32]
  node_indices_list = _pad_evenly(per_part_unique)

  local_elements_list: list[np.ndarray] = []
  for part, uniq in zip(elem_i32, per_part_unique, strict=True):
    if uniq.size == 0 or part.size == 0:
      local_elements_list.append(np.full(part.shape, SENTINEL, dtype=np.int32))
      continue
    valid = part != SENTINEL
    safe_part = np.where(valid, part, uniq[0])
    positions = np.searchsorted(uniq, safe_part).astype(np.int32)
    local_elements_list.append(np.where(valid, positions, np.int32(SENTINEL)))

  return np.stack(node_indices_list, axis=0), np.stack(
      local_elements_list, axis=0
  )
