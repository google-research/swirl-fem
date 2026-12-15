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

"""Crystal router [1], a sparse dynamic all-to-all collective operation.

References:
  [1] Fox GC, Johnson MA, Lyzenga GA, Otto SW, Salmon JK, Walker DW. Solving
      Problems on Concurrent Processors. Prentice-Hall, 1988.
      See also https://dl.acm.org/doi/10.1145/62297.62390.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import functools
from typing import Any, Literal, Protocol, Self, TypeVar, overload

import jax
from jax import core
from jax import lax
from jax import sharding
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import AxisName
from swirl_fem.communication.jit_distributed import device_put_sharded
from swirl_fem.communication.jit_distributed import jit_distributed
from swirl_fem.communication.semi_traced_scalar import SemiTracedScalar

_T = TypeVar('_T')


class CrystalRouterFn(Protocol):
  """Callable protocol returned by ``crystal_router_setup``."""

  @overload
  def __call__(
      self,
      n: ArrayLike,
      data: ArrayLike,
      target: ArrayLike,
      return_source: Literal[True] = True,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    ...

  @overload
  def __call__(
      self,
      n: ArrayLike,
      data: ArrayLike,
      target: ArrayLike,
      return_source: Literal[False],
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, jax.Array]:
    ...

  @overload
  def __call__(
      self,
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: Literal[True] = True,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T, jax.Array]:
    ...

  @overload
  def __call__(
      self,
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: Literal[False],
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T]:
    ...

  @overload
  def __call__(
      self,
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: bool,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T, jax.Array] | tuple[jax.Array, _T]:
    ...


CrystalRouter = CrystalRouterFn


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CrystalData:
  """Collection of parallel buffer arrays sharing a dynamic length ``n``.

  Attributes:
    data: List of ``jax.Array`` buffers sharing a common leading buffer
      dimension (or second dimension when sharded across partitions).
    n: Integer scalar ``jax.Array`` giving the active entry count along the
      buffer dimension (or 1D array of shape ``(num_partitions,)`` outside
      ``shard_map``).
  """

  data: list[jax.Array]
  n: jax.Array

  def replace(self, **changes: Any) -> Self:
    """Returns a copy of this ``CrystalData`` with updated fields.

    Args:
      **changes: Field names and replacement values forwarded to
        ``dataclasses.replace``.

    Returns:
      New ``CrystalData`` instance with ``changes`` applied.
    """
    return dataclasses.replace(self, **changes)

  def resize(self, size: int) -> CrystalData:
    """Returns a copy whose arrays are truncated or zero-padded to ``size``.

    Args:
      size: Non-negative target static length along axis 0.

    Returns:
      Resized ``CrystalData`` retaining the same dynamic count ``n``.
    """
    return CrystalData(
        data=_pad_to_size(self.data, size=size),
        n=self.n,
    )

  def select(self, mask: ArrayLike, size: int) -> CrystalData:
    """Compacts entries where ``mask`` is true into buffers of length ``size``.

    Args:
      mask: 1D boolean array matching the static length of ``self.data[0]``.
      size: Static output length along axis 0 (zero-padded beyond active count).

    Returns:
      Selected ``CrystalData`` with ``n = sum(mask)`` and static length
      ``size``.
    """
    mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
    n_axes = vma.union_varying_axes(mask_arr, self.n)
    count_dtype = _safe_count_dtype(self.n.dtype)
    count = vma.ensure_varying(
        jnp.sum(mask_arr, axis=0, dtype=count_dtype), n_axes
    )
    if not self.data:
      return CrystalData(data=[], n=count)
    fill_idx = vma.ensure_matching_vma(
        jnp.asarray(self.data[0].shape[0]), mask_arr
    )
    (indices,) = jnp.where(mask_arr, size=size, fill_value=fill_idx)
    selected: list[jax.Array] = []
    for a in self.data:
      axes = vma.union_varying_axes(a, indices)
      a_v = vma.ensure_varying(a, axes)
      idx_v = vma.ensure_varying(indices, axes)
      zero_pad = vma.ensure_varying(
          jnp.zeros((1,) + a.shape[1:], dtype=a.dtype), axes
      )
      padded = lax.concatenate((a_v, zero_pad), dimension=0)
      selected.append(padded.at[idx_v].get(mode='promise_in_bounds'))
    return CrystalData(data=selected, n=count)

  def __add__(self, other: CrystalData) -> CrystalData:
    """Concatenates active entries of ``other`` immediately after ``self``.

    Requires ``a.shape[0] >= self.n + b.shape[0]`` for paired arrays ``(a, b)``
    because ``lax.dynamic_update_slice`` clamps start indices to fit the full
    static length of ``b`` (including trailing padding beyond ``other.n``).

    Args:
      other: ``CrystalData`` to append onto ``self``.

    Returns:
      Concatenated ``CrystalData`` with the static length of ``self`` and
      dynamic length ``self.n + other.n``.
    """
    updated: list[jax.Array] = []
    for a, b in zip(self.data, other.data, strict=True):
      axes = vma.union_varying_axes(a, b, self.n)
      a_v = vma.ensure_varying(a, axes)
      b_v = vma.ensure_varying(b, axes)
      n_v = vma.ensure_varying(self.n, axes)
      if (
          axes
          and not jax.dtypes.issubdtype(a_v.dtype, jax.dtypes.prng_key)
          and jnp.issubdtype(a_v.dtype, jnp.inexact)
          and not getattr(jax.config, 'jax_auto_pcast', True)
      ):
        updated.append(_dynamic_update_axis0_vma(a_v, b_v, n_v))
      else:
        zero_idx = vma.ensure_varying(jnp.zeros((), dtype=self.n.dtype), axes)
        updated.append(
            lax.dynamic_update_slice(
                a_v, b_v, start_indices=(n_v,) + (zero_idx,) * (a.ndim - 1)
            )
        )
    n_axes = vma.union_varying_axes(self.n, other.n)
    total_n = vma.ensure_varying(self.n, n_axes) + vma.ensure_varying(
        other.n, n_axes
    )
    return CrystalData(data=updated, n=total_n)


@jax.custom_jvp
def _dynamic_update_axis0_vma(
    operand: jax.Array, update: jax.Array, start: jax.Array
) -> jax.Array:
  """Updates ``operand[start:start+len(update)]`` with JVP/VJP VMA safety."""
  axes = vma.union_varying_axes(operand, update, start)
  op_v = vma.ensure_varying(operand, axes)
  up_v = vma.ensure_varying(update, axes)
  st_v = vma.ensure_varying(start, axes)
  zero_i = vma.ensure_varying(jnp.zeros((), dtype=st_v.dtype), axes)
  return lax.dynamic_update_slice(
      op_v, up_v, start_indices=(st_v,) + (zero_i,) * (op_v.ndim - 1)
  )


@_dynamic_update_axis0_vma.defjvp
def _dynamic_update_axis0_vma_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  """JVP rule for ``_dynamic_update_axis0_vma`` using VMA-safe scatter-add."""
  operand, update, start = primals
  dop, dup, _ = tangents
  primal_out = _dynamic_update_axis0_vma(operand, update, start)
  n_op = operand.shape[0]
  n_up = update.shape[0]
  axes = vma.union_varying_axes(dop, dup, start)
  dop_v = vma.ensure_varying(dop, axes)
  dup_v = vma.ensure_varying(dup, axes)
  st_i32 = vma.ensure_varying(start.astype(jnp.int32), axes)
  zero_i = vma.ensure_varying(jnp.int32(0), axes)
  max_st = vma.ensure_varying(jnp.int32(max(n_op - n_up, 0)), axes)
  clamped = jnp.minimum(jnp.maximum(st_i32, zero_i), max_st)
  iota_op = vma.ensure_varying(jnp.arange(n_op, dtype=jnp.int32), axes)
  in_win = (iota_op >= clamped) & (
      iota_op < clamped + vma.ensure_varying(jnp.int32(n_up), axes)
  )
  keep_shape = (n_op,) + (1,) * (operand.ndim - 1)
  keep_w = (~in_win).astype(primal_out.dtype).reshape(keep_shape)
  kept = dop_v * keep_w
  if n_up == 0:
    return primal_out, kept
  slot_idx = clamped + vma.ensure_varying(
      jnp.arange(n_up, dtype=jnp.int32), axes
  )
  return primal_out, kept.at[slot_idx].add(dup_v, mode='promise_in_bounds')


def _safe_count_dtype(dtype: jnp.dtype) -> jnp.dtype:
  """Promotes narrow or unsigned integer count dtypes to avoid overflow."""
  resolved = jnp.dtype(dtype)
  if resolved in (jnp.int32, jnp.int64):
    return resolved
  if resolved in (jnp.uint32, jnp.uint64):
    return jax.dtypes.canonicalize_dtype(jnp.int64)
  return jnp.dtype(jnp.int32)


def _safe_target_dtype(dtype: jnp.dtype, num_partitions: int) -> jnp.dtype:
  """Promotes ``dtype`` if it cannot represent ``[0, num_partitions]``."""
  resolved = jnp.dtype(dtype)
  info = jnp.iinfo(resolved)
  if info.min <= 0 and info.max >= num_partitions:
    return resolved
  return jnp.dtype(jnp.int32 if num_partitions <= 2**31 - 1 else jnp.int64)


def _extract_addressable_rows(
    arr: ArrayLike,
) -> list[tuple[int, np.ndarray]] | None:
  """Extracts locally addressable ``(row_offset, rows)`` slices if concrete."""
  if isinstance(arr, core.Tracer):
    return None
  if isinstance(arr, jax.Array):
    if arr.is_fully_addressable:
      return [(0, np.asarray(arr))]
    chunks: list[tuple[int, np.ndarray]] = []
    seen_offsets: set[int] = set()
    for shard in arr.addressable_shards:
      if not shard.index or shard.index[0] is None:
        continue
      start = 0 if shard.index[0].start is None else int(shard.index[0].start)
      if start in seen_offsets:
        continue
      seen_offsets.add(start)
      chunks.append((start, np.asarray(shard.data)))
    return chunks
  return [(0, np.asarray(arr))]


def _validate_active_targets(
    n: ArrayLike, target: ArrayLike, num_partitions: int, static_len: int
) -> None:
  """Validates active destination indices lie in ``[0, num_partitions)``."""
  if static_len == 0:
    return
  n_chunks = _extract_addressable_rows(n)
  tgt_chunks = _extract_addressable_rows(target)
  if n_chunks is None or tgt_chunks is None:
    return
  n_by_row: dict[int, int] = {}
  for offset, chunk in n_chunks:
    for i, val in enumerate(np.ravel(chunk).tolist()):
      n_by_row[offset + i] = int(val)
  for offset, chunk in tgt_chunks:
    if chunk.ndim != 2:
      continue
    for i in range(chunk.shape[0]):
      raw_count = n_by_row.get(offset + i)
      if raw_count is None:
        continue
      active = min(max(raw_count, 0), static_len)
      if active == 0:
        continue
      active_targets = chunk[i, :active]
      t_min = int(active_targets.min())
      t_max = int(active_targets.max())
      if t_min < 0 or t_max >= num_partitions:
        raise ValueError(
            'Active target partition indices must lie in'
            f' [0, {num_partitions}); got range [{t_min}, {t_max}] on'
            f' partition {offset + i}.'
        )


def _pad_to_size(data: list[jax.Array], size: int) -> list[jax.Array]:
  """Resizes axis 0 of every array in ``data`` to ``size``, zero-padding."""
  if size < 0:
    raise ValueError(f'Buffer size must be non-negative; got {size}.')
  if not data:
    return data

  start_size = data[0].shape[0]
  if start_size == size:
    return data
  if start_size > size:
    return [vma.slice_prefix(a, size) for a in data]

  pad_size = size - start_size

  def _pad_array(arr: jax.Array) -> jax.Array:
    pad_shape = (pad_size,) + arr.shape[1:]
    padding = vma.ensure_matching_vma(
        jnp.zeros(pad_shape, dtype=arr.dtype), arr
    )
    return lax.concatenate((arr, padding), dimension=0)

  return [_pad_array(arr) for arr in data]


def _bit_ceil(n: int) -> int:
  """Returns the smallest power of 2 ``>= n`` (or ``0`` when ``n == 0``)."""
  if n < 0:
    raise ValueError(f'Expected non-negative integer; got {n}.')
  return 0 if n == 0 else 1 << (n - 1).bit_length()


def crystal_router_setup(
    mesh: sharding.Mesh, axis_name: AxisName
) -> CrystalRouterFn:
  """Creates a compiled sparse all-to-all crystal router on ``mesh``.

  Args:
    mesh: ``jax.sharding.Mesh`` across which data are partitioned. Supports both
      ``AxisType.Auto`` and ``AxisType.Explicit`` meshes.
    axis_name: Hashable axis name in ``mesh.axis_names`` along which buffers are
      sharded.

  Returns:
    A ``crystal_router`` callable performing dynamic sparse all-to-all exchanges
    along ``axis_name``, with outputs sharded via
    ``NamedSharding(mesh, PartitionSpec(axis_name))``.

  Raises:
    ValueError: If ``axis_name`` is not in ``mesh.axis_names``.
  """
  if axis_name not in mesh.axis_names:
    raise ValueError(
        f'Axis {axis_name!r} not found in mesh axes {mesh.axis_names!r}.'
    )
  crystal_flat = _crystal_router_flat(mesh, axis_name)
  num_partitions = mesh.shape[axis_name]
  part_sharding = sharding.NamedSharding(
      mesh, sharding.PartitionSpec(axis_name)
  )

  @overload
  def crystal_router(
      n: ArrayLike,
      data: ArrayLike,
      target: ArrayLike,
      return_source: Literal[True] = True,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    ...

  @overload
  def crystal_router(
      n: ArrayLike,
      data: ArrayLike,
      target: ArrayLike,
      return_source: Literal[False],
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, jax.Array]:
    ...

  @overload
  def crystal_router(
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: Literal[True] = True,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T, jax.Array]:
    ...

  @overload
  def crystal_router(
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: Literal[False],
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T]:
    ...

  @overload
  def crystal_router(
      n: ArrayLike,
      data: _T,
      target: ArrayLike,
      return_source: bool,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, _T, jax.Array] | tuple[jax.Array, _T]:
    ...

  def crystal_router(
      n: ArrayLike,
      data: Any,
      target: ArrayLike,
      return_source: bool = True,
      *,
      validate_targets: bool = True,
  ) -> tuple[jax.Array, Any, jax.Array] | tuple[jax.Array, Any]:
    """Performs sparse dynamic all-to-all routing across ``axis_name``.

    Routes entry ``data[p, j]`` to destination partition ``target[p, j]`` for
    every partition ``p`` and active index ``0 <= j < n[p]``. Ordering of
    received entries within each destination partition is unspecified. When
    ``return_source`` is ``True``, calling ``crystal_router(n_out, data_out,
    source)`` restores the original per-partition data up to permutation.

    Args:
      n: Integer 1D array of shape ``(num_partitions,)`` specifying the active
        count on each partition.
      data: Array or PyTree of arrays whose leaves have shape ``(num_partitions,
        static_len, ...)``. All leaves share communication rounds and must agree
        on their first two dimensions.
      target: Integer 2D array of shape ``(num_partitions, static_len)`` giving
        destination partition indices in ``[0, num_partitions)`` for active
        entries.
      return_source: If ``True``, also returns the source partition index for
        each received item.
      validate_targets: If ``True`` (default), validates active destination
        indices on the host before launching the router. Pass ``False`` inside
        hot loops to avoid the blocking device-to-host synchronization when
        targets are already guaranteed to lie in ``[0, num_partitions)``.

    Returns:
      ``(n_out, data_out, source)`` if ``return_source`` is ``True``, or
      ``(n_out, data_out)`` otherwise, with every output leaf sharded across
      ``axis_name``.

    Raises:
      ValueError: If ``n``, ``target``, or any leaf of ``data`` has an invalid
        shape or non-integer ``n``/``target`` dtype, or if ``validate_targets``
        is ``True`` and any active destination lies outside
        ``[0, num_partitions)``.
    """
    n_arr = device_put_sharded(n, part_sharding)
    target_arr = device_put_sharded(target, part_sharding)
    if n_arr.shape != (num_partitions,) or not jnp.issubdtype(
        n_arr.dtype, jnp.integer
    ):
      raise ValueError(
          f'n must be an integer 1D array of shape ({num_partitions},); got'
          f' shape {n_arr.shape!r} and dtype {n_arr.dtype}.'
      )
    if (
        target_arr.ndim != 2
        or target_arr.shape[0] != num_partitions
        or not jnp.issubdtype(target_arr.dtype, jnp.integer)
    ):
      raise ValueError(
          'target must be an integer 2D array with leading axis'
          f' {num_partitions}; got shape {target_arr.shape!r} and dtype'
          f' {target_arr.dtype}.'
      )
    static_len = target_arr.shape[1]
    if validate_targets:
      _validate_active_targets(
          n_arr if isinstance(n, jax.Array) else n,
          target_arr if isinstance(target, jax.Array) else target,
          num_partitions,
          static_len,
      )
    count_dtype = _safe_count_dtype(n_arr.dtype)
    if n_arr.dtype != count_dtype:
      n_upper = min(static_len, int(jnp.iinfo(n_arr.dtype).max))
      n_arr = jnp.clip(
          n_arr,
          jnp.zeros((), dtype=n_arr.dtype),
          jnp.asarray(n_upper, dtype=n_arr.dtype),
      ).astype(count_dtype)
    tgt_dtype = _safe_target_dtype(target_arr.dtype, num_partitions)
    if target_arr.dtype != tgt_dtype:
      target_arr = target_arr.astype(tgt_dtype)

    data_flat, tree_def = jax.tree.flatten(data)
    placed_data: list[jax.Array] = []
    for leaf in data_flat:
      leaf_arr = device_put_sharded(leaf, part_sharding)
      if leaf_arr.ndim < 2 or leaf_arr.shape[:2] != (
          num_partitions,
          static_len,
      ):
        raise ValueError(
            'Each leaf of data must have leading shape'
            f' ({num_partitions}, {static_len}); got {leaf_arr.shape!r}.'
        )
      placed_data.append(leaf_arr)

    out = crystal_flat(
        CrystalData(data=[target_arr, *placed_data], n=n_arr), return_source
    )
    if return_source:
      return (
          out.n,
          jax.tree.unflatten(tree_def, out.data[1:-1]),
          out.data[-1],
      )
    return out.n, jax.tree.unflatten(tree_def, out.data[1:])

  return crystal_router


def _crystal_router_flat(
    mesh: sharding.Mesh, axis_name: AxisName
) -> Callable[[CrystalData, bool], CrystalData]:
  """Builds the flat list-of-arrays crystal router with buffer growth."""
  part_spec = sharding.PartitionSpec(axis_name)
  rep_spec = sharding.PartitionSpec()
  rep_sharding = sharding.NamedSharding(mesh, rep_spec)

  jit_distr = functools.partial(jit_distributed, mesh=mesh, axis_name=axis_name)
  loop = jit_distr(
      functools.partial(_crystal_router_loop, axis_name=axis_name),
      in_specs=(part_spec, rep_spec),
      out_specs=(part_spec, rep_spec, rep_spec),
  )

  @jit_distr
  def resize(crystal_data: CrystalData, *, buffer_size: int) -> CrystalData:
    clamped = _clamp_count(crystal_data, crystal_data.data[0].shape[0])
    return clamped.resize(buffer_size)

  @jit_distr
  def init_source(target: jax.Array) -> jax.Array:
    idx = lax.axis_index(axis_name)
    axes = vma.union_varying_axes(target, idx)
    src = vma.ensure_varying(jnp.asarray(idx, dtype=target.dtype), axes)
    return jnp.broadcast_to(src, target.shape)

  @jit_distr
  def slice_to_max(crystal_data: CrystalData, *, max_size: int) -> CrystalData:
    return CrystalData(
        data=[vma.slice_prefix(a, max_size) for a in crystal_data.data],
        n=crystal_data.n,
    )

  def crystal(crystal_data: CrystalData, append_source: bool) -> CrystalData:
    """Executes ``_crystal_router_loop``, doubling buffers on overflow."""
    buffer_size = _bit_ceil(crystal_data.data[0].shape[1])
    if buffer_size == 0:
      zero_n = device_put_sharded(
          np.zeros(crystal_data.n.shape, dtype=crystal_data.n.dtype),
          sharding.NamedSharding(mesh, part_spec),
      )
      out_data = list(crystal_data.data)
      if append_source:
        out_data.append(init_source(crystal_data.data[0]))
      return CrystalData(data=out_data, n=zero_n)

    stage = device_put_sharded(np.int32(0), rep_sharding)
    crystal_data = resize(crystal_data, buffer_size=buffer_size)
    if append_source:
      crystal_data = CrystalData(
          data=[*crystal_data.data, init_source(crystal_data.data[0])],
          n=crystal_data.n,
      )
    while True:
      crystal_data, max_n_arr, stage = loop(
          crystal_data, stage, buffer_size=buffer_size
      )
      # `max_n_arr` is replicated (`PartitionSpec()`), so `int(max_n_arr)` is
      # addressable on every process in both single- and multi-host meshes.
      max_n = int(max_n_arr)
      if max_n > buffer_size:
        buffer_size = _bit_ceil(max_n)
        crystal_data = resize(crystal_data, buffer_size=buffer_size)
      else:
        return slice_to_max(crystal_data, max_size=max_n)

  return crystal


def _clamp_count(crystal_data: CrystalData, max_count: int) -> CrystalData:
  """Clamps ``crystal_data.n`` to ``[0, max_count]`` preserving VMA."""
  n_arr = crystal_data.n
  zero_n = vma.ensure_matching_vma(jnp.zeros((), dtype=n_arr.dtype), n_arr)
  cap_n = vma.ensure_matching_vma(
      jnp.asarray(max_count, dtype=n_arr.dtype), n_arr
  )
  return crystal_data.replace(n=jnp.clip(n_arr, zero_n, cap_n))


def _crystal_router_loop(
    crystal_data: CrystalData,
    start_stage: jax.Array,
    *,
    axis_name: AxisName,
    buffer_size: int,
) -> tuple[CrystalData, jax.Array, jax.Array]:
  """Runs divide-and-conquer crystal router stages inside ``shard_map``.

  At stage ``i``, each active contiguous partition interval
  ``[base_lo, base_lo + n)`` splits into ``[base_lo, base_hi)`` (size
  ``(n + 1) // 2``) and ``[base_hi, base_lo + n)``. Devices pair by reversing
  indices within the interval and exchange all items destined for the partner's
  subgroup. For odd ``n``, the middle device sends to ``base_hi`` in a second
  ``pshuffle`` so each device receives from at most two partners.

  Both ``max_size`` (reduced via ``lax.pmax``) and the returned stage index are
  statically invariant over ``axis_name``, allowing replicated
  ``PartitionSpec()`` output specs under ``check_vma=True``.

  Args:
    crystal_data: Per-partition ``CrystalData`` with destination indices in
      ``crystal_data.data[0]``.
    start_stage: Replicated integer scalar indicating the first stage to run
      (used to resume after buffer growth).
    axis_name: Hashable name of the active mapped axis.
    buffer_size: Static per-partition buffer capacity for this attempt.

  Returns:
    Tuple ``(crystal_data_out, max_size, restart_stage)``. When
    ``max_size <= buffer_size``, routing completed; otherwise resume from
    ``restart_stage`` with ``buffer_size >= max_size``.
  """
  idx, n = SemiTracedScalar.index_and_size(axis_name=axis_name)
  base_lo = SemiTracedScalar.constant(0, axis_name=axis_name)

  def _recurse(
      current_data: CrystalData,
      max_size: jax.Array,
      stage_idx: jax.Array,
      group_size: SemiTracedScalar,
      group_base: SemiTracedScalar,
  ) -> tuple[CrystalData, jax.Array, jax.Array]:
    if np.max(group_size.global_) <= 1:
      return current_data, max_size, stage_idx

    n_lo = (group_size + 1) // 2
    base_hi = group_base + n_lo
    is_lo = idx < base_hi
    target1 = group_size - 1 - (idx - group_base) + group_base
    zero_recv = SemiTracedScalar.constant(0, axis_name=axis_name)
    one_recv = SemiTracedScalar.constant(1, axis_name=axis_name)
    two_recv = SemiTracedScalar.constant(2, axis_name=axis_name)
    # For odd group sizes, the middle index maps to itself; redirect its send to
    # `base_hi` in a second communication round.
    is_self_target = target1 == idx
    is_recv_two = (group_size % 2 == 1) & (idx == base_hi)
    num_recv = SemiTracedScalar.where(is_self_target, zero_recv, one_recv)
    num_recv = SemiTracedScalar.where(is_recv_two, two_recv, num_recv)
    target2 = SemiTracedScalar.where(is_self_target, base_hi, idx)
    target2 = SemiTracedScalar.where(is_recv_two, idx - 1, target2)

    def _run_stage() -> tuple[CrystalData, jax.Array]:
      return _crystal_router_stage(
          current_data,
          cutoff=base_hi.local,
          num_recv=num_recv,
          axis_name=axis_name,
          perms=(target1.global_, target2.global_),
          buffer_size=buffer_size,
      )

    next_data, max_size = lax.cond(
        stage_idx >= start_stage,
        _run_stage,
        lambda: (current_data.resize(buffer_size), max_size),
    )

    next_size = SemiTracedScalar.where(is_lo, n_lo, group_size - n_lo)
    next_base = SemiTracedScalar.where(is_lo, group_base, base_hi)

    return lax.cond(
        max_size > buf_limit,
        lambda: (current_data.resize(buffer_size), max_size, stage_idx),
        lambda: _recurse(
            next_data,
            max_size,
            stage_idx + stage_one,
            next_size,
            next_base,
        ),
    )

  crystal_data = _clamp_count(crystal_data, crystal_data.data[0].shape[0])
  init_max = lax.pmax(crystal_data.n, axis_name=axis_name)
  buf_limit = vma.ensure_matching_vma(
      jnp.asarray(buffer_size, dtype=init_max.dtype), init_max
  )
  init_stage = vma.ensure_matching_vma(
      jnp.zeros((), dtype=start_stage.dtype), start_stage
  )
  stage_one = vma.ensure_matching_vma(
      jnp.asarray(1, dtype=start_stage.dtype), start_stage
  )
  return _recurse(crystal_data, init_max, init_stage, n, base_lo)


def _crystal_router_stage(
    crystal_data: CrystalData,
    cutoff: ArrayLike,
    num_recv: SemiTracedScalar,
    axis_name: AxisName,
    perms: tuple[np.ndarray, np.ndarray],
    buffer_size: int,
) -> tuple[CrystalData, jax.Array]:
  """Executes a single subgroup-exchange stage of the crystal router.

  Args:
    crystal_data: Per-partition ``CrystalData`` with destination indices in
      ``crystal_data.data[0]``.
    cutoff: Subgroup split index; partitions with ``axis_index < cutoff`` belong
      to the lower subgroup.
    num_recv: ``SemiTracedScalar`` taking values in ``{0, 1, 2}`` indicating how
      many partner messages each partition receives in this stage.
    axis_name: Hashable name of the active mapped axis.
    perms: Pair of permutation arrays for the primary and optional odd-group
      secondary ``lax.pshuffle`` calls.
    buffer_size: Static output length along axis 0.

  Returns:
    Tuple ``(crystal_data_out, n_max)`` where ``n_max`` is the replicated global
    maximum dynamic length ``lax.pmax(keep.n, axis_name=axis_name)``.
  """
  target = crystal_data.data[0]
  count = crystal_data.n
  data_size = target.shape[0]
  idx = lax.axis_index(axis_name=axis_name)
  stage_axes = vma.union_varying_axes(target, count, cutoff, idx)

  target_v = vma.ensure_varying(target, stage_axes)
  count_v = vma.ensure_varying(count, stage_axes)
  idx_v = vma.ensure_varying(idx, stage_axes)
  iota = vma.ensure_varying(
      jnp.arange(data_size, dtype=count.dtype), stage_axes
  )
  cutoff_t = vma.ensure_varying(
      jnp.asarray(cutoff, dtype=target.dtype), stage_axes
  )
  cutoff_i = vma.ensure_varying(
      jnp.asarray(cutoff, dtype=idx_v.dtype), stage_axes
  )

  mask = iota < count_v
  lo_mask = mask & (target_v < cutoff_t)
  keep_mask = lo_mask ^ (mask & (idx_v >= cutoff_i))
  send_mask = mask ^ keep_mask

  # Allocate `buffer_size + data_size` so `CrystalData.__add__` fits the full
  # static length of `send` via `lax.dynamic_update_slice`.
  keep = crystal_data.select(keep_mask, size=buffer_size + data_size)
  send = crystal_data.select(send_mask, size=data_size)

  num_recv_local = jnp.asarray(num_recv.local)
  recv_zero = vma.ensure_matching_vma(
      jnp.zeros((), dtype=num_recv_local.dtype), num_recv_local
  )
  send = lax.pshuffle(send, axis_name=axis_name, perm=perms[0])
  keep = lax.cond(
      jnp.greater(num_recv_local, recv_zero), lambda: keep + send, lambda: keep
  )

  if np.max(num_recv.global_) > 1:
    recv_two = vma.ensure_matching_vma(
        jnp.asarray(2, dtype=num_recv_local.dtype), num_recv_local
    )
    send = lax.pshuffle(send, axis_name=axis_name, perm=perms[1])
    keep = lax.cond(
        jnp.equal(num_recv_local, recv_two), lambda: keep + send, lambda: keep
    )

  return keep.resize(buffer_size), lax.pmax(keep.n, axis_name=axis_name)
