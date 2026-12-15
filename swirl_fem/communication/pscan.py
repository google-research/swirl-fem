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

"""Parallel exclusive prefix scan and all-reduce over a mapped device axis."""

from collections.abc import Callable, Hashable, Mapping
import dataclasses
import numbers
import types
from typing import Any, Literal, TypeAlias, TypeVar, overload

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.communication.semi_traced_scalar import SemiTracedScalar

AxisName: TypeAlias = Hashable
BinaryOp: TypeAlias = Callable[[jax.Array, jax.Array], jax.Array]
_T = TypeVar('_T')


@dataclasses.dataclass(frozen=True)
class _ScheduleStep:
  """One stage of the binary fan-in/fan-out communication schedule.

  Attributes:
    target: Global permutation array of length ``axis_size`` for ``pshuffle``.
    is_base_lo: Per-shard boolean flag identifying the lower subgroup leader.
    is_base_hi: Per-shard boolean flag identifying the upper subgroup leader.
  """

  target: np.ndarray
  is_base_lo: ArrayLike
  is_base_hi: ArrayLike


def _dtype_range(dtype: DTypeLike) -> tuple[ArrayLike, ArrayLike]:
  """Returns the ``(min, max)`` representable values of ``dtype``."""
  resolved = jnp.dtype(dtype)
  if resolved == jnp.dtype(bool):
    return (False, True)
  if jnp.issubdtype(resolved, jnp.complexfloating):
    raise ValueError(
        'maximum/minimum scan and reduction do not support complex dtype'
        f' {resolved}.'
    )
  if issubclass(resolved.type, numbers.Integral):
    int_info = jnp.iinfo(resolved)
    return (int_info.min, int_info.max)
  float_info = jnp.finfo(resolved)
  return (float_info.min, float_info.max)


def _validate_op_dtypes(op: BinaryOp, leaves: list[jax.Array]) -> None:
  """Validates that every leaf dtype in ``leaves`` is supported by ``op``."""
  if op in (jnp.maximum, jnp.minimum):
    for a in leaves:
      if jnp.issubdtype(a.dtype, jnp.complexfloating):
        raise ValueError(
            f'{op.__name__} does not support complex dtype {a.dtype}.'
        )
  elif op in (jnp.bitwise_and, jnp.bitwise_or, jnp.bitwise_xor):
    for a in leaves:
      if a.dtype != jnp.bool_ and not jnp.issubdtype(a.dtype, jnp.integer):
        raise ValueError(
            f'{op.__name__} requires bool or integer dtype; got {a.dtype}.'
        )


_UNIT_TABLE: Mapping[BinaryOp, Callable[[DTypeLike], ArrayLike]] = (
    types.MappingProxyType({
        jnp.add: lambda t: jnp.zeros((), dtype=t),
        jnp.multiply: lambda t: jnp.ones((), dtype=t),
        jnp.maximum: lambda t: _dtype_range(t)[0],
        jnp.minimum: lambda t: _dtype_range(t)[1],
        jnp.bitwise_and: lambda t: ~jnp.zeros((), dtype=t),
        jnp.bitwise_or: lambda t: jnp.zeros((), dtype=t),
        jnp.bitwise_xor: lambda t: jnp.zeros((), dtype=t),
    })
)

# Backwards-compatible immutable alias mapping supported monoid ops to units.
unit_table: Mapping[BinaryOp, Callable[[DTypeLike], ArrayLike]] = _UNIT_TABLE


def _apply_list_op(
    op: BinaryOp, xs: list[jax.Array], ys: list[jax.Array]
) -> list[jax.Array]:
  """Applies ``op`` elementwise across two equal-length lists of arrays."""
  return [op(a, b) for a, b in zip(xs, ys, strict=True)]


def _fanin_fanout_flat(
    x: list[jax.Array],
    op: BinaryOp,
    axis_name: AxisName,
    prefix_scan: bool,
    reduction: bool,
) -> list[jax.Array] | tuple[list[jax.Array], list[jax.Array]]:
  r"""Implements binary fan-in/fan-out exclusive prefix scan and all-reduce.

  Computes the parallel exclusive prefix scan and/or all-reduce of the arrays
  ``x`` using ``op`` along the mapped axis ``axis_name`` via a balanced binary
  fan-in/fan-out tree.

  Devices are organized into a binary tree by recursively subdividing the axis
  in half, assigning the extra element to the lower half whenever a group has
  odd size. For axis size 6, labeling each node by group size yields::

         ╭───6───╮
         │       │
       ╭─3─╮   ╭─3─╮
       2   1   2   1
      1^1     1^1

  Labeling each node with its lowest ("base") axis index produces the
  communication tree::

         ╭───0───╮
         │       │
       ╭─0─╮   ╭─3─╮
       0   2   3   5
      0^1     3^4

  Sibling base nodes exchange data going up the tree (fan-in) and propagate
  prefixes and reductions going down the tree (fan-out)::

      0<->1     3<->4
       0 <-> 2   3 <-> 5
         0   <->   3
       0 -> 2   3 -> 5
      0->1     3->4

  Each device maintains ``red`` (initialized to ``x``) and, if ``prefix_scan``
  is true, ``scan`` (initialized to the monoid identity). During fan-in, the
  left child updates ``red_low <- op(red_low, red_high)`` while the right child
  sets ``scan_high <- red_low`` (and in the root stage also
  ``red_high <- op(red_low, red_high)``). During fan-out, right children update
  ``scan_high <- op(scan_low, scan_high)`` and ``red_high <- red_low``.

  Compatible with ``jax.shard_map(..., check_vma=True)`` by aligning ``scan``
  and ``red`` to varying manual-axis types whenever at least one communication
  stage executes.

  Args:
    x: Flat list of per-partition ``jax.Array`` leaves inside a mapped context
      for ``axis_name``.
    op: Supported associative binary operation from ``unit_table``.
    axis_name: Hashable name of the active mapped axis.
    prefix_scan: Whether to compute the exclusive prefix scan.
    reduction: Whether to compute the all-reduce.

  Returns:
    The exclusive prefix-scan list if ``prefix_scan and not reduction``, the
    all-reduce list if ``reduction and not prefix_scan``, or ``(scan, red)`` if
    both are true.

  Raises:
    ValueError: If neither ``prefix_scan`` nor ``reduction`` is true, or if
      ``op`` is not a supported operation in ``unit_table``.
  """
  if not (prefix_scan or reduction):
    raise ValueError('At least one of prefix_scan or reduction must be True.')
  unit_fn = _UNIT_TABLE.get(op)
  if unit_fn is None:
    raise ValueError(
        f'Unsupported operation {op!r}; supported operations are'
        f' {list(_UNIT_TABLE)!r}.'
    )

  idx, n = SemiTracedScalar.index_and_size(axis_name=axis_name)
  base_lo = SemiTracedScalar.constant(0, axis_name=axis_name)
  schedule: list[_ScheduleStep] = []

  while np.max(n.global_) > 1:
    # Current group covers axis indices [base_lo, base_lo + n).
    n_lo = (n + 1) // 2
    base_hi = base_lo + n_lo
    is_lo = idx < base_hi
    is_base_lo = (n > 1) & (idx == base_lo)
    is_base_hi = (n > 1) & (idx == base_hi)
    target = SemiTracedScalar.where(is_base_lo, base_hi, idx)
    target = SemiTracedScalar.where(is_base_hi, base_lo, target)
    schedule.append(
        _ScheduleStep(
            target=target.global_,
            is_base_lo=is_base_lo.local,
            is_base_hi=is_base_hi.local,
        )
    )
    n = SemiTracedScalar.where(is_lo, n_lo, n - n_lo)
    base_lo = SemiTracedScalar.where(is_lo, base_lo, base_hi)

  red = [jnp.asarray(a) for a in x]
  _validate_op_dtypes(op, red)
  if schedule:
    # Align initial loop state VMA with `pshuffle` outputs while preserving any
    # additional manual axes on multi-axis meshes and `jax.auto_pcast(False)`.
    red = [vma.ensure_varying(a, (axis_name,)) for a in red]
  scan: list[jax.Array] = []
  if prefix_scan:
    scan = [
        vma.ensure_matching_vma(
            jnp.full(a.shape, fill_value=unit_fn(a.dtype), dtype=a.dtype), a
        )
        for a in red
    ]

  partner_red = red
  for step in reversed(schedule):
    partner_red = lax.pshuffle(red, axis_name=axis_name, perm=step.target)
    red = lax.cond(
        step.is_base_lo,
        lambda pair: _apply_list_op(op, pair[0], pair[1]),
        lambda pair: pair[0],
        (red, partner_red),
    )
    if prefix_scan:
      scan = lax.cond(
          step.is_base_hi,
          lambda pair: pair[1],
          lambda pair: pair[0],
          (scan, partner_red),
      )

  if reduction and schedule:
    red = lax.cond(
        schedule[0].is_base_hi,
        lambda pair: _apply_list_op(op, pair[0], pair[1]),
        lambda pair: pair[1],
        (partner_red, red),
    )

  if prefix_scan and reduction:
    state_both = (scan, red)
    for step in schedule[1:]:
      partner_both = lax.pshuffle(
          state_both, axis_name=axis_name, perm=step.target
      )
      state_both = lax.cond(
          step.is_base_hi,
          lambda pair: (_apply_list_op(op, pair[1][0], pair[0][0]), pair[1][1]),
          lambda pair: pair[0],
          (state_both, partner_both),
      )
    return state_both

  if prefix_scan:
    state_scan = scan
    for step in schedule[1:]:
      partner_scan = lax.pshuffle(
          state_scan, axis_name=axis_name, perm=step.target
      )
      state_scan = lax.cond(
          step.is_base_hi,
          lambda pair: _apply_list_op(op, pair[1], pair[0]),
          lambda pair: pair[0],
          (state_scan, partner_scan),
      )
    return state_scan

  state_red = red
  for step in schedule[1:]:
    partner_state = lax.pshuffle(
        state_red, axis_name=axis_name, perm=step.target
    )
    state_red = lax.cond(
        step.is_base_hi,
        lambda pair: pair[1],
        lambda pair: pair[0],
        (state_red, partner_state),
    )
  return state_red


def _fanin_fanout(
    x: _T,
    op: BinaryOp,
    axis_name: AxisName,
    prefix_scan: bool,
    reduction: bool,
) -> Any:
  """PyTree wrapper around ``_fanin_fanout_flat``."""
  x_flat, tree_def = jax.tree.flatten(x)
  outs_flat = _fanin_fanout_flat(
      x_flat,
      op=op,
      axis_name=axis_name,
      prefix_scan=prefix_scan,
      reduction=reduction,
  )
  if prefix_scan and reduction:
    assert isinstance(outs_flat, tuple)
    scan_flat, red_flat = outs_flat
    return (
        jax.tree.unflatten(tree_def, scan_flat),
        jax.tree.unflatten(tree_def, red_flat),
    )
  assert isinstance(outs_flat, list)
  return jax.tree.unflatten(tree_def, outs_flat)


@overload
def pscan(
    x: _T,
    op: BinaryOp,
    axis_name: AxisName,
    reduction: Literal[False] = False,
) -> _T:
  ...


@overload
def pscan(
    x: _T,
    op: BinaryOp,
    axis_name: AxisName,
    reduction: Literal[True],
) -> tuple[_T, _T]:
  ...


@overload
def pscan(
    x: _T,
    op: BinaryOp,
    axis_name: AxisName,
    reduction: bool,
) -> _T | tuple[_T, _T]:
  ...


def pscan(
    x: _T,
    op: BinaryOp,
    axis_name: AxisName,
    reduction: bool = False,
) -> _T | tuple[_T, _T]:
  """Computes a parallel exclusive prefix scan over mapped axis ``axis_name``.

  Maps across all leaves when ``x`` is a PyTree, batching communication across
  leaves at each tree stage. Compatible with ``jax.shard_map`` with
  ``check_vma=True``.

  Args:
    x: Array or PyTree of arrays inside a mapped context for ``axis_name``.
    op: Associative monoid operation from ``jax.numpy``: one of ``add``,
      ``multiply``, ``maximum``, ``minimum``, ``bitwise_and``, ``bitwise_or``,
      or ``bitwise_xor``.
    axis_name: Hashable name of the active mapped axis.
    reduction: If ``True``, also returns the all-reduce across ``axis_name``
      computed in the same fan-in/fan-out pass.

  Returns:
    A PyTree matching ``x`` holding the exclusive prefix scan along
    ``axis_name``, or a tuple ``(exclusive_scan, all_reduce)`` when
    ``reduction`` is ``True``.

  Raises:
    ValueError: If ``op`` is not in ``unit_table``.
  """
  return _fanin_fanout(
      x, op=op, axis_name=axis_name, prefix_scan=True, reduction=reduction
  )


def preduce(x: _T, op: BinaryOp, axis_name: AxisName) -> _T:
  """Computes an all-reduce over mapped axis ``axis_name``.

  Dispatches ``jnp.add``, ``jnp.maximum``, and ``jnp.minimum`` directly to
  ``lax.psum``, ``lax.pmax``, and ``lax.pmin`` (which yield axis-invariant VMA
  suitable for ``PartitionSpec()`` outputs under ``check_vma=True``), and falls
  back to the binary fan-in/fan-out tree for ``jnp.multiply``,
  ``jnp.bitwise_and``, ``jnp.bitwise_or``, and ``jnp.bitwise_xor`` (which return
  identical values per shard with varying VMA).

  Args:
    x: Array or PyTree of arrays inside a mapped context for ``axis_name``.
    op: Associative monoid operation from ``jax.numpy``: one of ``add``,
      ``multiply``, ``maximum``, ``minimum``, ``bitwise_and``, ``bitwise_or``,
      or ``bitwise_xor``.
    axis_name: Hashable name of the active mapped axis.

  Returns:
    A PyTree matching ``x`` holding the all-reduce of each leaf along
    ``axis_name``.

  Raises:
    ValueError: If ``op`` is not in ``unit_table``.
  """
  if op is jnp.add:
    return lax.psum(x, axis_name=axis_name)
  if op is jnp.maximum:
    _validate_op_dtypes(op, [jnp.asarray(a) for a in jax.tree.leaves(x)])
    return lax.pmax(x, axis_name=axis_name)
  if op is jnp.minimum:
    _validate_op_dtypes(op, [jnp.asarray(a) for a in jax.tree.leaves(x)])
    return lax.pmin(x, axis_name=axis_name)
  return _fanin_fanout(
      x, op=op, axis_name=axis_name, prefix_scan=False, reduction=True
  )
