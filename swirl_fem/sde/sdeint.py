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

"""Stratonovich & Itô SDE integrators (fixed, stateless, and adaptive).

Re-exports the fixed-step multi-method/multi-adjoint coupled integrator
``sdeint`` and the decoupled ``ito_to_stratonovich`` / ``solve_sde`` suite from
:mod:`swirl_fem.sde.solvers`, alongside O(1)-noise-memory ``sdeint_stateless``
and adaptive-step ``sdeint_adaptive`` backed by :class:`VirtualBrownianTree`.
"""

from collections.abc import Callable
import dataclasses
import functools
import operator
from typing import Any, Literal, TypeVar, overload

import jax
from jax import lax
from jax import sharding
from jax.experimental import checkify
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.sde import solvers
from swirl_fem.sde.brownian_tree import VirtualBrownianTree
from swirl_fem.sde.solvers import AdjointMode
from swirl_fem.sde.solvers import brownian_increment
from swirl_fem.sde.solvers import brownian_path
from swirl_fem.sde.solvers import coerce_like_state
from swirl_fem.sde.solvers import DiffusionFn
from swirl_fem.sde.solvers import DriftDiffusionFn
from swirl_fem.sde.solvers import DriftFn
from swirl_fem.sde.solvers import ito_to_stratonovich
from swirl_fem.sde.solvers import NoiseType
from swirl_fem.sde.solvers import sdeint
from swirl_fem.sde.solvers import SdeMethod
from swirl_fem.sde.solvers import SdeType
from swirl_fem.sde.solvers import solve_sde
from swirl_fem.sde.solvers import State

__all__ = [
    'AdaptiveStats',
    'AdjointMode',
    'DiffusionFn',
    'DriftDiffusionFn',
    'DriftFn',
    'NoiseType',
    'SdeMethod',
    'SdeType',
    'State',
    'VirtualBrownianTree',
    'brownian_increment',
    'brownian_path',
    'coerce_like_state',
    'ito_to_stratonovich',
    'ravel_first_arg',
    'sdeint',
    'sdeint_adaptive',
    'sdeint_stateless',
    'solve_sde',
]

_StateT = TypeVar('_StateT')

_align_cotangent_vma = solvers.align_cotangent_vma
_align_tree_vma = solvers.align_tree_vma
_ensure_inexact_array = solvers.ensure_inexact_array
_is_inexact = solvers.is_inexact
_scale_time = solvers.scale_scalar


def _zero_like_vma(x: Any) -> jax.Array:
  """Returns an array of zeros matching ``x``'s shape, dtype, and VMA."""
  arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
  return vma.ensure_matching_vma(jnp.zeros(arr.shape, dtype=arr.dtype), arr)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class AdaptiveStats:
  """Step-count and termination diagnostics from ``sdeint_adaptive``.

  Attributes:
    num_steps: Total attempted steps across all output segments (scalar
      ``int32`` ``jax.Array``).
    num_accepted: Total accepted steps across all output segments (scalar
      ``int32`` ``jax.Array``).
    num_rejected: Total rejected steps across all output segments (scalar
      ``int32`` ``jax.Array``).
    reached_end: Per-segment 1D ``bool`` ``jax.Array`` of shape
      ``(len(ts) - 1,)`` (or scalar ``bool`` inside single-segment helpers),
      ``True`` if segment ``[ts[j], ts[j + 1]]`` reached ``ts[j + 1]`` without
      hitting ``max_steps`` or aborting on a non-finite candidate state.
    had_non_finite: Per-segment 1D ``bool`` ``jax.Array`` of shape
      ``(len(ts) - 1,)`` (or scalar ``bool`` inside single-segment helpers),
      ``True`` if the segment aborted at ``dt_min`` because the candidate state
      remained non-finite (retaining the last finite state).
  """

  num_steps: jax.Array
  num_accepted: jax.Array
  num_rejected: jax.Array
  reached_end: jax.Array
  had_non_finite: jax.Array


@dataclasses.dataclass(frozen=True)
class _AdaptiveOptions:
  """Static hyperparameters for adaptive Stratonovich Heun integration."""

  rtol: float
  atol: float
  max_steps: int
  safety: float
  factormin: float
  factormax: float
  pcoeff: float
  icoeff: float
  dcoeff: float
  error_order: float
  adjoint_seminorm: bool
  throw: bool = False


def _check_reached_end(reached_end: jax.Array, msg: str) -> None:
  """Raises or emits a VMA-safe ``checkify.check`` if any segment fell short."""
  all_reached = jnp.all(lax.stop_gradient(reached_end))
  axes = vma.varying_axes(all_reached)
  for ax in sorted(axes, key=lambda a: (type(a).__qualname__, repr(a))):
    all_reached = lax.pmin(
        all_reached.astype(jnp.int32), axis_name=ax
    ).astype(jnp.bool_)
  if isinstance(all_reached, jax.core.Tracer):
    checkify.check(all_reached, msg)
  elif not bool(np.asarray(all_reached)):
    raise RuntimeError(msg)


def sdeint_stateless(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    rng: jax.Array,
    steps_per_segment: int,
    *args: Any,
    noise_shape: tuple[int, ...] = (),
    noise_dtype: DTypeLike | None = None,
) -> _StateT:
  r"""Integrates a Stratonovich SDE in O(1) noise memory via ``fold_in``.

  Mathematically identical in the forward pass to ``sdeint`` with increments
  drawn via ``brownian_increment(rng, k, |dt_seg|, noise_shape, noise_dtype)``
  (negated when ``dt_seg < 0`` for backward-time segments) for
  ``k = 0, 1, ..., (len(ts) - 1) * steps_per_segment - 1``, but regenerates
  each increment on the fly during forward and backward passes without storing
  an ``O(num_steps * prod(noise_shape))`` noise tensor. Unlike ``sdeint``,
  cotangents with respect to ``ts`` are not propagated (returned as ``None`` /
  zero).

  Args:
    f: Callable ``f(y, t, dw_step, *args) -> (drift, diffusion_increment)``.
    y0: Initial state PyTree at ``ts[0]``.
    ts: 1D array-like of evaluation times ``[t_0, ..., t_K]`` (``K >= 1``;
      supports increasing, decreasing, and stationary segments).
    rng: Base JAX PRNG key used with ``jax.random.fold_in``.
    steps_per_segment: Positive integer number of Euler-Heun steps per ``[ts[j],
      ts[j + 1]]`` segment.
    *args: Additional PyTree arguments forwarded to ``f``.
    noise_shape: Shape of each per-step Brownian increment ``dw_step``. Defaults
      to ``()`` (scalar noise).
    noise_dtype: Optional floating-point dtype for generated increments.
      Defaults to ``ts``'s canonical floating dtype.

  Returns:
    State trajectory PyTree matching ``y0`` with leading dimension ``K`` at
    ``ts[1:]``.

  Raises:
    ValueError: If ``ts`` has fewer than 2 entries or ``steps_per_segment < 1``.
  """
  ts_arr = _ensure_inexact_array(ts)
  if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
    raise ValueError(
        'ts must be a 1D array with at least 2 time points; got'
        f' shape {ts_arr.shape!r}.'
    )
  if (
      isinstance(steps_per_segment, (bool, np.bool_))
      or not isinstance(steps_per_segment, (int, np.integer))
      or steps_per_segment < 1
  ):
    raise ValueError(
        'steps_per_segment must be a positive integer; got'
        f' {steps_per_segment!r}.'
    )
  steps_int = int(steps_per_segment)
  num_segments = ts_arr.shape[0] - 1
  if num_segments * steps_int > int(np.iinfo(np.uint32).max):
    raise ValueError(
        'Total steps (len(ts) - 1) * steps_per_segment ='
        f' {num_segments * steps_int} exceeds uint32 counter range.'
    )
  resolved_noise_dtype = (
      ts_arr.dtype if noise_dtype is None else jnp.dtype(noise_dtype)
  )
  y0_init = jax.tree.map(_ensure_inexact_array, y0)
  carry_axes = vma.union_varying_axes(y0_init, ts_arr, rng, args)
  if carry_axes:
    y0_init = _align_tree_vma(y0_init, carry_axes)
    ts_arr = vma.ensure_varying(ts_arr, carry_axes)

  zero_i = vma.ensure_matching_vma(jnp.int32(0), ts_arr)
  tail_i = vma.ensure_matching_vma(
      jnp.arange(1, ts_arr.shape[0], dtype=jnp.int32), ts_arr
  )
  t0 = ts_arr.at[zero_i].get(mode='promise_in_bounds')
  touts = ts_arr.at[tail_i].get(mode='promise_in_bounds')
  seg_offsets = jnp.arange(num_segments, dtype=jnp.uint32) * np.uint32(
      steps_int
  )

  if frozenset(sharding.get_abstract_mesh().manual_axes) - carry_axes:
    sample_out = jax.eval_shape(
        lambda y, ta, tb, off, a: _sdeint_stateless_wrapper(
            f,
            False,
            steps_int,
            noise_shape,
            resolved_noise_dtype,
            y,
            (ta, tb),
            rng,
            off,
            *a,
        ),
        y0_init,
        t0,
        touts.at[vma.ensure_matching_vma(jnp.int32(0), touts)].get(
            mode='promise_in_bounds'
        ),
        seg_offsets.at[vma.ensure_matching_vma(jnp.int32(0), seg_offsets)].get(
            mode='promise_in_bounds'
        ),
        args,
    )
    extra_axes = vma.union_varying_axes(sample_out) - carry_axes
    if extra_axes:
      full_carry_axes = carry_axes | extra_axes
      y0_init = _align_tree_vma(y0_init, full_carry_axes)
      t0 = vma.ensure_varying(t0, full_carry_axes)
      touts = vma.ensure_varying(touts, full_carry_axes)

  def _scan_segment(
      carry: tuple[_StateT, jax.Array],
      segment_input: tuple[jax.Array, jax.Array],
  ) -> tuple[tuple[_StateT, jax.Array], _StateT]:
    step_offset, t_next = segment_input
    y_curr, t_curr = carry
    y_next = _sdeint_stateless_wrapper(
        f,
        False,
        steps_int,
        noise_shape,
        resolved_noise_dtype,
        y_curr,
        (t_curr, t_next),
        rng,
        step_offset,
        *args,
    )
    return (y_next, t_next), y_next

  _, ys = lax.scan(_scan_segment, (y0_init, t0), (seg_offsets, touts))
  return ys


def _closure_convert_vma(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    dw_sample: jax.Array,
    args: tuple[Any, ...],
) -> tuple[
    DriftDiffusionFn,
    _StateT,
    tuple[jax.Array, jax.Array],
    jax.Array,
    tuple[Any, ...],
]:
  """Closure-converts ``f`` and aligns operand VMA across varying axes only."""
  converted_f, y0_v, ts_v, dw_v, all_args = solvers.closure_convert_vma(
      f, y0, ts, dw_sample, dw_sample, args
  )
  return converted_f, y0_v, ts_v, dw_v, all_args


def _sdeint_stateless_wrapper(
    f: DriftDiffusionFn,
    reverse: bool,
    num_steps: int,
    noise_shape: tuple[int, ...],
    noise_dtype: jnp.dtype,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    rng: jax.Array,
    step_offset: jax.Array,
    *args: Any,
) -> _StateT:
  """Closure-converts ``f`` and runs stateless O(1)-memory ``_sdeint``."""
  dw_proto = vma.ensure_varying(
      jnp.zeros(noise_shape, dtype=noise_dtype),
      vma.union_varying_axes(y0, rng),
  )
  converted_f, y0_v, ts_v, _, all_args = _closure_convert_vma(
      f, y0, ts, dw_proto, args
  )
  return _sdeint_stateless_impl(
      converted_f,
      reverse,
      num_steps,
      noise_shape,
      noise_dtype,
      y0_v,
      ts_v,
      rng,
      step_offset,
      *all_args,
  )


def _euler_heun_update_leaf(
    dt: jax.Array,
    xi: jax.Array,
    dri: jax.Array,
    di: jax.Array,
    dhi: jax.Array,
) -> jax.Array:
  """Applies one Stratonovich Euler-Heun leaf update with VMA alignment."""
  dt_i = _scale_time(dt, xi)
  half_dtype = jnp.dtype(jnp.finfo(xi.dtype).dtype)
  half_i = vma.ensure_matching_vma(
      jnp.asarray(0.5, dtype=half_dtype).astype(xi.dtype), xi
  )
  return xi + dri * dt_i + half_i * (di + dhi)


def _build_fused_aug_f(
    f: DriftDiffusionFn,
    is_diff: tuple[bool, ...],
    args_treedef: Any,
) -> DriftDiffusionFn:
  """Builds the fused-VJP time-reversed Stratonovich adjoint vector field."""

  def _merge_args(
      diff_vals: tuple[Any, ...], nondiff_vals: tuple[Any, ...]
  ) -> tuple[Any, ...]:
    diff_iter = iter(diff_vals)
    nondiff_iter = iter(nondiff_vals)
    merged = [
        next(diff_iter) if keep else next(nondiff_iter) for keep in is_diff
    ]
    return jax.tree.unflatten(args_treedef, merged)

  def _aug_f(
      aug_state: tuple[_StateT, _StateT, tuple[jax.Array, ...]],
      t: jax.Array,
      dw_step: jax.Array,
      diff_vals: tuple[jax.Array, ...],
      nondiff_vals: tuple[Any, ...],
  ) -> tuple[
      tuple[_StateT, _StateT, tuple[jax.Array, ...]],
      tuple[_StateT, _StateT, tuple[jax.Array, ...]],
  ]:
    y, y_bar, _ = aug_state

    def _combined_fn(
        state: _StateT, d_vals: tuple[jax.Array, ...]
    ) -> tuple[_StateT, _StateT]:
      full_args = _merge_args(d_vals, nondiff_vals)
      drift, diff = f(state, -t, dw_step, *full_args)
      return coerce_like_state(drift, state), coerce_like_state(diff, state)

    (drift_dot, diff_dot), combined_vjp = jax.vjp(_combined_fn, y, diff_vals)
    y_bar_drift = jax.tree.map(vma.ensure_matching_vma, y_bar, drift_dot)
    zeros_diff = jax.tree.map(
        lambda d: vma.ensure_matching_vma(jnp.zeros(d.shape, dtype=d.dtype), d),
        diff_dot,
    )
    drift_y_bar, drift_diff_bar = combined_vjp((y_bar_drift, zeros_diff))
    drift_aug = (
        jax.tree.map(operator.neg, drift_dot),
        drift_y_bar,
        drift_diff_bar,
    )

    zeros_drift = jax.tree.map(
        lambda d: vma.ensure_matching_vma(jnp.zeros(d.shape, dtype=d.dtype), d),
        drift_dot,
    )
    y_bar_diff = jax.tree.map(vma.ensure_matching_vma, y_bar, diff_dot)
    diff_y_bar, diff_diff_bar = combined_vjp((zeros_drift, y_bar_diff))
    diff_aug = (
        jax.tree.map(operator.neg, diff_dot),
        diff_y_bar,
        diff_diff_bar,
    )
    return drift_aug, diff_aug

  return _aug_f


def _partition_args(
    args: tuple[Any, ...],
) -> tuple[tuple[bool, ...], Any, tuple[Any, ...], tuple[Any, ...]]:
  """Splits ``args`` into differentiable inexact leaves and non-inexact ones."""
  args_flat, args_treedef = jax.tree.flatten(args)
  is_diff = tuple(_is_inexact(leaf) for leaf in args_flat)
  diff_args = tuple(
      leaf for leaf, keep in zip(args_flat, is_diff, strict=True) if keep
  )
  nondiff_args = tuple(
      leaf for leaf, keep in zip(args_flat, is_diff, strict=True) if not keep
  )
  return is_diff, args_treedef, diff_args, nondiff_args


def _merge_cotangents(
    is_diff: tuple[bool, ...],
    args_treedef: Any,
    diff_args_bar: tuple[jax.Array, ...],
    nondiff_args: tuple[Any, ...],
) -> tuple[Any, ...]:
  """Recombines differentiable cotangents with ``float0`` non-diff leaves."""
  nondiff_zeros = tuple(
      jnp.zeros(np.shape(a), dtype=jax.dtypes.float0) for a in nondiff_args
  )
  diff_iter = iter(diff_args_bar)
  nondiff_iter = iter(nondiff_zeros)
  merged = [next(diff_iter) if keep else next(nondiff_iter) for keep in is_diff]
  return jax.tree.unflatten(args_treedef, merged)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _sdeint_stateless_impl(
    f: DriftDiffusionFn,
    reverse: bool,
    num_steps: int,
    noise_shape: tuple[int, ...],
    noise_dtype: jnp.dtype,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    rng: jax.Array,
    step_offset: jax.Array,
    *args: Any,
) -> _StateT:
  """Advances ``y0`` from ``ts[0]`` to ``ts[1]`` with O(1) ``fold_in`` noise."""
  t0, t1 = ts
  t_dtype = t0.dtype
  n_steps = vma.ensure_matching_vma(jnp.asarray(num_steps, dtype=t_dtype), t0)
  dt = (t1.astype(t_dtype) - t0) / n_steps
  zero_t = vma.ensure_matching_vma(jnp.zeros((), dtype=t_dtype), t0)
  abs_dt = jnp.abs(dt)
  one_t = vma.ensure_matching_vma(jnp.ones((), dtype=t_dtype), t0)
  update_leaf = functools.partial(_euler_heun_update_leaf, dt)
  y0_axes = vma.union_varying_axes(y0, t0)
  idx_axes = vma.union_varying_axes(step_offset, rng)
  offset_u32 = vma.ensure_varying(
      jnp.asarray(step_offset, dtype=jnp.uint32), idx_axes
  )
  last_idx = vma.ensure_varying(jnp.uint32(num_steps - 1), idx_axes)
  one_u32 = vma.ensure_varying(jnp.uint32(1), idx_axes)
  zero_u32 = vma.ensure_varying(jnp.uint32(0), idx_axes)

  def _step_fn(
      carry: tuple[_StateT, jax.Array], _: None
  ) -> tuple[tuple[_StateT, jax.Array], None]:
    x, local_idx = carry
    step_f = vma.ensure_matching_vma(local_idx.astype(t_dtype), t0)
    t = t0 + step_f * dt
    t_next = t0 + (step_f + one_t) * dt
    noise_local_idx = last_idx - local_idx if reverse else local_idx
    global_idx = offset_u32 + noise_local_idx
    raw_dw = vma.ensure_varying(
        brownian_increment(rng, global_idx, abs_dt, noise_shape, noise_dtype),
        y0_axes,
    )
    dw_step = vma.safe_where(dt < zero_t, -raw_dw, raw_dw)
    raw_drift, raw_diff = f(x, t, dw_step, *args)
    drift = coerce_like_state(raw_drift, x)
    diff = coerce_like_state(raw_diff, x)
    x_pred = jax.tree.map(operator.add, x, diff)
    _, raw_diff_heun = f(x_pred, t_next, dw_step, *args)
    diff_heun = coerce_like_state(raw_diff_heun, x)
    x_next = jax.tree.map(update_leaf, x, drift, diff, diff_heun)
    return (x_next, local_idx + one_u32), None

  (x1, _), _ = lax.scan(
      _step_fn, init=(y0, zero_u32), xs=None, length=num_steps
  )
  return x1


def _sdeint_stateless_fwd(
    f: DriftDiffusionFn,
    reverse: bool,
    num_steps: int,
    noise_shape: tuple[int, ...],
    noise_dtype: jnp.dtype,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    rng: jax.Array,
    step_offset: jax.Array,
    *args: Any,
) -> tuple[
    _StateT,
    tuple[
        _StateT,
        _StateT,
        tuple[jax.Array, jax.Array],
        jax.Array,
        jax.Array,
        tuple[Any, ...],
    ],
]:
  """Runs primal stateless Euler-Heun and saves only O(1) endpoint state."""
  y1 = _sdeint_stateless_impl(
      f,
      reverse,
      num_steps,
      noise_shape,
      noise_dtype,
      y0,
      ts,
      rng,
      step_offset,
      *args,
  )
  y0_meta = jax.tree.map(_zero_like_vma, y0)
  return y1, (y1, y0_meta, ts, rng, step_offset, args)


def _sdeint_stateless_rev(
    f: DriftDiffusionFn,
    reverse: bool,
    num_steps: int,
    noise_shape: tuple[int, ...],
    noise_dtype: jnp.dtype,
    res: tuple[
        _StateT,
        _StateT,
        tuple[jax.Array, jax.Array],
        jax.Array,
        jax.Array,
        tuple[Any, ...],
    ],
    y1_bar: _StateT,
) -> tuple[Any, ...]:
  """Runs O(1)-memory time-reversed Stratonovich adjoint via ``fold_in``."""
  y1, y0_meta, ts, rng, step_offset, args = res
  is_diff, args_treedef, diff_args, nondiff_args = _partition_args(args)
  aug_f = _build_fused_aug_f(f, is_diff, args_treedef)

  init_diff_bar = tuple(
      vma.ensure_matching_vma(jnp.zeros(a.shape, dtype=a.dtype), a)
      for a in diff_args
  )
  y1_bar_init = coerce_like_state(y1_bar, y1)
  aug_init_state = (y1, y1_bar_init, init_diff_bar)
  rev_ts = (-ts[1], -ts[0])

  _, y0_bar_raw, diff_args_bar_raw = _sdeint_stateless_wrapper(
      aug_f,
      not reverse,
      num_steps,
      noise_shape,
      noise_dtype,
      aug_init_state,
      rev_ts,
      rng,
      step_offset,
      diff_args,
      nondiff_args,
  )
  y0_bar = jax.tree.map(_align_cotangent_vma, y0_bar_raw, y0_meta)
  aligned_diff = tuple(
      _align_cotangent_vma(cb, p)
      for cb, p in zip(diff_args_bar_raw, diff_args, strict=True)
  )
  args_bar = _merge_cotangents(
      is_diff, args_treedef, aligned_diff, nondiff_args
  )
  rng_bar = jnp.zeros(np.shape(rng), dtype=jax.dtypes.float0)
  offset_bar = jnp.zeros(np.shape(step_offset), dtype=jax.dtypes.float0)
  return (y0_bar, None, rng_bar, offset_bar, *args_bar)


_sdeint_stateless_impl.defvjp(_sdeint_stateless_fwd, _sdeint_stateless_rev)


def _validate_positive_scalar_arg(name: str, value: Any) -> None:
  """Validates that an optional scalar argument is real, positive, & finite."""
  if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
    raise ValueError(f'{name} must be a positive finite scalar; got {value!r}.')
  if isinstance(value, jax.core.Tracer):
    dt = jnp.dtype(value.dtype)
    if (
        value.ndim != 0
        or dt == jnp.bool_
        or jnp.issubdtype(dt, jnp.complexfloating)
        or jax.dtypes.issubdtype(dt, jax.dtypes.prng_key)
    ):
      raise ValueError(
          f'{name} must be a positive finite scalar; got shape'
          f' {value.shape!r} and dtype {dt!r}.'
      )
    return
  if isinstance(value, jax.Array):
    dt = jnp.dtype(value.dtype)
    if (
        value.ndim != 0
        or dt == jnp.bool_
        or jnp.issubdtype(dt, jnp.complexfloating)
        or jax.dtypes.issubdtype(dt, jax.dtypes.prng_key)
    ):
      raise ValueError(
          f'{name} must be a positive finite scalar; got shape'
          f' {value.shape!r} and dtype {dt!r}.'
      )
    val_f = float(np.asarray(value))
  else:
    arr = np.asarray(value)
    if (
        arr.ndim != 0
        or arr.dtype == np.bool_
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
      raise ValueError(
          f'{name} must be a positive finite scalar; got {value!r}.'
      )
    val_f = float(arr)
  if not np.isfinite(val_f) or val_f <= 0.0:
    raise ValueError(f'{name} must be a positive finite scalar; got {value!r}.')


def _validate_nonneg_float(name: str, value: Any) -> float:
  """Validates a static non-negative finite float hyperparameter."""
  if isinstance(value, (bool, np.bool_)) or not isinstance(
      value, (int, float, np.integer, np.floating)
  ):
    raise ValueError(
        f'{name} must be a finite non-negative float; got {value!r}.'
    )
  val_f = float(value)
  if not np.isfinite(val_f) or val_f < 0.0:
    raise ValueError(
        f'{name} must be a finite non-negative float; got {value!r}.'
    )
  return val_f


def _half_like(ref: jax.Array) -> jax.Array:
  """Returns ``0.5`` cast to ``ref.dtype`` with matching VMA."""
  half_dtype = jnp.dtype(jnp.finfo(ref.dtype).dtype)
  return vma.ensure_matching_vma(
      jnp.asarray(0.5, dtype=half_dtype).astype(ref.dtype), ref
  )


def _heun_embedded_step(
    f: DriftDiffusionFn,
    x: _StateT,
    t: jax.Array,
    t_next: jax.Array,
    dt: jax.Array,
    dw_step: jax.Array,
    args: tuple[Any, ...],
) -> tuple[_StateT, _StateT]:
  """Evaluates 2-stage Stratonovich Heun update and embedded Euler error."""
  raw_f1, raw_g1 = f(x, t, dw_step, *args)
  f1 = coerce_like_state(raw_f1, x)
  g1 = coerce_like_state(raw_g1, x)

  x_euler = jax.tree.map(
      lambda xi, f1i, g1i: xi + f1i * _scale_time(dt, xi) + g1i, x, f1, g1
  )

  raw_f2, raw_g2 = f(x_euler, t_next, dw_step, *args)
  f2 = coerce_like_state(raw_f2, x)
  g2 = coerce_like_state(raw_g2, x)

  y_heun = jax.tree.map(
      lambda xi, f1i, g1i, f2i, g2i: (
          xi
          + _half_like(xi) * (f1i + f2i) * _scale_time(dt, xi)
          + _half_like(xi) * (g1i + g2i)
      ),
      x,
      f1,
      g1,
      f2,
      g2,
  )
  y_err = jax.tree.map(
      lambda xi, f1i, g1i, f2i, g2i: (
          _half_like(xi) * (f2i - f1i) * _scale_time(dt, xi)
          + _half_like(xi) * (g2i - g1i)
      ),
      x,
      f1,
      g1,
      f2,
      g2,
  )
  return y_heun, y_err


def _tree_all_finite(tree: Any, axes: frozenset[Any]) -> jax.Array:
  """Returns whether every leaf in ``tree`` contains only finite entries."""
  ok = vma.ensure_varying(jnp.asarray(True, dtype=jnp.bool_), axes)
  for leaf in jax.tree.leaves(tree):
    if leaf.size > 0:
      ok = ok & vma.ensure_varying(jnp.all(jnp.isfinite(leaf)), axes)
  return ok


def _tree_rms_error(
    y0_tree: Any,
    y1_tree: Any,
    err_tree: Any,
    rtol: float,
    atol: float,
    out_dtype: jnp.dtype,
    axes: frozenset[Any],
) -> tuple[jax.Array, jax.Array]:
  """Computes mixed-dtype, complex-safe, overflow-safe RMS error and flags."""
  y0_leaves = jax.tree.leaves(y0_tree)
  y1_leaves = jax.tree.leaves(y1_tree)
  err_leaves = jax.tree.leaves(err_tree)
  total_elems = sum(int(np.prod(leaf.shape)) for leaf in err_leaves)
  if total_elems == 0:
    return (
        vma.ensure_varying(jnp.zeros((), dtype=out_dtype), axes),
        vma.ensure_varying(jnp.asarray(True, dtype=jnp.bool_), axes),
    )

  acc_dtype = jnp.dtype(
      jax.dtypes.canonicalize_dtype(jnp.promote_types(out_dtype, jnp.float32))
  )
  acc_finfo = jnp.finfo(acc_dtype)
  sq_sum = vma.ensure_varying(jnp.zeros((), dtype=acc_dtype), axes)
  all_finite = vma.ensure_varying(jnp.asarray(True, dtype=jnp.bool_), axes)

  for y0_l, y1_l, err_l in zip(y0_leaves, y1_leaves, err_leaves, strict=True):
    if err_l.size == 0:
      continue
    real_dt = jnp.dtype(jnp.finfo(err_l.dtype).dtype)
    leaf_acc_dt = jnp.dtype(
        jax.dtypes.canonicalize_dtype(jnp.promote_types(real_dt, jnp.float32))
    )
    is_fin = jnp.isfinite(y1_l) & jnp.isfinite(err_l)
    all_finite = all_finite & vma.ensure_varying(jnp.all(is_fin), axes)

    zero_l = vma.ensure_matching_vma(
        jnp.zeros(err_l.shape, dtype=err_l.dtype), err_l
    )
    y0_safe = vma.safe_where(jnp.isfinite(y0_l), y0_l, zero_l)
    y1_safe = vma.safe_where(is_fin, y1_l, zero_l)
    err_safe = vma.safe_where(is_fin, err_l, zero_l)

    atol_l = vma.ensure_matching_vma(
        jnp.asarray(atol, dtype=leaf_acc_dt), err_l
    )
    rtol_l = vma.ensure_matching_vma(
        jnp.asarray(rtol, dtype=leaf_acc_dt), err_l
    )
    leaf_finfo = jnp.finfo(leaf_acc_dt)
    tiny_l = vma.ensure_matching_vma(
        jnp.asarray(float(leaf_finfo.tiny), dtype=leaf_acc_dt), err_l
    )
    scale = jnp.maximum(
        atol_l
        + rtol_l
        * jnp.maximum(
            jnp.abs(y0_safe).astype(leaf_acc_dt),
            jnp.abs(y1_safe).astype(leaf_acc_dt),
        ),
        tiny_l,
    )
    max_sq = min(float(leaf_finfo.max), float(acc_finfo.max))
    ratio_cap_val = min(
        1e15,
        0.5 * float(np.sqrt(max_sq / total_elems)),
    )
    ratio_cap = vma.ensure_matching_vma(
        jnp.asarray(ratio_cap_val, dtype=leaf_acc_dt), err_l
    )
    ratio = jnp.minimum(
        jnp.abs(err_safe).astype(leaf_acc_dt) / scale, ratio_cap
    )
    leaf_sq = jnp.sum(ratio * ratio).astype(acc_dtype)
    sq_sum = sq_sum + vma.ensure_varying(leaf_sq, axes)

  inv_n = vma.ensure_varying(
      jnp.asarray(1.0 / total_elems, dtype=acc_dtype), axes
  )
  rms_acc = jnp.sqrt(sq_sum * inv_n)
  out_cap_val = min(1e15, 0.5 * float(jnp.finfo(out_dtype).max))
  out_cap = vma.ensure_varying(
      jnp.asarray(out_cap_val, dtype=acc_dtype), axes
  )
  return jnp.minimum(rms_acc, out_cap).astype(out_dtype), all_finite


def _compute_step_error(
    y0: Any,
    y1: Any,
    y_err: Any,
    rtol: float,
    atol: float,
    use_adjoint_seminorm: bool,
    out_dtype: jnp.dtype,
    axes: frozenset[Any],
) -> tuple[jax.Array, jax.Array]:
  """Computes finite scaled error norm and an ``all_finite`` validity flag."""
  big_err_val = min(1e6, 0.25 * float(jnp.finfo(out_dtype).max))
  big_err = vma.ensure_varying(jnp.asarray(big_err_val, dtype=out_dtype), axes)
  if use_adjoint_seminorm:
    err_y, fin_y = _tree_rms_error(
        y0[0], y1[0], y_err[0], rtol, atol, out_dtype, axes
    )
    err_ybar, fin_ybar = _tree_rms_error(
        y0[1], y1[1], y_err[1], rtol, atol, out_dtype, axes
    )
    fin_params = _tree_all_finite(y1[2], axes) & _tree_all_finite(
        y_err[2], axes
    )
    all_fin = fin_y & fin_ybar & fin_params
    raw_err = jnp.maximum(err_y, err_ybar)
  else:
    raw_err, all_fin = _tree_rms_error(
        y0, y1, y_err, rtol, atol, out_dtype, axes
    )
  return vma.safe_where(all_fin, raw_err, big_err), all_fin


def _sdeint_adaptive_wrapper(
    f: DriftDiffusionFn,
    reverse: bool,
    opts: _AdaptiveOptions,
    use_adjoint_seminorm: bool,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    vbt: VirtualBrownianTree,
    step_bounds: tuple[jax.Array, jax.Array, jax.Array],
    *args: Any,
) -> tuple[_StateT, AdaptiveStats]:
  """Closure-converts ``f`` and runs adaptive Stratonovich Heun solve."""
  dw_proto = vma.ensure_varying(
      jnp.zeros(vbt.shape, dtype=vbt.dtype),
      vma.union_varying_axes(y0, ts, vbt, step_bounds),
  )
  converted_f, y0_v, ts_v, _, all_args = _closure_convert_vma(
      f, y0, ts, dw_proto, args
  )
  full_axes = vma.union_varying_axes(y0_v, ts_v, vbt, step_bounds, all_args)
  y0_v = _align_tree_vma(y0_v, full_axes)
  ts_v = (
      _align_tree_vma(ts_v[0], full_axes),
      _align_tree_vma(ts_v[1], full_axes),
  )
  bounds_v = (
      _align_tree_vma(step_bounds[0], full_axes),
      _align_tree_vma(step_bounds[1], full_axes),
      _align_tree_vma(step_bounds[2], full_axes),
  )
  return _sdeint_adaptive_impl(
      converted_f,
      reverse,
      opts,
      use_adjoint_seminorm,
      y0_v,
      ts_v,
      vbt,
      bounds_v,
      *all_args,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3))
def _sdeint_adaptive_impl(
    f: DriftDiffusionFn,
    reverse: bool,
    opts: _AdaptiveOptions,
    use_adjoint_seminorm: bool,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    vbt: VirtualBrownianTree,
    step_bounds: tuple[jax.Array, jax.Array, jax.Array],
    *args: Any,
) -> tuple[_StateT, AdaptiveStats]:
  """Advances ``y0`` across ``[ts[0], ts[1]]`` with PI/PID adaptive Heun."""
  t0, t1 = ts
  t_dtype = t0.dtype
  dt_init, dt_min, dt_max = step_bounds
  loop_axes = vma.union_varying_axes(y0, t0, t1, vbt, step_bounds, args)

  y0_v = _align_tree_vma(y0, loop_axes)
  t0_v = vma.ensure_varying(t0, loop_axes)
  t1_v = vma.ensure_varying(t1.astype(t_dtype), loop_axes)
  dt_init_v = vma.ensure_varying(dt_init.astype(t_dtype), loop_axes)
  dt_min_v = vma.ensure_varying(dt_min.astype(t_dtype), loop_axes)
  dt_max_v = vma.ensure_varying(dt_max.astype(t_dtype), loop_axes)

  def _const_t(val: float) -> jax.Array:
    return vma.ensure_varying(jnp.asarray(val, dtype=t_dtype), loop_axes)

  t_finfo = jnp.finfo(t_dtype)
  zero_t = _const_t(0.0)
  one_t = _const_t(1.0)
  err_floor = _const_t(max(1e-6, float(t_finfo.tiny)))
  err_ceil = _const_t(min(1e6, 0.25 * float(t_finfo.max)))
  neg_twenty = _const_t(-20.0)
  pos_twenty = _const_t(20.0)
  safety_t = _const_t(opts.safety)
  factormin_t = _const_t(opts.factormin)
  factormax_t = _const_t(opts.factormax)
  reject_max_t = _const_t(max(opts.factormin, min(opts.safety, 0.9)))

  inv_order = 1.0 / opts.error_order
  inv_order_t = _const_t(inv_order)
  beta1_t = _const_t((opts.icoeff + opts.pcoeff + opts.dcoeff) * inv_order)
  beta2_t = _const_t(-(opts.pcoeff + 2.0 * opts.dcoeff) * inv_order)
  beta3_t = _const_t(opts.dcoeff * inv_order)

  zero_i32 = vma.ensure_varying(jnp.int32(0), loop_axes)
  one_i32 = vma.ensure_varying(jnp.int32(1), loop_axes)
  max_steps_i32 = vma.ensure_varying(jnp.int32(opts.max_steps), loop_axes)
  false_b = vma.ensure_varying(jnp.asarray(False, dtype=jnp.bool_), loop_axes)

  def _cond_fn(
      carry: tuple[
          _StateT,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
      ],
  ) -> jax.Array:
    _, t, _, _, _, _, num_steps, _, _, non_finite_abort = carry
    return (t < t1_v) & (num_steps < max_steps_i32) & (~non_finite_abort)

  def _body_fn(
      carry: tuple[
          _StateT,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
          jax.Array,
      ],
  ) -> tuple[
      _StateT,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
  ]:
    (
        y,
        t,
        dt,
        prev_log_inv_err_1,
        prev_log_inv_err_2,
        prev_rejected,
        num_steps,
        num_accepted,
        num_rejected,
        _,
    ) = carry

    # Guarantee strict IEEE-754 time progress even at large |t| in float32.
    t_min_next = lax.nextafter(t, t1_v)
    t_cand = jnp.maximum(t + dt, t_min_next)
    hit_end = t_cand >= t1_v
    t_next = vma.safe_where(hit_end, t1_v, t_cand)
    dt_actual = t_next - t
    ulp_step = t_min_next - t
    at_min_step = (dt_actual <= dt_min_v) | (dt_actual <= ulp_step)

    if reverse:
      dw_step = vbt.increment(-t_next, -t)
    else:
      dw_step = vbt.increment(t, t_next)
    dw_step = vma.ensure_varying(dw_step, loop_axes)

    y_cand, y_err = _heun_embedded_step(
        f, y, t, t_next, dt_actual, dw_step, args
    )
    err_norm, all_fin = _compute_step_error(
        y,
        y_cand,
        y_err,
        opts.rtol,
        opts.atol,
        use_adjoint_seminorm,
        t_dtype,
        loop_axes,
    )
    keep_step = ((err_norm <= one_t) | at_min_step) & all_fin
    hit_non_finite = at_min_step & (~all_fin)

    y_next = jax.tree.map(
        lambda cand, curr: vma.safe_where(keep_step, cand, curr), y_cand, y
    )
    t_out = vma.safe_where(keep_step, t_next, t)

    # PI/PID step-size controller in clamped log-error space (NaN-free).
    err_clamped = jnp.clip(err_norm, err_floor, err_ceil)
    log_inv_err = -jnp.log(err_clamped)

    log_mult = (
        beta1_t * log_inv_err
        + beta2_t * prev_log_inv_err_1
        + beta3_t * prev_log_inv_err_2
    )
    factor_accept = jnp.clip(
        safety_t * jnp.exp(jnp.clip(log_mult, neg_twenty, pos_twenty)),
        factormin_t,
        factormax_t,
    )
    # Hairer-Wanner anti-chatter: disallow growth right after a rejection.
    factor_accept = vma.safe_where(
        prev_rejected, jnp.minimum(factor_accept, one_t), factor_accept
    )
    # Rejection strictly shrinks `dt_actual`.
    factor_reject = jnp.clip(
        safety_t
        * jnp.exp(jnp.clip(inv_order_t * log_inv_err, neg_twenty, zero_t)),
        factormin_t,
        reject_max_t,
    )
    factor = vma.safe_where(keep_step, factor_accept, factor_reject)
    dt_proposed = jnp.clip(dt_actual * factor, dt_min_v, dt_max_v)
    dt_next = vma.safe_where(
        keep_step & hit_end, jnp.maximum(dt, dt_proposed), dt_proposed
    )

    # Do not let a force-accepted min-step error poison subsequent P/D terms.
    forced_accept = at_min_step & (err_norm > one_t) & all_fin
    recorded_log_inv_err = vma.safe_where(forced_accept, zero_t, log_inv_err)
    next_log_1 = vma.safe_where(
        keep_step, recorded_log_inv_err, prev_log_inv_err_1
    )
    next_log_2 = vma.safe_where(
        keep_step, prev_log_inv_err_1, prev_log_inv_err_2
    )
    next_prev_rejected = ~keep_step

    return (
        y_next,
        t_out,
        dt_next,
        next_log_1,
        next_log_2,
        next_prev_rejected,
        num_steps + one_i32,
        num_accepted + vma.safe_where(keep_step, one_i32, zero_i32),
        num_rejected + vma.safe_where(keep_step, zero_i32, one_i32),
        hit_non_finite,
    )

  init_carry = (
      y0_v,
      t0_v,
      dt_init_v,
      zero_t,
      zero_t,
      false_b,
      zero_i32,
      zero_i32,
      zero_i32,
      false_b,
  )
  (
      y_final,
      t_final,
      _,
      _,
      _,
      _,
      n_steps,
      n_acc,
      n_rej,
      non_finite_abort,
  ) = lax.while_loop(_cond_fn, _body_fn, init_carry)
  reached_end = (t_final >= t1_v) & (~non_finite_abort)
  return y_final, AdaptiveStats(
      num_steps=n_steps,
      num_accepted=n_acc,
      num_rejected=n_rej,
      reached_end=reached_end,
      had_non_finite=non_finite_abort,
  )


def _sdeint_adaptive_fwd(
    f: DriftDiffusionFn,
    reverse: bool,
    opts: _AdaptiveOptions,
    use_adjoint_seminorm: bool,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    vbt: VirtualBrownianTree,
    step_bounds: tuple[jax.Array, jax.Array, jax.Array],
    *args: Any,
) -> tuple[
    tuple[_StateT, AdaptiveStats],
    tuple[
        _StateT,
        _StateT,
        tuple[jax.Array, jax.Array],
        VirtualBrownianTree,
        tuple[jax.Array, jax.Array, jax.Array],
        tuple[Any, ...],
    ],
]:
  """Runs primal adaptive Stratonovich Heun and saves O(1) endpoint state."""
  y1, stats = _sdeint_adaptive_impl(
      f,
      reverse,
      opts,
      use_adjoint_seminorm,
      y0,
      ts,
      vbt,
      step_bounds,
      *args,
  )
  y0_meta = jax.tree.map(_zero_like_vma, y0)
  return (y1, stats), (y1, y0_meta, ts, vbt, step_bounds, args)


def _sdeint_adaptive_rev(
    f: DriftDiffusionFn,
    reverse: bool,
    opts: _AdaptiveOptions,
    use_adjoint_seminorm: bool,
    res: tuple[
        _StateT,
        _StateT,
        tuple[jax.Array, jax.Array],
        VirtualBrownianTree,
        tuple[jax.Array, jax.Array, jax.Array],
        tuple[Any, ...],
    ],
    g: tuple[_StateT, Any],
) -> tuple[Any, ...]:
  """Runs time-reversed adaptive Stratonovich adjoint over the same VBT."""
  del use_adjoint_seminorm
  y1, y0_meta, ts, vbt, step_bounds, args = res
  y1_bar, _ = g
  is_diff, args_treedef, diff_args, nondiff_args = _partition_args(args)
  aug_f = _build_fused_aug_f(f, is_diff, args_treedef)

  init_diff_bar = tuple(
      vma.ensure_matching_vma(jnp.zeros(a.shape, dtype=a.dtype), a)
      for a in diff_args
  )
  y1_bar_init = coerce_like_state(y1_bar, y1)
  aug_init_state = (y1, y1_bar_init, init_diff_bar)
  rev_ts = (-ts[1], -ts[0])

  (_, y0_bar_raw, diff_args_bar_raw), adj_stats = _sdeint_adaptive_wrapper(
      aug_f,
      not reverse,
      opts,
      opts.adjoint_seminorm,
      aug_init_state,
      rev_ts,
      vbt,
      step_bounds,
      diff_args,
      nondiff_args,
  )
  if opts.throw:
    _check_reached_end(
        adj_stats.reached_end,
        'sdeint_adaptive adjoint failed to reach segment end (hit max_steps'
        ' or non-finite state).',
    )
  y0_bar = jax.tree.map(_align_cotangent_vma, y0_bar_raw, y0_meta)
  aligned_diff = tuple(
      _align_cotangent_vma(cb, p)
      for cb, p in zip(diff_args_bar_raw, diff_args, strict=True)
  )
  args_bar = _merge_cotangents(
      is_diff, args_treedef, aligned_diff, nondiff_args
  )
  # Gradients with respect to `ts`, `vbt`, and `step_bounds` are not propagated.
  return (y0_bar, None, None, None, *args_bar)


_sdeint_adaptive_impl.defvjp(_sdeint_adaptive_fwd, _sdeint_adaptive_rev)


@overload
def sdeint_adaptive(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    brownian: VirtualBrownianTree | jax.Array,
    *args: Any,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    dt0: ArrayLike | None = None,
    dt_min: ArrayLike | None = None,
    dt_max: ArrayLike | None = None,
    max_steps: int = 4096,
    safety: float = 0.9,
    factormin: float = 0.2,
    factormax: float = 5.0,
    pcoeff: float = 0.1,
    icoeff: float = 0.3,
    dcoeff: float = 0.0,
    error_order: float = 1.0,
    adjoint_seminorm: bool = True,
    noise_shape: tuple[int, ...] = (),
    noise_dtype: DTypeLike | None = None,
    brownian_tol: ArrayLike | None = None,
    return_stats: Literal[False] = False,
    throw: bool = False,
) -> _StateT:
  ...


@overload
def sdeint_adaptive(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    brownian: VirtualBrownianTree | jax.Array,
    *args: Any,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    dt0: ArrayLike | None = None,
    dt_min: ArrayLike | None = None,
    dt_max: ArrayLike | None = None,
    max_steps: int = 4096,
    safety: float = 0.9,
    factormin: float = 0.2,
    factormax: float = 5.0,
    pcoeff: float = 0.1,
    icoeff: float = 0.3,
    dcoeff: float = 0.0,
    error_order: float = 1.0,
    adjoint_seminorm: bool = True,
    noise_shape: tuple[int, ...] = (),
    noise_dtype: DTypeLike | None = None,
    brownian_tol: ArrayLike | None = None,
    return_stats: Literal[True],
    throw: bool = False,
) -> tuple[_StateT, AdaptiveStats]:
  ...


@overload
def sdeint_adaptive(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    brownian: VirtualBrownianTree | jax.Array,
    *args: Any,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    dt0: ArrayLike | None = None,
    dt_min: ArrayLike | None = None,
    dt_max: ArrayLike | None = None,
    max_steps: int = 4096,
    safety: float = 0.9,
    factormin: float = 0.2,
    factormax: float = 5.0,
    pcoeff: float = 0.1,
    icoeff: float = 0.3,
    dcoeff: float = 0.0,
    error_order: float = 1.0,
    adjoint_seminorm: bool = True,
    noise_shape: tuple[int, ...] = (),
    noise_dtype: DTypeLike | None = None,
    brownian_tol: ArrayLike | None = None,
    return_stats: bool,
    throw: bool = False,
) -> _StateT | tuple[_StateT, AdaptiveStats]:
  ...


def sdeint_adaptive(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    brownian: VirtualBrownianTree | jax.Array,
    *args: Any,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    dt0: ArrayLike | None = None,
    dt_min: ArrayLike | None = None,
    dt_max: ArrayLike | None = None,
    max_steps: int = 4096,
    safety: float = 0.9,
    factormin: float = 0.2,
    factormax: float = 5.0,
    pcoeff: float = 0.1,
    icoeff: float = 0.3,
    dcoeff: float = 0.0,
    error_order: float = 1.0,
    adjoint_seminorm: bool = True,
    noise_shape: tuple[int, ...] = (),
    noise_dtype: DTypeLike | None = None,
    brownian_tol: ArrayLike | None = None,
    return_stats: bool = False,
    throw: bool = False,
) -> _StateT | tuple[_StateT, AdaptiveStats]:
  r"""Integrates a Stratonovich SDE adaptively with a ``VirtualBrownianTree``.

  Uses an embedded 2-stage Stratonovich Heun / Euler pair (2 NFEs/step) coupled
  with an insensitive PI/PID step-size controller and a time-reversed
  continuous Stratonovich adjoint VJP (Li et al. 2020; Kidger et al. 2021) that
  queries the exact same ``VirtualBrownianTree`` path in reverse time. Unlike
  ``sdeint``, cotangents with respect to ``ts`` (as well as ``brownian`` and
  step bounds) are not propagated (returned as ``None`` / zero).

  If a segment exhausts ``max_steps`` before reaching ``ts[j + 1]`` or aborts
  at ``dt_min`` due to a persistent non-finite candidate state, the segment
  stops early at the last finite state, records ``reached_end[j] = False`` (and
  ``had_non_finite[j] = True`` on non-finite abort) in ``AdaptiveStats``, and
  continues the remaining segments from that state. Callers should inspect
  ``stats.reached_end`` (via ``return_stats=True``) or set ``throw=True`` when
  incomplete segments or truncated adjoints must not be tolerated.

  Args:
    f: Callable ``f(y, t, dw_step, *args) -> (drift, diffusion_increment)``.
    y0: Initial state PyTree at ``ts[0]``.
    ts: 1D array-like of strictly increasing evaluation times ``[t_0, t_1, ...,
      t_K]`` with ``K >= 1``.
    brownian: Either a :class:`VirtualBrownianTree` covering ``[ts[0], ts[-1]]``
      or a JAX PRNG key (from which a ``VirtualBrownianTree`` is constructed
      automatically using ``noise_shape``, ``noise_dtype``, and
      ``brownian_tol``).
    *args: Additional PyTree arguments forwarded to ``f``.
    rtol: Relative error tolerance. Defaults to ``1e-3``.
    atol: Absolute error tolerance. Defaults to ``1e-5``.
    dt0: Optional initial step size proposal. Defaults to ``0.05`` of each
      segment length clamped to ``[dt_min, dt_max]``.
    dt_min: Optional minimum step size. Defaults to ``min(max(1e-6 * (ts[-1] -
      ts[0]), 2 * eps * max(|ts[0]|, |ts[-1]|), tiny), ts[-1] - ts[0])``
      (further capped at ``dt_max`` when provided).
    dt_max: Optional maximum step size. Defaults to ``ts[-1] - ts[0]``.
    max_steps: Maximum attempted steps per ``[ts[j], ts[j + 1]]`` segment.
      Defaults to ``4096``. Segments hitting ``max_steps`` before ``ts[j + 1]``
      report ``reached_end[j] = False`` in ``AdaptiveStats``.
    safety: Controller safety multiplier in ``(0, 1]``. Defaults to ``0.9``.
    factormin: Minimum step-size contraction factor in ``(0, 1)``. Defaults to
      ``0.2``.
    factormax: Maximum step-size expansion factor ``>= 1``. Defaults to ``5.0``.
    pcoeff: Proportional PI/PID controller gain. Defaults to ``0.1``.
    icoeff: Integral PI/PID controller gain. Defaults to ``0.3``.
    dcoeff: Derivative PI/PID controller gain. Defaults to ``0.0``.
    error_order: Effective local error order divisor ``q > 0``. Defaults to
      ``1.0``.
    adjoint_seminorm: If ``True`` (default), error control in the backward
      adjoint solve monitors ``max(rms(y_err), rms(y_bar_err))`` so high-
      dimensional parameter cotangents do not dilute state/adjoint accuracy.
    noise_shape: Noise tensor shape when ``brownian`` is a PRNG key. Ignored if
      ``brownian`` is already a ``VirtualBrownianTree``.
    noise_dtype: Noise dtype when ``brownian`` is a PRNG key (defaults to
      ``ts``'s canonical floating dtype). Ignored if ``brownian`` is already a
      ``VirtualBrownianTree``.
    brownian_tol: Leaf tolerance when ``brownian`` is a PRNG key (defaults to
      ``0.5 * dt_min``). Ignored if ``brownian`` is already a
      ``VirtualBrownianTree``.
    return_stats: If ``True``, returns ``(ys, AdaptiveStats(...))``; otherwise
      returns ``ys``.
    throw: If ``True``, checks that every forward segment (and, when
      differentiating, every reverse adjoint segment) reaches its endpoint
      without hitting ``max_steps`` or aborting on a non-finite candidate.
      Raises ``RuntimeError`` under eager execution, or registers a
      ``jax.experimental.checkify.check`` error under JAX transformations
      (``jax.jit``, ``jax.grad``, ``jax.shard_map``), which requires wrapping
      the outer transformed callable in ``jax.experimental.checkify.checkify``.
      Defaults to ``False``.

  Returns:
    State trajectory PyTree matching ``y0`` with leading dimension ``K`` at
    ``ts[1:]``, or ``(ys, stats)`` when ``return_stats=True``.

  Raises:
    ValueError: If ``ts``, tolerances, controller gains, step bounds, or
      ``brownian`` fail validation.
    RuntimeError: If ``throw=True`` under eager execution and any segment fails
      to reach its endpoint (traced calls raise
      ``jax.experimental.checkify.JaxRuntimeError`` when ``err.throw()`` is
      invoked).
  """
  ts_raw = ts if isinstance(ts, jax.Array) else jnp.asarray(ts)
  if ts_raw.dtype == jnp.bool_ or jax.dtypes.issubdtype(
      ts_raw.dtype, jax.dtypes.prng_key
  ):
    raise ValueError(f'ts must be real floating-point; got {ts_raw.dtype!r}.')
  ts_arr = _ensure_inexact_array(ts_raw)
  if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
    raise ValueError(
        'ts must be a 1D array with at least 2 time points; got'
        f' shape {ts_arr.shape!r}.'
    )
  if not jnp.issubdtype(ts_arr.dtype, jnp.floating):
    raise ValueError(f'ts must be real floating-point; got {ts_arr.dtype!r}.')
  ts_np: np.ndarray | None = None
  if not isinstance(ts_arr, jax.core.Tracer):
    ts_np = np.asarray(ts_arr)
    if not np.all(np.isfinite(ts_np)) or np.any(np.diff(ts_np) <= 0.0):
      raise ValueError(
          f'ts must be finite and strictly increasing; got {ts_np!r}.'
      )

  rtol_f = _validate_nonneg_float('rtol', rtol)
  atol_f = _validate_nonneg_float('atol', atol)
  if rtol_f + atol_f <= 0.0:
    raise ValueError(
        f'At least one of rtol ({rtol_f}) or atol ({atol_f}) must be positive.'
    )
  if (
      isinstance(max_steps, (bool, np.bool_))
      or not isinstance(max_steps, (int, np.integer))
      or int(max_steps) < 1
      or int(max_steps) > int(np.iinfo(np.int32).max)
  ):
    raise ValueError(
        f'max_steps must be a positive int32 integer; got {max_steps!r}.'
    )
  max_steps_int = int(max_steps)

  safety_f = _validate_nonneg_float('safety', safety)
  if not (0.0 < safety_f <= 1.0):
    raise ValueError(f'safety must lie in (0, 1]; got {safety_f!r}.')
  factormin_f = _validate_nonneg_float('factormin', factormin)
  factormax_f = _validate_nonneg_float('factormax', factormax)
  if not (0.0 < factormin_f < 1.0):
    raise ValueError(f'factormin must lie in (0, 1); got {factormin_f!r}.')
  if factormax_f < 1.0:
    raise ValueError(f'factormax must be at least 1.0; got {factormax_f!r}.')

  pcoeff_f = _validate_nonneg_float('pcoeff', pcoeff)
  icoeff_f = _validate_nonneg_float('icoeff', icoeff)
  dcoeff_f = _validate_nonneg_float('dcoeff', dcoeff)
  if pcoeff_f + icoeff_f + dcoeff_f <= 0.0:
    raise ValueError(
        'At least one of pcoeff, icoeff, dcoeff must be positive; got '
        f'({pcoeff_f}, {icoeff_f}, {dcoeff_f}).'
    )
  error_order_f = _validate_nonneg_float('error_order', error_order)
  if error_order_f <= 0.0:
    raise ValueError(f'error_order must be positive; got {error_order_f!r}.')

  t_dtype = ts_arr.dtype
  ts_axes = vma.union_varying_axes(ts_arr)
  total_span = ts_arr[-1] - ts_arr[0]

  t_info = jnp.finfo(t_dtype)
  eps = float(t_info.eps)
  tiny = float(t_info.tiny)
  t_scale = jnp.maximum(jnp.abs(ts_arr[0]), jnp.abs(ts_arr[-1]))
  min_ulp_dt = jnp.maximum(
      vma.ensure_varying(jnp.asarray(2.0 * eps, dtype=t_dtype), ts_axes)
      * t_scale,
      vma.ensure_varying(jnp.asarray(tiny, dtype=t_dtype), ts_axes),
  )

  if dt_min is None:
    raw_dt_min = jnp.maximum(
        vma.ensure_varying(jnp.asarray(1e-6, dtype=t_dtype), ts_axes)
        * total_span,
        min_ulp_dt,
    )
    dt_min_arr = jnp.minimum(raw_dt_min, total_span)
  else:
    _validate_positive_scalar_arg('dt_min', dt_min)
    dt_min_arr = (
        dt_min.astype(t_dtype)
        if isinstance(dt_min, jax.Array)
        else jnp.asarray(dt_min, dtype=t_dtype)
    )

  if dt_max is None:
    dt_max_arr = jnp.maximum(
        vma.ensure_matching_vma(total_span, dt_min_arr),
        vma.ensure_matching_vma(dt_min_arr, total_span),
    )
  else:
    _validate_positive_scalar_arg('dt_max', dt_max)
    dt_max_arr = (
        dt_max.astype(t_dtype)
        if isinstance(dt_max, jax.Array)
        else jnp.asarray(dt_max, dtype=t_dtype)
    )
    if dt_min is None:
      dt_min_arr = jnp.minimum(
          vma.ensure_matching_vma(dt_min_arr, dt_max_arr),
          vma.ensure_matching_vma(dt_max_arr, dt_min_arr),
      )
    elif not isinstance(dt_min_arr, jax.core.Tracer) and not isinstance(
        dt_max_arr, jax.core.Tracer
    ):
      if float(np.asarray(dt_max_arr)) < float(np.asarray(dt_min_arr)):
        raise ValueError(
            f'dt_max ({float(np.asarray(dt_max_arr))}) must be >= dt_min'
            f' ({float(np.asarray(dt_min_arr))}).'
        )

  dt0_arr: jax.Array | None
  if dt0 is None:
    dt0_arr = None
  else:
    _validate_positive_scalar_arg('dt0', dt0)
    dt0_arr = (
        dt0.astype(t_dtype)
        if isinstance(dt0, jax.Array)
        else jnp.asarray(dt0, dtype=t_dtype)
    )

  if isinstance(brownian, VirtualBrownianTree):
    vbt = brownian
    if (
        ts_np is not None
        and not isinstance(vbt.t0, jax.core.Tracer)
        and not isinstance(vbt.t1, jax.core.Tracer)
    ):
      ts0_f = float(ts_np[0])
      ts1_f = float(ts_np[-1])
      vt0_f = float(np.asarray(vbt.t0))
      vt1_f = float(np.asarray(vbt.t1))
      if ts0_f < vt0_f or ts1_f > vt1_f:
        raise ValueError(
            f'VirtualBrownianTree domain [{vt0_f}, {vt1_f}] does not cover'
            f' integration interval [{ts0_f}, {ts1_f}].'
        )
  else:
    if brownian_tol is None:
      vbt_tol = (
          vma.ensure_matching_vma(jnp.asarray(0.5, dtype=t_dtype), dt_min_arr)
          * dt_min_arr
      )
    else:
      _validate_positive_scalar_arg('brownian_tol', brownian_tol)
      vbt_tol = (
          brownian_tol.astype(t_dtype)
          if isinstance(brownian_tol, jax.Array)
          else jnp.asarray(brownian_tol, dtype=t_dtype)
      )
    resolved_noise_dtype = (
        t_dtype
        if noise_dtype is None
        else jnp.dtype(jax.dtypes.canonicalize_dtype(noise_dtype))
    )
    vbt = VirtualBrownianTree.create(
        brownian,
        ts_arr[0],
        ts_arr[-1],
        vbt_tol,
        shape=noise_shape,
        dtype=resolved_noise_dtype,
    )

  opts = _AdaptiveOptions(
      rtol=rtol_f,
      atol=atol_f,
      max_steps=max_steps_int,
      safety=safety_f,
      factormin=factormin_f,
      factormax=factormax_f,
      pcoeff=pcoeff_f,
      icoeff=icoeff_f,
      dcoeff=dcoeff_f,
      error_order=error_order_f,
      adjoint_seminorm=bool(adjoint_seminorm),
      throw=bool(throw),
  )

  y0_init = jax.tree.map(_ensure_inexact_array, y0)
  carry_axes = vma.union_varying_axes(
      y0_init, ts_arr, vbt, dt_min_arr, dt_max_arr, args
  )
  if dt0_arr is not None:
    carry_axes = carry_axes | vma.union_varying_axes(dt0_arr)
  if carry_axes:
    y0_init = _align_tree_vma(y0_init, carry_axes)
    ts_arr = vma.ensure_varying(ts_arr, carry_axes)
    dt_min_arr = vma.ensure_varying(dt_min_arr, carry_axes)
    dt_max_arr = vma.ensure_varying(dt_max_arr, carry_axes)
    if dt0_arr is not None:
      dt0_arr = vma.ensure_varying(dt0_arr, carry_axes)

  t0 = ts_arr[0]
  touts = ts_arr[1:]
  frac_005 = vma.ensure_varying(jnp.asarray(0.05, dtype=t_dtype), carry_axes)

  def _seg_dt_init(
      ta: jax.Array,
      tb: jax.Array,
      d0: jax.Array | None,
      dmin: jax.Array,
      dmax: jax.Array,
      frac: jax.Array,
  ) -> jax.Array:
    raw = frac * (tb - ta) if d0 is None else d0
    return jnp.clip(raw, dmin, dmax)

  if frozenset(sharding.get_abstract_mesh().manual_axes) - carry_axes:
    sample_dt_init = _seg_dt_init(
        t0, touts[0], dt0_arr, dt_min_arr, dt_max_arr, frac_005
    )
    sample_out, _ = jax.eval_shape(
        lambda y, ta, tb, di, a: _sdeint_adaptive_wrapper(
            f,
            False,
            opts,
            False,
            y,
            (ta, tb),
            vbt,
            (di, dt_min_arr, dt_max_arr),
            *a,
        ),
        y0_init,
        t0,
        touts[0],
        sample_dt_init,
        args,
    )
    extra_axes = vma.union_varying_axes(sample_out) - carry_axes
    if extra_axes:
      full_carry_axes = carry_axes | extra_axes
      y0_init = _align_tree_vma(y0_init, full_carry_axes)
      t0 = vma.ensure_varying(t0, full_carry_axes)
      touts = vma.ensure_varying(touts, full_carry_axes)
      dt_min_arr = vma.ensure_varying(dt_min_arr, full_carry_axes)
      dt_max_arr = vma.ensure_varying(dt_max_arr, full_carry_axes)
      frac_005 = vma.ensure_varying(frac_005, full_carry_axes)
      if dt0_arr is not None:
        dt0_arr = vma.ensure_varying(dt0_arr, full_carry_axes)

  def _scan_segment(
      carry: tuple[_StateT, jax.Array],
      t_next: jax.Array,
  ) -> tuple[tuple[_StateT, jax.Array], tuple[_StateT, AdaptiveStats]]:
    y_curr, t_curr = carry
    dt_init = _seg_dt_init(
        t_curr, t_next, dt0_arr, dt_min_arr, dt_max_arr, frac_005
    )
    y_next, seg_stats = _sdeint_adaptive_wrapper(
        f,
        False,
        opts,
        False,
        y_curr,
        (t_curr, t_next),
        vbt,
        (dt_init, dt_min_arr, dt_max_arr),
        *args,
    )
    return (y_next, t_next), (y_next, seg_stats)

  _, (ys, seg_stats) = lax.scan(_scan_segment, (y0_init, t0), touts)
  if throw:
    _check_reached_end(
        seg_stats.reached_end,
        'sdeint_adaptive failed to reach segment end (hit max_steps or'
        ' non-finite state).',
    )
  if return_stats:
    total_stats = AdaptiveStats(
        num_steps=jnp.sum(seg_stats.num_steps, axis=0, dtype=jnp.int32),
        num_accepted=jnp.sum(seg_stats.num_accepted, axis=0, dtype=jnp.int32),
        num_rejected=jnp.sum(seg_stats.num_rejected, axis=0, dtype=jnp.int32),
        reached_end=seg_stats.reached_end,
        had_non_finite=seg_stats.had_non_finite,
    )
    return ys, total_stats
  return ys


def ravel_first_arg(
    f: DriftDiffusionFn, unravel: Callable[[jax.Array], Any]
) -> Callable[..., tuple[jax.Array, jax.Array]]:
  """Wraps ``f(y, *args) -> (drift, diff)`` to operate on 1D flattened ``y``.

  Args:
    f: Callable taking an unraveled PyTree state ``y`` as its first argument and
      returning a ``(drift, diffusion_increment)`` pair of PyTrees matching
      ``y`` (or scalar broadcasts).
    unravel: Unraveling callable produced by
      ``jax.flatten_util.ravel_pytree(y0)``.

  Returns:
    Callable mapping ``(y_flat, *args)`` to a pair of 1D ``jax.Array``s with the
    same dtype as ``y_flat``.
  """

  @functools.wraps(f)
  def _wrapped(y_flat: jax.Array, *args: Any) -> tuple[jax.Array, jax.Array]:
    y = unravel(y_flat)
    drift, diff = f(y, *args)
    drift_flat, _ = ravel_pytree(coerce_like_state(drift, y))
    diff_flat, _ = ravel_pytree(coerce_like_state(diff, y))
    return drift_flat.astype(y_flat.dtype), diff_flat.astype(y_flat.dtype)

  return _wrapped
