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

"""Fixed-step Stratonovich/Itô SDE solvers and scalable adjoints in JAX.

Provides:
  * ``sdeint``: Coupled Stratonovich SDE integrator supporting ``'euler_heun'``,
    ``'heun'``, and ``'reversible_heun'`` steppers, ``'continuous'``,
    ``'reversible'``, ``'checkpoint'``, and ``'direct'`` adjoints (propagating
    exact cotangents for ``y0``, ``ts``, array ``dw``, ``*args``, and closures
    with a single fused backward scan for continuous adjoints), and both
    materialized increment arrays and ``VirtualBrownianTree``.
  * ``ito_to_stratonovich``: Matrix-free Wong-Zakai Itô-to-Stratonovich drift
    converter supporting ``'diagonal'``, ``'elementwise_diagonal'``,
    ``'additive'``, ``'scalar'``, and ``'general'`` noise structures.
  * ``solve_sde``: Decoupled ``(drift_fn, diffusion_fn)`` solver supporting
    both Itô and Stratonovich SDEs across all five noise structures, including a
    true 1-NFE/step FSAL ``ReversibleHeun`` forward and exact O(1)-memory
    discrete adjoint (Kidger et al., 2021).

References:
  [1] Schaffter, T. (2010). Numerical Integration of SDEs: A Short Tutorial.
  [2] Li, X., Wong, T.-K. L., Chen, R. T. Q., & Duvenaud, D. (2020). Scalable
      Gradients for Stochastic Differential Equations. AISTATS 2020.
  [3] Kidger, P., Foster, J., Li, X., Oberhauser, H., & Lyons, T. (2021).
      Efficient and Accurate Gradients for Neural SDEs. NeurIPS 2021.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import math
import operator
from typing import Any, Literal, TypeAlias, TypeVar

import jax
from jax import lax
from jax import sharding
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np
from swirl_fem.communication import vma
from swirl_fem.sde.brownian_tree import sample_normal_vma
from swirl_fem.sde.brownian_tree import VirtualBrownianTree

# Arbitrary JAX PyTree representing the SDE state at a single time instant.
State: TypeAlias = Any
_StateT = TypeVar('_StateT')
DriftDiffusionFn: TypeAlias = Callable[..., tuple[Any, Any]]
DriftFn: TypeAlias = Callable[..., Any]
DiffusionFn: TypeAlias = Callable[..., Any]
SdeMethod: TypeAlias = Literal['euler_heun', 'heun', 'reversible_heun']
AdjointMode: TypeAlias = Literal[
    'continuous', 'reversible', 'checkpoint', 'direct'
]
SdeType: TypeAlias = Literal['stratonovich', 'ito']
NoiseType: TypeAlias = Literal[
    'diagonal', 'elementwise_diagonal', 'additive', 'scalar', 'general'
]

_VALID_METHODS: frozenset[str] = frozenset(
    {'euler_heun', 'heun', 'reversible_heun'}
)
_VALID_ADJOINTS: frozenset[str] = frozenset(
    {'continuous', 'reversible', 'checkpoint', 'direct'}
)
_VALID_SDE_TYPES: frozenset[str] = frozenset({'stratonovich', 'ito'})
_VALID_NOISE_TYPES: frozenset[str] = frozenset(
    {'diagonal', 'elementwise_diagonal', 'additive', 'scalar', 'general'}
)


def _is_bool_like(x: Any) -> bool:
  """Returns whether ``x`` is a Python/NumPy bool or boolean array."""
  return isinstance(x, (bool, np.bool_)) or (
      isinstance(x, (np.ndarray, jax.Array)) and x.dtype == jnp.bool_
  )


def _is_inexact(x: Any) -> bool:
  """Returns whether ``x`` has a differentiable floating or complex dtype."""
  dt = jax.dtypes.result_type(x)
  return not jax.dtypes.issubdtype(dt, jax.dtypes.prng_key) and jnp.issubdtype(
      dt, jnp.inexact
  )


def _real_dtype(dtype: DTypeLike) -> jnp.dtype:
  """Returns the real floating component dtype of an inexact ``dtype``."""
  return jnp.dtype(jnp.finfo(jnp.dtype(dtype)).dtype)


def _ensure_inexact_array(x: Any) -> jax.Array:
  """Converts ``x`` to a ``jax.Array``, promoting integer/bool to float."""
  arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
  if _is_inexact(arr):
    return arr
  float_dtype = jax.dtypes.canonicalize_dtype(
      np.promote_types(np.dtype(arr.dtype), np.float32)
  )
  return arr.astype(float_dtype)


def _zero_like_vma(x: Any) -> jax.Array:
  """Returns an array of zeros matching ``x``'s shape, dtype, and VMA."""
  arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
  return vma.ensure_matching_vma(jnp.zeros(arr.shape, dtype=arr.dtype), arr)


def _zero_cotangent(primal: Any) -> jax.Array:
  """Returns the canonical zero cotangent (inexact or ``float0``) for a leaf."""
  if _is_inexact(primal):
    return _zero_like_vma(primal)
  return jnp.zeros(np.shape(primal), dtype=jax.dtypes.float0)


def _add_vma(a: jax.Array, b: jax.Array) -> jax.Array:
  """Adds two arrays with aligned manual-axis VMA."""
  axes = vma.union_varying_axes(a, b)
  return vma.ensure_varying(a, axes) + vma.ensure_varying(b, axes)


def _sub_vma(a: jax.Array, b: jax.Array) -> jax.Array:
  """Subtracts two arrays with aligned manual-axis VMA."""
  axes = vma.union_varying_axes(a, b)
  return vma.ensure_varying(a, axes) - vma.ensure_varying(b, axes)


def _mul_vma(a: jax.Array, b: jax.Array) -> jax.Array:
  """Multiplies two arrays with aligned manual-axis VMA."""
  axes = vma.union_varying_axes(a, b)
  return vma.ensure_varying(a, axes) * vma.ensure_varying(b, axes)


def _add_cotangent(acc: Any, delta: Any) -> Any:
  """Accumulates cotangent ``delta`` onto ``acc``, skipping ``float0``/None."""
  if delta is None or not _is_inexact(acc):
    return acc
  delta_arr = jnp.asarray(delta, dtype=acc.dtype)
  return _add_vma(acc, delta_arr)


def _align_cotangent_vma(cot: Any, primal: Any) -> Any:
  """Reduces extra varying manual axes on ``cot`` not present in ``primal``."""
  if not _is_inexact(primal):
    return jnp.zeros(np.shape(primal), dtype=jax.dtypes.float0)
  p_arr = primal if isinstance(primal, jax.Array) else jnp.asarray(primal)
  c_arr = jnp.asarray(cot, dtype=p_arr.dtype)
  extra = vma.varying_axes(c_arr) - vma.varying_axes(p_arr)
  if extra:
    ordered = tuple(
        sorted(extra, key=lambda ax: (type(ax).__qualname__, repr(ax)))
    )
    c_arr = lax.psum(c_arr, axis_name=ordered)
  return vma.ensure_varying(c_arr, vma.varying_axes(p_arr))


def _align_tree_vma(tree: _StateT, axes: frozenset[Any]) -> _StateT:
  """Converts leaves to arrays and promotes non-PRNG leaves to ``axes``."""

  def _align_leaf(leaf: Any) -> jax.Array:
    arr = leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf)
    if axes and not jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key):
      return vma.ensure_varying(arr, axes)
    return arr

  return jax.tree.map(_align_leaf, tree)


def _is_scalar_broadcast(update: Any, ref: Any) -> bool:
  """Returns whether ``update`` is a scalar broadcasting onto PyTree ``ref``."""
  is_ref_leaf = isinstance(
      ref, (jax.Array, np.ndarray, int, float, complex, bool, np.generic)
  )
  if is_ref_leaf:
    return False
  if isinstance(update, (int, float, complex, bool, np.generic)):
    return True
  return isinstance(update, (jax.Array, np.ndarray)) and update.ndim == 0


def coerce_like_state(update: Any, ref: _StateT) -> _StateT:
  """Coerces ``update`` to match ``ref`` in PyTree structure, shape, & dtype."""

  def _coerce_leaf(r: Any, u: Any) -> jax.Array:
    r_dtype = jnp.dtype(jax.dtypes.result_type(r))
    r_shape = np.shape(r)
    return vma.ensure_matching_vma(
        jnp.broadcast_to(jnp.asarray(u, dtype=r_dtype), r_shape), r
    )

  if _is_scalar_broadcast(update, ref):
    return jax.tree.map(lambda r: _coerce_leaf(r, update), ref)
  return jax.tree.map(_coerce_leaf, ref, update)


def _scale_scalar(val: ArrayLike, ref: Any) -> jax.Array:
  """Casts scalar ``val`` to ``ref``'s dtype with matching VMA."""
  ref_dtype = jnp.dtype(jax.dtypes.result_type(ref))
  rdt = _real_dtype(ref_dtype)
  arr = val if isinstance(val, jax.Array) else jnp.asarray(val, dtype=rdt)
  scaled = arr.astype(rdt).astype(ref_dtype)
  return vma.ensure_matching_vma(scaled, ref)


def _real_tree_inner(
    a: Any, b: Any, out_dtype: jnp.dtype, ref_vma: Any
) -> jax.Array:
  """Computes JAX-VJP bilinear ``sum_leaf Re(a_leaf * b_leaf)``."""
  acc = vma.ensure_matching_vma(jnp.zeros((), dtype=out_dtype), ref_vma)
  for a_leaf, b_leaf in zip(
      jax.tree.leaves(a), jax.tree.leaves(b), strict=True
  ):
    axes = vma.union_varying_axes(a_leaf, b_leaf)
    prod = vma.ensure_varying(a_leaf, axes) * vma.ensure_varying(b_leaf, axes)
    term = jnp.sum(jnp.real(prod)).astype(out_dtype)
    acc = _add_vma(acc, term)
  return acc


def brownian_path(
    rng: jax.Array,
    n: int,
    dtype: DTypeLike = jnp.float32,
    *,
    dt_total: float = 1.0,
) -> jax.Array:
  r"""Samples ``n`` i.i.d. Brownian increments :math:`\Delta W_k` on ``[0, T]``.

  Draws Gaussian increments of variance ``dt_total / n`` directly in ``dtype``
  with full ``jax.auto_pcast(False)`` VMA safety across all floating dtypes.

  Args:
    rng: JAX PRNG key (from ``jax.random.key``).
    n: Positive integer number of uniform sub-intervals.
    dtype: Floating-point output dtype. Defaults to ``jnp.float32``.
    dt_total: Finite positive total interval length ``T > 0``. Defaults to
      ``1.0``.

  Returns:
    1D ``jax.Array`` of shape ``(n,)`` and given ``dtype``.

  Raises:
    ValueError: If ``n`` is boolean or ``< 1``, or ``dt_total`` is boolean,
      non-finite, or ``<= 0``.
  """
  if _is_bool_like(n):
    raise ValueError(f'n must be an integer, not bool; got {n!r}.')
  n_int = operator.index(n)
  if n_int < 1:
    raise ValueError(f'n must be at least 1; got {n!r}.')
  if (
      _is_bool_like(dt_total)
      or not math.isfinite(float(dt_total))
      or float(dt_total) <= 0.0
  ):
    raise ValueError(f'dt_total must be finite and positive; got {dt_total!r}.')
  resolved_dtype = jnp.dtype(jax.dtypes.canonicalize_dtype(dtype))
  axes = vma.union_varying_axes(rng)
  z = sample_normal_vma(rng, (n_int,), resolved_dtype, axes)
  std = vma.ensure_varying(
      jnp.sqrt(jnp.asarray(float(dt_total) / n_int, dtype=resolved_dtype)),
      axes,
  )
  return _mul_vma(std, z)


def brownian_increment(
    rng: jax.Array,
    step_idx: ArrayLike,
    dt_step: ArrayLike,
    shape: tuple[int, ...] = (),
    dtype: DTypeLike = jnp.float32,
) -> jax.Array:
  r"""Statelessly draws Brownian increment :math:`\Delta W_k` at ``step_idx``.

  Uses counter-based ``jax.random.fold_in(rng, step_idx)`` so identical
  increments can be regenerated in O(1) memory and O(1) compute during forward
  and reverse-mode adjoint scans without storing a full noise trajectory.

  Args:
    rng: Base JAX PRNG key (typed ``jax.random.key`` or legacy ``PRNGKey``).
    step_idx: Non-negative integer step index.
    dt_step: Non-negative finite scalar step size :math:`\Delta t`.
    shape: Trailing noise tensor shape. Defaults to ``()``.
    dtype: Floating-point output dtype. Defaults to ``jnp.float32``.

  Returns:
    ``jax.Array`` of shape ``shape`` and dtype ``dtype`` drawn from
    :math:`\mathcal{N}(0, \Delta t \, I)`.
  """
  if _is_bool_like(step_idx):
    raise ValueError(
        f'step_idx must be a non-negative integer; got {step_idx!r}.'
    )
  if not isinstance(step_idx, jax.core.Tracer):
    idx_np = np.asarray(step_idx)
    if (
        idx_np.dtype == np.bool_
        or not np.issubdtype(idx_np.dtype, np.integer)
        or (idx_np.size > 0 and int(idx_np.min()) < 0)
    ):
      raise ValueError(
          f'step_idx must be a non-negative integer; got {step_idx!r}.'
      )
  if _is_bool_like(dt_step):
    raise ValueError(f'dt_step must be a non-negative scalar; got {dt_step!r}.')
  if not isinstance(dt_step, jax.core.Tracer):
    dt_np = np.asarray(dt_step)
    if (
        dt_np.dtype == np.bool_
        or (dt_np.size > 0 and not np.all(np.isfinite(dt_np)))
        or (dt_np.size > 0 and float(np.min(dt_np)) < 0.0)
    ):
      raise ValueError(
          f'dt_step must be finite and non-negative; got {dt_step!r}.'
      )

  resolved_dtype = jnp.dtype(jax.dtypes.canonicalize_dtype(dtype))
  idx_raw = jnp.asarray(step_idx, dtype=jnp.uint32)
  key_axes = vma.union_varying_axes(rng, idx_raw)
  rng_v = vma.ensure_varying(rng, key_axes)
  idx_u32 = vma.ensure_varying(idx_raw, key_axes)
  step_key = jax.random.fold_in(rng_v, idx_u32)
  raw_normal = sample_normal_vma(step_key, shape, resolved_dtype, key_axes)
  dt_arr = jnp.asarray(dt_step, dtype=resolved_dtype)
  zero_dt = vma.ensure_matching_vma(jnp.zeros((), dtype=resolved_dtype), dt_arr)
  std = jnp.sqrt(jnp.maximum(dt_arr, zero_dt))
  return _mul_vma(std, raw_normal)


def _resolve_method_and_adjoint(
    method: str, adjoint: str | None, *, default_continuous: bool
) -> tuple[SdeMethod, AdjointMode]:
  """Validates ``(method, adjoint)`` and resolves the default adjoint mode."""
  if method == 'euler_heun':
    resolved_method: SdeMethod = 'euler_heun'
  elif method == 'heun':
    resolved_method = 'heun'
  elif method == 'reversible_heun':
    resolved_method = 'reversible_heun'
  else:
    raise ValueError(
        f'Unknown method {method!r}; expected one of {sorted(_VALID_METHODS)}.'
    )
  if adjoint is None:
    if resolved_method == 'reversible_heun':
      resolved_adj: AdjointMode = 'reversible'
    elif default_continuous:
      resolved_adj = 'continuous'
    else:
      resolved_adj = 'checkpoint'
  elif adjoint == 'continuous':
    resolved_adj = 'continuous'
  elif adjoint == 'reversible':
    resolved_adj = 'reversible'
  elif adjoint == 'checkpoint':
    resolved_adj = 'checkpoint'
  elif adjoint == 'direct':
    resolved_adj = 'direct'
  else:
    raise ValueError(
        f'Unknown adjoint {adjoint!r}; expected one of'
        f' {sorted(_VALID_ADJOINTS)}.'
    )
  if resolved_adj == 'reversible' and resolved_method != 'reversible_heun':
    raise ValueError(
        "adjoint='reversible' requires method='reversible_heun'; got"
        f' method={resolved_method!r}.'
    )
  if resolved_adj == 'continuous' and resolved_method == 'reversible_heun':
    raise ValueError(
        "method='reversible_heun' supports adjoint in {'reversible',"
        " 'checkpoint', 'direct'}, not 'continuous'."
    )
  return resolved_method, resolved_adj


def _resolve_vbt_steps_per_segment(
    ts: ArrayLike,
    num_segments: int,
    dt: float | None,
    num_steps: int | None,
) -> int:
  """Resolves static positive ``steps_per_segment`` for a virtual path."""
  if dt is not None and num_steps is not None:
    raise ValueError('Specify at most one of dt or num_steps, not both.')
  if num_steps is not None:
    if _is_bool_like(num_steps):
      raise ValueError(
          f'num_steps must be an integer, not bool; got {num_steps!r}.'
      )
    steps_int = operator.index(num_steps)
    if steps_int < num_segments or steps_int % num_segments != 0:
      raise ValueError(
          f'num_steps ({steps_int}) must be a positive multiple of'
          f' len(ts) - 1 = {num_segments}.'
      )
    return steps_int // num_segments
  if dt is None:
    raise ValueError(
        'Either dt or num_steps must be provided when integrating with a'
        ' VirtualBrownianTree.'
    )
  if _is_bool_like(dt) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
    raise ValueError(f'dt must be finite and positive; got {dt!r}.')
  if isinstance(ts, jax.core.Tracer):
    raise ValueError(
        'Pass an explicit static num_steps when ts is traced with a'
        ' VirtualBrownianTree.'
    )
  ts_np = np.asarray(ts, dtype=np.float64)
  max_seg = float(np.max(np.abs(np.diff(ts_np))))
  if max_seg == 0.0:
    return 1
  return max(1, int(math.ceil(max_seg / float(dt) - 1e-12)))


def _validate_vbt_domain(ts_arr: jax.Array, vbt: VirtualBrownianTree) -> None:
  """Validates that concrete finite ``ts`` lie in ``[vbt.t0, vbt.t1]``."""
  # When `ts_arr`, `vbt.t0`, or `vbt.t1` is a JAX tracer (e.g. inside `jit`),
  # domain validation is skipped and out-of-domain queries clamp to endpoints.
  if (
      not isinstance(ts_arr, jax.core.Tracer)
      and not isinstance(vbt.t0, jax.core.Tracer)
      and not isinstance(vbt.t1, jax.core.Tracer)
  ):
    ts_np = np.asarray(ts_arr, dtype=np.float64)
    if not np.all(np.isfinite(ts_np)):
      raise ValueError('ts must contain finite time values; got non-finite ts.')
    ts_lo = float(np.min(ts_np))
    ts_hi = float(np.max(ts_np))
    vt0 = float(np.asarray(vbt.t0))
    vt1 = float(np.asarray(vbt.t1))
    if not (np.isfinite(vt0) and np.isfinite(vt1)):
      raise ValueError(
          f'VirtualBrownianTree domain [{vt0}, {vt1}] must be finite.'
      )
    if ts_lo < vt0 or ts_hi > vt1:
      raise ValueError(
          f'VirtualBrownianTree domain [{vt0}, {vt1}] does not cover'
          f' integration range [{ts_lo}, {ts_hi}].'
      )


def _checkpoint_scan(
    step_fn: Callable[[_StateT, Any], tuple[_StateT, Any]],
    init: _StateT,
    xs: Any,
    *,
    length: int,
    reverse: bool = False,
) -> tuple[_StateT, Any]:
  """Runs ``lax.scan`` with hierarchical sqrt ``jax.checkpoint``."""
  remat_step = jax.checkpoint(step_fn)
  if length <= 4:
    return lax.scan(remat_step, init, xs, length=length, reverse=reverse)
  block = max(2, int(math.isqrt(length)))
  n_full = length // block
  rem = length % block

  def _slice_xs(start: int, count: int) -> Any:
    def _slice_leaf(a: jax.Array) -> jax.Array:
      idx = vma.ensure_matching_vma(
          jnp.arange(start, start + count, dtype=jnp.int32), a
      )
      return a.at[idx].get(mode='promise_in_bounds')

    return jax.tree.map(_slice_leaf, xs)

  def _reshape_xs(sub: Any) -> Any:
    return jax.tree.map(lambda a: a.reshape((n_full, block, *a.shape[1:])), sub)

  @jax.checkpoint
  def _block_step(carry: _StateT, block_xs: Any) -> tuple[_StateT, Any]:
    return lax.scan(remat_step, carry, block_xs, length=block, reverse=reverse)

  def _concat_outs(a: Any, b: Any) -> Any:
    return jax.tree.map(lambda x, y: lax.concatenate((x, y), dimension=0), a, b)

  def _unblock_outs(out_tree: Any) -> Any:
    return jax.tree.map(
        lambda a: a.reshape((n_full * block, *a.shape[2:])), out_tree
    )

  if rem == 0:
    carry, outs = lax.scan(
        _block_step, init, _reshape_xs(xs), length=n_full, reverse=reverse
    )
    return carry, _unblock_outs(outs)

  main_xs = _reshape_xs(_slice_xs(0, n_full * block))
  tail_xs = _slice_xs(n_full * block, rem)
  if not reverse:
    carry, outs_main = lax.scan(_block_step, init, main_xs, length=n_full)
    carry, outs_tail = lax.scan(remat_step, carry, tail_xs, length=rem)
    return carry, _concat_outs(_unblock_outs(outs_main), outs_tail)
  carry, outs_tail = lax.scan(
      remat_step, init, tail_xs, length=rem, reverse=True
  )
  carry, outs_main = lax.scan(
      _block_step, carry, main_xs, length=n_full, reverse=True
  )
  return carry, _concat_outs(_unblock_outs(outs_main), outs_tail)


def _one_step_explicit(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    x: _StateT,
    t_left: jax.Array,
    t_right: jax.Array,
    dt: jax.Array,
    dw_step: jax.Array,
    args: tuple[Any, ...],
) -> _StateT:
  """Executes one ``'euler_heun'`` or ``'heun'`` step on PyTree ``x``."""
  raw_drift, raw_diff = f(x, t_left, dw_step, *args)
  drift = coerce_like_state(raw_drift, x)
  diff = coerce_like_state(raw_diff, x)
  if method == 'euler_heun':
    x_pred = jax.tree.map(_add_vma, x, diff)
    _, raw_diff_corr = f(x_pred, t_right, dw_step, *args)
    diff_corr = coerce_like_state(raw_diff_corr, x)

    def _eh_leaf(
        xi: jax.Array, fi: jax.Array, gi: jax.Array, ghi: jax.Array
    ) -> jax.Array:
      dt_i = _scale_scalar(dt, xi)
      half_i = _scale_scalar(0.5, xi)
      return xi + fi * dt_i + half_i * (gi + ghi)

    return jax.tree.map(_eh_leaf, x, drift, diff, diff_corr)

  def _pred_leaf(xi: jax.Array, fi: jax.Array, gi: jax.Array) -> jax.Array:
    return xi + fi * _scale_scalar(dt, xi) + gi

  x_pred = jax.tree.map(_pred_leaf, x, drift, diff)
  raw_drift_corr, raw_diff_corr = f(x_pred, t_right, dw_step, *args)
  drift_corr = coerce_like_state(raw_drift_corr, x)
  diff_corr = coerce_like_state(raw_diff_corr, x)

  def _heun_leaf(
      xi: jax.Array,
      fi: jax.Array,
      fhi: jax.Array,
      gi: jax.Array,
      ghi: jax.Array,
  ) -> jax.Array:
    dt_i = _scale_scalar(dt, xi)
    half_i = _scale_scalar(0.5, xi)
    return xi + half_i * ((fi + fhi) * dt_i + (gi + ghi))

  return jax.tree.map(_heun_leaf, x, drift, drift_corr, diff, diff_corr)


def _run_reversible_segment_scan(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    use_checkpoint: bool,
    state0: tuple[_StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    args: tuple[Any, ...],
) -> tuple[_StateT, _StateT]:
  """Advances Reversible Heun state ``(yh, z)`` across ``(ts[0], ts[1])``."""
  t0, t1 = ts
  t_dtype = t0.dtype
  t0_v = t0
  t1_v = vma.ensure_matching_vma(t1.astype(t_dtype), t0_v)
  n_arr = vma.ensure_matching_vma(jnp.asarray(n_steps, dtype=t_dtype), t0_v)
  dt = (t1_v - t0_v) * vma.reciprocal_vma(n_arr)
  one_t = vma.ensure_matching_vma(jnp.ones((), dtype=t_dtype), t0_v)
  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _rev_heun_step(
      carry: tuple[_StateT, _StateT], step_in: Any
  ) -> tuple[tuple[_StateT, _StateT], None]:
    yh_k, z_k = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_matching_vma(idx.astype(t_dtype), t0_v)
    t_left = t0_v + idx_f * dt
    t_right = t0_v + (idx_f + one_t) * dt
    dw_k = noise.increment(t_left, t_right) if use_vbt else step_in[1]
    raw_f0, raw_d0 = f(yh_k, t_left, dw_k, *args)
    f0 = coerce_like_state(raw_f0, z_k)
    d0 = coerce_like_state(raw_d0, z_k)

    def _leap(
        yhi: jax.Array, zi: jax.Array, fi: jax.Array, di: jax.Array
    ) -> jax.Array:
      two_i = _scale_scalar(2.0, zi)
      return two_i * zi - yhi + fi * _scale_scalar(dt, zi) + di

    yh_next = jax.tree.map(_leap, yh_k, z_k, f0, d0)
    raw_f1, raw_d1 = f(yh_next, t_right, dw_k, *args)
    f1 = coerce_like_state(raw_f1, z_k)
    d1 = coerce_like_state(raw_d1, z_k)

    def _corr(
        zi: jax.Array,
        f0i: jax.Array,
        f1i: jax.Array,
        d0i: jax.Array,
        d1i: jax.Array,
    ) -> jax.Array:
      dt_i = _scale_scalar(dt, zi)
      half_i = _scale_scalar(0.5, zi)
      return zi + half_i * ((f0i + f1i) * dt_i + (d0i + d1i))

    z_next = jax.tree.map(_corr, z_k, f0, f1, d0, d1)
    return (yh_next, z_next), None

  if use_checkpoint:
    end_state, _ = _checkpoint_scan(
        _rev_heun_step, state0, scan_xs, length=n_steps
    )
  else:
    end_state, _ = lax.scan(_rev_heun_step, state0, scan_xs, length=n_steps)
  return end_state


def _run_segment_scan(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    use_vbt: bool,
    n_steps: int,
    use_checkpoint: bool,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    args: tuple[Any, ...],
) -> _StateT:
  """Advances ``y0`` across ``(ts[0], ts[1])`` with drift-free step times."""
  t0, t1 = ts
  t_dtype = t0.dtype
  t0_v = t0
  t1_v = vma.ensure_matching_vma(t1.astype(t_dtype), t0_v)
  n_arr = vma.ensure_matching_vma(jnp.asarray(n_steps, dtype=t_dtype), t0_v)
  dt = (t1_v - t0_v) * vma.reciprocal_vma(n_arr)
  one_t = vma.ensure_matching_vma(jnp.ones((), dtype=t_dtype), t0_v)
  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _explicit_step(x: _StateT, step_in: Any) -> tuple[_StateT, None]:
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_matching_vma(idx.astype(t_dtype), t0_v)
    t_left = t0_v + idx_f * dt
    t_right = t0_v + (idx_f + one_t) * dt
    dw_k = noise.increment(t_left, t_right) if use_vbt else step_in[1]
    x_next = _one_step_explicit(
        f, method, x, t_left, t_right, dt, dw_k, args
    )
    return x_next, None

  if use_checkpoint:
    end_carry, _ = _checkpoint_scan(_explicit_step, y0, scan_xs, length=n_steps)
  else:
    end_carry, _ = lax.scan(_explicit_step, y0, scan_xs, length=n_steps)
  return end_carry


def _closure_convert_vma(
    f: Callable[..., Any],
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    sample_dw: jax.Array,
    args: tuple[Any, ...],
) -> tuple[
    Callable[..., Any],
    _StateT,
    tuple[jax.Array, jax.Array],
    Any,
    tuple[Any, ...],
]:
  """Closure-converts ``f`` and aligns operand VMA across varying axes only."""
  base_axes = vma.union_varying_axes(y0, ts, noise, sample_dw, args)

  def _align_inputs(
      axes: frozenset[Any],
  ) -> tuple[
      _StateT, tuple[jax.Array, jax.Array], Any, jax.Array, tuple[Any, ...]
  ]:
    return (
        _align_tree_vma(y0, axes),
        (_align_tree_vma(ts[0], axes), _align_tree_vma(ts[1], axes)),
        _align_tree_vma(noise, axes),
        _align_tree_vma(sample_dw, axes),
        _align_tree_vma(args, axes),
    )

  y0_v, ts_v, noise_v, sdw_v, args_v = _align_inputs(base_axes)
  extra_manual = frozenset(sharding.get_abstract_mesh().manual_axes) - base_axes
  try:
    converted_f, consts = jax.closure_convert(f, y0_v, ts_v[0], sdw_v, *args_v)
    probe_axes = base_axes
  except ValueError as exc:
    if not extra_manual:
      raise
    ordered_extra = tuple(
        sorted(extra_manual, key=lambda ax: (type(ax).__qualname__, repr(ax)))
    )
    candidates = [
        *(base_axes | {ax} for ax in ordered_extra),
        base_axes | extra_manual,
    ]
    converted_f = None
    consts = []
    probe_axes = base_axes
    for cand_axes in candidates:
      cy, cts, cnoise, csdw, cargs = _align_inputs(cand_axes)
      try:
        converted_f, consts = jax.closure_convert(f, cy, cts[0], csdw, *cargs)
        y0_v, ts_v, noise_v, sdw_v, args_v = cy, cts, cnoise, csdw, cargs
        probe_axes = cand_axes
        break
      except ValueError:
        continue
    if converted_f is None:
      raise exc

  if not consts:
    return converted_f, y0_v, ts_v, noise_v, args_v

  full_axes = probe_axes | vma.union_varying_axes(consts)
  if full_axes != probe_axes:
    y0_v, ts_v, noise_v, sdw_v, args_v = _align_inputs(full_axes)
  consts_v = _align_tree_vma(tuple(consts), full_axes)
  converted_f, empty_consts = jax.closure_convert(
      converted_f, y0_v, ts_v[0], sdw_v, *args_v, *consts_v
  )
  assert not empty_consts
  return converted_f, y0_v, ts_v, noise_v, (*args_v, *consts_v)


def _partition_diff_args(
    args: tuple[Any, ...],
) -> tuple[
    tuple[jax.Array, ...],
    tuple[Any, ...],
    Callable[[tuple[Any, ...], tuple[Any, ...]], tuple[Any, ...]],
]:
  """Splits ``args`` into inexact ``jax.Array`` leaves and non-inexact ones."""
  args_flat, args_treedef = jax.tree.flatten(args)
  is_diff = tuple(_is_inexact(leaf) for leaf in args_flat)
  diff_args = tuple(
      leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf)
      for leaf, keep in zip(args_flat, is_diff, strict=True)
      if keep
  )
  nondiff_args = tuple(
      leaf for leaf, keep in zip(args_flat, is_diff, strict=True) if not keep
  )

  def _merge(
      diff_vals: tuple[Any, ...], nondiff_vals: tuple[Any, ...]
  ) -> tuple[Any, ...]:
    diff_iter = iter(diff_vals)
    nondiff_iter = iter(nondiff_vals)
    merged = [
        next(diff_iter) if keep else next(nondiff_iter) for keep in is_diff
    ]
    return jax.tree.unflatten(args_treedef, merged)

  return diff_args, nondiff_args, _merge


def _sdeint_continuous_wrapper(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    use_vbt: bool,
    n_steps: int,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> _StateT:
  """Closure-converts ``f`` and runs ``_sdeint_continuous``."""
  if use_vbt:
    sample_dw = vma.ensure_varying(
        jnp.zeros(noise.shape, dtype=noise.dtype),
        vma.union_varying_axes(noise),
    )
  else:
    sample_dw = noise[0]
  converted_f, y0_v, ts_v, noise_v, all_args = _closure_convert_vma(
      f, y0, ts, noise, sample_dw, args
  )
  return _sdeint_continuous(
      converted_f,
      method,
      use_vbt,
      n_steps,
      y0_v,
      ts_v,
      noise_v,
      *all_args,
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3))
def _sdeint_continuous(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    use_vbt: bool,
    n_steps: int,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> _StateT:
  """Primal Stratonovich segment solve paired with single-scan adjoint."""
  return _run_segment_scan(
      f, method, use_vbt, n_steps, False, y0, ts, noise, args
  )


def _sdeint_continuous_fwd(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    use_vbt: bool,
    n_steps: int,
    y0: _StateT,
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[
    _StateT,
    tuple[_StateT, _StateT, tuple[jax.Array, jax.Array], Any, tuple[Any, ...]],
]:
  """Forward pass saving only terminal state ``y1`` (``O(1)`` in steps)."""
  y1 = _sdeint_continuous(f, method, use_vbt, n_steps, y0, ts, noise, *args)
  y0_meta = jax.tree.map(_zero_like_vma, y0)
  return y1, (y1, y0_meta, ts, noise, args)


def _sdeint_continuous_rev(
    f: DriftDiffusionFn,
    method: Literal['euler_heun', 'heun'],
    use_vbt: bool,
    n_steps: int,
    res: tuple[
        _StateT, _StateT, tuple[jax.Array, jax.Array], Any, tuple[Any, ...]
    ],
    y1_bar: _StateT,
) -> tuple[Any, ...]:
  """Single-scan fused time-reversed Stratonovich adjoint (Li et al. [2]).

  Integrates the backward Stratonovich adjoint SDE in a single reverse
  ``lax.scan`` without dividing by ``dt`` (handling ``t1 > t0``, ``t1 == t0``,
  and ``t1 < t0`` uniformly), accumulating exact ``y0``, ``ts``, array ``dw``,
  and ``*args`` cotangents simultaneously. For ``method='euler_heun'``, the
  predictor stage evaluates a diffusion-only VJP, eliminating wasted drift VJPs.

  Args:
    f: Closure-converted drift-diffusion callable.
    method: Forward stepper name (``'euler_heun'`` or ``'heun'``).
    use_vbt: Whether ``noise`` is a ``VirtualBrownianTree``.
    n_steps: Static number of substeps in this segment.
    res: Saved residuals ``(y1, y0_meta, ts, noise, args)`` from forward pass.
    y1_bar: Incoming terminal state cotangent PyTree.

  Returns:
    Tuple of cotangents ``(y0_bar, ts_bar, noise_bar, *args_bar)``.
  """
  y1, y0_meta, ts, noise, args = res
  t0, t1 = ts
  t_dtype = t0.dtype
  diff_args, nondiff_args, merge_args = _partition_diff_args(args)
  y1_bar_init = coerce_like_state(y1_bar, y1)

  rev_axes = vma.union_varying_axes(y1, y1_bar_init, t0, t1, noise, diff_args)
  y1_v = _align_tree_vma(y1, rev_axes)
  y1_bar_v = _align_tree_vma(y1_bar_init, rev_axes)
  diff_args_v = _align_tree_vma(diff_args, rev_axes)
  t0_v = vma.ensure_varying(t0, rev_axes)
  t1_v = vma.ensure_varying(t1.astype(t_dtype), rev_axes)
  n_arr = vma.ensure_varying(jnp.asarray(n_steps, dtype=t_dtype), rev_axes)
  inv_n = vma.reciprocal_vma(n_arr)
  dt_v = (t1_v - t0_v) * inv_n
  one_t_v = vma.ensure_varying(jnp.ones((), dtype=t_dtype), rev_axes)
  half_t_v = vma.ensure_varying(jnp.asarray(0.5, dtype=t_dtype), rev_axes)

  def _both_fn(
      state: _StateT,
      pos_t: jax.Array,
      dw_step: jax.Array,
      d_vals: tuple[jax.Array, ...],
  ) -> tuple[_StateT, _StateT]:
    full_args = merge_args(d_vals, nondiff_args)
    dr, df = f(state, pos_t, dw_step, *full_args)
    return coerce_like_state(dr, state), coerce_like_state(df, state)

  def _diff_only_fn(
      state: _StateT,
      pos_t: jax.Array,
      dw_step: jax.Array,
      d_vals: tuple[jax.Array, ...],
  ) -> _StateT:
    full_args = merge_args(d_vals, nondiff_args)
    _, df = f(state, pos_t, dw_step, *full_args)
    return coerce_like_state(df, state)

  def _eval_both(
      st: _StateT, ab: _StateT, pos_t: jax.Array, dw_k: jax.Array
  ) -> tuple[
      _StateT,
      _StateT,
      _StateT,
      jax.Array,
      jax.Array,
      tuple[Any, ...],
      _StateT,
      jax.Array,
      jax.Array,
      tuple[Any, ...],
  ]:
    (mu, g), both_vjp = jax.vjp(_both_fn, st, pos_t, dw_k, diff_args_v)
    ab_f = jax.tree.map(vma.ensure_matching_vma, ab, mu)
    ab_g = jax.tree.map(vma.ensure_matching_vma, ab, g)
    z_f = jax.tree.map(_zero_like_vma, mu)
    z_g = jax.tree.map(_zero_like_vma, g)
    fy, ft, fdw, fargs = both_vjp((ab_f, z_g))
    gy, gt, gdw, gargs = both_vjp((z_f, ab_g))
    return mu, g, fy, ft, fdw, fargs, gy, gt, gdw, gargs

  def _eval_diff_only(
      st: _StateT, ab: _StateT, pos_t: jax.Array, dw_k: jax.Array
  ) -> tuple[_StateT, _StateT, jax.Array, jax.Array, tuple[Any, ...]]:
    g, diff_vjp = jax.vjp(_diff_only_fn, st, pos_t, dw_k, diff_args_v)
    ab_g = jax.tree.map(vma.ensure_matching_vma, ab, g)
    gy, gt, gdw, gargs = diff_vjp(ab_g)
    return g, gy, gt, gdw, gargs

  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _rev_step(
      carry: tuple[
          _StateT, _StateT, tuple[jax.Array, ...], jax.Array, jax.Array
      ],
      step_in: Any,
  ) -> tuple[
      tuple[_StateT, _StateT, tuple[jax.Array, ...], jax.Array, jax.Array],
      jax.Array | None,
  ]:
    y_c, a_c, d_bar, t0_expl, dt_acc = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_varying(idx.astype(t_dtype), rev_axes)
    t_left = t0_v + idx_f * dt_v
    t_right = t0_v + (idx_f + one_t_v) * dt_v
    dw_k = _align_tree_vma(
        noise.increment(t_left, t_right) if use_vbt else step_in[1], rev_axes
    )

    mu_r, g_r, fy_r, ft_r, fdw_r, fargs_r, gy_r, gt_r, gdw_r, gargs_r = (
        _eval_both(y_c, a_c, t_right, dw_k)
    )
    ft_r_t = vma.ensure_varying(ft_r.astype(t_dtype), rev_axes)
    gt_r_t = vma.ensure_varying(gt_r.astype(t_dtype), rev_axes)

    if method == 'euler_heun':
      y_p = jax.tree.map(_sub_vma, y_c, g_r)
      a_p = jax.tree.map(_add_vma, a_c, gy_r)
      g_l, gy_l, gt_l, gdw_l, gargs_l = _eval_diff_only(y_p, a_p, t_left, dw_k)
      gt_l_t = vma.ensure_varying(gt_l.astype(t_dtype), rev_axes)

      y_n = jax.tree.map(
          lambda yi, mi, gr, gl: yi
          - mi * _scale_scalar(dt_v, yi)
          - _scale_scalar(0.5, yi) * (gr + gl),
          y_c,
          mu_r,
          g_r,
          g_l,
      )
      a_n = jax.tree.map(
          lambda ai, fyi, gyr, gyl: ai
          + fyi * _scale_scalar(dt_v, ai)
          + _scale_scalar(0.5, ai) * (gyr + gyl),
          a_c,
          fy_r,
          gy_r,
          gy_l,
      )
      d_bar_n = tuple(
          _add_cotangent(
              acc,
              _add_vma(
                  _mul_vma(
                      jnp.asarray(fr, dtype=acc.dtype),
                      _scale_scalar(dt_v, acc),
                  ),
                  _mul_vma(
                      _scale_scalar(0.5, acc),
                      _add_vma(
                          jnp.asarray(gr, dtype=acc.dtype),
                          jnp.asarray(gl, dtype=acc.dtype),
                      ),
                  ),
              ),
          )
          for acc, fr, gr, gl in zip(
              d_bar, fargs_r, gargs_r, gargs_l, strict=True
          )
      )
      gt_r_eff = _add_vma(_mul_vma(ft_r_t, dt_v), _mul_vma(half_t_v, gt_r_t))
      gt_l_eff = _mul_vma(half_t_v, gt_l_t)
      dt_direct = _real_tree_inner(a_c, mu_r, t_dtype, t0_v)
      if use_vbt:
        dw_out: jax.Array | None = None
      else:
        dw_out = vma.ensure_matching_vma(
            _add_vma(
                _mul_vma(
                    jnp.asarray(fdw_r, dtype=dw_k.dtype),
                    _scale_scalar(dt_v, dw_k),
                ),
                _mul_vma(
                    _scale_scalar(0.5, dw_k),
                    _add_vma(
                        jnp.asarray(gdw_r, dtype=dw_k.dtype),
                        jnp.asarray(gdw_l, dtype=dw_k.dtype),
                    ),
                ),
            ),
            dw_k,
        )
    else:
      y_p = jax.tree.map(
          lambda yi, mi, gi: yi - mi * _scale_scalar(dt_v, yi) - gi,
          y_c,
          mu_r,
          g_r,
      )
      a_p = jax.tree.map(
          lambda ai, fyi, gyi: ai + fyi * _scale_scalar(dt_v, ai) + gyi,
          a_c,
          fy_r,
          gy_r,
      )
      mu_l, g_l, fy_l, ft_l, fdw_l, fargs_l, gy_l, gt_l, gdw_l, gargs_l = (
          _eval_both(y_p, a_p, t_left, dw_k)
      )
      ft_l_t = vma.ensure_varying(ft_l.astype(t_dtype), rev_axes)
      gt_l_t = vma.ensure_varying(gt_l.astype(t_dtype), rev_axes)

      y_n = jax.tree.map(
          lambda yi, mr, ml, gr, gl: yi
          - _scale_scalar(0.5, yi)
          * ((mr + ml) * _scale_scalar(dt_v, yi) + gr + gl),
          y_c,
          mu_r,
          mu_l,
          g_r,
          g_l,
      )
      a_n = jax.tree.map(
          lambda ai, fyr, fyl, gyr, gyl: ai
          + _scale_scalar(0.5, ai)
          * ((fyr + fyl) * _scale_scalar(dt_v, ai) + gyr + gyl),
          a_c,
          fy_r,
          fy_l,
          gy_r,
          gy_l,
      )
      d_bar_n = tuple(
          _add_cotangent(
              acc,
              _mul_vma(
                  _scale_scalar(0.5, acc),
                  _add_vma(
                      _mul_vma(
                          _add_vma(
                              jnp.asarray(fr, dtype=acc.dtype),
                              jnp.asarray(fl, dtype=acc.dtype),
                          ),
                          _scale_scalar(dt_v, acc),
                      ),
                      _add_vma(
                          jnp.asarray(gr, dtype=acc.dtype),
                          jnp.asarray(gl, dtype=acc.dtype),
                      ),
                  ),
              ),
          )
          for acc, fr, fl, gr, gl in zip(
              d_bar, fargs_r, fargs_l, gargs_r, gargs_l, strict=True
          )
      )
      gt_r_eff = _mul_vma(half_t_v, _add_vma(_mul_vma(ft_r_t, dt_v), gt_r_t))
      gt_l_eff = _mul_vma(half_t_v, _add_vma(_mul_vma(ft_l_t, dt_v), gt_l_t))
      dt_direct = _mul_vma(
          half_t_v,
          _add_vma(
              _real_tree_inner(a_c, mu_r, t_dtype, t0_v),
              _real_tree_inner(a_p, mu_l, t_dtype, t0_v),
          ),
      )
      if use_vbt:
        dw_out = None
      else:
        dw_out = vma.ensure_matching_vma(
            _mul_vma(
                _scale_scalar(0.5, dw_k),
                _add_vma(
                    _mul_vma(
                        _add_vma(
                            jnp.asarray(fdw_r, dtype=dw_k.dtype),
                            jnp.asarray(fdw_l, dtype=dw_k.dtype),
                        ),
                        _scale_scalar(dt_v, dw_k),
                    ),
                    _add_vma(
                        jnp.asarray(gdw_r, dtype=dw_k.dtype),
                        jnp.asarray(gdw_l, dtype=dw_k.dtype),
                    ),
                ),
            ),
            dw_k,
        )

    t0_expl_n = _add_vma(t0_expl, _add_vma(gt_l_eff, gt_r_eff))
    dt_acc_n = _add_vma(
        dt_acc,
        _add_vma(
            dt_direct,
            _add_vma(
                _mul_vma(idx_f, gt_l_eff),
                _mul_vma(idx_f + one_t_v, gt_r_eff),
            ),
        ),
    )
    return (y_n, a_n, d_bar_n, t0_expl_n, dt_acc_n), dw_out

  t_zero = _zero_like_vma(t0_v)
  init_diff_bar = tuple(_zero_like_vma(a) for a in diff_args_v)
  init_carry = (y1_v, y1_bar_v, init_diff_bar, t_zero, t_zero)
  (_, y0_bar_raw, diff_args_bar, t0_expl_end, dt_acc_end), dw_bars = lax.scan(
      _rev_step, init_carry, scan_xs, length=n_steps, reverse=True
  )

  t1_bar_raw = _mul_vma(dt_acc_end, inv_n)
  t0_bar_raw = _sub_vma(t0_expl_end, t1_bar_raw)

  if use_vbt:
    noise_bar: Any = jax.tree.map(_zero_cotangent, noise)
  else:
    noise_bar = _align_cotangent_vma(dw_bars, noise)

  y0_bar = jax.tree.map(_align_cotangent_vma, y0_bar_raw, y0_meta)
  ts_bar = (
      _align_cotangent_vma(t0_bar_raw, t0),
      _align_cotangent_vma(t1_bar_raw, t1),
  )
  aligned_diff_bar = tuple(
      _align_cotangent_vma(cb, p)
      for cb, p in zip(diff_args_bar, diff_args, strict=True)
  )
  nondiff_zeros = tuple(
      jnp.zeros(np.shape(a), dtype=jax.dtypes.float0) for a in nondiff_args
  )
  args_bar = merge_args(aligned_diff_bar, nondiff_zeros)
  return (y0_bar, ts_bar, noise_bar, *args_bar)


_sdeint_continuous.defvjp(_sdeint_continuous_fwd, _sdeint_continuous_rev)


def _sdeint_reversible_wrapper(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[_StateT, _StateT]:
  """Closure-converts ``f`` and runs ``O(1)``-memory ``_sdeint_reversible``."""
  yh0, z0 = state0
  if use_vbt:
    sample_dw = vma.ensure_varying(
        jnp.zeros(noise.shape, dtype=noise.dtype),
        vma.union_varying_axes(noise),
    )
  else:
    sample_dw = noise[0]
  converted_f, z0_v, ts_v, noise_v, all_args = _closure_convert_vma(
      f, z0, ts, noise, sample_dw, args
  )
  state_axes = vma.union_varying_axes(yh0, z0_v)
  state0_v = (
      _align_tree_vma(yh0, state_axes),
      _align_tree_vma(z0_v, state_axes),
  )
  return _sdeint_reversible(
      converted_f, use_vbt, n_steps, state0_v, ts_v, noise_v, *all_args
  )


def _reversible_coupled_forward(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    args: tuple[Any, ...],
) -> tuple[_StateT, _StateT]:
  """Forward Reversible Heun scan returning terminal pair ``(yh_N, z_N)``."""
  t0, t1 = ts
  t_dtype = t0.dtype
  t1_v = vma.ensure_matching_vma(t1.astype(t_dtype), t0)
  n_arr = vma.ensure_matching_vma(jnp.asarray(n_steps, dtype=t_dtype), t0)
  dt = (t1_v - t0) * vma.reciprocal_vma(n_arr)
  one_t = vma.ensure_matching_vma(jnp.ones((), dtype=t_dtype), t0)
  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _step(
      carry: tuple[_StateT, _StateT], step_in: Any
  ) -> tuple[tuple[_StateT, _StateT], None]:
    yh_k, z_k = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_matching_vma(idx.astype(t_dtype), t0)
    t_left = t0 + idx_f * dt
    t_right = t0 + (idx_f + one_t) * dt
    dw_k = noise.increment(t_left, t_right) if use_vbt else step_in[1]
    raw_f0, raw_d0 = f(yh_k, t_left, dw_k, *args)
    f0 = coerce_like_state(raw_f0, z_k)
    d0 = coerce_like_state(raw_d0, z_k)
    yh_next = jax.tree.map(
        lambda yhi, zi, fi, di: _scale_scalar(2.0, zi) * zi
        - yhi
        + fi * _scale_scalar(dt, zi)
        + di,
        yh_k,
        z_k,
        f0,
        d0,
    )
    raw_f1, raw_d1 = f(yh_next, t_right, dw_k, *args)
    f1 = coerce_like_state(raw_f1, z_k)
    d1 = coerce_like_state(raw_d1, z_k)
    z_next = jax.tree.map(
        lambda zi, f0i, f1i, d0i, d1i: zi
        + _scale_scalar(0.5, zi)
        * ((f0i + f1i) * _scale_scalar(dt, zi) + d0i + d1i),
        z_k,
        f0,
        f1,
        d0,
        d1,
    )
    return (yh_next, z_next), None

  (yh_end, z_end), _ = lax.scan(_step, state0, scan_xs, length=n_steps)
  return yh_end, z_end


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2))
def _sdeint_reversible(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[_StateT, _StateT]:
  """Reversible Heun segment solve carrying ``(yh, z)`` across segments."""
  return _reversible_coupled_forward(
      f, use_vbt, n_steps, state0, ts, noise, args
  )


def _sdeint_reversible_fwd(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[
    tuple[_StateT, _StateT],
    tuple[
        _StateT,
        _StateT,
        tuple[_StateT, _StateT],
        tuple[jax.Array, jax.Array],
        Any,
        tuple[Any, ...],
    ],
]:
  """Forward pass for ``_sdeint_reversible`` saving terminal ``(yh, z)``."""
  yh_end, z_end = _reversible_coupled_forward(
      f, use_vbt, n_steps, state0, ts, noise, args
  )
  state0_meta = jax.tree.map(_zero_like_vma, state0)
  return (yh_end, z_end), (yh_end, z_end, state0_meta, ts, noise, args)


def _sdeint_reversible_rev(
    f: DriftDiffusionFn,
    use_vbt: bool,
    n_steps: int,
    res: tuple[
        _StateT,
        _StateT,
        tuple[_StateT, _StateT],
        tuple[jax.Array, jax.Array],
        Any,
        tuple[Any, ...],
    ],
    state_end_bar: tuple[_StateT, _StateT],
) -> tuple[Any, ...]:
  """Exact discrete adjoint of ``_sdeint_reversible`` in ``O(1)`` memory."""
  yh_end, z_end, state0_meta, ts, noise, args = res
  yh_end_bar, z_end_bar = state_end_bar
  t0, t1 = ts
  t_dtype = t0.dtype
  diff_args, nondiff_args, merge_args = _partition_diff_args(args)
  yh_bar_init = coerce_like_state(yh_end_bar, yh_end)
  z_bar_init = coerce_like_state(z_end_bar, z_end)
  rev_axes = vma.union_varying_axes(
      yh_end, z_end, yh_bar_init, z_bar_init, t0, t1, noise, diff_args
  )

  yh_end_v = _align_tree_vma(yh_end, rev_axes)
  z_end_v = _align_tree_vma(z_end, rev_axes)
  yh_bar_v = _align_tree_vma(yh_bar_init, rev_axes)
  z_bar_v = _align_tree_vma(z_bar_init, rev_axes)
  diff_args_v = _align_tree_vma(diff_args, rev_axes)
  t0_v = vma.ensure_varying(t0, rev_axes)
  t1_v = vma.ensure_varying(t1.astype(t_dtype), rev_axes)
  n_arr = vma.ensure_varying(jnp.asarray(n_steps, dtype=t_dtype), rev_axes)
  inv_n = vma.reciprocal_vma(n_arr)
  dt = (t1_v - t0_v) * inv_n
  one_t = vma.ensure_varying(jnp.ones((), dtype=t_dtype), rev_axes)

  def _eval_f(
      state: _StateT,
      time_s: jax.Array,
      dw_s: jax.Array,
      d_vals: tuple[jax.Array, ...],
  ) -> tuple[_StateT, _StateT]:
    full = merge_args(d_vals, nondiff_args)
    rf, rd = f(state, time_s, dw_s, *full)
    return coerce_like_state(rf, state), coerce_like_state(rd, state)

  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _rev_step(carry: tuple[Any, ...], step_in: Any) -> tuple[Any, Any]:
    yh_next, z_next, yh_bar_next, z_bar_next, d_bar, t0_bar, dt_bar = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_varying(idx.astype(t_dtype), rev_axes)
    t_left = t0_v + idx_f * dt
    t_right = t0_v + (idx_f + one_t) * dt
    dw_k = _align_tree_vma(
        noise.increment(t_left, t_right) if use_vbt else step_in[1], rev_axes
    )

    (f1, d1), vjp1 = jax.vjp(_eval_f, yh_next, t_right, dw_k, diff_args_v)
    yh_k = jax.tree.map(
        lambda yhi, zi, fi, di: _scale_scalar(2.0, zi) * zi
        - yhi
        - fi * _scale_scalar(dt, zi)
        - di,
        yh_next,
        z_next,
        f1,
        d1,
    )
    (f0, d0), vjp0 = jax.vjp(_eval_f, yh_k, t_left, dw_k, diff_args_v)
    z_k = jax.tree.map(
        lambda zi, f0i, f1i, d0i, d1i: zi
        - _scale_scalar(0.5, zi)
        * ((f0i + f1i) * _scale_scalar(dt, zi) + d0i + d1i),
        z_next,
        f0,
        f1,
        d0,
        d1,
    )

    f1_bar = jax.tree.map(
        lambda zbi, fi: vma.ensure_matching_vma(
            _scale_scalar(0.5, zbi) * _scale_scalar(dt, zbi) * zbi, fi
        ),
        z_bar_next,
        f1,
    )
    d1_bar = jax.tree.map(
        lambda zbi, di: vma.ensure_matching_vma(
            _scale_scalar(0.5, zbi) * zbi, di
        ),
        z_bar_next,
        d1,
    )
    dyh1, dt_right_bar, ddw1, dd1 = vjp1((f1_bar, d1_bar))
    yh_bar_tot = jax.tree.map(_add_vma, yh_bar_next, dyh1)

    f0_bar = jax.tree.map(
        lambda zbi, ybi, fi: vma.ensure_matching_vma(
            _scale_scalar(dt, fi) * (_scale_scalar(0.5, zbi) * zbi + ybi), fi
        ),
        z_bar_next,
        yh_bar_tot,
        f0,
    )
    d0_bar = jax.tree.map(
        lambda zbi, ybi, di: vma.ensure_matching_vma(
            _scale_scalar(0.5, zbi) * zbi + ybi, di
        ),
        z_bar_next,
        yh_bar_tot,
        d0,
    )
    dyh0, dt_left_bar, ddw0, dd0 = vjp0((f0_bar, d0_bar))

    z_bar_k = jax.tree.map(
        lambda zbi, ybi: _add_vma(zbi, _scale_scalar(2.0, ybi) * ybi),
        z_bar_next,
        yh_bar_tot,
    )
    yh_bar_k = jax.tree.map(_sub_vma, dyh0, yh_bar_tot)
    d_bar = tuple(
        _add_cotangent(_add_cotangent(acc, g1), g0)
        for acc, g1, g0 in zip(d_bar, dd1, dd0, strict=True)
    )

    if use_vbt:
      dw_out = None
    else:
      dw_out = jax.tree.map(
          lambda w0, w1, wk: vma.ensure_matching_vma(
              _add_vma(w0, w1).astype(wk.dtype), wk
          ),
          ddw0,
          ddw1,
          dw_k,
      )
    dt_l = vma.ensure_varying(dt_left_bar.astype(t_dtype), rev_axes)
    dt_r = vma.ensure_varying(dt_right_bar.astype(t_dtype), rev_axes)

    f_avg = jax.tree.map(
        lambda f0i, f1i: _scale_scalar(0.5, f0i) * (f0i + f1i), f0, f1
    )
    dt_direct = _add_vma(
        _real_tree_inner(z_bar_next, f_avg, t_dtype, t0_v),
        _real_tree_inner(yh_bar_tot, f0, t_dtype, t0_v),
    )
    dt_bar = _add_vma(
        dt_bar,
        _add_vma(
            dt_direct,
            _add_vma(_mul_vma(idx_f, dt_l), _mul_vma(idx_f + one_t, dt_r)),
        ),
    )
    t0_bar = _add_vma(t0_bar, _add_vma(dt_l, dt_r))
    return (yh_k, z_k, yh_bar_k, z_bar_k, d_bar, t0_bar, dt_bar), dw_out

  init_carry = (
      yh_end_v,
      z_end_v,
      yh_bar_v,
      z_bar_v,
      tuple(_zero_like_vma(a) for a in diff_args_v),
      _zero_like_vma(t0_v),
      _zero_like_vma(t0_v),
  )
  (_, _, yh_bar_0, z_bar_0, d_bar_end, t0_expl, dt_bar_end), dw_bars = lax.scan(
      _rev_step, init_carry, scan_xs, length=n_steps, reverse=True
  )

  t1_bar_raw = _mul_vma(dt_bar_end, inv_n)
  t0_bar_raw = _sub_vma(t0_expl, t1_bar_raw)

  if use_vbt:
    noise_bar: Any = jax.tree.map(_zero_cotangent, noise)
  else:
    noise_bar = jax.tree.map(_align_cotangent_vma, dw_bars, noise)

  state0_bar = jax.tree.map(
      _align_cotangent_vma, (yh_bar_0, z_bar_0), state0_meta
  )
  ts_bar = (
      _align_cotangent_vma(t0_bar_raw, t0),
      _align_cotangent_vma(t1_bar_raw, t1),
  )
  aligned_diff = tuple(
      _align_cotangent_vma(cb, p)
      for cb, p in zip(d_bar_end, diff_args, strict=True)
  )
  nondiff_zeros = tuple(
      jnp.zeros(np.shape(a), dtype=jax.dtypes.float0) for a in nondiff_args
  )
  return (
      state0_bar,
      ts_bar,
      noise_bar,
      *merge_args(aligned_diff, nondiff_zeros),
  )


_sdeint_reversible.defvjp(_sdeint_reversible_fwd, _sdeint_reversible_rev)


def _first_slice_vma(tree: Any) -> Any:
  """Extracts ``leaf[0]`` with JVP/VJP safety under ``auto_pcast(False)``."""
  return jax.tree.map(
      lambda a: a.at[vma.ensure_matching_vma(jnp.int32(0), a)].get(
          mode='promise_in_bounds'
      ),
      tree,
  )


def sdeint(
    f: DriftDiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    dw: ArrayLike | VirtualBrownianTree,
    *args: Any,
    method: SdeMethod = 'euler_heun',
    adjoint: AdjointMode | None = None,
    dt: float | None = None,
    num_steps: int | None = None,
) -> _StateT:
  r"""Integrates a Stratonovich SDE across ``ts`` with scalable adjoints.

  Solves the Stratonovich stochastic differential equation [1, 2, 3]

  .. math::

    dY_t = \mu(Y_t, t; \theta)\,dt + \sigma(Y_t, t; \theta) \circ dW_t

  across consecutive output intervals ``[ts[0], ts[1]], ..., [ts[K-1], ts[K]]``
  (supporting increasing, decreasing, and zero-length intervals). Preserves
  individual leaf dtypes across mixed-precision ``y0``, ``ts``, ``dw``, and
  ``*args``, supports non-differentiable ``*args`` leaves (bools, ints, PRNG
  keys) and Python scalar ``*args``, and propagates cotangents for ``y0``,
  ``ts``, array ``dw``, ``*args``, and closed-over tracers.

  Args:
    f: Callable ``f(y, t, dw_step, *args) -> (drift, diffusion_increment)``
      returning PyTrees matching ``y0`` (or scalar broadcasts), where ``drift``
      evaluates :math:`\mu(y, t; \theta)` and ``diffusion_increment`` evaluates
      :math:`\sigma(y, t; \theta)\,\Delta W_t`.
    y0: Initial state PyTree at ``ts[0]``.
    ts: 1D array-like of evaluation times ``[t_0, t_1, ..., t_K]`` with length
      ``K + 1 >= 2`` (forward, backward, or stationary segments).
    dw: Either an array-like of Brownian increments with leading dimension ``n``
      divisible by ``K = len(ts) - 1`` (at least one step per segment) and
      arbitrary trailing noise dimensions, or a ``VirtualBrownianTree`` for
      stateless :math:`O(1)`-memory integration (with ``dt`` or ``num_steps``;
      keep ``dw.tol <= dt`` to avoid intra-leaf variance under-dispersion, and
      note that traced ``ts`` skips domain validation and clamps out-of-domain
      queries to ``[dw.t0, dw.t1]``).
    *args: Additional PyTree arguments (differentiable or non-differentiable)
      forwarded to ``f``.
    method: Integration scheme: ``'euler_heun'`` (default, strong order 1.0 on
      commutative noise, order-1 ODE limit), ``'heun'`` (Stratonovich Heun,
      strong order 1.0 on commutative noise, order-2 ODE limit), or
      ``'reversible_heun'`` (Kidger et al. [3] algebraically reversible Heun).
    adjoint: Differentiation strategy: ``'continuous'`` (single-scan fused Li et
      al. [2] backward Stratonovich adjoint SDE; default for ``'euler_heun'``
      and ``'heun'``), ``'reversible'`` (exact :math:`O(1)`- memory discrete
      adjoint; default for ``'reversible_heun'``), ``'checkpoint'`` (exact
      :math:`O(\sqrt{N})`-memory ``jax.checkpoint``, supporting ``jax.jvp`` and
      stiff SDEs), or ``'direct'`` (unrolled scan autodiff, supporting
      ``jax.jvp``).
    dt: Optional positive step size when ``dw`` is a ``VirtualBrownianTree``
      (mutually exclusive with ``num_steps``).
    num_steps: Optional positive total step count divisible by ``len(ts) - 1``
      when ``dw`` is a ``VirtualBrownianTree``.

  Returns:
    State trajectory PyTree matching ``y0`` with a leading dimension of size
    ``K = len(ts) - 1`` containing the integrated states at ``ts[1:]``.

  Raises:
    ValueError: If ``ts``, ``dw``, ``method``, ``adjoint``, ``dt``, or
      ``num_steps`` is invalid.
  """
  resolved_method, resolved_adj = _resolve_method_and_adjoint(
      method, adjoint, default_continuous=True
  )
  ts_arr = _ensure_inexact_array(ts)
  if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
    raise ValueError(
        'ts must be a 1D array with at least 2 time points; got'
        f' shape {ts_arr.shape!r}.'
    )
  num_segments = ts_arr.shape[0] - 1

  use_vbt = isinstance(dw, VirtualBrownianTree)
  if use_vbt:
    assert isinstance(dw, VirtualBrownianTree)
    _validate_vbt_domain(ts_arr, dw)
    steps_per_segment = _resolve_vbt_steps_per_segment(
        ts, num_segments, dt, num_steps
    )
    dw_source: Any = dw
  else:
    if dt is not None or num_steps is not None:
      raise ValueError(
          'dt and num_steps are only valid when dw is a VirtualBrownianTree.'
      )
    dw_arr = _ensure_inexact_array(dw)
    if (
        dw_arr.ndim < 1
        or dw_arr.shape[0] < num_segments
        or (dw_arr.shape[0] % num_segments != 0)
    ):
      bad_len = dw_arr.shape[0] if dw_arr.ndim >= 1 else 0
      raise ValueError(
          f'dw leading length ({bad_len}) must be a positive multiple of'
          f' len(ts) - 1 = {num_segments}.'
      )
    steps_per_segment = dw_arr.shape[0] // num_segments
    dw_source = dw_arr.reshape(
        (num_segments, steps_per_segment, *dw_arr.shape[1:])
    )

  y0_init = jax.tree.map(_ensure_inexact_array, y0)
  carry_axes = vma.union_varying_axes(y0_init, ts_arr, dw_source, args)
  args_work = args
  if carry_axes:
    y0_init = _align_tree_vma(y0_init, carry_axes)
    ts_arr = vma.ensure_varying(ts_arr, carry_axes)
    args_work = _align_tree_vma(args_work, carry_axes)

  if resolved_method == 'reversible_heun':

    def _integrate_rev_segment(
        state_c: tuple[_StateT, _StateT],
        t_a: jax.Array,
        t_b: jax.Array,
        seg_noise: Any,
        seg_args: tuple[Any, ...],
    ) -> tuple[_StateT, _StateT]:
      if resolved_adj == 'reversible':
        return _sdeint_reversible_wrapper(
            f,
            use_vbt,
            steps_per_segment,
            state_c,
            (t_a, t_b),
            seg_noise,
            *seg_args,
        )
      return _run_reversible_segment_scan(
          f,
          use_vbt,
          steps_per_segment,
          resolved_adj == 'checkpoint',
          state_c,
          (t_a, t_b),
          seg_noise,
          seg_args,
      )

    zero_i = vma.ensure_matching_vma(jnp.int32(0), ts_arr)
    tail_i = vma.ensure_matching_vma(
        jnp.arange(1, ts_arr.shape[0], dtype=jnp.int32), ts_arr
    )
    t0 = ts_arr.at[zero_i].get(mode='promise_in_bounds')
    touts = ts_arr.at[tail_i].get(mode='promise_in_bounds')
    first_noise = dw_source if use_vbt else _first_slice_vma(dw_source)

    if frozenset(sharding.get_abstract_mesh().manual_axes) - carry_axes:
      sample_out = jax.eval_shape(
          _integrate_rev_segment,
          (y0_init, y0_init),
          t0,
          _first_slice_vma(touts),
          first_noise,
          args_work,
      )
      extra_axes = vma.union_varying_axes(sample_out) - carry_axes
      if extra_axes:
        full_axes = carry_axes | extra_axes
        y0_init = _align_tree_vma(y0_init, full_axes)
        t0 = vma.ensure_varying(t0, full_axes)
        touts = vma.ensure_varying(touts, full_axes)
        args_work = _align_tree_vma(args_work, full_axes)

    state0_rev = (y0_init, y0_init)
    if num_segments == 1:
      _, z1 = _integrate_rev_segment(
          state0_rev, t0, _first_slice_vma(touts), first_noise, args_work
      )
      return jax.tree.map(lambda leaf: leaf[jnp.newaxis], z1)

    if use_vbt:

      def _scan_rev_vbt(
          carry: tuple[tuple[_StateT, _StateT], jax.Array], t_next: jax.Array
      ) -> tuple[tuple[tuple[_StateT, _StateT], jax.Array], _StateT]:
        st_curr, t_curr = carry
        st_next = _integrate_rev_segment(
            st_curr, t_curr, t_next, dw_source, args_work
        )
        return (st_next, t_next), st_next[1]

      _, ys = lax.scan(_scan_rev_vbt, (state0_rev, t0), touts)
      return ys

    def _scan_rev_arr(
        carry: tuple[tuple[_StateT, _StateT], jax.Array],
        seg_in: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[tuple[_StateT, _StateT], jax.Array], _StateT]:
      dw_seg, t_next = seg_in
      st_curr, t_curr = carry
      st_next = _integrate_rev_segment(
          st_curr, t_curr, t_next, dw_seg, args_work
      )
      return (st_next, t_next), st_next[1]

    _, ys = lax.scan(_scan_rev_arr, (state0_rev, t0), (dw_source, touts))
    return ys

  lit_method: Literal['euler_heun', 'heun'] = resolved_method

  def _integrate_segment(
      y_c: _StateT,
      t_a: jax.Array,
      t_b: jax.Array,
      seg_noise: Any,
      seg_args: tuple[Any, ...],
  ) -> _StateT:
    if resolved_adj == 'continuous':
      return _sdeint_continuous_wrapper(
          f,
          lit_method,
          use_vbt,
          steps_per_segment,
          y_c,
          (t_a, t_b),
          seg_noise,
          *seg_args,
      )
    return _run_segment_scan(
        f,
        lit_method,
        use_vbt,
        steps_per_segment,
        resolved_adj == 'checkpoint',
        y_c,
        (t_a, t_b),
        seg_noise,
        seg_args,
    )

  zero_i = vma.ensure_matching_vma(jnp.int32(0), ts_arr)
  tail_i = vma.ensure_matching_vma(
      jnp.arange(1, ts_arr.shape[0], dtype=jnp.int32), ts_arr
  )
  t0 = ts_arr.at[zero_i].get(mode='promise_in_bounds')
  touts = ts_arr.at[tail_i].get(mode='promise_in_bounds')
  first_noise = dw_source if use_vbt else _first_slice_vma(dw_source)

  if frozenset(sharding.get_abstract_mesh().manual_axes) - carry_axes:
    sample_out = jax.eval_shape(
        _integrate_segment,
        y0_init,
        t0,
        _first_slice_vma(touts),
        first_noise,
        args_work,
    )
    extra_axes = vma.union_varying_axes(sample_out) - carry_axes
    if extra_axes:
      full_axes = carry_axes | extra_axes
      y0_init = _align_tree_vma(y0_init, full_axes)
      t0 = vma.ensure_varying(t0, full_axes)
      touts = vma.ensure_varying(touts, full_axes)
      args_work = _align_tree_vma(args_work, full_axes)

  if num_segments == 1:
    y1 = _integrate_segment(
        y0_init, t0, _first_slice_vma(touts), first_noise, args_work
    )
    return jax.tree.map(lambda leaf: leaf[jnp.newaxis], y1)

  if use_vbt:

    def _scan_vbt(
        carry: tuple[_StateT, jax.Array], t_next: jax.Array
    ) -> tuple[tuple[_StateT, jax.Array], _StateT]:
      y_curr, t_curr = carry
      y_next = _integrate_segment(y_curr, t_curr, t_next, dw_source, args_work)
      return (y_next, t_next), y_next

    _, ys = lax.scan(_scan_vbt, (y0_init, t0), touts)
    return ys

  def _scan_arr(
      carry: tuple[_StateT, jax.Array], seg_in: tuple[jax.Array, jax.Array]
  ) -> tuple[tuple[_StateT, jax.Array], _StateT]:
    dw_seg, t_next = seg_in
    y_curr, t_curr = carry
    y_next = _integrate_segment(y_curr, t_curr, t_next, dw_seg, args_work)
    return (y_next, t_next), y_next

  _, ys = lax.scan(_scan_arr, (y0_init, t0), (dw_source, touts))
  return ys


# ---------------------------------------------------------------------------
# Decoupled Li et al. (2020) / Kidger et al. (2021) interface (`solve_sde`)
# ---------------------------------------------------------------------------


def _coerce_diffusion(
    raw_g: Any, ref_y: _StateT, noise_type: NoiseType, noise_dim: int | None
) -> _StateT:
  """Coerces diffusion output to match ``ref_y`` and ``noise_type``."""
  if noise_type != 'general':
    return coerce_like_state(raw_g, ref_y)
  assert noise_dim is not None

  def _coerce_mat(r: jax.Array, g: Any) -> jax.Array:
    g_arr = jnp.asarray(g, dtype=r.dtype)
    expected = (*r.shape, noise_dim)
    if g_arr.shape != expected:
      raise ValueError(
          "noise_type='general' requires diffusion leaf of shape"
          f' {expected!r}; got {g_arr.shape!r}.'
      )
    return vma.ensure_matching_vma(g_arr, r)

  return jax.tree.map(_coerce_mat, ref_y, raw_g)


def _unpack_flat_noise(flat_dw: jax.Array, ref_tree: _StateT) -> _StateT:
  """Unpacks 1D ``flat_dw`` of size ``sum(leaf.size)`` to match ``ref_tree``."""
  leaves, treedef = jax.tree.flatten(ref_tree)
  out_leaves: list[jax.Array] = []
  cursor = 0
  for leaf in leaves:
    next_cursor = cursor + leaf.size
    if leaf.size == 0:
      chunk = vma.ensure_matching_vma(
          jnp.zeros((0,), dtype=flat_dw.dtype), flat_dw
      )
    else:
      idx = vma.ensure_matching_vma(
          jnp.arange(cursor, next_cursor, dtype=jnp.int32), flat_dw
      )
      chunk = flat_dw.at[idx].get(mode='promise_in_bounds')
    out_leaves.append(chunk.reshape(leaf.shape))
    cursor = next_cursor
  return jax.tree.unflatten(treedef, out_leaves)


def _apply_noise(g: _StateT, dw_step: Any, noise_type: NoiseType) -> _StateT:
  """Computes the diffusion action ``G(g, dw_step)`` matching state PyTree."""
  if noise_type == 'general':

    def _matvec(gi: jax.Array) -> jax.Array:
      axes = vma.union_varying_axes(gi, dw_step)
      gi_v = vma.ensure_varying(gi, axes)
      dw_v = vma.ensure_varying(jnp.asarray(dw_step, dtype=gi.dtype), axes)
      return jnp.einsum(
          '...m,m->...', gi_v, dw_v, precision=lax.Precision.HIGHEST
      )

    return jax.tree.map(_matvec, g)

  if noise_type == 'scalar':
    dw_scalar = jnp.reshape(jnp.asarray(dw_step), ())
    return jax.tree.map(
        lambda gi: _mul_vma(gi, _scale_scalar(dw_scalar, gi)), g
    )

  if isinstance(dw_step, jax.Array) and not isinstance(g, jax.Array):
    dw_tree = _unpack_flat_noise(dw_step, g)
    return jax.tree.map(
        lambda gi, wi: _mul_vma(gi, wi.astype(gi.dtype)), g, dw_tree
    )

  return jax.tree.map(
      lambda gi, wi: _mul_vma(gi, jnp.asarray(wi, dtype=gi.dtype)), g, dw_step
  )


def _pullback_noise_g(
    y_bar: _StateT, g_ref: _StateT, dw_step: Any, noise_type: NoiseType
) -> _StateT:
  """JAX VJP pullback ``G_g^*(y_bar, dw_step)`` matching diffusion ``g_ref``."""
  if noise_type == 'general':

    def _outer(ybi: jax.Array, gi: jax.Array) -> jax.Array:
      axes = vma.union_varying_axes(ybi, gi, dw_step)
      yb_v = vma.ensure_varying(ybi, axes)[..., jnp.newaxis]
      dw_v = vma.ensure_varying(jnp.asarray(dw_step, dtype=gi.dtype), axes)
      return vma.ensure_matching_vma(yb_v * dw_v, gi)

    return jax.tree.map(_outer, y_bar, g_ref)

  if noise_type == 'scalar':
    dw_scalar = jnp.reshape(jnp.asarray(dw_step), ())

    def _scale_dw(ybi: jax.Array, gi: jax.Array) -> jax.Array:
      w_s = _scale_scalar(dw_scalar, ybi)
      return vma.ensure_matching_vma(_mul_vma(ybi, w_s), gi)

    return jax.tree.map(_scale_dw, y_bar, g_ref)

  dw_tree = (
      _unpack_flat_noise(dw_step, g_ref)
      if isinstance(dw_step, jax.Array) and not isinstance(g_ref, jax.Array)
      else dw_step
  )

  def _elem_dw(ybi: jax.Array, gi: jax.Array, wi: Any) -> jax.Array:
    w_s = jnp.asarray(wi, dtype=ybi.dtype)
    return vma.ensure_matching_vma(_mul_vma(ybi, w_s), gi)

  return jax.tree.map(_elem_dw, y_bar, g_ref, dw_tree)


def _pullback_noise_w(
    g: _StateT, y_bar: _StateT, dw_ref: Any, noise_type: NoiseType
) -> Any:
  """JAX VJP pullback ``G_w^*(g, y_bar)`` matching increment ``dw_ref``."""

  def _project_dtype(val: jax.Array, w_dtype: jnp.dtype) -> jax.Array:
    if jnp.issubdtype(w_dtype, jnp.floating):
      return jnp.real(val).astype(w_dtype)
    return val.astype(w_dtype)

  if noise_type == 'general':
    w_dtype = dw_ref.dtype
    acc = _zero_like_vma(dw_ref)
    for gi, ybi in zip(jax.tree.leaves(g), jax.tree.leaves(y_bar), strict=True):
      axes = vma.union_varying_axes(gi, ybi)
      prod = (
          vma.ensure_varying(gi, axes)
          * vma.ensure_varying(ybi, axes)[..., jnp.newaxis]
      )
      reduce_axes = tuple(range(gi.ndim - 1))
      term = _project_dtype(jnp.sum(prod, axis=reduce_axes), w_dtype)
      acc = _add_vma(acc, term)
    return vma.ensure_matching_vma(acc, dw_ref)

  if noise_type == 'scalar':
    w_dtype = dw_ref.dtype
    total = _zero_like_vma(dw_ref)
    for gi, ybi in zip(jax.tree.leaves(g), jax.tree.leaves(y_bar), strict=True):
      axes = vma.union_varying_axes(gi, ybi)
      prod = vma.ensure_varying(gi, axes) * vma.ensure_varying(ybi, axes)
      term = jnp.broadcast_to(
          _project_dtype(jnp.sum(prod), w_dtype), dw_ref.shape
      )
      total = _add_vma(total, term)
    return vma.ensure_matching_vma(total, dw_ref)

  if isinstance(dw_ref, jax.Array) and not isinstance(g, jax.Array):
    w_dtype = dw_ref.dtype
    parts: list[jax.Array] = []
    for gi, ybi in zip(jax.tree.leaves(g), jax.tree.leaves(y_bar), strict=True):
      axes = vma.union_varying_axes(gi, ybi, dw_ref)
      prod = vma.ensure_varying(gi, axes) * vma.ensure_varying(ybi, axes)
      parts.append(
          vma.ensure_matching_vma(
              _project_dtype(prod.reshape((-1,)), w_dtype), dw_ref
          )
      )
    if not parts:
      return _zero_like_vma(dw_ref)
    return vma.ensure_matching_vma(lax.concatenate(parts, dimension=0), dw_ref)

  def _leaf_w_bar(gi: jax.Array, ybi: jax.Array, wi: jax.Array) -> jax.Array:
    axes = vma.union_varying_axes(gi, ybi)
    prod = vma.ensure_varying(gi, axes) * vma.ensure_varying(ybi, axes)
    return vma.ensure_matching_vma(_project_dtype(prod, wi.dtype), wi)

  return jax.tree.map(_leaf_w_bar, g, y_bar, dw_ref)


def ito_to_stratonovich(
    drift_fn: DriftFn,
    diffusion_fn: DiffusionFn,
    *,
    noise_type: NoiseType = 'diagonal',
) -> DriftFn:
  r"""Converts an Itô drift ``drift_fn`` to its Stratonovich equivalent.

  Applies the exact matrix-free Wong-Zakai drift correction [2]:

  .. math::

    \tilde{\mu}_i(y, t)
    = \mu_i(y, t) - \frac{1}{2} \sum_{r=1}^{m} \sum_{j=1}^{d}
      \frac{\partial \sigma_{i, r}(y, t)}{\partial y_j}\,\sigma_{j, r}(y, t),

  specialized by ``noise_type``:
    * ``'additive'``: :math:`\tilde{\mu} = \mu` (zero extra evaluations).
    * ``'scalar'`` and ``'elementwise_diagonal'`` (where
      :math:`\partial \sigma_i / \partial y_j = 0` for :math:`i \neq j`):
      single matrix-free ``jax.jvp``
      :math:`\mu - \frac{1}{2} (\partial_y \sigma)[\sigma]`.
    * ``'diagonal'``: exact diagonal
      :math:`\mu_i - \frac{1}{2} (\partial_{y_i} \sigma_i)\,\sigma_i` via
      basis-``vmap``ped ``jax.jvp``, remaining exact even when
      :math:`\sigma_i(y, t)` couples distinct state coordinates :math:`y_j`.
    * ``'general'``: exact column sum
      :math:`\mu - \frac{1}{2} \sum_{r=1}^m (\partial_y \sigma_{\cdot, r})
      [\sigma_{\cdot, r}]` via column-``vmap``ped ``jax.jvp``.

  Args:
    drift_fn: Itô drift ``drift_fn(y, t, *args) -> drift`` matching ``y``.
    diffusion_fn: Diffusion ``diffusion_fn(y, t, *args) -> sigma``.
    noise_type: Noise structure (one of ``'diagonal'``,
      ``'elementwise_diagonal'``, ``'additive'``, ``'scalar'``, ``'general'``).

  Returns:
    Converted Stratonovich drift callable ``(y, t, *args) -> strat_drift``.

  Raises:
    ValueError: If ``noise_type`` is unrecognized.
  """
  if noise_type not in _VALID_NOISE_TYPES:
    raise ValueError(
        f'Unknown noise_type {noise_type!r}; expected one of'
        f' {sorted(_VALID_NOISE_TYPES)}.'
    )
  if noise_type == 'additive':
    return drift_fn

  def _subtract_half(mu: _StateT, corr: _StateT) -> _StateT:
    return jax.tree.map(
        lambda mi, ci: _sub_vma(mi, _scale_scalar(0.5, mi) * ci), mu, corr
    )

  if noise_type in ('scalar', 'elementwise_diagonal'):

    @functools.wraps(drift_fn)
    def _single_jvp_drift(y: _StateT, t: jax.Array, *args: Any) -> _StateT:
      y_arr = jax.tree.map(_ensure_inexact_array, y)
      mu = coerce_like_state(drift_fn(y_arr, t, *args), y_arr)
      g_fn = lambda st: coerce_like_state(diffusion_fn(st, t, *args), st)
      g_val = g_fn(y_arr)
      _, dg_g = jax.jvp(g_fn, (y_arr,), (g_val,))
      return _subtract_half(mu, dg_g)

    return _single_jvp_drift

  if noise_type == 'diagonal':

    @functools.wraps(drift_fn)
    def _exact_diag_drift(y: _StateT, t: jax.Array, *args: Any) -> _StateT:
      y_arr = jax.tree.map(_ensure_inexact_array, y)
      mu = coerce_like_state(drift_fn(y_arr, t, *args), y_arr)
      g_fn = lambda st: coerce_like_state(diffusion_fn(st, t, *args), st)
      leaves, treedef = jax.tree.flatten(y_arr)
      g_val = g_fn(y_arr)
      g_leaves = jax.tree.leaves(g_val)
      total_dim = sum(leaf.size for leaf in leaves)
      if total_dim == 0:
        return mu

      offsets: list[tuple[int, int]] = []
      cursor = 0
      for leaf in leaves:
        offsets.append((cursor, cursor + leaf.size))
        cursor += leaf.size

      def _col_diag(col_idx: jax.Array) -> list[jax.Array]:
        tangents: list[jax.Array] = []
        for leaf, g_leaf, (lo, hi) in zip(
            leaves, g_leaves, offsets, strict=True
        ):
          axes = vma.union_varying_axes(leaf, g_leaf, col_idx)
          iota = vma.ensure_varying(
              jnp.arange(lo, hi, dtype=jnp.int32).reshape(leaf.shape), axes
          )
          sel = iota == vma.ensure_varying(col_idx, axes)
          tangents.append(vma.mask_zeros(sel, g_leaf))
        _, jvp_out = jax.jvp(
            g_fn, (y_arr,), (jax.tree.unflatten(treedef, tangents),)
        )
        return jax.tree.leaves(jvp_out)

      all_cols = jax.vmap(_col_diag)(jnp.arange(total_dim, dtype=jnp.int32))
      corr_leaves: list[jax.Array] = []
      for col_leaf, leaf, (lo, hi) in zip(
          all_cols, leaves, offsets, strict=True
      ):
        if leaf.size == 0:
          corr_leaves.append(_zero_like_vma(leaf))
          continue
        axes = vma.union_varying_axes(col_leaf, leaf)
        row_idx = vma.ensure_varying(jnp.arange(lo, hi, dtype=jnp.int32), axes)
        local_idx = vma.ensure_varying(
            jnp.arange(leaf.size, dtype=jnp.int32), axes
        )
        flat_col = vma.ensure_varying(
            col_leaf.reshape((total_dim, leaf.size)), axes
        )
        diag_vals = flat_col.at[row_idx, local_idx].get(
            mode='promise_in_bounds'
        )
        corr_leaves.append(
            vma.ensure_matching_vma(diag_vals.reshape(leaf.shape), leaf)
        )
      return _subtract_half(mu, jax.tree.unflatten(treedef, corr_leaves))

    return _exact_diag_drift

  @functools.wraps(drift_fn)
  def _general_drift(y: _StateT, t: jax.Array, *args: Any) -> _StateT:
    y_arr = jax.tree.map(_ensure_inexact_array, y)
    mu = coerce_like_state(drift_fn(y_arr, t, *args), y_arr)
    raw_g = diffusion_fn(y_arr, t, *args)
    g_leaves = [jnp.asarray(gl) for gl in jax.tree.leaves(raw_g)]
    if not g_leaves:
      return mu
    if g_leaves[0].ndim < 1:
      raise ValueError(
          "noise_type='general' requires diffusion leaves with trailing noise"
          f' dimension (*y_leaf.shape, m); got shape {g_leaves[0].shape!r}.'
      )
    noise_dim = g_leaves[0].shape[-1]
    g_val = _coerce_diffusion(raw_g, y_arr, 'general', noise_dim)
    if noise_dim == 0:
      return mu

    def _g_col(st: _StateT, r: jax.Array) -> _StateT:
      g_st = _coerce_diffusion(
          diffusion_fn(st, t, *args), st, 'general', noise_dim
      )
      return jax.tree.map(
          lambda gi: gi.at[..., vma.ensure_matching_vma(r, gi)].get(
              mode='promise_in_bounds'
          ),
          g_st,
      )

    def _one_col(r: jax.Array) -> _StateT:
      tangent = jax.tree.map(
          lambda gi: gi.at[..., vma.ensure_matching_vma(r, gi)].get(
              mode='promise_in_bounds'
          ),
          g_val,
      )
      _, dg_r = jax.jvp(lambda st: _g_col(st, r), (y_arr,), (tangent,))
      return dg_r

    col_terms = jax.vmap(_one_col)(jnp.arange(noise_dim, dtype=jnp.int32))
    corr = jax.tree.map(lambda c: jnp.sum(c, axis=0), col_terms)
    return _subtract_half(mu, corr)

  return _general_drift


def _fsal_reversible_heun_forward(
    vf_fn: Callable[..., tuple[Any, Any]],
    noise_type: NoiseType,
    noise_dim: int | None,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT, _StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    args: tuple[Any, ...],
) -> tuple[_StateT, _StateT, _StateT, _StateT]:
  """True 1-NFE/step FSAL Reversible Heun segment scan (``n_steps`` evals)."""
  t0, t1 = ts
  t_dtype = t0.dtype
  t1_v = vma.ensure_matching_vma(t1.astype(t_dtype), t0)
  n_arr = vma.ensure_matching_vma(jnp.asarray(n_steps, dtype=t_dtype), t0)
  dt = (t1_v - t0) * vma.reciprocal_vma(n_arr)
  one_t = vma.ensure_matching_vma(jnp.ones((), dtype=t_dtype), t0)

  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _step(
      carry: tuple[_StateT, _StateT, _StateT, _StateT], step_in: Any
  ) -> tuple[tuple[_StateT, _StateT, _StateT, _StateT], None]:
    yh_k, z_k, f_k, g_k = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_matching_vma(idx.astype(t_dtype), t0)
    t_left = t0 + idx_f * dt
    t_right = t0 + (idx_f + one_t) * dt
    dw_k = noise.increment(t_left, t_right) if use_vbt else step_in[1]

    gdw_k = _apply_noise(g_k, dw_k, noise_type)
    yh_next = jax.tree.map(
        lambda yhi, zi, fi, di: _scale_scalar(2.0, zi) * zi
        - yhi
        + fi * _scale_scalar(dt, zi)
        + di,
        yh_k,
        z_k,
        f_k,
        gdw_k,
    )
    raw_fn, raw_gn = vf_fn(yh_next, t_right, *args)
    f_next = coerce_like_state(raw_fn, z_k)
    g_next = _coerce_diffusion(raw_gn, z_k, noise_type, noise_dim)
    g_sum = jax.tree.map(_add_vma, g_k, g_next)
    gdw_sum = _apply_noise(g_sum, dw_k, noise_type)
    z_next = jax.tree.map(
        lambda zi, fk, fn, gsi: zi
        + _scale_scalar(0.5, zi) * ((fk + fn) * _scale_scalar(dt, zi) + gsi),
        z_k,
        f_k,
        f_next,
        gdw_sum,
    )
    return (yh_next, z_next, f_next, g_next), None

  (yh_end, z_end, f_end, g_end), _ = lax.scan(
      _step, state0, scan_xs, length=n_steps
  )
  return yh_end, z_end, f_end, g_end


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _fsal_reversible_heun(
    vf_fn: Callable[..., tuple[Any, Any]],
    noise_type: NoiseType,
    noise_dim: int | None,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT, _StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[_StateT, _StateT, _StateT, _StateT]:
  """FSAL Reversible Heun segment solve carrying ``(yh, z, f, g)``."""
  return _fsal_reversible_heun_forward(
      vf_fn, noise_type, noise_dim, use_vbt, n_steps, state0, ts, noise, args
  )


def _fsal_reversible_heun_fwd(
    vf_fn: Callable[..., tuple[Any, Any]],
    noise_type: NoiseType,
    noise_dim: int | None,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT, _StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[tuple[_StateT, _StateT, _StateT, _StateT], tuple[Any, ...]]:
  """Forward pass for ``_fsal_reversible_heun`` saving terminal FSAL state."""
  yh_end, z_end, f_end, g_end = _fsal_reversible_heun_forward(
      vf_fn, noise_type, noise_dim, use_vbt, n_steps, state0, ts, noise, args
  )
  state0_meta = jax.tree.map(_zero_like_vma, state0)
  return (yh_end, z_end, f_end, g_end), (
      yh_end,
      z_end,
      f_end,
      g_end,
      state0_meta,
      ts,
      noise,
      args,
  )


def _fsal_reversible_heun_rev(
    vf_fn: Callable[..., tuple[Any, Any]],
    noise_type: NoiseType,
    noise_dim: int | None,
    use_vbt: bool,
    n_steps: int,
    res: tuple[Any, ...],
    state_end_bar: tuple[_StateT, _StateT, _StateT, _StateT],
) -> tuple[Any, ...]:
  """Exact 1-VJP/step O(1)-memory discrete adjoint of FSAL Reversible Heun."""
  yh_end, z_end, f_end, g_end, state0_meta, ts, noise, args = res
  yh_end_bar, z_end_bar, f_end_bar, g_end_bar = state_end_bar
  t0, t1 = ts
  t_dtype = t0.dtype
  diff_args, nondiff_args, merge_args = _partition_diff_args(args)
  yh_bar_init = coerce_like_state(yh_end_bar, yh_end)
  z_bar_init = coerce_like_state(z_end_bar, z_end)
  f_bar_init = coerce_like_state(f_end_bar, f_end)
  g_bar_init = coerce_like_state(g_end_bar, g_end)
  rev_axes = vma.union_varying_axes(
      yh_end,
      z_end,
      f_end,
      g_end,
      yh_bar_init,
      z_bar_init,
      f_bar_init,
      g_bar_init,
      t0,
      t1,
      noise,
      diff_args,
  )

  yh_end_v = _align_tree_vma(yh_end, rev_axes)
  z_end_v = _align_tree_vma(z_end, rev_axes)
  f_end_v = _align_tree_vma(f_end, rev_axes)
  g_end_v = _align_tree_vma(g_end, rev_axes)
  yh_bar_v = _align_tree_vma(yh_bar_init, rev_axes)
  z_bar_v = _align_tree_vma(z_bar_init, rev_axes)
  f_bar_v = _align_tree_vma(f_bar_init, rev_axes)
  g_bar_v = _align_tree_vma(g_bar_init, rev_axes)
  diff_args_v = _align_tree_vma(diff_args, rev_axes)
  t0_v = vma.ensure_varying(t0, rev_axes)
  t1_v = vma.ensure_varying(t1.astype(t_dtype), rev_axes)
  n_arr = vma.ensure_varying(jnp.asarray(n_steps, dtype=t_dtype), rev_axes)
  inv_n = vma.reciprocal_vma(n_arr)
  dt = (t1_v - t0_v) * inv_n
  one_t = vma.ensure_varying(jnp.ones((), dtype=t_dtype), rev_axes)

  def _eval_vf(
      state: _StateT, time_s: jax.Array, d_vals: tuple[jax.Array, ...]
  ) -> tuple[_StateT, _StateT]:
    rf, rg = vf_fn(state, time_s, *merge_args(d_vals, nondiff_args))
    return (
        coerce_like_state(rf, state),
        _coerce_diffusion(rg, state, noise_type, noise_dim),
    )

  step_ids = jnp.arange(n_steps, dtype=jnp.int32)
  scan_xs: Any = step_ids if use_vbt else (step_ids, noise)

  def _rev_step(carry: tuple[Any, ...], step_in: Any) -> tuple[Any, Any]:
    (
        yh_next,
        z_next,
        f_next,
        g_next,
        yh_bar_next,
        z_bar_next,
        f_bar_next,
        g_bar_next,
        d_bar,
        t0_bar,
        dt_bar,
    ) = carry
    idx = step_in if use_vbt else step_in[0]
    idx_f = vma.ensure_varying(idx.astype(t_dtype), rev_axes)
    t_left = t0_v + idx_f * dt
    t_right = t0_v + (idx_f + one_t) * dt
    dw_k = _align_tree_vma(
        noise.increment(t_left, t_right) if use_vbt else step_in[1], rev_axes
    )

    gdw_next = _apply_noise(g_next, dw_k, noise_type)
    yh_k = jax.tree.map(
        lambda yhi, zi, fi, di: _scale_scalar(2.0, zi) * zi
        - yhi
        - fi * _scale_scalar(dt, zi)
        - di,
        yh_next,
        z_next,
        f_next,
        gdw_next,
    )
    f_k, g_k = _eval_vf(yh_k, t_left, diff_args_v)
    g_sum = jax.tree.map(_add_vma, g_k, g_next)
    gdw_sum = _apply_noise(g_sum, dw_k, noise_type)
    z_k = jax.tree.map(
        lambda zi, fk, fn, gsi: zi
        - _scale_scalar(0.5, zi) * ((fk + fn) * _scale_scalar(dt, zi) + gsi),
        z_next,
        f_k,
        f_next,
        gdw_sum,
    )

    half_zbar = jax.tree.map(
        lambda zbi: _scale_scalar(0.5, zbi) * zbi, z_bar_next
    )
    f_bar_tot = jax.tree.map(
        lambda fbi, hzbi, fi: vma.ensure_matching_vma(
            _add_vma(fbi, _scale_scalar(dt, fi) * hzbi), fi
        ),
        f_bar_next,
        half_zbar,
        f_next,
    )
    dg_corr = _pullback_noise_g(half_zbar, g_next, dw_k, noise_type)
    g_bar_tot = jax.tree.map(
        lambda gbi, dgi, gi: vma.ensure_matching_vma(_add_vma(gbi, dgi), gi),
        g_bar_next,
        dg_corr,
        g_next,
    )
    _, vjp_next = jax.vjp(_eval_vf, yh_next, t_right, diff_args_v)
    dyh_next, dt_right_bar, dd_next = vjp_next((f_bar_tot, g_bar_tot))
    yh_bar_tot = jax.tree.map(_add_vma, yh_bar_next, dyh_next)
    d_bar = tuple(
        _add_cotangent(acc, d) for acc, d in zip(d_bar, dd_next, strict=True)
    )

    z_bar_k = jax.tree.map(
        lambda zbi, ybi: _add_vma(zbi, _scale_scalar(2.0, ybi) * ybi),
        z_bar_next,
        yh_bar_tot,
    )
    yh_bar_k = jax.tree.map(operator.neg, yh_bar_tot)
    comb_bar = jax.tree.map(_add_vma, half_zbar, yh_bar_tot)
    f_bar_k = jax.tree.map(
        lambda cbi, fi: _scale_scalar(dt, fi) * cbi, comb_bar, f_k
    )
    g_bar_k = _pullback_noise_g(comb_bar, g_k, dw_k, noise_type)

    if use_vbt:
      dw_bar_k = None
    else:
      dw_bar_k = jax.tree.map(
          _add_vma,
          _pullback_noise_w(g_sum, half_zbar, dw_k, noise_type),
          _pullback_noise_w(g_k, yh_bar_tot, dw_k, noise_type),
      )

    dt_r = vma.ensure_varying(dt_right_bar.astype(t_dtype), rev_axes)
    f_avg = jax.tree.map(
        lambda fk, fn: _scale_scalar(0.5, fk) * (fk + fn), f_k, f_next
    )
    dt_direct = _add_vma(
        _real_tree_inner(z_bar_next, f_avg, t_dtype, t0_v),
        _real_tree_inner(yh_bar_tot, f_k, t_dtype, t0_v),
    )
    dt_bar = _add_vma(
        dt_bar, _add_vma(dt_direct, _mul_vma(idx_f + one_t, dt_r))
    )
    t0_bar = _add_vma(t0_bar, dt_r)
    new_carry = (
        yh_k,
        z_k,
        f_k,
        g_k,
        yh_bar_k,
        z_bar_k,
        f_bar_k,
        g_bar_k,
        d_bar,
        t0_bar,
        dt_bar,
    )
    return new_carry, dw_bar_k

  init_carry = (
      yh_end_v,
      z_end_v,
      f_end_v,
      g_end_v,
      yh_bar_v,
      z_bar_v,
      f_bar_v,
      g_bar_v,
      tuple(_zero_like_vma(a) for a in diff_args_v),
      _zero_like_vma(t0_v),
      _zero_like_vma(t0_v),
  )
  (
      (
          _,
          _,
          _,
          _,
          yh_bar_0,
          z_bar_0,
          f_bar_0,
          g_bar_0,
          d_bar,
          t0_bar,
          dt_bar,
      ),
      dw_bars,
  ) = lax.scan(_rev_step, init_carry, scan_xs, length=n_steps, reverse=True)

  t1_bar_raw = _mul_vma(dt_bar, inv_n)
  t0_bar_raw = _sub_vma(t0_bar, t1_bar_raw)

  if use_vbt:
    noise_bar: Any = jax.tree.map(_zero_cotangent, noise)
  else:
    noise_bar = jax.tree.map(_align_cotangent_vma, dw_bars, noise)

  state0_bar = jax.tree.map(
      _align_cotangent_vma,
      (yh_bar_0, z_bar_0, f_bar_0, g_bar_0),
      state0_meta,
  )
  ts_bar = (
      _align_cotangent_vma(t0_bar_raw, t0),
      _align_cotangent_vma(t1_bar_raw, t1),
  )
  aligned_diff = tuple(
      _align_cotangent_vma(cb, p)
      for cb, p in zip(d_bar, diff_args, strict=True)
  )
  nondiff_zeros = tuple(
      jnp.zeros(np.shape(a), dtype=jax.dtypes.float0) for a in nondiff_args
  )
  return (
      state0_bar,
      ts_bar,
      noise_bar,
      *merge_args(aligned_diff, nondiff_zeros),
  )


_fsal_reversible_heun.defvjp(
    _fsal_reversible_heun_fwd, _fsal_reversible_heun_rev
)


def _fsal_reversible_heun_wrapper(
    vf_fn: Callable[..., tuple[Any, Any]],
    noise_type: NoiseType,
    noise_dim: int | None,
    use_vbt: bool,
    n_steps: int,
    state0: tuple[_StateT, _StateT, _StateT, _StateT],
    ts: tuple[jax.Array, jax.Array],
    noise: Any,
    *args: Any,
) -> tuple[_StateT, _StateT, _StateT, _StateT]:
  """Closure-converts ``vf_fn`` and invokes ``_fsal_reversible_heun``."""
  yh0, z0, f0, g0 = state0
  dummy_dw = vma.ensure_matching_vma(jnp.zeros((), dtype=ts[0].dtype), ts[0])
  adapted = lambda y, t, _dw, *a: vf_fn(y, t, *a)
  conv, z0_v, ts_v, noise_v, all_args = _closure_convert_vma(
      adapted, z0, ts, noise, dummy_dw, args
  )
  state_axes = vma.union_varying_axes(yh0, z0_v, f0, g0)
  state0_v = (
      _align_tree_vma(yh0, state_axes),
      _align_tree_vma(z0_v, state_axes),
      _align_tree_vma(f0, state_axes),
      _align_tree_vma(g0, state_axes),
  )
  pure_vf = lambda y, t, *a: conv(y, t, _zero_like_vma(t), *a)
  return _fsal_reversible_heun(
      pure_vf,
      noise_type,
      noise_dim,
      use_vbt,
      n_steps,
      state0_v,
      ts_v,
      noise_v,
      *all_args,
  )


def solve_sde(
    drift_fn: DriftFn,
    diffusion_fn: DiffusionFn,
    y0: _StateT,
    ts: ArrayLike,
    bm: ArrayLike | VirtualBrownianTree,
    *args: Any,
    sde_type: SdeType = 'stratonovich',
    noise_type: NoiseType = 'diagonal',
    method: SdeMethod = 'reversible_heun',
    adjoint: AdjointMode | None = None,
    dt: float | None = None,
    num_steps: int | None = None,
) -> _StateT:
  r"""Solves an Itô or Stratonovich SDE with decoupled drift and diffusion.

  Implements the decoupled interface of Li et al. [2] and the 1-NFE/step FSAL
  Reversible Heun solver of Kidger et al. [3]:

  .. math::

    dY_t = \mu(Y_t, t; \theta)\,dt + \sigma(Y_t, t; \theta) \circ dW_t
    \quad \text{or} \quad
    dY_t = \mu(Y_t, t; \theta)\,dt + \sigma(Y_t, t; \theta)\,dW_t.

  When ``sde_type='ito'``, ``drift_fn`` is converted to the equivalent
  Stratonovich drift via ``ito_to_stratonovich`` before integration so all
  Stratonovich solvers and adjoints (``'reversible'``, ``'continuous'``,
  ``'checkpoint'``, and ``'direct'``) converge to the exact Itô solution.

  Args:
    drift_fn: Callable ``drift_fn(y, t, *args) -> drift`` returning a PyTree
      matching ``y0`` (or scalar broadcast).
    diffusion_fn: Callable ``diffusion_fn(y, t, *args) -> sigma``. For
      ``noise_type`` in ``{'diagonal', 'elementwise_diagonal', 'additive',
      'scalar'}``, returns a PyTree matching ``y0``; for ``'general'``, each
      leaf has shape ``(*y_leaf.shape, m)`` for ``m``-dimensional Brownian
      noise.
    y0: Initial state PyTree at ``ts[0]``.
    ts: 1D array-like of evaluation times ``[t_0, ..., t_K]`` (``K >= 1``).
    bm: Either a ``VirtualBrownianTree`` (recommended for :math:`O(1)` memory;
      keep ``bm.tol <= dt`` to avoid intra-leaf variance under-dispersion, and
      note that traced ``ts`` skips domain validation and clamps out-of-domain
      queries to ``[bm.t0, bm.t1]``) or a materialized Brownian increment array
      (or matching PyTree) with leading dimension ``n`` divisible by
      ``K = len(ts) - 1``.
    *args: Additional PyTree arguments (differentiable or non-differentiable)
      forwarded to both ``drift_fn`` and ``diffusion_fn``.
    sde_type: ``'stratonovich'`` (default) or ``'ito'``.
    noise_type: One of ``'diagonal'`` (default, exact even when coordinates
      couple), ``'elementwise_diagonal'`` (single-JVP fast path when
      :math:`\sigma_i` depends only on :math:`y_i`), ``'additive'``,
      ``'scalar'``, or ``'general'`` (matrix diffusion).
    method: One of ``'reversible_heun'`` (default, 1 NFE/step FSAL), ``'heun'``,
      or ``'euler_heun'``.
    adjoint: Optional override in ``{'reversible', 'continuous', 'checkpoint',
      'direct'}``. Defaults to ``'reversible'`` for ``'reversible_heun'`` and
      ``'continuous'`` for ``'euler_heun'`` / ``'heun'``.
    dt: Positive step size when ``bm`` is a ``VirtualBrownianTree``.
    num_steps: Positive total step count divisible by ``len(ts) - 1`` when
      ``bm`` is a ``VirtualBrownianTree``.

  Returns:
    State trajectory PyTree matching ``y0`` with leading dimension
    ``len(ts) - 1`` containing the integrated states at ``ts[1:]``.

  Raises:
    ValueError: If any configuration option or noise/time shape is invalid.
  """
  if sde_type not in _VALID_SDE_TYPES:
    raise ValueError(
        f'Unknown sde_type {sde_type!r}; expected one of'
        f' {sorted(_VALID_SDE_TYPES)}.'
    )
  if noise_type not in _VALID_NOISE_TYPES:
    raise ValueError(
        f'Unknown noise_type {noise_type!r}; expected one of'
        f' {sorted(_VALID_NOISE_TYPES)}.'
    )
  resolved_method, resolved_adj = _resolve_method_and_adjoint(
      method, adjoint, default_continuous=True
  )

  use_vbt_bm = isinstance(bm, VirtualBrownianTree)
  is_leaf_y = isinstance(
      y0, (jax.Array, np.ndarray, int, float, complex, bool, np.generic)
  )
  y_leaves, y_treedef = jax.tree.flatten(y0)
  noise_dim: int | None = None
  is_pytree_bm = False

  if noise_type in ('general', 'scalar'):
    if use_vbt_bm:
      assert isinstance(bm, VirtualBrownianTree)
      noise_shape = bm.shape
    else:
      bm_check = _ensure_inexact_array(bm)
      noise_shape = bm_check.shape[1:]
    if noise_type == 'general':
      if len(noise_shape) != 1:
        raise ValueError(
            "noise_type='general' requires 1D Brownian noise of shape (m,); got"
            f' {noise_shape!r}.'
        )
      noise_dim = int(noise_shape[0])
    elif noise_shape not in ((), (1,)):
      raise ValueError(
          "noise_type='scalar' requires scalar () or (1,) Brownian noise; got"
          f' {noise_shape!r}.'
      )
  elif is_leaf_y:
    y_shape = np.shape(y0)
    if use_vbt_bm:
      assert isinstance(bm, VirtualBrownianTree)
      noise_shape = bm.shape
    else:
      noise_shape = _ensure_inexact_array(bm).shape[1:]
    if noise_shape != y_shape:
      raise ValueError(
          f'noise_type={noise_type!r} requires Brownian noise shape matching'
          f' y0 shape {y_shape!r}; got {noise_shape!r}.'
      )
  else:
    total_y_size = sum(int(np.prod(np.shape(yl))) for yl in y_leaves)
    if use_vbt_bm:
      assert isinstance(bm, VirtualBrownianTree)
      if bm.shape != (total_y_size,):
        raise ValueError(
            f'Multi-leaf PyTree y0 with noise_type={noise_type!r} and'
            f' VirtualBrownianTree requires shape=({total_y_size},); got'
            f' {bm.shape!r}. Use noise_type="scalar" for shared scalar noise.'
        )
    elif isinstance(bm, (jax.Array, np.ndarray, list)) and (
        not isinstance(y0, list) or isinstance(bm, (jax.Array, np.ndarray))
    ):
      bm_flat_arr = _ensure_inexact_array(bm)
      if bm_flat_arr.ndim != 2 or bm_flat_arr.shape[1] != total_y_size:
        raise ValueError(
            f'Multi-leaf PyTree y0 with noise_type={noise_type!r} requires'
            ' either a matching PyTree of (n, *leaf.shape) increments or a 2D'
            f' (n, {total_y_size}) array; got shape {bm_flat_arr.shape!r}.'
            ' Use noise_type="scalar" for shared scalar noise.'
        )
    else:
      bm_leaves, bm_treedef = jax.tree.flatten(bm)
      if bm_treedef != y_treedef:
        raise ValueError(
            f'PyTree bm structure {bm_treedef} must match y0 structure'
            f' {y_treedef} for noise_type={noise_type!r}.'
        )
      lead_sizes: set[int] = set()
      for yl, bl in zip(y_leaves, bm_leaves, strict=True):
        bl_arr = _ensure_inexact_array(bl)
        y_sh = np.shape(yl)
        if bl_arr.ndim < 1 or bl_arr.shape[1:] != y_sh:
          raise ValueError(
              f'PyTree bm leaf shape {bl_arr.shape!r} must equal'
              f' (n, *{y_sh!r}) for noise_type={noise_type!r}.'
          )
        lead_sizes.add(bl_arr.shape[0])
      if len(lead_sizes) > 1:
        raise ValueError(
            'All PyTree bm leaves must share the same leading step count; got'
            f' {sorted(lead_sizes)!r}.'
        )
      is_pytree_bm = True

  strat_drift = (
      ito_to_stratonovich(drift_fn, diffusion_fn, noise_type=noise_type)
      if sde_type == 'ito'
      else drift_fn
  )

  if resolved_method == 'reversible_heun' and resolved_adj == 'reversible':
    ts_arr = _ensure_inexact_array(ts)
    if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
      raise ValueError(
          'ts must be a 1D array with at least 2 time points; got'
          f' shape {ts_arr.shape!r}.'
      )
    num_segments = ts_arr.shape[0] - 1
    use_vbt = use_vbt_bm
    if use_vbt:
      assert isinstance(bm, VirtualBrownianTree)
      _validate_vbt_domain(ts_arr, bm)
      steps_per_seg = _resolve_vbt_steps_per_segment(
          ts, num_segments, dt, num_steps
      )
      bm_source: Any = bm
    elif is_pytree_bm:
      if dt is not None or num_steps is not None:
        raise ValueError(
            'dt and num_steps are only valid when bm is a VirtualBrownianTree.'
        )
      bm_tree = jax.tree.map(_ensure_inexact_array, bm)
      bm_tree_leaves = jax.tree.leaves(bm_tree)
      if not bm_tree_leaves:
        steps_per_seg = 1
        bm_source = bm_tree
      else:
        n_total = bm_tree_leaves[0].shape[0]
        if n_total < num_segments or n_total % num_segments != 0:
          raise ValueError(
              f'bm leading length ({n_total}) must be a positive multiple of'
              f' len(ts) - 1 = {num_segments}.'
          )
        steps_per_seg = n_total // num_segments
        bm_source = jax.tree.map(
            lambda a: a.reshape((num_segments, steps_per_seg, *a.shape[1:])),
            bm_tree,
        )
    else:
      if dt is not None or num_steps is not None:
        raise ValueError(
            'dt and num_steps are only valid when bm is a VirtualBrownianTree.'
        )
      bm_arr = _ensure_inexact_array(bm)
      if (
          bm_arr.ndim < 1
          or bm_arr.shape[0] < num_segments
          or (bm_arr.shape[0] % num_segments != 0)
      ):
        bad_len = bm_arr.shape[0] if bm_arr.ndim >= 1 else 0
        raise ValueError(
            f'bm leading length ({bad_len}) must be a positive multiple of'
            f' len(ts) - 1 = {num_segments}.'
        )
      steps_per_seg = bm_arr.shape[0] // num_segments
      bm_source = bm_arr.reshape(
          (num_segments, steps_per_seg, *bm_arr.shape[1:])
      )

    def _vf_fn(st: _StateT, time_s: jax.Array, *a: Any) -> tuple[Any, Any]:
      return strat_drift(st, time_s, *a), diffusion_fn(st, time_s, *a)

    y0_init = jax.tree.map(_ensure_inexact_array, y0)
    carry_axes = vma.union_varying_axes(y0_init, ts_arr, bm_source, args)
    args_work = args
    if carry_axes:
      y0_init = _align_tree_vma(y0_init, carry_axes)
      ts_arr = vma.ensure_varying(ts_arr, carry_axes)
      args_work = _align_tree_vma(args_work, carry_axes)
    zero_i = vma.ensure_matching_vma(jnp.int32(0), ts_arr)
    tail_i = vma.ensure_matching_vma(
        jnp.arange(1, ts_arr.shape[0], dtype=jnp.int32), ts_arr
    )
    t0 = ts_arr.at[zero_i].get(mode='promise_in_bounds')
    touts = ts_arr.at[tail_i].get(mode='promise_in_bounds')
    first_bm = bm_source if use_vbt else _first_slice_vma(bm_source)

    def _eval_init_vf(
        st: _StateT, time_s: jax.Array, a_vals: tuple[Any, ...]
    ) -> tuple[_StateT, _StateT]:
      rf, rg = _vf_fn(st, time_s, *a_vals)
      return (
          coerce_like_state(rf, st),
          _coerce_diffusion(rg, st, noise_type, noise_dim),
      )

    extra_manual = (
        frozenset(sharding.get_abstract_mesh().manual_axes) - carry_axes
    )
    if extra_manual:
      try:
        sample_fg = jax.eval_shape(_eval_init_vf, y0_init, t0, args_work)
        probe_y0, probe_t0, probe_args = y0_init, t0, args_work
      except ValueError as exc:
        ordered_extra = tuple(
            sorted(
                extra_manual, key=lambda ax: (type(ax).__qualname__, repr(ax))
            )
        )
        candidates = [
            *(carry_axes | {ax} for ax in ordered_extra),
            carry_axes | extra_manual,
        ]
        sample_fg = None
        probe_y0, probe_t0, probe_args = y0_init, t0, args_work
        for cand_axes in candidates:
          cy0 = _align_tree_vma(y0_init, cand_axes)
          ct0 = vma.ensure_varying(t0, cand_axes)
          cargs = _align_tree_vma(args_work, cand_axes)
          try:
            sample_fg = jax.eval_shape(_eval_init_vf, cy0, ct0, cargs)
            probe_y0, probe_t0, probe_args = cy0, ct0, cargs
            break
          except ValueError:
            continue
        if sample_fg is None:
          raise exc
      sample = jax.eval_shape(
          lambda st, ta, tb, sn: _fsal_reversible_heun_wrapper(
              _vf_fn,
              noise_type,
              noise_dim,
              use_vbt,
              steps_per_seg,
              st,
              (ta, tb),
              sn,
              *probe_args,
          ),
          (probe_y0, probe_y0, sample_fg[0], sample_fg[1]),
          probe_t0,
          _first_slice_vma(touts),
          first_bm,
      )
      extra = vma.union_varying_axes(probe_y0, sample_fg, sample) - carry_axes
      if extra:
        full = carry_axes | extra
        y0_init = _align_tree_vma(y0_init, full)
        t0 = vma.ensure_varying(t0, full)
        touts = vma.ensure_varying(touts, full)
        args_work = _align_tree_vma(args_work, full)

    f0, g0 = _eval_init_vf(y0_init, t0, args_work)
    init_state_axes = vma.union_varying_axes(y0_init, f0, g0, t0, touts)
    if init_state_axes:
      y0_init = _align_tree_vma(y0_init, init_state_axes)
      f0 = _align_tree_vma(f0, init_state_axes)
      g0 = _align_tree_vma(g0, init_state_axes)
      t0 = vma.ensure_varying(t0, init_state_axes)
      touts = vma.ensure_varying(touts, init_state_axes)
      args_work = _align_tree_vma(args_work, init_state_axes)
    state0_fsal = (y0_init, y0_init, f0, g0)

    if num_segments == 1:
      _, z1, _, _ = _fsal_reversible_heun_wrapper(
          _vf_fn,
          noise_type,
          noise_dim,
          use_vbt,
          steps_per_seg,
          state0_fsal,
          (t0, _first_slice_vma(touts)),
          first_bm,
          *args_work,
      )
      return jax.tree.map(lambda leaf: leaf[jnp.newaxis], z1)

    if use_vbt:

      def _scan_fsal_vbt(
          carry: tuple[tuple[_StateT, _StateT, _StateT, _StateT], jax.Array],
          t_next: jax.Array,
      ) -> tuple[
          tuple[tuple[_StateT, _StateT, _StateT, _StateT], jax.Array], _StateT
      ]:
        st_c, tc = carry
        st_n = _fsal_reversible_heun_wrapper(
            _vf_fn,
            noise_type,
            noise_dim,
            True,
            steps_per_seg,
            st_c,
            (tc, t_next),
            bm_source,
            *args_work,
        )
        return (st_n, t_next), st_n[1]

      _, ys = lax.scan(_scan_fsal_vbt, (state0_fsal, t0), touts)
      return ys

    def _scan_fsal_arr(
        carry: tuple[tuple[_StateT, _StateT, _StateT, _StateT], jax.Array],
        seg_in: tuple[Any, jax.Array],
    ) -> tuple[
        tuple[tuple[_StateT, _StateT, _StateT, _StateT], jax.Array], _StateT
    ]:
      dw_seg, t_next = seg_in
      st_c, tc = carry
      st_n = _fsal_reversible_heun_wrapper(
          _vf_fn,
          noise_type,
          noise_dim,
          False,
          steps_per_seg,
          st_c,
          (tc, t_next),
          dw_seg,
          *args_work,
      )
      return (st_n, t_next), st_n[1]

    _, ys = lax.scan(_scan_fsal_arr, (state0_fsal, t0), (bm_source, touts))
    return ys

  if is_pytree_bm:
    bm_arr_leaves = [_ensure_inexact_array(bl) for bl in jax.tree.leaves(bm)]
    if not bm_arr_leaves:
      n_emp = max(1, int(np.shape(ts)[0]) - 1)
      packed_bm: Any = jnp.zeros((n_emp, 0), dtype=jnp.float32)
    else:
      common_dt = jax.dtypes.canonicalize_dtype(
          functools.reduce(
              np.promote_types, [np.dtype(a.dtype) for a in bm_arr_leaves]
          )
      )
      bm_axes = vma.union_varying_axes(bm_arr_leaves)
      flat_parts = [
          vma.ensure_varying(
              a.reshape((a.shape[0], -1)).astype(common_dt), bm_axes
          )
          for a in bm_arr_leaves
      ]
      packed_bm = lax.concatenate(flat_parts, dimension=1)
  else:
    packed_bm = bm

  def _coupled(
      st: _StateT, time_s: jax.Array, dw_step: jax.Array, *a: Any
  ) -> tuple[_StateT, _StateT]:
    mu = coerce_like_state(strat_drift(st, time_s, *a), st)
    g = _coerce_diffusion(
        diffusion_fn(st, time_s, *a), st, noise_type, noise_dim
    )
    return mu, _apply_noise(g, dw_step, noise_type)

  return sdeint(
      _coupled,
      y0,
      ts,
      packed_bm,
      *args,
      method=resolved_method,
      adjoint=resolved_adj,
      dt=dt,
      num_steps=num_steps,
  )


# Shared internal helpers imported by `swirl_fem.sde.sdeint`.
align_cotangent_vma = _align_cotangent_vma
align_tree_vma = _align_tree_vma
closure_convert_vma = _closure_convert_vma
ensure_inexact_array = _ensure_inexact_array
is_inexact = _is_inexact
scale_scalar = _scale_scalar

__all__ = [
    'AdjointMode',
    'DiffusionFn',
    'DriftDiffusionFn',
    'DriftFn',
    'NoiseType',
    'SdeMethod',
    'SdeType',
    'State',
    'brownian_increment',
    'brownian_path',
    'coerce_like_state',
    'ito_to_stratonovich',
    'sdeint',
    'solve_sde',
]
