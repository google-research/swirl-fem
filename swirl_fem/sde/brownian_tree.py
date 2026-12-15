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

"""O(1)-memory Virtual Brownian Tree for adaptive-step SDE integration.

Implements the dyadic Brownian bridge algorithm of Li et al. (2020) with the
exact-variance square-root leaf spline of Kidger (2021, Section 5.5.2),
increment-tracked anti-cancellation bridge updates, and single-loop
lowest-common-ancestor (LCA) shared-prefix queries for arbitrary sub-intervals.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, Literal, Self

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jax.typing import DTypeLike
import numpy as np
from swirl_fem.communication import vma

SplineType = Literal['sqrt', 'zero']

_VALID_SPLINES = frozenset(('sqrt', 'zero'))


def _cast_array(x: ArrayLike, dtype: jnp.dtype) -> jax.Array:
  """Converts ``x`` to a ``jax.Array`` of ``dtype`` preserving VMA."""
  if isinstance(x, jax.Array):
    return x if x.dtype == dtype else x.astype(dtype)
  return jnp.asarray(x, dtype=dtype)


def _resolve_time_dtype(*values: Any) -> jnp.dtype:
  """Resolves a common floating dtype from scalar time inputs."""
  float_dtypes: list[jnp.dtype] = []
  for val in values:
    if isinstance(val, (jax.Array, np.ndarray, np.generic)):
      dt = jnp.dtype(val.dtype)
      if jnp.issubdtype(dt, jnp.floating):
        float_dtypes.append(dt)
  if not float_dtypes:
    return jnp.asarray(0.0).dtype
  out_dt = float_dtypes[0]
  for dt in float_dtypes[1:]:
    out_dt = jnp.dtype(jnp.promote_types(out_dt, dt))
  return jnp.dtype(jax.dtypes.canonicalize_dtype(out_dt))


def _validate_real_scalar(name: str, value: Any) -> None:
  """Validates that ``value`` is not boolean or complex."""
  if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
    raise ValueError(f'{name} must be a real scalar; got {value!r}.')
  if isinstance(value, (jax.Array, np.ndarray, np.generic)):
    dt = jnp.dtype(value.dtype)
    if (
        dt == jnp.bool_
        or jnp.issubdtype(dt, jnp.complexfloating)
        or jax.dtypes.issubdtype(dt, jax.dtypes.prng_key)
    ):
      raise ValueError(f'{name} must be a real scalar; got dtype {dt!r}.')


def _pcast_context(axes: frozenset[Any]) -> Any:
  """Returns an ``auto_pcast(True)`` context when needed by ``jax.random``."""
  auto_pcast = getattr(jax, 'auto_pcast', None)
  if (
      axes
      and auto_pcast is not None
      and not getattr(jax.config, 'jax_auto_pcast', True)
  ):
    return auto_pcast(True)
  return contextlib.nullcontext()


def _box_muller_normal(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    axes: frozenset[Any],
) -> jax.Array:
  """Samples standard normal noise via Box-Muller without ``erf_inv``.

  Using ``jax.random.uniform`` avoids JAX's ``erf_inv`` MLIR lowering path,
  which re-traces an internal comparison under the outer ``jax_auto_pcast``
  setting and raises VMA mismatches when ``auto_pcast(False)`` is active.

  Args:
    key: PRNG key array.
    shape: Output sample shape.
    dtype: Floating-point output dtype.
    axes: Active manual varying axes for VMA alignment.

  Returns:
    Standard normal ``jax.Array`` with shape ``shape`` and dtype ``dtype``.
  """
  compute_dtype = (
      dtype if dtype in (jnp.float32, jnp.float64) else jnp.dtype(jnp.float32)
  )
  k1, k2 = jax.random.split(key, 2)
  one = vma.ensure_varying(jnp.asarray(1.0, dtype=compute_dtype), axes)
  neg_two = vma.ensure_varying(jnp.asarray(-2.0, dtype=compute_dtype), axes)
  two_pi = vma.ensure_varying(
      jnp.asarray(2.0 * np.pi, dtype=compute_dtype), axes
  )
  # 1 - U with U in [0, 1) lies strictly in (0, 1], preventing log(0).
  u1 = one - jax.random.uniform(k1, shape, dtype=compute_dtype)
  u2 = jax.random.uniform(k2, shape, dtype=compute_dtype)
  z = jnp.sqrt(neg_two * jnp.log(u1)) * jnp.cos(two_pi * u2)
  return z.astype(dtype)


def sample_normal_vma(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    axes: frozenset[Any],
) -> jax.Array:
  """Samples standard normal noise safely under ``auto_pcast(False)``."""
  key_v = vma.ensure_varying(key, axes)
  with _pcast_context(axes):
    out = _box_muller_normal(key_v, shape, dtype, axes)
  return vma.ensure_varying(out, axes)


_sample_normal_vma = sample_normal_vma


def _sample_normal_pair_vma(
    key_a: jax.Array,
    key_b: jax.Array,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    axes: frozenset[Any],
) -> tuple[jax.Array, jax.Array]:
  """Samples two normal tensors via unbatched draws for PRNG consistency."""
  # Two unbatched draws guarantee bitwise agreement between `increment(a, b)`
  # and `evaluate(b) - evaluate(a)` across all JAX PRNGs (including rbg on TPU).
  return (
      sample_normal_vma(key_a, shape, dtype, axes),
      sample_normal_vma(key_b, shape, dtype, axes),
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class VirtualBrownianTree:
  r"""Deterministic O(1)-memory Brownian motion path on ``[t0, t1]``.

  Supports querying :math:`W_t - W_{t_0}` via :meth:`evaluate` and arbitrary
  increments :math:`W_{t_{\text{end}}} - W_{t_{\text{start}}}` via
  :meth:`increment` in :math:`O(\log((t_1 - t_0) / \text{tol}))` time and
  :math:`O(1)` memory.

  All queries are consistent regardless of evaluation order, making this object
  suitable for adaptive step-size SDE solvers (including rejected step
  refinements) and time-reversed continuous adjoint integration.

  Attributes:
    rng: Base JAX PRNG key (typed ``jax.random.key`` or legacy ``PRNGKey``).
    t0: Lower domain endpoint (scalar floating ``jax.Array``).
    t1: Upper domain endpoint (scalar floating ``jax.Array``, ``t1 > t0``).
    tol: Target leaf time resolution (scalar floating ``jax.Array``, ``tol >
      0``). Internally floored to ``(t1 - t0) * 2 ** (-nmant)`` (e.g.
      ``(t1 - t0) / 128`` in ``bfloat16``) so dyadic midpoints remain strictly
      representable in IEEE-754 arithmetic. Callers integrating an SDE with
      step size ``dt`` should keep ``tol <= dt``: with ``spline='sqrt'``, two
      queries inside the same leaf share one leaf normal ``z``, under-dispersing
      intra-leaf increment variance when ``b - a << leaf_width``.
    shape: Static trailing shape of each Brownian sample.
    dtype: Static floating output dtype of Brownian samples.
    spline: Static leaf interpolation mode: ``'sqrt'`` (exact marginal variance
      at all points inside a leaf, Kidger 2021) or ``'zero'`` (piecewise linear
      within a leaf).
  """

  rng: jax.Array
  t0: jax.Array
  t1: jax.Array
  tol: jax.Array
  shape: tuple[int, ...] = dataclasses.field(metadata={'static': True})
  dtype: jnp.dtype = dataclasses.field(metadata={'static': True})
  spline: SplineType = dataclasses.field(
      default='sqrt', metadata={'static': True}
  )

  @classmethod
  def create(
      cls,
      rng: jax.Array,
      t0: ArrayLike,
      t1: ArrayLike,
      tol: ArrayLike,
      *,
      shape: tuple[int, ...] = (),
      dtype: DTypeLike = jnp.float32,
      spline: SplineType = 'sqrt',
  ) -> Self:
    """Constructs and validates a ``VirtualBrownianTree`` on ``[t0, t1]``.

    Args:
      rng: Base JAX PRNG key (typed ``jax.random.key`` or legacy ``PRNGKey``).
      t0: Lower domain endpoint.
      t1: Upper domain endpoint strictly greater than ``t0``.
      tol: Positive leaf time resolution. Keep ``tol <= dt`` for SDE step size
        ``dt`` to avoid intra-leaf variance under-dispersion (internally floored
        at ``(t1 - t0) * 2 ** (-nmant)`` for the time dtype).
      shape: Trailing noise tensor shape. Defaults to ``()``.
      dtype: Floating-point output dtype. Defaults to ``jnp.float32``.
      spline: Leaf interpolation mode, either ``'sqrt'`` or ``'zero'``. Defaults
        to ``'sqrt'``.

    Returns:
      Validated ``VirtualBrownianTree`` instance.

    Raises:
      ValueError: If any argument fails type, domain, shape, or dtype checks.
    """
    if spline not in _VALID_SPLINES:
      raise ValueError(
          f'spline must be one of {sorted(_VALID_SPLINES)!r}; got {spline!r}.'
      )
    if not isinstance(shape, tuple) or any(
        isinstance(d, (bool, np.bool_))
        or not isinstance(d, (int, np.integer))
        or int(d) < 0
        for d in shape
    ):
      raise ValueError(
          f'shape must be a tuple of non-negative ints; got {shape!r}.'
      )
    shape_tuple = tuple(int(d) for d in shape)

    resolved_dtype = jnp.dtype(jax.dtypes.canonicalize_dtype(dtype))
    if not jnp.issubdtype(resolved_dtype, jnp.floating):
      raise ValueError(f'dtype must be a floating-point dtype; got {dtype!r}.')

    rng_arr = rng if isinstance(rng, jax.Array) else jnp.asarray(rng)
    is_typed_key = jax.dtypes.issubdtype(rng_arr.dtype, jax.dtypes.prng_key)
    is_legacy_key = (
        rng_arr.dtype == jnp.uint32
        and rng_arr.ndim == 1
        and rng_arr.shape[0] >= 2
    )
    if is_typed_key:
      if rng_arr.ndim != 0:
        raise ValueError(
            'rng must be a single JAX PRNG key (use jax.vmap for batched'
            f' keys); got shape {rng_arr.shape!r}.'
        )
    elif not is_legacy_key:
      raise ValueError(
          'rng must be a single JAX PRNG key; got dtype'
          f' {rng_arr.dtype!r} and shape {rng_arr.shape!r}.'
      )

    _validate_real_scalar('t0', t0)
    _validate_real_scalar('t1', t1)
    _validate_real_scalar('tol', tol)

    time_dtype = _resolve_time_dtype(t0, t1, tol)
    t0_arr = _cast_array(t0, time_dtype)
    t1_arr = _cast_array(t1, time_dtype)
    tol_arr = _cast_array(tol, time_dtype)

    if t0_arr.ndim != 0 or t1_arr.ndim != 0 or tol_arr.ndim != 0:
      raise ValueError(
          't0, t1, and tol must be scalars; got shapes '
          f'{t0_arr.shape!r}, {t1_arr.shape!r}, {tol_arr.shape!r}.'
      )

    if not isinstance(t0_arr, jax.core.Tracer) and not isinstance(
        t1_arr, jax.core.Tracer
    ):
      t0_f = float(np.asarray(t0_arr))
      t1_f = float(np.asarray(t1_arr))
      if not (np.isfinite(t0_f) and np.isfinite(t1_f)) or t0_f >= t1_f:
        raise ValueError(
            f'Expected finite t0 < t1; got t0={t0_f!r}, t1={t1_f!r}.'
        )
    if not isinstance(tol_arr, jax.core.Tracer):
      tol_f = float(np.asarray(tol_arr))
      if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f'tol must be positive and finite; got {tol_f!r}.')

    return cls(
        rng=rng_arr,
        t0=t0_arr,
        t1=t1_arr,
        tol=tol_arr,
        shape=shape_tuple,
        dtype=resolved_dtype,
        spline=spline,
    )

  def _setup_query(self, *times: ArrayLike) -> tuple[
      tuple[jax.Array, ...],
      jax.Array,
      jax.Array,
      jax.Array,
      jax.Array,
      jnp.dtype,
      jnp.dtype,
      frozenset[Any],
  ]:
    """Normalizes query times and initializes root Brownian tree state."""
    t_dtype = self.t0.dtype
    w_dtype = self.dtype

    t_arrays: list[jax.Array] = []
    for idx, t in enumerate(times):
      _validate_real_scalar(f'time[{idx}]', t)
      arr = lax.stop_gradient(_cast_array(t, t_dtype))
      if arr.ndim != 0:
        raise ValueError(
            'VirtualBrownianTree queries require scalar times (use jax.vmap'
            f' for batched queries); got shape {arr.shape!r}.'
        )
      t_arrays.append(arr)

    t0 = lax.stop_gradient(self.t0)
    t1 = lax.stop_gradient(self.t1)
    tol = lax.stop_gradient(self.tol)

    axes = vma.union_varying_axes(self.rng, t0, t1, tol, *t_arrays)
    rng_v = vma.ensure_varying(self.rng, axes)
    t0_v = vma.ensure_varying(t0, axes)
    t1_v = vma.ensure_varying(t1, axes)
    tol_v = vma.ensure_varying(tol, axes)

    zero_t = vma.ensure_varying(jnp.zeros((), dtype=t_dtype), axes)
    one_t = vma.ensure_varying(jnp.ones((), dtype=t_dtype), axes)
    span = t1_v - t0_v

    norm_times = tuple(
        jnp.clip((vma.ensure_varying(t_arr, axes) - t0_v) / span, zero_t, one_t)
        for t_arr in t_arrays
    )

    min_su_val = float(np.ldexp(1.0, -int(jnp.finfo(t_dtype).nmant)))
    min_su = vma.ensure_varying(jnp.asarray(min_su_val, dtype=t_dtype), axes)
    eff_tol = jnp.maximum(tol_v / span, min_su)

    zero_u32 = vma.ensure_varying(jnp.uint32(0), axes)
    one_u32 = vma.ensure_varying(jnp.uint32(1), axes)
    root_w_key = jax.random.fold_in(rng_v, zero_u32)
    root_tree_key = jax.random.fold_in(rng_v, one_u32)
    w_01 = _sample_normal_vma(root_w_key, self.shape, w_dtype, axes)

    return (
        norm_times,
        span,
        eff_tol,
        w_01,
        root_tree_key,
        t_dtype,
        w_dtype,
        axes,
    )

  def _leaf_bridge_std(
      self,
      r: jax.Array,
      s: jax.Array,
      su: jax.Array,
      t_dtype: jnp.dtype,
      axes: frozenset[Any],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes leaf offsets ``(sr, ru)`` and bridge standard deviation."""
    zero_t = vma.ensure_varying(jnp.zeros((), dtype=t_dtype), axes)
    sr = jnp.clip(r - s, zero_t, su)
    ru = jnp.maximum(su - sr, zero_t)
    # Divide before multiplying to avoid squaring tiny `su` values.
    bridge_var = jnp.maximum(sr * (ru / su), zero_t)
    return sr, ru, jnp.sqrt(bridge_var)

  def evaluate(self, t: ArrayLike) -> jax.Array:
    r"""Evaluates :math:`W_t - W_{t_0}` at scalar time ``t``.

    Args:
      t: Scalar evaluation time (clamped to ``[t0, t1]``).

    Returns:
      ``jax.Array`` of shape ``self.shape`` and dtype ``self.dtype``.
    """
    (r,), span, eff_tol, w_01, root_tree_key, t_dtype, w_dtype, axes = (
        self._setup_query(t)
    )
    zero_t = vma.ensure_varying(jnp.zeros((), dtype=t_dtype), axes)
    one_t = vma.ensure_varying(jnp.ones((), dtype=t_dtype), axes)
    half_t = vma.ensure_varying(jnp.asarray(0.5, dtype=t_dtype), axes)
    half_w = vma.ensure_varying(jnp.asarray(0.5, dtype=w_dtype), axes)
    zero_w = vma.ensure_varying(jnp.zeros(self.shape, dtype=w_dtype), axes)
    tag_mid = vma.ensure_varying(jnp.uint32(0), axes)
    tag_left = vma.ensure_varying(jnp.uint32(1), axes)
    tag_right = vma.ensure_varying(jnp.uint32(2), axes)

    def _cond(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
      _, su, _, _, _ = carry
      return su > eff_tol

    def _body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
      s, su, acc, w_su, key = carry
      st = half_t * su
      t_mid = s + st
      z_mid = _sample_normal_vma(
          jax.random.fold_in(key, tag_mid), self.shape, w_dtype, axes
      )
      std_mid = (half_t * jnp.sqrt(su)).astype(w_dtype)
      half_inc = half_w * w_su
      delta = std_mid * z_mid
      w_st = half_inc + delta
      w_tu = half_inc - delta
      go_right = r > t_mid
      s_next = vma.safe_where(go_right, t_mid, s)
      acc_next = vma.safe_where(go_right, acc + w_st, acc)
      w_su_next = vma.safe_where(go_right, w_tu, w_st)
      child_tag = vma.safe_where(go_right, tag_right, tag_left)
      key_next = jax.random.fold_in(key, child_tag)
      return s_next, st, acc_next, w_su_next, key_next

    s_f, su_f, acc_f, w_su_f, key_f = lax.while_loop(
        _cond, _body, (zero_t, one_t, zero_w, w_01, root_tree_key)
    )
    sr, _, bridge_std = self._leaf_bridge_std(r, s_f, su_f, t_dtype, axes)
    leaf_val = (sr / su_f).astype(w_dtype) * w_su_f
    if self.spline == 'sqrt':
      z_leaf = _sample_normal_vma(
          jax.random.fold_in(key_f, tag_mid), self.shape, w_dtype, axes
      )
      leaf_val = leaf_val + bridge_std.astype(w_dtype) * z_leaf
    scale_w = vma.ensure_varying(jnp.sqrt(span).astype(w_dtype), axes)
    return scale_w * (acc_f + leaf_val)

  def increment(self, t_start: ArrayLike, t_end: ArrayLike) -> jax.Array:
    r"""Evaluates :math:`W_{t_{\text{end}}} - W_{t_{\text{start}}}` via LCA.

    Tracks both endpoints in a single top-down dyadic bisection loop: while they
    share an ancestor interval no accumulator updates occur, and after splitting
    at their lowest common ancestor (LCA) both branches accumulate sub-interval
    increments directly toward the LCA midpoint. This eliminates :math:`O(1)`
    cancellation even when ``[t_start, t_end]`` is tiny or straddles an interior
    dyadic midpoint, guarantees exact antisymmetry
    ``increment(b, a) == -increment(a, b)`` and ``increment(t, t) == 0``, and
    matches ``evaluate(t_end) - evaluate(t_start)``.

    Args:
      t_start: Scalar interval start time (clamped to ``[t0, t1]``).
      t_end: Scalar interval end time (clamped to ``[t0, t1]``).

    Returns:
      ``jax.Array`` of shape ``self.shape`` and dtype ``self.dtype``.
    """
    (r_a, r_b), span, eff_tol, w_01, root_tree_key, t_dtype, w_dtype, axes = (
        self._setup_query(t_start, t_end)
    )
    zero_t = vma.ensure_varying(jnp.zeros((), dtype=t_dtype), axes)
    one_t = vma.ensure_varying(jnp.ones((), dtype=t_dtype), axes)
    half_t = vma.ensure_varying(jnp.asarray(0.5, dtype=t_dtype), axes)
    half_w = vma.ensure_varying(jnp.asarray(0.5, dtype=w_dtype), axes)
    zero_w = vma.ensure_varying(jnp.zeros(self.shape, dtype=w_dtype), axes)
    tag_mid = vma.ensure_varying(jnp.uint32(0), axes)
    tag_left = vma.ensure_varying(jnp.uint32(1), axes)
    tag_right = vma.ensure_varying(jnp.uint32(2), axes)
    true_b = vma.ensure_varying(jnp.asarray(True, dtype=jnp.bool_), axes)

    reversed_order = r_a > r_b
    lo = vma.safe_where(reversed_order, r_b, r_a)
    hi = vma.safe_where(reversed_order, r_a, r_b)

    def _cond(
        carry: tuple[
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
      _, _, su, _, _, _, _, _, _ = carry
      return (su > eff_tol) & (lo < hi)

    def _body(
        carry: tuple[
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
      s_lo, s_hi, su, acc, w_su_lo, w_su_hi, key_lo, key_hi, same_node = carry
      st = half_t * su
      mid_lo = s_lo + st
      mid_hi = s_hi + st
      std_mid = (half_t * jnp.sqrt(su)).astype(w_dtype)

      z_lo, z_hi = _sample_normal_pair_vma(
          jax.random.fold_in(key_lo, tag_mid),
          jax.random.fold_in(key_hi, tag_mid),
          self.shape,
          w_dtype,
          axes,
      )
      half_lo = half_w * w_su_lo
      delta_lo = std_mid * z_lo
      w_lo_l = half_lo + delta_lo
      w_lo_r = half_lo - delta_lo

      half_hi = half_w * w_su_hi
      delta_hi = std_mid * z_hi
      w_hi_l = half_hi + delta_hi
      w_hi_r = half_hi - delta_hi

      lo_right = lo > mid_lo
      hi_right = hi > mid_hi

      add_lo = vma.safe_where((~same_node) & (~lo_right), w_lo_r, zero_w)
      add_hi = vma.safe_where((~same_node) & hi_right, w_hi_l, zero_w)
      acc_next = acc + add_lo + add_hi
      same_next = same_node & (lo_right == hi_right)

      s_lo_next = vma.safe_where(lo_right, mid_lo, s_lo)
      w_su_lo_next = vma.safe_where(lo_right, w_lo_r, w_lo_l)
      key_lo_next = jax.random.fold_in(
          key_lo, vma.safe_where(lo_right, tag_right, tag_left)
      )

      s_hi_next = vma.safe_where(hi_right, mid_hi, s_hi)
      w_su_hi_next = vma.safe_where(hi_right, w_hi_r, w_hi_l)
      key_hi_next = jax.random.fold_in(
          key_hi, vma.safe_where(hi_right, tag_right, tag_left)
      )
      return (
          s_lo_next,
          s_hi_next,
          st,
          acc_next,
          w_su_lo_next,
          w_su_hi_next,
          key_lo_next,
          key_hi_next,
          same_next,
      )

    init_carry = (
        zero_t,
        zero_t,
        one_t,
        zero_w,
        w_01,
        w_01,
        root_tree_key,
        root_tree_key,
        true_b,
    )
    (
        s_lo_f,
        s_hi_f,
        su_f,
        acc_f,
        w_su_lo_f,
        w_su_hi_f,
        key_lo_f,
        key_hi_f,
        same_f,
    ) = lax.while_loop(_cond, _body, init_carry)

    sr_lo, ru_lo, std_lo = self._leaf_bridge_std(
        lo, s_lo_f, su_f, t_dtype, axes
    )
    sr_hi, _, std_hi = self._leaf_bridge_std(hi, s_hi_f, su_f, t_dtype, axes)

    lin_same = ((sr_hi - sr_lo) / su_f).astype(w_dtype) * w_su_lo_f
    lin_split = (ru_lo / su_f).astype(w_dtype) * w_su_lo_f + (
        sr_hi / su_f
    ).astype(w_dtype) * w_su_hi_f
    leaf_inc = vma.safe_where(same_f, lin_same, lin_split)

    if self.spline == 'sqrt':
      z_lo_leaf, z_hi_leaf = _sample_normal_pair_vma(
          jax.random.fold_in(key_lo_f, tag_mid),
          jax.random.fold_in(key_hi_f, tag_mid),
          self.shape,
          w_dtype,
          axes,
      )
      bridge_same = (std_hi - std_lo).astype(w_dtype) * z_lo_leaf
      bridge_split = (
          std_hi.astype(w_dtype) * z_hi_leaf
          - std_lo.astype(w_dtype) * z_lo_leaf
      )
      leaf_inc = leaf_inc + vma.safe_where(same_f, bridge_same, bridge_split)

    norm_inc = acc_f + leaf_inc
    pos_one_w = vma.ensure_varying(jnp.ones((), dtype=w_dtype), axes)
    neg_one_w = vma.ensure_varying(jnp.asarray(-1.0, dtype=w_dtype), axes)
    sign_w = vma.safe_where(reversed_order, neg_one_w, pos_one_w)
    scale_w = vma.ensure_varying(jnp.sqrt(span).astype(w_dtype), axes)
    signed_inc = sign_w * scale_w * norm_inc
    return vma.safe_where(lo == hi, zero_w, signed_inc)

  def __call__(
      self, t_start: ArrayLike, t_end: ArrayLike | None = None
  ) -> jax.Array:
    """Evaluates ``evaluate(t_start)`` or ``increment(t_start, t_end)``."""
    if t_end is None:
      return self.evaluate(t_start)
    return self.increment(t_start, t_end)
