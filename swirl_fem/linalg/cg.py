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

"""Preconditioned and distributed conjugate gradient linear solver."""

from collections.abc import Callable, Hashable, Mapping, Sequence
import functools
import math
import operator
from typing import Any, TypeAlias, TypeVar

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import vma

AxisName: TypeAlias = Hashable
_T = TypeVar('_T')


def _promote_inexact(dtypes: Sequence[jnp.dtype]) -> jnp.dtype:
  """Promotes ``dtypes`` to a common floating or complex ``jnp.dtype``."""
  if not dtypes:
    return jnp.dtype(jnp.float32)
  acc = jnp.dtype(dtypes[0])
  for dt in dtypes[1:]:
    cur = jnp.dtype(dt)
    if acc != cur:
      acc = jnp.dtype(np.promote_types(acc, cur))
  if not jnp.issubdtype(acc, jnp.inexact):
    acc = jnp.dtype(np.promote_types(np.dtype(acc), np.float32))
  return jax.dtypes.canonicalize_dtype(acc)


def _validate_nonneg_tol(name: str, val: float | jax.Array) -> None:
  """Validates that a concrete tolerance scalar is finite and non-negative."""
  if isinstance(val, jax.core.Tracer):
    return
  if (
      isinstance(val, (bool, np.bool_))
      or (isinstance(val, (np.ndarray, jax.Array)) and val.dtype == jnp.bool_)
      or not (math.isfinite(float(val)) and float(val) >= 0.0)
  ):
    raise ValueError(f'{name} must be finite and non-negative; got {val!r}.')


def _local_vdot_real(
    a: _T,
    b: _T,
    *,
    dot_fn: Callable[[jax.Array, jax.Array], jax.Array],
    dtype: jnp.dtype,
    real_dtype: jnp.dtype,
    vec_axes: frozenset[AxisName],
    scalar_axes: frozenset[AxisName],
) -> jax.Array:
  """Computes the unreduced real part of a PyTree inner product."""
  a_leaves = jax.tree.leaves(a)
  b_leaves = jax.tree.leaves(b)
  if not a_leaves:
    return vma.ensure_varying(jnp.zeros((), dtype=real_dtype), scalar_axes)
  products = [
      jnp.real(
          jnp.asarray(
              dot_fn(
                  vma.ensure_varying(x, vec_axes),
                  vma.ensure_varying(y, vec_axes),
              ),
              dtype=dtype,
          )
      ).astype(real_dtype)
      for x, y in zip(a_leaves, b_leaves, strict=True)
  ]
  return functools.reduce(operator.add, products)


def _vdot_real(
    a: _T,
    b: _T,
    *,
    dot_fn: Callable[[jax.Array, jax.Array], jax.Array],
    axis_name: AxisName | None,
    dtype: jnp.dtype,
    real_dtype: jnp.dtype,
    vec_axes: frozenset[AxisName],
    scalar_axes: frozenset[AxisName],
) -> jax.Array:
  """Computes the real part of a PyTree inner product with VMA alignment."""
  total = _local_vdot_real(
      a,
      b,
      dot_fn=dot_fn,
      dtype=dtype,
      real_dtype=real_dtype,
      vec_axes=vec_axes,
      scalar_axes=scalar_axes,
  )
  if axis_name is not None:
    total = lax.psum(
        vma.ensure_varying(total, (axis_name,)), axis_name=axis_name
    )
  return vma.ensure_varying(total, scalar_axes)


def _vdot_real_and_all_finite(
    a: _T,
    b: _T,
    check_tree: Any,
    *,
    dot_fn: Callable[[jax.Array, jax.Array], jax.Array],
    axis_name: AxisName | None,
    dtype: jnp.dtype,
    real_dtype: jnp.dtype,
    vec_axes: frozenset[AxisName],
    scalar_axes: frozenset[AxisName],
    zero: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Computes ``_vdot_real(a, b)`` and ``all_finite(check_tree)`` in one psum."""
  local_dot = _local_vdot_real(
      a,
      b,
      dot_fn=dot_fn,
      dtype=dtype,
      real_dtype=real_dtype,
      vec_axes=vec_axes,
      scalar_axes=scalar_axes,
  )
  check_leaves = jax.tree.leaves(check_tree)
  if not check_leaves:
    local_ok = jnp.bool_(True)
  else:
    local_ok = functools.reduce(
        operator.and_, [jnp.all(jnp.isfinite(leaf)) for leaf in check_leaves]
    )
  if axis_name is None:
    return (
        vma.ensure_varying(local_dot, scalar_axes),
        vma.ensure_varying(local_ok, scalar_axes),
    )
  reduce_axes = scalar_axes | frozenset({axis_name})
  packed = jnp.stack((
      vma.ensure_varying(local_dot, reduce_axes),
      vma.ensure_varying((~local_ok).astype(real_dtype), reduce_axes),
  ))
  reduced = lax.psum(packed, axis_name=axis_name)
  return (
      vma.ensure_varying(reduced[0], scalar_axes),
      vma.ensure_varying(reduced[1] == zero, scalar_axes),
  )


def cg(
    A: Callable[[_T], _T],  # pylint: disable=invalid-name
    b: _T,
    x0: _T | None = None,
    *,
    tol: float | jax.Array = 1e-5,
    atol: float | jax.Array = 0.0,
    maxiter: int | jax.Array | None = None,
    M: Callable[[_T], _T] | None = None,  # pylint: disable=invalid-name
    dot_fn: Callable[[jax.Array, jax.Array], jax.Array] = jnp.vdot,
    axis_name: AxisName | None = None,
) -> tuple[_T, Mapping[str, jax.Array]]:
  r"""Solves the symmetric positive (semi-)definite system ``A(x) = b`` via PCG.

  Extends ``jax.scipy.sparse.linalg.cg`` with:
    * Preconditioned residual termination ``<r_k, M(r_k)> <= max(tol^2 <b,
      M(b)>, atol^2)``, accommodating projection preconditioners ``M`` (such as
      direct-stiffness summation :math:`Q Q^T` or nullspace projection).
    * Distributed SPMD execution inside ``jax.shard_map(..., check_vma=True)``
      when ``axis_name`` is supplied, summing all inner products across
      ``axis_name`` with ``lax.psum`` so scalars (including the returned
      diagnostic leaves) are axis-invariant and iteration counts match
      single-device execution.
    * Exact preservation of input floating-point precision (``float32`` or
      ``float64``) and diagnostic reporting (final preconditioned squared
      residual and iteration count).

  Args:
    A: Linear callable computing ``A(x)`` on a PyTree ``x`` matching ``b``. For
      distributed FEM solves with ``M = mesh.exchange``, ``A`` maps continuous
      nodal vectors to unassembled nodal residuals.
    b: Right-hand-side PyTree of ``jax.Array`` leaves.
    x0: Optional initial guess PyTree matching ``b``. If ``None``, starts from
      all zeros.
    tol: Relative convergence tolerance on the ``M``-seminorm of the residual.
      Defaults to ``1e-5``.
    atol: Absolute convergence tolerance on the ``M``-seminorm of the residual.
      Defaults to ``0.0``.
    maxiter: Optional maximum number of iterations. If ``None``, defaults to
      ``10 * global_num_entries`` (matching SciPy).
    M: Optional symmetric positive semi-definite preconditioner or continuity
      projector mapping residuals to search-space vectors. If ``None``, uses the
      identity map.
    dot_fn: Leaf-level inner product ``(x, y) -> scalar``. Defaults to
      ``jnp.vdot``.
    axis_name: Optional hashable mesh axis name for distributed all-reduces via
      ``lax.psum``. If ``None``, runs on a single device.

  Returns:
    Tuple ``(x, info)`` where ``x`` is the converged (or final) iterate with the
    same PyTree structure and leaf dtypes as ``b``, and ``info`` is a mapping
    with scalar ``jax.Array`` keys ``'residual'`` (final ``<r, M(r)>``),
    ``'num_iterations'``, and ``'breakdown'`` (boolean indicating early exit on
    non-positive curvature or non-finite intermediate values; all invariant over
    ``axis_name`` when distributed).

  Raises:
    ValueError: If ``tol``, ``atol``, or ``maxiter`` is invalid, or if any of
      them varies along ``axis_name``.
  """
  _validate_nonneg_tol('tol', tol)
  _validate_nonneg_tol('atol', atol)
  param_axes = vma.union_varying_axes(tol, atol, maxiter)
  if axis_name is not None and axis_name in param_axes:
    raise ValueError(
        f'tol, atol, and maxiter must not vary along distributed axis'
        f' {axis_name!r}; got varying axes {sorted(param_axes, key=repr)!r}.'
    )
  precond: Callable[[_T], _T] = (lambda x: x) if M is None else M
  b_arr = jax.tree.map(jnp.asarray, b)
  b_leaves = jax.tree.leaves(b_arr)
  int32_max = int(np.iinfo(np.int32).max)
  resolved_maxiter: int | jax.Array
  if maxiter is None:
    local_size = sum(leaf.size for leaf in b_leaves)
    num_parts = 1 if axis_name is None else lax.axis_size(axis_name)
    resolved_maxiter = min(10 * local_size * num_parts, int32_max)
  else:
    if isinstance(maxiter, jax.core.Tracer):
      resolved_maxiter = maxiter
    else:
      if isinstance(maxiter, (bool, np.bool_)) or (
          isinstance(maxiter, (np.ndarray, jax.Array))
          and maxiter.dtype == jnp.bool_
      ):
        raise ValueError(
            f'maxiter must be an integer, not bool; got {maxiter!r}.'
        )
      maxiter_int = operator.index(maxiter)
      if maxiter_int < 0:
        raise ValueError(f'maxiter must be non-negative; got {maxiter!r}.')
      resolved_maxiter = min(maxiter_int, int32_max)

  def _zero_like_vma(leaf: jax.Array) -> jax.Array:
    return vma.ensure_matching_vma(
        jnp.zeros(leaf.shape, dtype=leaf.dtype), leaf
    )

  if x0 is None:
    init_raw: Any = jax.tree.map(_zero_like_vma, b_arr)
  else:
    init_raw = jax.tree.map(jnp.asarray, x0)
  in_dtype = _promote_inexact(
      [leaf.dtype for leaf in (*b_leaves, *jax.tree.leaves(init_raw))]
  )
  init_axes = vma.union_varying_axes(b_arr, init_raw) | param_axes

  def _cast_align(tree: Any, dt: jnp.dtype, axes: frozenset[AxisName]) -> Any:
    return jax.tree.map(
        lambda leaf: vma.ensure_varying(jnp.asarray(leaf, dtype=dt), axes), tree
    )

  b_work = _cast_align(b_arr, in_dtype, init_axes)
  init_x = _cast_align(init_raw, in_dtype, init_axes)
  ax0 = jax.tree.map(jnp.asarray, A(init_x))
  mid_dtype = _promote_inexact(
      [in_dtype, *[leaf.dtype for leaf in jax.tree.leaves(ax0)]]
  )
  mid_axes = init_axes | vma.union_varying_axes(ax0)
  r0_mid = jax.tree.map(
      operator.sub,
      _cast_align(b_work, mid_dtype, mid_axes),
      _cast_align(ax0, mid_dtype, mid_axes),
  )
  p0_raw = jax.tree.map(jnp.asarray, precond(r0_mid))
  dtype = _promote_inexact(
      [mid_dtype, *[leaf.dtype for leaf in jax.tree.leaves(p0_raw)]]
  )
  real_dtype = jnp.dtype(jnp.finfo(dtype).dtype)
  vec_axes = mid_axes | vma.union_varying_axes(p0_raw)
  scalar_axes = (
      vec_axes if axis_name is None else vec_axes - frozenset({axis_name})
  )

  b_work = _cast_align(b_work, dtype, vec_axes)
  init_x = _cast_align(init_x, dtype, vec_axes)
  r0 = _cast_align(r0_mid, dtype, vec_axes)
  p0 = _cast_align(p0_raw, dtype, vec_axes)

  vdot_fn = functools.partial(
      _vdot_real,
      dot_fn=dot_fn,
      axis_name=axis_name,
      dtype=dtype,
      real_dtype=real_dtype,
      vec_axes=vec_axes,
      scalar_axes=scalar_axes,
  )
  zero = vma.ensure_varying(jnp.zeros((), dtype=real_dtype), scalar_axes)
  one = vma.ensure_varying(jnp.ones((), dtype=real_dtype), scalar_axes)
  vdot_and_finite_fn = functools.partial(
      _vdot_real_and_all_finite,
      dot_fn=dot_fn,
      axis_name=axis_name,
      dtype=dtype,
      real_dtype=real_dtype,
      vec_axes=vec_axes,
      scalar_axes=scalar_axes,
      zero=zero,
  )

  mb = _cast_align(precond(b_work), dtype, vec_axes)
  bs = jnp.maximum(vdot_fn(b_work, mb), zero)
  tol_arr = vma.ensure_varying(jnp.asarray(tol, dtype=real_dtype), scalar_axes)
  atol_arr = vma.ensure_varying(
      jnp.asarray(atol, dtype=real_dtype), scalar_axes
  )
  tol2 = jnp.square(tol_arr)
  rel_tol2 = vma.mask_zeros(bs != zero, tol2) * vma.mask_zeros(
      tol2 != zero, bs
  )
  atol2 = jnp.maximum(rel_tol2, jnp.square(atol_arr))
  maxiter_arr = vma.ensure_varying(
      jnp.asarray(resolved_maxiter, dtype=jnp.int32), scalar_axes
  )
  step_zero = vma.ensure_varying(jnp.int32(0), scalar_axes)
  step_one = vma.ensure_varying(jnp.int32(1), scalar_axes)

  def _cond_fun(
      state: tuple[_T, _T, jax.Array, _T, jax.Array, jax.Array],
  ) -> jax.Array:
    _, _, gamma, _, step, broken = state
    return (~broken) & (gamma > atol2) & (step < maxiter_arr)

  def _body_fun(
      state: tuple[_T, _T, jax.Array, _T, jax.Array, jax.Array],
  ) -> tuple[_T, _T, jax.Array, _T, jax.Array, jax.Array]:
    x, r, gamma, p, step, _ = state
    ap = _cast_align(A(p), dtype, vec_axes)
    curvature = vdot_fn(p, ap)
    cur_broken = (curvature <= zero) | (~jnp.isfinite(curvature))
    safe_curvature = vma.safe_where(~cur_broken, curvature, one)
    alpha_raw = gamma / safe_curvature
    alpha_broken = cur_broken | (~jnp.isfinite(alpha_raw))
    alpha = vma.safe_where(~alpha_broken, alpha_raw, zero)
    alpha_vec = vma.ensure_varying(alpha.astype(dtype), vec_axes)
    alpha_ok_vec = vma.ensure_varying(~alpha_broken, vec_axes)
    ap_safe = jax.tree.map(lambda a: vma.mask_zeros(alpha_ok_vec, a), ap)

    scale_alpha = functools.partial(operator.mul, alpha_vec)
    x_cand = jax.tree.map(operator.add, x, jax.tree.map(scale_alpha, p))
    r_cand = jax.tree.map(operator.sub, r, jax.tree.map(scale_alpha, ap_safe))
    z_cand = _cast_align(precond(r_cand), dtype, vec_axes)
    gamma_cand, x_cand_finite = vdot_and_finite_fn(r_cand, z_cand, x_cand)
    safe_gamma = vma.safe_where(gamma != zero, gamma, one)
    beta_raw = gamma_cand / safe_gamma
    is_broken = (
        alpha_broken
        | (~x_cand_finite)
        | (~jnp.isfinite(gamma_cand))
        | (~jnp.isfinite(beta_raw))
    )
    beta = vma.safe_where(~is_broken & (gamma != zero), beta_raw, zero)
    beta_vec = vma.ensure_varying(beta.astype(dtype), vec_axes)
    scale_beta = functools.partial(operator.mul, beta_vec)
    p_cand = jax.tree.map(operator.add, z_cand, jax.tree.map(scale_beta, p))

    is_broken_vec = vma.ensure_varying(is_broken, vec_axes)
    x_next = jax.tree.map(
        lambda prev, cand: vma.safe_where(is_broken_vec, prev, cand), x, x_cand
    )
    r_next = jax.tree.map(
        lambda prev, cand: vma.safe_where(is_broken_vec, prev, cand), r, r_cand
    )
    gamma_next = vma.safe_where(is_broken, gamma, gamma_cand)
    p_next = jax.tree.map(
        lambda prev, cand: vma.safe_where(is_broken_vec, prev, cand), p, p_cand
    )
    return x_next, r_next, gamma_next, p_next, step + step_one, is_broken

  gamma0, init_x_finite = vdot_and_finite_fn(r0, p0, init_x)
  init_broken = vma.ensure_varying(
      (~jnp.isfinite(gamma0)) | (~jnp.isfinite(atol2)) | (~init_x_finite),
      scalar_axes,
  )
  initial_state = (init_x, r0, gamma0, p0, step_zero, init_broken)
  x_final, _, final_gamma, _, num_iters, broken = lax.while_loop(
      _cond_fun, _body_fun, initial_state
  )
  info: dict[str, jax.Array] = {
      'residual': final_gamma,
      'num_iterations': num_iters,
      'breakdown': broken,
  }
  return x_final, info


def implicit_symmetric_cg(
    matvec: Callable[[Any, jax.Array], jax.Array],
    precond: Callable[[Any, jax.Array], jax.Array] | None,
    tol: float | jax.Array,
    atol: float | jax.Array,
    axis_name: AxisName | None,
    rhs: jax.Array,
    op_args: Any,
    rhs_proj: Callable[[Any, jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, Mapping[str, jax.Array]]:
  """Solves symmetric/Hermitian ``matvec(op_args, x) = rhs`` via implicit CG.

  Supports forward-mode (``jax.jvp``), reverse-mode (``jax.grad``), and
  higher-order (``jax.hessian``) automatic differentiation on both single-device
  and distributed ``jax.shard_map(..., check_vma=True)`` meshes (including under
  ``jax.auto_pcast(False)``) via ``jax.lax.custom_linear_solve(...,
  has_aux=True)`` while preserving exact single-solve diagnostic output ``info``
  (``'residual'``, ``'num_iterations'``, and ``'breakdown'``). Uses
  ``symmetric=True`` for real symmetric operators and a conjugated Hermitian
  ``transpose_solve`` (``A^T y = conj(A) y = g => y = conj(A^{-1} conj(g))``)
  for complex Hermitian operators. For positive semi-definite systems (e.g. pure
  Neumann/periodic Poisson or the incompressible pressure Schur complement),
  pass ``rhs_proj`` removing the nullspace component from ``rhs``, forward
  tangents, and adjoint cotangents before Krylov iterations to prevent
  floating-point nullspace drift (Kaasschieter 1988) while preserving exact
  symmetry ``G == G^T``.

  Args:
    matvec: Pure callable ``(op_args, x) -> A(x)`` representing a real symmetric
      or complex Hermitian positive (semi-)definite linear operator.
    precond: Optional pure callable ``(op_args, r) -> M(r)`` applying an
      SPD/HPD preconditioner or symmetric continuity/nullspace projector.
    tol: Relative CG residual tolerance.
    atol: Absolute CG residual tolerance.
    axis_name: Optional mesh axis name for distributed inner-product reductions.
    rhs: Right-hand-side ``jax.Array``.
    op_args: Explicit PyTree of operator and preconditioner data.
    rhs_proj: Optional pure topological projector ``(op_args, b) -> b_perp``
      satisfying ``M(b_perp) == M(b)`` and removing components in ``ker(A)``
      prior to forward and tangent/adjoint CG solves.

  Returns:
    Tuple ``(solution, info)`` matching ``cg``.

  Raises:
    ValueError: If ``tol`` or ``atol`` is invalid or varies along ``axis_name``.
  """
  _validate_nonneg_tol('tol', tol)
  _validate_nonneg_tol('atol', atol)
  param_axes = vma.union_varying_axes(tol, atol)
  if axis_name is not None and axis_name in param_axes:
    raise ValueError(
        f'tol and atol must not vary along distributed axis {axis_name!r};'
        f' got varying axes {sorted(param_axes, key=repr)!r}.'
    )
  rhs_arr = rhs if isinstance(rhs, jax.Array) else jnp.asarray(rhs)

  def _align_op_leaf(leaf: Any, axes: frozenset[AxisName]) -> Any:
    if not axes:
      return leaf
    arr = leaf if isinstance(leaf, jax.Array) else jnp.asarray(leaf)
    if jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key):
      return arr
    return vma.ensure_varying(arr, axes)

  target_axes = vma.union_varying_axes(rhs_arr, op_args) | param_axes
  sol_dtype = _promote_inexact([rhs_arr.dtype])

  def _align_probe(
      axes: frozenset[AxisName], dt: jnp.dtype
  ) -> tuple[jax.Array, Any]:
    return (
        vma.ensure_varying(rhs_arr.astype(dt), axes),
        jax.tree.map(lambda leaf: _align_op_leaf(leaf, axes), op_args),
    )

  rhs_probe, op_args_probe = _align_probe(target_axes, sol_dtype)
  for stage_fn in (rhs_proj, matvec, precond):
    if stage_fn is None:
      continue
    sample = jax.eval_shape(
        functools.partial(stage_fn, op_args_probe), rhs_probe
    )
    next_axes = target_axes | vma.union_varying_axes(sample)
    next_dtype = _promote_inexact([sol_dtype, sample.dtype])
    if next_axes != target_axes or next_dtype != sol_dtype:
      target_axes = next_axes
      sol_dtype = next_dtype
      rhs_probe, op_args_probe = _align_probe(target_axes, sol_dtype)
  rhs_aligned, op_args_v = rhs_probe, op_args_probe
  tol_aligned: float | jax.Array = (
      vma.ensure_varying(tol, target_axes)
      if isinstance(tol, jax.Array)
      else tol
  )
  atol_aligned: float | jax.Array = (
      vma.ensure_varying(atol, target_axes)
      if isinstance(atol, jax.Array)
      else atol
  )
  precond_fn = (
      None if precond is None else functools.partial(precond, op_args_v)
  )

  def _aligned_matvec(x: jax.Array) -> jax.Array:
    return vma.ensure_varying(
        jnp.asarray(matvec(op_args_v, x), dtype=sol_dtype), target_axes
    )

  def _solve(b_vec: jax.Array) -> tuple[jax.Array, Mapping[str, jax.Array]]:
    if rhs_proj is None:
      b_use = b_vec
    else:
      b_use = vma.ensure_varying(
          jnp.asarray(rhs_proj(op_args_v, b_vec), dtype=sol_dtype),
          target_axes,
      )
    if axis_name is not None and axis_name in target_axes:
      tol_use: float | jax.Array = (
          lax.pmax(tol_aligned, axis_name=axis_name)
          if isinstance(tol_aligned, jax.Array)
          else tol_aligned
      )
      atol_use: float | jax.Array = (
          lax.pmax(atol_aligned, axis_name=axis_name)
          if isinstance(atol_aligned, jax.Array)
          else atol_aligned
      )
    else:
      tol_use = tol_aligned
      atol_use = atol_aligned
    sol, info = cg(
        _aligned_matvec,
        b_use,
        M=precond_fn,
        tol=tol_use,
        atol=atol_use,
        axis_name=axis_name,
    )
    info_aligned: dict[str, jax.Array] = {
        'residual': vma.ensure_varying(info['residual'], target_axes),
        'num_iterations': vma.ensure_varying(
            info['num_iterations'], target_axes
        ),
        'breakdown': vma.ensure_varying(info['breakdown'], target_axes),
    }
    return vma.ensure_varying(sol, target_axes), info_aligned

  if jnp.issubdtype(sol_dtype, jnp.complexfloating):

    def _transpose_solve(
        unused_vecmat: Callable[[jax.Array], jax.Array], b_vec: jax.Array
    ) -> tuple[jax.Array, Mapping[str, jax.Array]]:
      sol_conj, info_conj = _solve(jnp.conj(b_vec))
      return jnp.conj(sol_conj), info_conj

    sol_out, info_v = lax.custom_linear_solve(
        _aligned_matvec,
        rhs_aligned,
        solve=lambda _mv, b_vec: _solve(b_vec),
        transpose_solve=_transpose_solve,
        symmetric=False,
        has_aux=True,
    )
  else:
    sol_out, info_v = lax.custom_linear_solve(
        _aligned_matvec,
        rhs_aligned,
        solve=lambda _mv, b_vec: _solve(b_vec),
        symmetric=True,
        has_aux=True,
    )
  if axis_name is not None and axis_name in target_axes:
    info_out: dict[str, jax.Array] = {
        'residual': lax.pmax(info_v['residual'], axis_name=axis_name),
        'num_iterations': lax.pmax(
            info_v['num_iterations'], axis_name=axis_name
        ),
        'breakdown': lax.pmax(
            info_v['breakdown'].astype(jnp.int32), axis_name=axis_name
        ).astype(jnp.bool_),
    }
    return sol_out, info_out
  return sol_out, info_v
