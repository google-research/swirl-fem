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

"""Tests for single-device and distributed preconditioned CG."""

import contextlib
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import jit_distributed
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import gather_scatter
from swirl_fem.linalg.cg import cg
from swirl_fem.linalg.cg import implicit_symmetric_cg

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class CgTest(parameterized.TestCase):

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_cg_ndarray_preserves_dtype(self, dtype: jnp.dtype) -> None:
    matvec = lambda x: jnp.asarray(2.0, dtype=x.dtype) * x
    b = jnp.arange(9, dtype=dtype).reshape((3, 3))
    actual, info = cg(matvec, b)
    self.assertEqual(actual.dtype, dtype)
    self.assertEqual(info['residual'].dtype, dtype)
    np.testing.assert_allclose(b / 2, actual, rtol=1e-6)

  def test_cg_pytree(self) -> None:
    matvec = lambda x: {
        'a': x['a'] + 0.5 * x['b'],
        'b': 0.5 * x['a'] + x['b'],
    }
    b = jax.tree.map(jnp.asarray, {'a': 1.0, 'b': -4.0})
    actual, _ = cg(matvec, b)
    self.assertEqual({'a', 'b'}, actual.keys())
    self.assertAlmostEqual(4.0, float(actual['a']), places=6)
    self.assertAlmostEqual(-6.0, float(actual['b']), places=6)

  def test_preconditioner(self) -> None:
    # 2 * x[0] = 1, 0 * x[1] = 2 is solvable on range(M) with M(x) = [x[0], 0].
    matvec = lambda x: jnp.array([2.0 * x[0], 0.0 * x[1]])
    b = 1.0 + jnp.arange(2.0)
    precond = lambda x: jnp.array([x[0], 0.0])
    actual, _ = cg(matvec, b, M=precond)
    np.testing.assert_allclose(np.array([0.5, 0.0]), actual)

  def test_distributed_cg_matches_single_device_tridiagonal(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # 8-element 1D chain (9 global nodes, 7 interior DOFs) across 4 partitions,
    # solving the assembled SPD tridiagonal system (-Delta + I) u = b.
    node_indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.int32
    )
    gather_indices, _ = gather_scatter.get_exchange_indices(node_indices)
    local_k = jnp.array([[1.5, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 1.5]])
    # Assemble global 9x9 reference matrix.
    global_k = np.zeros((9, 9), dtype=np.float64)
    for part_nodes in node_indices:
      global_k[np.ix_(part_nodes, part_nodes)] += np.asarray(local_k)
    b_local = np.arange(1, 13, dtype=np.float64).reshape((4, 3))
    b_global = np.zeros((9,), dtype=np.float64)
    for p, part_nodes in enumerate(node_indices):
      b_global[part_nodes] += b_local[p]
    expected_global, ref_info = cg(
        lambda u: jnp.asarray(global_k) @ u,
        jnp.asarray(b_global),
        tol=1e-12,
    )

    mesh = make_mesh((_NUM_DEVICES,), ('i',))
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def solve_local(
        rhs: jax.Array, gather_idx: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
      exch = lambda v: gather_scatter.exchange(v, gather_idx, axis_name='i')
      sol, info = cg(
          lambda v: vma.ensure_matching_vma(local_k, v) @ v,
          rhs,
          M=exch,
          tol=1e-12,
          axis_name='i',
      )
      return sol, dict(info)

    solve_dist = jit_distributed(
        solve_local,
        mesh,
        'i',
        out_specs=(
            part,
            {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
        ),
    )
    u_dist, dist_info = solve_dist(b_local, gather_indices)
    expected_sharding = sharding.NamedSharding(mesh, part)
    self.assertTrue(
        u_dist.sharding.is_equivalent_to(expected_sharding, u_dist.ndim)
    )
    self.assertEqual(
        int(dist_info['num_iterations']), int(ref_info['num_iterations'])
    )
    np.testing.assert_allclose(
        np.asarray(u_dist),
        np.asarray(expected_global)[node_indices],
        atol=1e-11,
    )

  def test_cg_integer_narrow_complex_and_no_auto_pcast(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # Integer RHS promotes cleanly to float even under strict dtype promotion.
    b_int = jnp.array([2, 6, 10], dtype=jnp.int32)
    x_int, info_int = cg(
        lambda v: jnp.asarray(2.0, dtype=v.dtype) * v, b_int, tol=1e-6
    )
    self.assertTrue(jnp.issubdtype(x_int.dtype, jnp.floating))
    self.assertTrue(jnp.issubdtype(info_int['residual'].dtype, jnp.floating))
    np.testing.assert_allclose(np.asarray(x_int), [1.0, 3.0, 5.0], atol=1e-5)

    # Narrow b (float16) with float32 operator promotes carry cleanly.
    b_f16 = jnp.array([3.0, 9.0], dtype=jnp.float16)
    x_up, _ = cg(
        lambda v: jnp.float32(3.0) * v.astype(jnp.float32), b_f16, tol=1e-5
    )
    self.assertEqual(x_up.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(x_up), [1.0, 3.0], atol=1e-5)

    # Complex Hermitian positive-definite system solves with real residual.
    c_dtype = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64
    hpd = jnp.array(
        [[4.0 + 0.0j, 1.0 - 1.0j], [1.0 + 1.0j, 3.0 + 0.0j]], dtype=c_dtype
    )
    x_true = jnp.array([1.0 + 2.0j, -0.5 + 1.0j], dtype=c_dtype)
    b_c = hpd @ x_true
    x_c, info_c = cg(lambda v: hpd @ v, b_c, tol=1e-6)
    self.assertEqual(x_c.dtype, c_dtype)
    self.assertTrue(jnp.issubdtype(info_c['residual'].dtype, jnp.floating))
    np.testing.assert_allclose(np.asarray(x_c), np.asarray(x_true), atol=1e-5)

    # Per-shard (axis_name=None) and distributed CG under `auto_pcast(False)`.
    mesh = make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()
    rhs = np.arange(1.0, _NUM_DEVICES * 2 + 1.0, dtype=np.float32).reshape(
        _NUM_DEVICES, 2
    )
    with set_test_device_count.disable_auto_pcast():
      quadruple = lambda v: (v + v) + (v + v)
      per_shard = jit_distributed(
          lambda r: cg(quadruple, r, tol=1e-6)[0],
          mesh,
          'i',
      )
      np.testing.assert_allclose(np.asarray(per_shard(rhs)), 0.25 * rhs)

      dist_solve = jit_distributed(
          lambda r: cg(quadruple, r, tol=1e-6, axis_name='i'),
          mesh,
          'i',
          out_specs=(
              part,
              {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
          ),
      )
      u_d, info_d = dist_solve(rhs)
      np.testing.assert_allclose(np.asarray(u_d), 0.25 * rhs, atol=1e-6)
      self.assertLessEqual(float(info_d['residual']), 1e-10)

      # bfloat16 preserves dtype cleanly under strict promotion.
      b_bf16 = jnp.array([2.0, 4.0], dtype=jnp.bfloat16)
      x_bf16, _ = cg(lambda v: v + v, b_bf16, tol=1e-2)
      self.assertEqual(x_bf16.dtype, jnp.bfloat16)
      np.testing.assert_allclose(
          np.asarray(x_bf16, dtype=np.float32), [1.0, 2.0], atol=2e-2
      )

      # implicit_symmetric_cg all-reduces cotangent when `rhs` is replicated.
      def _rep_rhs_loss(r_rep: jax.Array, diag_s: jax.Array) -> jax.Array:
        mv = lambda d, v: d * vma.ensure_matching_vma(v, d)
        sol, _ = implicit_symmetric_cg(mv, None, 1e-6, 0.0, 'i', r_rep, diag_s)
        return jax.lax.psum(jnp.sum(sol), axis_name='i')

      grad_rep = jit_distributed(
          jax.grad(_rep_rhs_loss, argnums=(0, 1)),
          mesh,
          'i',
          in_specs=(rep, part),
          out_specs=(rep, part),
      )
      g_r, g_d = grad_rep(np.ones((2,), dtype=np.float32), rhs)
      np.testing.assert_allclose(
          np.asarray(g_r), np.sum(1.0 / rhs, axis=0), rtol=1e-5
      )
      np.testing.assert_allclose(np.asarray(g_d), -1.0 / (rhs**2), rtol=1e-5)

    # Validation rejects negative tol, atol, and maxiter.
    b_val = jnp.ones((2,), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'tol'):
      cg(lambda v: v, b_val, tol=-1e-5)
    with self.assertRaisesRegex(ValueError, 'atol'):
      cg(lambda v: v, b_val, atol=-1e-5)
    with self.assertRaisesRegex(ValueError, 'maxiter'):
      cg(lambda v: v, b_val, maxiter=-1)

    # Forward-mode JVP and 2nd-order Hessian on unmapped implicit_symmetric_cg:
    # d/da (1 / a) = -1 / a^2, d^2/da^2 (1 / a) = 2 / a^3.
    def _inv_loss(a: jax.Array) -> jax.Array:
      sol, _ = implicit_symmetric_cg(
          lambda coeff, v: coeff * v,
          None,
          1e-7,
          0.0,
          None,
          jnp.ones((1,), dtype=a.dtype),
          a,
      )
      return sol[0]

    a_val = jnp.asarray(2.0, dtype=jnp.float32)
    primal, tangent = jax.jvp(_inv_loss, (a_val,), (jnp.float32(1.0),))
    np.testing.assert_allclose(float(primal), 0.5, rtol=1e-5)
    np.testing.assert_allclose(float(tangent), -0.25, rtol=1e-5)
    hess_val = float(jax.hessian(_inv_loss)(a_val))
    np.testing.assert_allclose(hess_val, 2.0 / 8.0, rtol=1e-5)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_distributed_implicit_cg_jvp_grad_hessian_and_guards(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-6
    check_tol = 1e-6 if jax.config.jax_enable_x64 else 2e-3

    # Singular periodic 1D Laplacian: JVP, VJP, and Hessian match FD.
    lap = jnp.array(
        [
            [2.0, -1.0, 0.0, -1.0],
            [-1.0, 2.0, -1.0, 0.0],
            [0.0, -1.0, 2.0, -1.0],
            [-1.0, 0.0, -1.0, 2.0],
        ],
        dtype=dtype,
    )
    weights = jnp.array([1.0, 2.0, -0.5, 3.0], dtype=dtype)

    def _sing_mv(scale: jax.Array, x: jax.Array) -> jax.Array:
      return scale * (lap @ x)

    def _proj(scale: jax.Array, r: jax.Array) -> jax.Array:
      del scale
      return r - jnp.mean(r)

    def _sing_loss(scale: jax.Array, b: jax.Array) -> jax.Array:
      sol, _ = implicit_symmetric_cg(
          _sing_mv, _proj, tol, 0.0, None, b, scale, _proj
      )
      return jnp.dot(weights, sol) + jnp.asarray(0.5, dtype=dtype) * jnp.sum(
          sol * sol
      )

    sc0 = jnp.asarray(2.5, dtype=dtype)
    b0 = jnp.array([1.0, -0.5, 0.25, -0.75], dtype=dtype)
    dsc = jnp.asarray(0.3, dtype=dtype)
    db = jnp.array([0.4, -0.2, 0.1, -0.3], dtype=dtype)
    _, jvp_val = jax.jvp(_sing_loss, (sc0, b0), (dsc, db))
    g_sc, g_b = jax.grad(_sing_loss, argnums=(0, 1))(sc0, b0)
    np.testing.assert_allclose(
        float(jvp_val), float(g_sc * dsc + jnp.dot(g_b, db)), rtol=check_tol
    )
    if jax.config.jax_enable_x64:
      hess_sc = float(jax.hessian(lambda s: _sing_loss(s, b0))(sc0))
      eps = 1e-5
      fd_hess = float(
          jax.grad(lambda s: _sing_loss(s, b0))(sc0 + eps)
          - jax.grad(lambda s: _sing_loss(s, b0))(sc0 - eps)
      ) / (2.0 * eps)
      np.testing.assert_allclose(hess_sc, fd_hess, rtol=1e-6)

    # Distributed JVP, grad, Hessian, and replicated-rhs with naive `d * v`
    # matvec (no manual VMA alignment inside matvec) under `auto_pcast(False)`.
    mesh = make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()
    diag = jax.device_put(
        np.arange(1.0, 1.0 + 2 * _NUM_DEVICES)
        .reshape(_NUM_DEVICES, 2)
        .astype(np.dtype(dtype)),
        sharding.NamedSharding(mesh, part),
    )
    rhs = jax.device_put(
        np.ones((_NUM_DEVICES, 2), dtype=np.dtype(dtype)),
        sharding.NamedSharding(mesh, part),
    )
    rhs_rep = jax.device_put(
        np.array([1.5, 2.5], dtype=np.dtype(dtype)),
        sharding.NamedSharding(mesh, rep),
    )

    def _naive_mv(d: jax.Array, v: jax.Array) -> jax.Array:
      return d * v

    local_solve = jit_distributed(
        lambda ds, rs: (lambda out: (out[0], out[1]['num_iterations']))(
            implicit_symmetric_cg(_naive_mv, None, tol, 0.0, 'i', rs, ds)
        ),
        mesh,
        'i',
        in_specs=(part, part),
        out_specs=(part, rep),
    )
    dist_rep_loss = jit_distributed(
        lambda rs_rep, ds: jax.lax.psum(
            jnp.sum(
                implicit_symmetric_cg(
                    _naive_mv, None, tol, 0.0, 'i', rs_rep, ds
                )[0]
            ),
            'i',
        ),
        mesh,
        'i',
        in_specs=(rep, part),
        out_specs=rep,
    )
    dist_scale_loss = jit_distributed(
        lambda s_rep, ds, rs: jax.lax.psum(
            jnp.sum(
                implicit_symmetric_cg(
                    _naive_mv,
                    None,
                    tol,
                    0.0,
                    'i',
                    rs,
                    vma.ensure_matching_vma(s_rep, ds) * ds,
                )[0]
            ),
            'i',
        ),
        mesh,
        'i',
        in_specs=(rep, part, part),
        out_specs=rep,
    )

    scale0 = jax.device_put(
        np.asarray(2.0, dtype=np.dtype(dtype)),
        sharding.NamedSharding(mesh, rep),
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      (sol_d, iters_d), (dsol_d, _) = jax.jvp(
          local_solve, (diag, rhs), (rhs, rhs)
      )
      g_rep_r, g_rep_d = jax.grad(dist_rep_loss, argnums=(0, 1))(rhs_rep, diag)
      hess_scale = jax.hessian(lambda s: dist_scale_loss(s, diag, rhs))(scale0)
    self.assertGreater(int(iters_d), 0)
    diag_np = np.asarray(diag)
    np.testing.assert_allclose(np.asarray(sol_d), 1.0 / diag_np, rtol=check_tol)
    np.testing.assert_allclose(
        np.asarray(dsol_d),
        1.0 / diag_np - 1.0 / (diag_np**2),
        rtol=check_tol,
    )
    np.testing.assert_allclose(
        np.asarray(g_rep_r), np.sum(1.0 / diag_np, axis=0), rtol=check_tol
    )
    np.testing.assert_allclose(
        np.asarray(g_rep_d),
        -np.asarray(rhs_rep)[None, :] / (diag_np**2),
        rtol=check_tol,
    )
    expected_hess = float(2.0 / (2.0**3) * np.sum(1.0 / diag_np))
    np.testing.assert_allclose(float(hess_scale), expected_hess, rtol=check_tol)

    # Non-finite and boolean scalar guards.
    for bad in (float('nan'), float('inf'), True, np.bool_(True)):
      bad_any: Any = bad
      with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
        cg(lambda x: x, jnp.ones((2,)), tol=bad_any)
      with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
        cg(lambda x: x, jnp.ones((2,)), atol=bad_any)
    for bad_maxiter in (True, np.bool_(False)):
      bad_mi: Any = bad_maxiter
      with self.assertRaisesRegex(ValueError, 'maxiter'):
        cg(lambda x: x, jnp.ones((2,)), maxiter=bad_mi)

    # Integer `rhs` with float operator (under strict dtype promotion) and
    # precision-promoting preconditioner (`float32` rhs -> `float64` precond).
    d_float = jnp.array([2.0, 4.0], dtype=dtype)
    b_int = jnp.array([2, 8], dtype=jnp.int32)
    sol_int, _ = implicit_symmetric_cg(
        lambda d, x: d * x, None, tol, 0.0, None, b_int, d_float
    )
    np.testing.assert_allclose(np.asarray(sol_int), [1.0, 2.0], rtol=check_tol)
    if jax.config.jax_enable_x64:
      b_f32 = jnp.array([2.0, 8.0], dtype=jnp.float32)
      sol_pc, _ = implicit_symmetric_cg(
          lambda d, x: d.astype(x.dtype) * x,
          lambda d, r: r.astype(jnp.float64) / d.astype(jnp.float64),
          1e-12,
          0.0,
          None,
          b_f32,
          jnp.array([2.0, 4.0], dtype=jnp.float32),
      )
      self.assertEqual(sol_pc.dtype, jnp.float64)
      np.testing.assert_allclose(np.asarray(sol_pc), [1.0, 2.0], rtol=1e-11)

  def test_maxiter_truncation_and_zero_rhs_nan_safety(self) -> None:
    n = 12
    diag = jnp.linspace(1.0, 100.0, n)
    b = jnp.ones((n,), dtype=diag.dtype)
    x0 = jnp.full((n,), 0.25, dtype=diag.dtype)

    # maxiter=0 returns initial guess untouched with zero iterations.
    x_zero_iter, info0 = cg(lambda v: diag * v, b, x0=x0, maxiter=0, tol=1e-12)
    np.testing.assert_array_equal(x_zero_iter, x0)
    self.assertEqual(int(info0['num_iterations']), 0)

    # Small maxiter stops early with accurate iteration count and >0 residual.
    _, info_trunc = cg(lambda v: diag * v, b, maxiter=2, tol=1e-12)
    self.assertEqual(int(info_trunc['num_iterations']), 2)
    self.assertGreater(float(info_trunc['residual']), 1e-6)

    # Zero RHS converges in 0 iterations with zero NaNs under debug_nans.
    with jax.debug_nans(True):
      x_zero, info_z = cg(lambda v: diag * v, jnp.zeros((n,)), tol=1e-10)
    np.testing.assert_array_equal(x_zero, jnp.zeros((n,)))
    self.assertEqual(int(info_z['num_iterations']), 0)
    self.assertEqual(float(info_z['residual']), 0.0)
    self.assertFalse(bool(info_z['breakdown']))

    # Zero-curvature and negative-curvature breakdown exit immediately after 1
    # step instead of spinning or stepping uphill, preserving x0 with
    # breakdown=True.
    x_brk, info_brk = cg(
        jnp.zeros_like, b, x0=x0, maxiter=50, tol=1e-12
    )
    np.testing.assert_array_equal(x_brk, x0)
    self.assertEqual(int(info_brk['num_iterations']), 1)
    self.assertTrue(bool(info_brk['breakdown']))
    self.assertGreater(float(info_brk['residual']), 0.0)

    x_neg, info_neg = cg(lambda v: -v, b, x0=x0, maxiter=50, tol=1e-12)
    np.testing.assert_array_equal(x_neg, x0)
    self.assertEqual(int(info_neg['num_iterations']), 1)
    self.assertTrue(bool(info_neg['breakdown']))

    # Pure absolute tolerance (`tol=0.0`) with overflowing `<b, M(b)>` must not
    # trigger `0.0 * inf = NaN` under `debug_nans(True)`.
    b_large = jnp.full((2,), 1e20, dtype=jnp.float32)
    with jax.debug_nans(True):
      x_abs, info_abs = cg(
          lambda v: v, b_large, x0=b_large, tol=0.0, atol=1e-3, maxiter=5
      )
    np.testing.assert_array_equal(x_abs, b_large)
    self.assertEqual(int(info_abs['num_iterations']), 0)
    self.assertFalse(bool(info_abs['breakdown']))

    # Non-finite curvature during iteration breaks cleanly without corrupting x,
    # and non-finite initial residual flags breakdown at step 0.
    with jax.debug_nans(False):
      x_inf, info_inf = cg(
          lambda v: jnp.where(v == 0.0, 0.0, jnp.inf), b, maxiter=10, tol=1e-12
      )
      x_nan, info_nan = cg(
          lambda v: jnp.full_like(v, jnp.nan), b, x0=x0, maxiter=10, tol=1e-12
      )
    np.testing.assert_array_equal(x_inf, jnp.zeros_like(b))
    self.assertEqual(int(info_inf['num_iterations']), 1)
    self.assertTrue(bool(info_inf['breakdown']))
    np.testing.assert_array_equal(x_nan, x0)
    self.assertEqual(int(info_nan['num_iterations']), 0)
    self.assertTrue(bool(info_nan['breakdown']))

  def test_implicit_cg_2d_nullspace_hessian_and_integer_rhs(self) -> None:
    if not jax.config.jax_enable_x64:
      return
    # 2x2 periodic graph Laplacian (rank 3, nullspace = span{1}).
    lap = jnp.array(
        [
            [4.0, -2.0, -2.0, 0.0],
            [-2.0, 4.0, 0.0, -2.0],
            [-2.0, 0.0, 4.0, -2.0],
            [0.0, -2.0, -2.0, 4.0],
        ],
        dtype=jnp.float64,
    )

    def proj(unused_a: jax.Array, r: jax.Array) -> jax.Array:
      return r - jnp.mean(r)

    def loss(alpha: jax.Array) -> jax.Array:
      rhs_int = jnp.array([2, -1, -1, 0], dtype=jnp.int32)
      sol, _ = implicit_symmetric_cg(
          lambda a, x: a * (lap @ x),
          proj,
          1e-12,
          0.0,
          None,
          rhs_int,
          alpha,
          proj,
      )
      return jnp.dot(jnp.array([1.0, -2.0, 0.5, 0.5]), sol)

    a0 = jnp.float64(3.0)
    # Linear scaling: sol(a) = (1/a) sol(1) => d2(loss)/da2 = 2 * loss(a) / a^2.
    val = float(loss(a0))
    grad_val = float(jax.grad(loss)(a0))
    hess_val = float(jax.hessian(loss)(a0))
    np.testing.assert_allclose(grad_val, -val / float(a0), rtol=1e-9)
    np.testing.assert_allclose(hess_val, 2.0 * val / float(a0**2), rtol=1e-8)

  def test_cg_replicated_vma_alpha_overflow_and_hermitian_vjp(self) -> None:
    # 1. Replicated inputs inside shard_map(..., check_vma=True) with
    #    auto_pcast(False) do not crash on lax.psum in _vdot_real.
    mesh = jax.make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    rep = sharding.PartitionSpec()
    part = sharding.PartitionSpec('i')
    b_rep = jax.device_put(
        jnp.array([2.0, 4.0], dtype=jnp.float32),
        sharding.NamedSharding(mesh, rep),
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      sol_rep, info_rep = jax.shard_map(
          lambda rhs: cg(lambda x: 2.0 * x, rhs, tol=1e-6, axis_name='i'),
          mesh=mesh,
          in_specs=rep,
          out_specs=(
              rep,
              {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
          ),
          check_vma=True,
      )(b_rep)
    np.testing.assert_allclose(sol_rep, jnp.array([1.0, 2.0]), rtol=1e-5)
    self.assertFalse(bool(info_rep['breakdown']))

    # 2. Alpha overflow (tiny finite curvature, large gamma), x_cand overflow
    #    (finite alpha * p > float32 max), and non-finite preconditioner output
    #    all trigger breakdown while preserving the last finite iterate.
    b_alpha_ovf = jnp.array([1.0, 1.0], dtype=jnp.float32)
    x_alpha_ovf, info_alpha_ovf = cg(
        lambda x: jnp.float32(1e-39) * x, b_alpha_ovf, tol=1e-6, maxiter=10
    )
    self.assertTrue(bool(info_alpha_ovf['breakdown']))
    self.assertEqual(int(info_alpha_ovf['num_iterations']), 1)
    np.testing.assert_array_equal(x_alpha_ovf, jnp.zeros_like(b_alpha_ovf))

    b_huge = jnp.array([1e10, 1e10], dtype=jnp.float32)
    x_ovf, info_ovf = cg(
        lambda x: jnp.float32(1e-35) * x, b_huge, tol=1e-6, maxiter=10
    )
    self.assertTrue(bool(info_ovf['breakdown']))
    self.assertEqual(int(info_ovf['num_iterations']), 1)
    self.assertTrue(bool(jnp.all(jnp.isfinite(x_ovf))))
    np.testing.assert_array_equal(x_ovf, jnp.zeros_like(b_huge))

    def bad_precond(r: jax.Array) -> jax.Array:
      # Returns finite r on first call (r0) if small, or inf on updated r.
      return jnp.where(jnp.max(jnp.abs(r)) < 1.5, jnp.inf * r, r)

    x_bp, info_bp = cg(
        lambda x: jnp.array([2.0, 3.0], dtype=jnp.float32) * x,
        jnp.array([2.0, 2.0], dtype=jnp.float32),
        M=bad_precond,
        tol=1e-6,
        maxiter=10,
    )
    self.assertTrue(bool(info_bp['breakdown']))
    self.assertTrue(bool(jnp.all(jnp.isfinite(x_bp))))

    # Operator producing `inf` must not trigger `0 * inf = NaN` under
    # `debug_nans(True)`, and non-finite `x0` with zero operator sets breakdown
    # at step 0.
    with jax.debug_nans(True):
      x_inf_ap, info_inf_ap = cg(
          lambda x: jnp.float32(1e38) * x,
          jnp.array([10.0, 10.0], dtype=jnp.float32),
          tol=1e-6,
          maxiter=10,
      )
    self.assertTrue(bool(info_inf_ap['breakdown']))
    self.assertEqual(int(info_inf_ap['num_iterations']), 1)
    np.testing.assert_array_equal(
        x_inf_ap, jnp.zeros((2,), dtype=jnp.float32)
    )

    x_nan_init, info_nan_init = cg(
        jnp.zeros_like,
        jnp.array([1.0, 1.0], dtype=jnp.float32),
        x0=jnp.array([jnp.nan, 0.0], dtype=jnp.float32),
        tol=1e-6,
        maxiter=10,
    )
    self.assertTrue(bool(info_nan_init['breakdown']))
    self.assertEqual(int(info_nan_init['num_iterations']), 0)
    self.assertTrue(bool(jnp.isnan(x_nan_init[0])))

    # 3. implicit_symmetric_cg with closed-over replicated tracer (aligned via
    #    ensure_matching_vma) and traced replicated tol under auto_pcast(False).
    def _closed_over_loss(
        s_rep: jax.Array, t_rep: jax.Array, b_part: jax.Array
    ) -> jax.Array:
      def _local(s: jax.Array, t: jax.Array, b: jax.Array) -> jax.Array:
        def _mv(unused_op: tuple[()], x: jax.Array) -> jax.Array:
          return vma.ensure_matching_vma(s, x) * x

        sol, _ = implicit_symmetric_cg(_mv, None, t, 0.0, 'i', b, ())
        return lax.psum(jnp.sum(sol), 'i')

      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(rep, rep, part),
          out_specs=rep,
          check_vma=True,
      )(s_rep, t_rep, b_part)

    with (
        jax.enable_x64(True),
        set_test_device_count.disable_auto_pcast(),
        jax.set_mesh(mesh),
    ):
      rhs_sharded = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float64),
          sharding.NamedSharding(mesh, part),
      )
      scale_rep = jax.device_put(
          jnp.float64(3.0), sharding.NamedSharding(mesh, rep)
      )
      tol_rep = jax.device_put(
          jnp.float64(1e-10), sharding.NamedSharding(mesh, rep)
      )
      val_cl, grad_s = jax.value_and_grad(_closed_over_loss)(
          scale_rep, tol_rep, rhs_sharded
      )
    n_total = float(_NUM_DEVICES * 2)
    np.testing.assert_allclose(float(val_cl), n_total / 3.0, rtol=1e-9)
    np.testing.assert_allclose(float(grad_s), -n_total / 9.0, rtol=1e-9)

    # 4. Complex Hermitian (A^H = A != A^T) reverse-mode gradient parity.
    if jax.config.jax_enable_x64:
      h_mat = jnp.array(
          [[4.0 + 0.0j, 1.0 - 2.0j], [1.0 + 2.0j, 5.0 + 0.0j]],
          dtype=jnp.complex128,
      )
      w = jnp.array([1.0 + 0.5j, -0.3 + 1.2j], dtype=jnp.complex128)
      b_c = jnp.array([2.0 - 1.0j, 0.5 + 3.0j], dtype=jnp.complex128)

      def _herm_loss(rhs_c: jax.Array) -> jax.Array:
        sol_c, _ = implicit_symmetric_cg(
            lambda m, x: m @ x, None, 1e-12, 0.0, None, rhs_c, h_mat
        )
        return jnp.real(jnp.vdot(w, sol_c))

      def _ref_loss(rhs_c: jax.Array) -> jax.Array:
        sol_c = jnp.linalg.solve(h_mat, rhs_c)
        return jnp.real(jnp.vdot(w, sol_c))

      grad_cg = jax.grad(_herm_loss)(b_c)
      grad_ref = jax.grad(_ref_loss)(b_c)
      np.testing.assert_allclose(
          np.asarray(grad_cg), np.asarray(grad_ref), rtol=1e-10, atol=1e-10
      )

  @parameterized.named_parameters(
      ('auto_pcast_true', True),
      ('auto_pcast_false', False),
  )
  def test_param_axes_traced_tol_atol_maxiter_and_rhs_proj(
      self, auto_pcast: bool
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    pcast_ctx = (
        contextlib.nullcontext
        if auto_pcast
        else set_test_device_count.disable_auto_pcast
    )
    mesh_1d = jax.make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    rep = sharding.PartitionSpec()
    part = sharding.PartitionSpec('i')

    # 1. Per-shard (axis_name=None) cg with replicated b/A and sharded
    #    tol/atol/maxiter along 'i'.
    with pcast_ctx(), jax.set_mesh(mesh_1d):
      diag_rep = jax.device_put(
          jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32),
          sharding.NamedSharding(mesh_1d, rep),
      )
      b_rep = jax.device_put(
          jnp.ones((4,), dtype=jnp.float32),
          sharding.NamedSharding(mesh_1d, rep),
      )
      tol_sharded = jax.device_put(
          jnp.array([1e-6, 1e-6, 1e-6, 1e-6], dtype=jnp.float32),
          sharding.NamedSharding(mesh_1d, part),
      )
      atol_sharded = jax.device_put(
          jnp.zeros((_NUM_DEVICES,), dtype=jnp.float32),
          sharding.NamedSharding(mesh_1d, part),
      )
      maxiter_sharded = jax.device_put(
          jnp.array([0, 1, 2, 4], dtype=jnp.int32),
          sharding.NamedSharding(mesh_1d, part),
      )

      def _per_shard_cg(
          d: jax.Array,
          rhs: jax.Array,
          t: jax.Array,
          at: jax.Array,
          mi: jax.Array,
      ) -> tuple[jax.Array, jax.Array]:
        sol, info = cg(
            lambda x: vma.ensure_matching_vma(d, x) * x,
            rhs,
            tol=t[0],
            atol=at[0],
            maxiter=mi[0],
        )
        return sol[None, :], info['num_iterations'][None]

      sol_ps, iters_ps = jax.shard_map(
          _per_shard_cg,
          mesh=mesh_1d,
          in_specs=(rep, rep, part, part, part),
          out_specs=(part, part),
          check_vma=True,
      )(diag_rep, b_rep, tol_sharded, atol_sharded, maxiter_sharded)
      sol_ps_np = np.asarray(sol_ps)
      np.testing.assert_array_equal(np.asarray(iters_ps), [0, 1, 2, 4])
      np.testing.assert_allclose(sol_ps_np[0], np.zeros((4,), dtype=np.float32))
      np.testing.assert_allclose(
          sol_ps_np[3],
          np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float32),
          rtol=1e-5,
      )

      # 2. Reject axis_name-varying tol, atol, and maxiter in cg and
      #    implicit_symmetric_cg.
      b_part = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float32),
          sharding.NamedSharding(mesh_1d, part),
      )
      with self.assertRaisesRegex(ValueError, 'must not vary along'):
        jax.shard_map(
            lambda b, t: cg(lambda x: 2.0 * x, b, tol=t[0], axis_name='i')[0],
            mesh=mesh_1d,
            in_specs=(part, part),
            out_specs=part,
            check_vma=True,
        )(b_part, tol_sharded)
      with self.assertRaisesRegex(ValueError, 'must not vary along'):
        jax.shard_map(
            lambda b, at: cg(lambda x: 2.0 * x, b, atol=at[0], axis_name='i')[
                0
            ],
            mesh=mesh_1d,
            in_specs=(part, part),
            out_specs=part,
            check_vma=True,
        )(b_part, atol_sharded)
      with self.assertRaisesRegex(ValueError, 'must not vary along'):
        jax.shard_map(
            lambda b, mi: cg(
                lambda x: 2.0 * x, b, maxiter=mi[0], axis_name='i'
            )[0],
            mesh=mesh_1d,
            in_specs=(part, part),
            out_specs=part,
            check_vma=True,
        )(b_part, maxiter_sharded)
      with self.assertRaisesRegex(ValueError, 'must not vary along'):
        jax.shard_map(
            lambda b, t: implicit_symmetric_cg(
                lambda op, x: op * x,
                None,
                t[0],
                0.0,
                'i',
                b,
                jnp.float32(2.0),
            )[0],
            mesh=mesh_1d,
            in_specs=(part, part),
            out_specs=part,
            check_vma=True,
        )(b_part, tol_sharded)

    # Reject invalid concrete tol/atol in implicit_symmetric_cg.
    for bad in (-1e-5, float('nan'), True):
      bad_any: Any = bad
      with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
        implicit_symmetric_cg(
            lambda s, x: s * x,
            None,
            bad_any,
            0.0,
            None,
            jnp.ones((2,), dtype=jnp.float32),
            jnp.float32(2.0),
        )
      with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
        implicit_symmetric_cg(
            lambda s, x: s * x,
            None,
            1e-6,
            bad_any,
            None,
            jnp.ones((2,), dtype=jnp.float32),
            jnp.float32(2.0),
        )

    # 3. 2D mesh ('b', 'i'): batch-varying tol/atol/maxiter with distributed
    #    axis_name='i' in both cg and implicit_symmetric_cg.
    mesh_2d = jax.make_mesh(
        (2, 2),
        ('b', 'i'),
        axis_types=(sharding.AxisType.Explicit, sharding.AxisType.Explicit),
    )
    spec_b = sharding.PartitionSpec('b')
    spec_i = sharding.PartitionSpec(None, 'i')
    spec_bi = sharding.PartitionSpec('b', 'i')
    with jax.enable_x64(True), pcast_ctx(), jax.set_mesh(mesh_2d):
      diag_i = jax.device_put(
          np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64),
          sharding.NamedSharding(mesh_2d, spec_i),
      )
      rhs_i = jax.device_put(
          np.ones((1, 4), dtype=np.float64),
          sharding.NamedSharding(mesh_2d, spec_i),
      )
      tol_b = jax.device_put(
          np.array([1e-12, 1e-12], dtype=np.float64),
          sharding.NamedSharding(mesh_2d, spec_b),
      )
      atol_b = jax.device_put(
          np.array([0.0, 0.0], dtype=np.float64),
          sharding.NamedSharding(mesh_2d, spec_b),
      )
      maxiter_b = jax.device_put(
          np.array([1, 8], dtype=np.int32),
          sharding.NamedSharding(mesh_2d, spec_b),
      )

      def _batch_cg(
          d: jax.Array,
          rhs: jax.Array,
          t: jax.Array,
          at: jax.Array,
          mi: jax.Array,
      ) -> tuple[jax.Array, jax.Array]:
        sol, info = cg(
            lambda x: vma.ensure_matching_vma(d, x) * x,
            rhs,
            tol=t[0],
            atol=at[0],
            maxiter=mi[0],
            axis_name='i',
        )
        return sol, info['num_iterations'][None]

      sol_2d, iters_2d = jax.shard_map(
          _batch_cg,
          mesh=mesh_2d,
          in_specs=(spec_i, spec_i, spec_b, spec_b, spec_b),
          out_specs=(spec_bi, spec_b),
          check_vma=True,
      )(diag_i, rhs_i, tol_b, atol_b, maxiter_b)
      iters_2d_np = np.asarray(iters_2d)
      sol_2d_np = np.asarray(sol_2d)
      self.assertEqual(int(iters_2d_np[0]), 1)
      self.assertGreater(int(iters_2d_np[1]), 1)
      np.testing.assert_allclose(
          sol_2d_np[1],
          np.array([1.0, 0.5, 1.0 / 3.0, 0.25], dtype=np.float64),
          rtol=1e-10,
      )

      def _batch_implicit_loss(
          d: jax.Array, rhs: jax.Array, t: jax.Array, at: jax.Array
      ) -> jax.Array:
        def _local(
            d_l: jax.Array, r_l: jax.Array, t_l: jax.Array, at_l: jax.Array
        ) -> jax.Array:
          sol, _ = implicit_symmetric_cg(
              lambda op, x: op * x, None, t_l[0], at_l[0], 'i', r_l, d_l
          )
          return lax.psum(jnp.sum(sol), axis_name=('b', 'i'))

        return jax.shard_map(
            _local,
            mesh=mesh_2d,
            in_specs=(spec_i, spec_i, spec_b, spec_b),
            out_specs=rep,
            check_vma=True,
        )(d, rhs, t, at)

      val_2d, grad_d_2d = jax.value_and_grad(_batch_implicit_loss)(
          diag_i, rhs_i, tol_b, atol_b
      )
      expected_sum = 2.0 * float(np.sum(1.0 / np.asarray(diag_i)))
      np.testing.assert_allclose(float(val_2d), expected_sum, rtol=1e-10)
      np.testing.assert_allclose(
          np.asarray(grad_d_2d),
          -2.0 / (np.asarray(diag_i) ** 2),
          rtol=1e-10,
      )

    # 4. implicit_symmetric_cg with traced replicated tol/atol (including
    #    default auto_pcast=True) and grad parity.
    with jax.enable_x64(True), pcast_ctx(), jax.set_mesh(mesh_1d):
      rhs_s = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float64),
          sharding.NamedSharding(mesh_1d, part),
      )
      scale_s = jax.device_put(
          jnp.float64(3.0), sharding.NamedSharding(mesh_1d, rep)
      )
      tol_r = jax.device_put(
          jnp.float64(1e-10), sharding.NamedSharding(mesh_1d, rep)
      )
      atol_r = jax.device_put(
          jnp.float64(0.0), sharding.NamedSharding(mesh_1d, rep)
      )

      def _traced_tol_loss(
          s: jax.Array, t: jax.Array, at: jax.Array, b: jax.Array
      ) -> jax.Array:
        def _local(
            s_l: jax.Array, t_l: jax.Array, at_l: jax.Array, b_l: jax.Array
        ) -> jax.Array:
          sol, _ = implicit_symmetric_cg(
              lambda op, x: op * x, None, t_l, at_l, 'i', b_l, s_l
          )
          return lax.psum(jnp.sum(sol), axis_name='i')

        return jax.shard_map(
            _local,
            mesh=mesh_1d,
            in_specs=(rep, rep, rep, part),
            out_specs=rep,
            check_vma=True,
        )(s, t, at, b)

      val_tr, grad_tr = jax.value_and_grad(_traced_tol_loss)(
          scale_s, tol_r, atol_r, rhs_s
      )
      n_total = float(_NUM_DEVICES * 2)
      np.testing.assert_allclose(float(val_tr), n_total / 3.0, rtol=1e-9)
      np.testing.assert_allclose(float(grad_tr), -n_total / 9.0, rtol=1e-9)

      # 5. rhs_proj introducing a new varying manual axis ('i') when rhs,
      #    op_args, matvec, and precond are all replicated (idempotent
      #    orthogonal projector selecting component 0 on even ranks and
      #    component 1 on odd ranks).
      rhs_rep_1d = jax.device_put(
          jnp.array([2.0, 4.0], dtype=jnp.float64),
          sharding.NamedSharding(mesh_1d, rep),
      )

      def _proj_varying(unused_op: jax.Array, b: jax.Array) -> jax.Array:
        is_even = (lax.axis_index('i') % 2) == 0
        mask = jnp.stack((is_even, ~is_even))
        return vma.mask_zeros(mask, b)

      def _proj_axis_solve(
          s: jax.Array, b: jax.Array
      ) -> tuple[jax.Array, dict[str, jax.Array]]:
        sol, info = implicit_symmetric_cg(
            lambda op, x: op * x,
            None,
            1e-12,
            0.0,
            'i',
            b,
            s,
            rhs_proj=_proj_varying,
        )
        return sol[None, :], dict(info)

      sol_pv, info_pv = jax.shard_map(
          _proj_axis_solve,
          mesh=mesh_1d,
          in_specs=(rep, rep),
          out_specs=(
              part,
              {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
          ),
          check_vma=True,
      )(scale_s, rhs_rep_1d)
      expected_pv = (
          np.array(
              [[2.0, 0.0], [0.0, 4.0], [2.0, 0.0], [0.0, 4.0]],
              dtype=np.float64,
          )
          / 3.0
      )
      np.testing.assert_allclose(np.asarray(sol_pv), expected_pv, rtol=1e-10)
      self.assertFalse(bool(info_pv['breakdown']))

      def _proj_axis_loss(s: jax.Array, b: jax.Array) -> jax.Array:
        sol, _ = jax.shard_map(
            _proj_axis_solve,
            mesh=mesh_1d,
            in_specs=(rep, rep),
            out_specs=(
                part,
                {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
            ),
            check_vma=True,
        )(s, b)
        return jnp.sum(sol)

      g_s_pv, g_b_pv = jax.grad(_proj_axis_loss, argnums=(0, 1))(
          scale_s, rhs_rep_1d
      )
      # Two even ranks pick b[0]=2, two odd ranks pick b[1]=4 => sum = 12 / s.
      np.testing.assert_allclose(float(g_s_pv), -12.0 / 9.0, rtol=1e-10)
      np.testing.assert_allclose(
          np.asarray(g_b_pv),
          np.array([2.0 / 3.0, 2.0 / 3.0], dtype=np.float64),
          rtol=1e-10,
      )

      # 5b. Probe propagation: replicated rhs/op_args, rhs_proj introduces 'i',
      #     and precond calls a variant-to-invariant collective (`lax.pmean`)
      #     over 'i' (requires rhs_proj to be probed before precond with
      #     updated target_axes).
      def _precond_with_collective(
          unused_op: jax.Array, r: jax.Array
      ) -> jax.Array:
        # Identity up to a zero-valued collective check exercising VMA on 'i'.
        avg = lax.pmean(r, axis_name='i')
        return r + vma.ensure_matching_vma(avg - avg, r)

      sol_prop = jax.shard_map(
          lambda s, b: implicit_symmetric_cg(
              lambda op, x: op * x,
              _precond_with_collective,
              1e-12,
              0.0,
              'i',
              b,
              s,
              rhs_proj=_proj_varying,
          )[0][None, :],
          mesh=mesh_1d,
          in_specs=(rep, rep),
          out_specs=part,
          check_vma=True,
      )(scale_s, rhs_rep_1d)
      np.testing.assert_allclose(np.asarray(sol_prop), expected_pv, rtol=1e-10)

      # 6. rhs_proj promoting precision (float32 rhs/matvec -> float64 rhs_proj)
      #    without a promoting preconditioner.
      b_f32 = jnp.array([2.0, 8.0], dtype=jnp.float32)
      d_f32 = jnp.array([2.0, 4.0], dtype=jnp.float32)
      sol_proj_f64, _ = implicit_symmetric_cg(
          lambda d, x: d.astype(x.dtype) * x,
          None,
          1e-12,
          0.0,
          None,
          b_f32,
          d_f32,
          rhs_proj=lambda unused_d, b: b.astype(jnp.float64),
      )
      self.assertEqual(sol_proj_f64.dtype, jnp.float64)
      np.testing.assert_allclose(
          np.asarray(sol_proj_f64), [1.0, 2.0], rtol=1e-11
      )

  def test_distributed_cg_fused_collective_and_single_rank_overflow(
      self,
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = jax.make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    # Verify the while-loop body emits 2 psum collectives per iteration (for
    # curvature and fused (gamma_cand, x_cand_finite)) and 0 pmin collectives.
    def _iter_subjaxprs(params: dict[str, Any]) -> list[Any]:
      subjaxprs = []
      for val in params.values():
        items = val if isinstance(val, (tuple, list)) else (val,)
        for item in items:
          if hasattr(item, 'eqns'):
            subjaxprs.append(item)
          elif hasattr(item, 'jaxpr') and hasattr(item.jaxpr, 'eqns'):
            subjaxprs.append(item.jaxpr)
      return subjaxprs

    def _count_primitives(jaxpr: Any, names: set[str]) -> dict[str, int]:
      counts = {name: 0 for name in names}
      for eqn in jaxpr.eqns:
        if eqn.primitive.name in counts:
          counts[eqn.primitive.name] += 1
        for subjaxpr in _iter_subjaxprs(eqn.params):
          sub_counts = _count_primitives(subjaxpr, names)
          for k, v in sub_counts.items():
            counts[k] += v
      return counts

    def _find_while_body_jaxprs(jaxpr: Any) -> list[Any]:
      bodies = []
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == 'while':
          bodies.append(eqn.params['body_jaxpr'].jaxpr)
        for subjaxpr in _iter_subjaxprs(eqn.params):
          bodies.extend(_find_while_body_jaxprs(subjaxpr))
      return bodies

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      b_part = jax.device_put(
          jnp.ones((_NUM_DEVICES, 2), dtype=jnp.float32),
          sharding.NamedSharding(mesh, part),
      )
      shmap_cg = jax.shard_map(
          lambda rhs: cg(lambda x: x + x, rhs, tol=1e-6, axis_name='i'),
          mesh=mesh,
          in_specs=part,
          out_specs=(
              part,
              {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
          ),
          check_vma=True,
      )
      closed_jaxpr = jax.make_jaxpr(shmap_cg)(b_part)
      while_bodies = _find_while_body_jaxprs(closed_jaxpr.jaxpr)
      self.assertLen(while_bodies, 1)
      body_counts = _count_primitives(
          while_bodies[0], {'psum', 'psum_invariant', 'pmin', 'unreduced_pmin'}
      )
      self.assertEqual(
          body_counts['psum'] + body_counts['psum_invariant'], 2
      )
      self.assertEqual(
          body_counts['pmin'] + body_counts['unreduced_pmin'], 0
      )

      # Overflow on only rank 0 must propagate breakdown=True to every rank and
      # preserve the last finite iterate (0) everywhere.
      b_single_ovf = jax.device_put(
          np.array(
              [[1e10, 1e10], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
              dtype=np.float32,
          ),
          sharding.NamedSharding(mesh, part),
      )
      sol_ovf, info_ovf = jax.shard_map(
          lambda rhs: cg(
              lambda x: vma.ensure_matching_vma(jnp.float32(1e-35), x) * x,
              rhs,
              tol=1e-6,
              maxiter=10,
              axis_name='i',
          ),
          mesh=mesh,
          in_specs=part,
          out_specs=(
              part,
              {'residual': rep, 'num_iterations': rep, 'breakdown': rep},
          ),
          check_vma=True,
      )(b_single_ovf)
      self.assertTrue(bool(info_ovf['breakdown']))
      self.assertEqual(int(info_ovf['num_iterations']), 1)
      np.testing.assert_array_equal(
          np.asarray(sol_ovf), np.zeros((_NUM_DEVICES, 2), dtype=np.float32)
      )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
