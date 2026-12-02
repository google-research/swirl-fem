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

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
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
        out_specs=(part, {'residual': rep, 'num_iterations': rep}),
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
          out_specs=(part, {'residual': rep, 'num_iterations': rep}),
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


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
