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

"""Tests for O(1)-memory VirtualBrownianTree."""

import os
from typing import Any

from absl.testing import absltest
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.sde.brownian_tree import SplineType
from swirl_fem.sde.brownian_tree import VirtualBrownianTree

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class VirtualBrownianTreeTest(absltest.TestCase):

  def test_determinism_order_invariance_and_boundaries(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    atol = 1e-13 if jax.config.jax_enable_x64 else 1e-5
    vbt = VirtualBrownianTree.create(
        jax.random.key(42),
        jnp.asarray(0.5, dtype=dtype),
        jnp.asarray(2.5, dtype=dtype),
        jnp.asarray(1e-3, dtype=dtype),
        shape=(3,),
        dtype=dtype,
    )

    eval_jit = jax.jit(vbt.evaluate)
    inc_jit = jax.jit(vbt.increment)

    # One eager call verifies eager-mode execution matches jitted execution.
    eager_t1 = vbt(jnp.asarray(2.5, dtype=dtype))
    jit_t1 = eval_jit(jnp.asarray(2.5, dtype=dtype))
    np.testing.assert_allclose(
        np.asarray(eager_t1),
        np.asarray(jit_t1),
        rtol=0.0,
        atol=4.0 * float(np.finfo(dtype).eps),
    )
    np.testing.assert_array_equal(
        np.asarray(jit_t1),
        np.asarray(eval_jit(jnp.asarray(2.5, dtype=dtype))),
    )

    np.testing.assert_array_equal(
        np.asarray(eval_jit(jnp.asarray(0.5, dtype=dtype))),
        np.zeros((3,), dtype=np.dtype(dtype)),
    )
    np.testing.assert_array_equal(
        np.asarray(
            inc_jit(
                jnp.asarray(1.23, dtype=dtype), jnp.asarray(1.23, dtype=dtype)
            )
        ),
        np.zeros((3,), dtype=np.dtype(dtype)),
    )
    np.testing.assert_allclose(
        np.asarray(eager_t1),
        np.asarray(
            inc_jit(
                jnp.asarray(0.5, dtype=dtype), jnp.asarray(2.5, dtype=dtype)
            )
        ),
        atol=atol,
        rtol=atol,
    )

    # Exact antisymmetry increment(b, a) == -increment(a, b).
    a = jnp.asarray(0.83, dtype=dtype)
    b = jnp.asarray(2.17, dtype=dtype)
    inc_ab = inc_jit(a, b)
    inc_ba = inc_jit(b, a)
    np.testing.assert_array_equal(np.asarray(inc_ba), -np.asarray(inc_ab))

    # Order invariance across shuffled evaluation orders.
    ts_fwd = [0.5, 0.77, 1.0, 1.5, 1.88, 2.5]
    vals_fwd = [
        np.asarray(eval_jit(jnp.asarray(t, dtype=dtype))) for t in ts_fwd
    ]
    perm = [4, 1, 5, 0, 3, 2]
    vals_perm = {
        idx: np.asarray(eval_jit(jnp.asarray(ts_fwd[idx], dtype=dtype)))
        for idx in perm
    }
    for idx, expected in enumerate(vals_fwd):
      np.testing.assert_array_equal(vals_perm[idx], expected)

    # Out-of-domain queries clamp to [t0, t1].
    np.testing.assert_array_equal(
        np.asarray(eval_jit(jnp.asarray(-1.0, dtype=dtype))),
        np.zeros((3,), dtype=np.dtype(dtype)),
    )
    np.testing.assert_array_equal(
        np.asarray(eval_jit(jnp.asarray(10.0, dtype=dtype))),
        np.asarray(eval_jit(jnp.asarray(2.5, dtype=dtype))),
    )

  def test_exact_telescoping_inter_leaf_straddling_and_intra_leaf(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    atol = 1e-12 if jax.config.jax_enable_x64 else 5e-6
    splines: tuple[SplineType, ...] = ('sqrt', 'zero')
    for spline in splines:
      vbt = VirtualBrownianTree.create(
          jax.random.key(7),
          jnp.asarray(0.0, dtype=dtype),
          jnp.asarray(1.0, dtype=dtype),
          jnp.asarray(1.0 / 32.0, dtype=dtype),
          shape=(2, 2),
          dtype=dtype,
          spline=spline,
      )
      # Grid mixes inter-leaf points, dyadic midpoints (0.5), tiny steps
      # straddling 0.5, and multiple points inside a single leaf [0.0, 1/32].
      grid = jnp.array(
          [
              0.0,
              0.005,
              0.013,
              0.025,
              1.0 / 32.0,
              0.25,
              0.5 - 1e-4,
              0.5,
              0.5 + 1e-4,
              0.73,
              0.99,
              1.0,
          ],
          dtype=dtype,
      )
      eval_batch = jax.jit(jax.vmap(vbt.evaluate))
      inc_batch = jax.jit(jax.vmap(vbt.increment))
      inc_single = jax.jit(vbt.increment)
      incs = inc_batch(grid[:-1], grid[1:])
      evals = eval_batch(grid)

      # Direct parity: increment(a, b) == evaluate(b) - evaluate(a).
      np.testing.assert_allclose(
          np.asarray(incs),
          np.asarray(evals[1:] - evals[:-1]),
          atol=atol,
          rtol=atol,
      )
      # Full-path telescoping.
      np.testing.assert_allclose(
          np.asarray(jnp.sum(incs, axis=0)),
          np.asarray(inc_single(grid[0], grid[-1])),
          atol=atol,
          rtol=atol,
      )
      # Intra-leaf telescoping within [0.0, 1/32].
      intra_sum = incs[0] + incs[1] + incs[2]
      np.testing.assert_allclose(
          np.asarray(intra_sum),
          np.asarray(inc_single(grid[0], grid[3])),
          atol=atol,
          rtol=atol,
      )
      # Tiny step straddling t = 0.5 matches sum of two halves.
      straddle = inc_single(grid[6], grid[8])
      np.testing.assert_allclose(
          np.asarray(straddle),
          np.asarray(incs[6] + incs[7]),
          atol=atol,
          rtol=atol,
      )

  def test_monte_carlo_moments_covariance_and_leaf_spline(self) -> None:
    num_samples = 8192
    keys = jax.random.split(jax.random.key(1234), num_samples)

    def _eval_batch(
        spline: SplineType, tol: float
    ) -> tuple[jax.Array, jax.Array]:
      def _one(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        vbt = VirtualBrownianTree.create(
            key,
            jnp.float32(0.0),
            jnp.float32(1.0),
            jnp.float32(tol),
            shape=(2,),
            dtype=jnp.float32,
            spline=spline,
        )
        w_a = vbt.evaluate(jnp.float32(0.125))
        w_b = vbt.evaluate(jnp.float32(0.625))
        return w_a, w_b

      return jax.jit(jax.vmap(_one))(keys)

    # Fine tree: verify mean, variance, covariance, and increment independence.
    w_a, w_b = _eval_batch('sqrt', 1.0 / 64.0)
    w_a_np = np.asarray(w_a, dtype=np.float64)
    w_b_np = np.asarray(w_b, dtype=np.float64)
    dw_ab = w_b_np - w_a_np

    np.testing.assert_allclose(w_a_np.mean(axis=0), 0.0, atol=0.02)
    np.testing.assert_allclose(w_b_np.mean(axis=0), 0.0, atol=0.03)
    np.testing.assert_allclose(w_a_np.var(axis=0), 0.125, rtol=0.06)
    np.testing.assert_allclose(w_b_np.var(axis=0), 0.625, rtol=0.06)
    np.testing.assert_allclose(dw_ab.var(axis=0), 0.5, rtol=0.06)
    # Cov(W_a, W_b) = min(0.125, 0.625) = 0.125.
    cov_ab = np.mean(w_a_np * w_b_np, axis=0)
    np.testing.assert_allclose(cov_ab, 0.125, atol=0.02)
    # Disjoint increments W_a and (W_b - W_a) are uncorrelated.
    cov_inc = np.mean(w_a_np * dw_ab, axis=0)
    np.testing.assert_allclose(cov_inc, 0.0, atol=0.02)
    # Independent vector channels.
    cross_cov = float(np.mean(w_b_np[:, 0] * w_b_np[:, 1]))
    self.assertLess(abs(cross_cov), 0.03)

    # Coarse leaf tol = 0.25 at midpoint t = 0.125:
    # 'sqrt' preserves exact Var(W_0.125) = 0.125;
    # 'zero' underestimates to 0.125 - 0.25 / 4 = 0.0625.
    w_mid_sqrt, _ = _eval_batch('sqrt', 0.25)
    w_mid_zero, _ = _eval_batch('zero', 0.25)
    np.testing.assert_allclose(
        np.asarray(w_mid_sqrt, dtype=np.float64).var(axis=0),
        0.125,
        rtol=0.06,
    )
    np.testing.assert_allclose(
        np.asarray(w_mid_zero, dtype=np.float64).var(axis=0),
        0.0625,
        rtol=0.06,
    )

  def test_extreme_tol_shifted_float32_legacy_key_and_mixed_dtypes(
      self,
  ) -> None:
    # Extreme tol < float32 eps must terminate cleanly without hanging or NaNs.
    vbt_tiny = VirtualBrownianTree.create(
        jax.random.key(0),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-30),
        dtype=jnp.float32,
    )
    val_tiny = jax.jit(vbt_tiny.increment)(jnp.float32(0.2), jnp.float32(0.7))
    self.assertEqual(val_tiny.dtype, jnp.float32)
    self.assertTrue(bool(jnp.isfinite(val_tiny)))

    # Coarse tol > t1 - t0 executes 0 loop iterations and remains exact.
    vbt_coarse = VirtualBrownianTree.create(
        jax.random.key(1),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(10.0),
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(
        float(vbt_coarse.increment(jnp.float32(0.2), jnp.float32(0.8))),
        float(
            vbt_coarse.evaluate(jnp.float32(0.8))
            - vbt_coarse.evaluate(jnp.float32(0.2))
        ),
        atol=1e-6,
    )

    # Shifted high-magnitude interval [1000.0, 1000.001] in float32.
    t0 = jnp.float32(1000.0)
    t1 = jnp.float32(1000.001)
    t_mid = jnp.float32(1000.0005)
    vbt_shift = VirtualBrownianTree.create(
        jax.random.key(5), t0, t1, jnp.float32(1e-6), dtype=jnp.float32
    )
    inc1 = vbt_shift.increment(t0, t_mid)
    inc2 = vbt_shift.increment(t_mid, t1)
    inc_tot = vbt_shift.increment(t0, t1)
    self.assertTrue(bool(jnp.isfinite(inc_tot)))
    np.testing.assert_allclose(
        float(inc1 + inc2), float(inc_tot), atol=1e-6, rtol=1e-5
    )

    # Legacy PRNGKey and rbg PRNG backend maintain increment/evaluate parity.
    vbt_rbg = VirtualBrownianTree.create(
        jax.random.key(9, impl='rbg'),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-3),
        shape=(4,),
        dtype=jnp.float32,
    )
    rbg_inc = vbt_rbg.increment(jnp.float32(0.17), jnp.float32(0.83))
    rbg_diff = vbt_rbg.evaluate(jnp.float32(0.83)) - vbt_rbg.evaluate(
        jnp.float32(0.17)
    )
    np.testing.assert_allclose(
        np.asarray(rbg_inc), np.asarray(rbg_diff), atol=1e-6
    )

    vbt_legacy = VirtualBrownianTree.create(
        jax.random.PRNGKey(9),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-3),
        shape=(2,),
        dtype=jnp.float32,
    )
    legacy_inc = jax.jit(vbt_legacy.increment)(
        jnp.float32(0.1), jnp.float32(0.9)
    )
    self.assertEqual(legacy_inc.shape, (2,))
    self.assertTrue(bool(jnp.all(jnp.isfinite(legacy_inc))))

    # Mixed time/noise dtypes work under JAX_NUMPY_DTYPE_PROMOTION=strict.
    if jax.config.jax_enable_x64:
      vbt_mix = VirtualBrownianTree.create(
          jax.random.key(11),
          jnp.float32(0.0),
          jnp.float32(1.0),
          jnp.float32(1e-3),
          dtype=jnp.float64,
      )
      out_mix = vbt_mix.increment(jnp.float64(0.25), jnp.float64(0.75))
      self.assertEqual(out_mix.dtype, jnp.float64)
      self.assertTrue(bool(jnp.isfinite(out_mix)))

    # Low-precision bfloat16 and float16 time/output dtypes work cleanly.
    for low_dt in (jnp.bfloat16, jnp.float16):
      vbt_low = VirtualBrownianTree.create(
          jax.random.key(19),
          jnp.asarray(0.0, dtype=low_dt),
          jnp.asarray(1.0, dtype=low_dt),
          jnp.asarray(1e-3, dtype=low_dt),
          shape=(2,),
          dtype=low_dt,
      )
      inc_low = jax.jit(vbt_low.increment)(
          jnp.asarray(0.25, dtype=low_dt), jnp.asarray(0.75, dtype=low_dt)
      )
      inc_low_rev = jax.jit(vbt_low.increment)(
          jnp.asarray(0.75, dtype=low_dt), jnp.asarray(0.25, dtype=low_dt)
      )
      self.assertEqual(inc_low.dtype, low_dt)
      self.assertTrue(bool(jnp.all(jnp.isfinite(inc_low))))
      np.testing.assert_array_equal(
          np.asarray(inc_low_rev), -np.asarray(inc_low)
      )

    # Empty trailing shape (0,) executes cleanly without shape errors.
    vbt_empty = VirtualBrownianTree.create(
        jax.random.key(23),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-2),
        shape=(0,),
        dtype=jnp.float32,
    )
    self.assertEqual(
        vbt_empty.increment(jnp.float32(0.1), jnp.float32(0.9)).shape, (0,)
    )
    self.assertEqual(vbt_empty.evaluate(jnp.float32(0.5)).shape, (0,))

  def test_vmap_mixed_intervals_and_batched_trees(self) -> None:
    keys = jax.random.split(jax.random.key(55), 3)
    tols = jnp.array([1e-1, 1e-2, 1e-3], dtype=jnp.float32)
    vbts = jax.vmap(
        lambda k, tol: VirtualBrownianTree.create(
            k,
            jnp.float32(0.0),
            jnp.float32(1.0),
            tol,
            shape=(2,),
            dtype=jnp.float32,
        )
    )(keys, tols)
    # Mix zero-length (lo == hi), forward (lo < hi), and reversed (lo > hi).
    t_starts = jnp.array([0.4, 0.2, 0.8], dtype=jnp.float32)
    t_ends = jnp.array([0.4, 0.7, 0.3], dtype=jnp.float32)
    batched_incs = jax.jit(jax.vmap(lambda tr, a, b: tr.increment(a, b)))(
        vbts, t_starts, t_ends
    )
    self.assertEqual(batched_incs.shape, (3, 2))
    np.testing.assert_array_equal(
        np.asarray(batched_incs[0]), np.zeros((2,), dtype=np.float32)
    )
    for i in range(3):
      single = VirtualBrownianTree.create(
          keys[i],
          jnp.float32(0.0),
          jnp.float32(1.0),
          tols[i],
          shape=(2,),
          dtype=jnp.float32,
      ).increment(t_starts[i], t_ends[i])
      np.testing.assert_allclose(
          np.asarray(batched_incs[i]), np.asarray(single), atol=1e-6
      )

  def test_grad_safety_and_tracer_leaks(self) -> None:
    vbt = VirtualBrownianTree.create(
        jax.random.key(3),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-2),
        dtype=jnp.float32,
    )

    def loss(scale: jax.Array, t_query: jax.Array) -> jax.Array:
      dw = vbt.increment(jnp.float32(0.0), t_query)
      return scale * dw + jnp.square(t_query)

    with jax.check_tracer_leaks(True):
      g_scale, g_t = jax.jit(jax.grad(loss, argnums=(0, 1)))(
          jnp.float32(2.0), jnp.float32(0.5)
      )
    np.testing.assert_allclose(
        float(g_scale),
        float(vbt.increment(jnp.float32(0.0), jnp.float32(0.5))),
        atol=1e-6,
    )
    # Gradient through `vbt` is stopped, so d/dt comes solely from t^2 -> 2t.
    np.testing.assert_allclose(float(g_t), 1.0, atol=1e-6)

  def test_shard_map_vma_and_disable_auto_pcast(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)

    expected_t = np.asarray(
        jax.jit(
            jax.vmap(
                lambda tb: VirtualBrownianTree.create(
                    jax.random.key(21),
                    jnp.float32(0.0),
                    jnp.float32(1.0),
                    jnp.float32(1e-2),
                    shape=(2,),
                    dtype=jnp.float32,
                ).increment(jnp.float32(0.1), tb)
            )
        )(jnp.array([0.35, 0.85], dtype=jnp.float32))
    )
    expected_v = np.asarray(
        jax.jit(
            jax.vmap(
                lambda k: VirtualBrownianTree.create(
                    k,
                    jnp.float32(0.0),
                    jnp.float32(1.0),
                    jnp.float32(1e-2),
                    shape=(2,),
                    dtype=jnp.float32,
                ).increment(jnp.float32(0.2), jnp.float32(0.7))
            )
        )(jax.random.split(jax.random.key(33), 2))
    )

    for axis_type in (
        sharding.AxisType.Auto,
        sharding.AxisType.Explicit,
    ):
      mesh = make_mesh(
          (2, 2), ('batch', 'domain'), axis_types=(axis_type, axis_type)
      )
      b_spec = sharding.PartitionSpec('batch')
      rep_spec = sharding.PartitionSpec()

      t_ends = jax.device_put(
          jnp.array([0.35, 0.85], dtype=jnp.float32),
          sharding.NamedSharding(mesh, b_spec),
      )
      vbt_rep = VirtualBrownianTree.create(
          jax.device_put(
              jax.random.key(21), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(0.0), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(1.0), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(1e-2), sharding.NamedSharding(mesh, rep_spec)
          ),
          shape=(2,),
          dtype=jnp.float32,
      )

      def _query_varying_t(
          t_b: jax.Array, tree: VirtualBrownianTree
      ) -> jax.Array:
        return tree.increment(jnp.float32(0.1), jnp.squeeze(t_b, axis=0))[
            None, :
        ]

      with set_test_device_count.disable_auto_pcast():
        # Unvarying `domain` axis stays untainted (out_specs=b_spec).
        out = jax.shard_map(
            _query_varying_t,
            mesh=mesh,
            in_specs=(b_spec, rep_spec),
            out_specs=b_spec,
            check_vma=True,
        )(t_ends, vbt_rep)
      np.testing.assert_allclose(np.asarray(out), expected_t, atol=1e-6)

      # Varying `vbt` (per-shard keys) with unvarying scalar times.
      keys_b = jax.device_put(
          jax.random.split(jax.random.key(33), 2),
          sharding.NamedSharding(mesh, b_spec),
      )

      def _query_varying_vbt(key_b: jax.Array) -> jax.Array:
        local_vbt = VirtualBrownianTree.create(
            jnp.squeeze(key_b, axis=0),
            jnp.float32(0.0),
            jnp.float32(1.0),
            jnp.float32(1e-2),
            shape=(2,),
            dtype=jnp.float32,
        )
        return local_vbt.increment(jnp.float32(0.2), jnp.float32(0.7))[None, :]

      with set_test_device_count.disable_auto_pcast():
        out_v = jax.shard_map(
            _query_varying_vbt,
            mesh=mesh,
            in_specs=b_spec,
            out_specs=b_spec,
            check_vma=True,
        )(keys_b)
      np.testing.assert_allclose(np.asarray(out_v), expected_v, atol=1e-6)

  def test_input_validation(self) -> None:
    key = jax.random.key(0)
    with self.assertRaisesRegex(ValueError, 't0 < t1'):
      VirtualBrownianTree.create(key, 1.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 't0 < t1'):
      VirtualBrownianTree.create(key, 2.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 'tol must be positive'):
      VirtualBrownianTree.create(key, 0.0, 1.0, 0.0)
    with self.assertRaisesRegex(ValueError, 'tol must be positive'):
      VirtualBrownianTree.create(key, 0.0, 1.0, -0.1)
    bad_spline: Any = 'cubic'
    with self.assertRaisesRegex(ValueError, 'spline'):
      VirtualBrownianTree.create(key, 0.0, 1.0, 0.1, spline=bad_spline)
    with self.assertRaisesRegex(ValueError, 'shape'):
      VirtualBrownianTree.create(key, 0.0, 1.0, 0.1, shape=(-1,))
    with self.assertRaisesRegex(ValueError, 'floating-point'):
      VirtualBrownianTree.create(key, 0.0, 1.0, 0.1, dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, 'PRNG key'):
      VirtualBrownianTree.create(jnp.float32(1.0), 0.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 'PRNG key'):
      VirtualBrownianTree.create(jnp.uint32(0), 0.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 'PRNG key'):
      VirtualBrownianTree.create(jax.random.split(key, 2), 0.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 'PRNG key'):
      VirtualBrownianTree.create(
          jnp.zeros((2, 2), dtype=jnp.uint32), 0.0, 1.0, 0.1
      )
    with self.assertRaisesRegex(ValueError, 'real scalar'):
      VirtualBrownianTree.create(key, True, 1.0, 0.1)

    vbt = VirtualBrownianTree.create(key, 0.0, 1.0, 0.1)
    with self.assertRaisesRegex(ValueError, 'scalar times'):
      vbt.evaluate(jnp.array([0.2, 0.5]))

  def test_anticancellation_tiny_interval_straddling_midpoint(self) -> None:
    delta = np.float32(2.0**-14)
    tol = np.float32(2.0**-16)
    keys = jax.random.split(jax.random.key(314), 4096)

    def sample_inc(k: jax.Array) -> jax.Array:
      vbt = VirtualBrownianTree.create(
          k, t0=0.0, t1=1.0, tol=tol, shape=(), dtype=jnp.float32
      )
      return vbt.increment(np.float32(0.5) - delta, np.float32(0.5) + delta)

    incs = np.asarray(jax.vmap(sample_inc)(keys), dtype=np.float64)
    self.assertTrue(bool(np.all(np.isfinite(incs))))
    np.testing.assert_allclose(np.var(incs), 2.0 * float(delta), rtol=0.08)

  def test_negative_and_asymmetric_domains_and_out_of_domain_clamping(
      self,
  ) -> None:
    key = jax.random.key(77)
    for t0, t1, t_mid in ((-3.5, -1.0, -2.25), (-2.0, 1.5, 0.0)):
      for spline in ('sqrt', 'zero'):
        vbt = VirtualBrownianTree.create(
            key,
            t0=t0,
            t1=t1,
            tol=1e-4,
            shape=(2,),
            dtype=jnp.float64,
            spline=spline,
        )
        np.testing.assert_allclose(vbt.evaluate(t0), 0.0, atol=1e-15)
        inc_a = vbt.increment(t0, t_mid)
        inc_b = vbt.increment(t_mid, t1)
        rtol = 1e-7 if jax.config.x64_enabled else 1e-5
        atol = 1e-13 if jax.config.x64_enabled else 1e-5
        np.testing.assert_allclose(
            inc_a + inc_b, vbt.increment(t0, t1), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            vbt.increment(t_mid, t0), -inc_a, rtol=rtol, atol=atol
        )
        # Out-of-domain clamping on increment.
        np.testing.assert_allclose(
            vbt.increment(t0 - 2.0, t0 - 0.25), 0.0, atol=1e-15
        )
        np.testing.assert_allclose(
            vbt.increment(t1 + 0.25, t1 + 3.0), 0.0, atol=1e-15
        )
        np.testing.assert_allclose(
            vbt.increment(t0 - 2.0, t_mid),
            vbt.evaluate(t_mid),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            vbt.increment(t_mid, t1 + 2.0),
            vbt.increment(t_mid, t1),
            rtol=rtol,
            atol=atol,
        )

    # Monte Carlo variance check across [-1.25, 0.75] (width 2.0).
    keys = jax.random.split(jax.random.key(88), 2048)
    samples = np.asarray(
        jax.vmap(
            lambda k: VirtualBrownianTree.create(
                k, t0=-2.0, t1=1.5, tol=1e-3, shape=(), dtype=jnp.float64
            ).increment(-1.25, 0.75)
        )(keys)
    )
    np.testing.assert_allclose(np.var(samples), 2.0, rtol=0.1)

  def test_pytree_roundtrip_jit_reuse_and_extra_validation_guards(self) -> None:
    vbt1 = VirtualBrownianTree.create(
        jax.random.key(1),
        t0=0.0,
        t1=1.0,
        tol=1e-3,
        shape=(3,),
        dtype=jnp.float64,
    )
    vbt2 = VirtualBrownianTree.create(
        jax.random.key(2),
        t0=0.0,
        t1=1.0,
        tol=1e-3,
        shape=(3,),
        dtype=jnp.float64,
    )
    leaves, treedef = jax.tree.flatten(vbt1)
    self.assertLen(leaves, 4)
    restored = jax.tree.unflatten(treedef, leaves)
    np.testing.assert_allclose(restored.evaluate(0.5), vbt1.evaluate(0.5))

    compile_count = 0

    @jax.jit
    def eval_mid(tree: VirtualBrownianTree) -> jax.Array:
      nonlocal compile_count
      compile_count += 1
      return tree.increment(0.2, 0.8)

    y1 = eval_mid(vbt1)
    y2 = eval_mid(vbt2)
    self.assertEqual(compile_count, 1)
    self.assertFalse(bool(np.allclose(y1, y2)))

    k = jax.random.key(0)
    with self.assertRaises(ValueError):
      VirtualBrownianTree.create(k, t0=float('nan'), t1=1.0, tol=1e-3)
    with self.assertRaises(ValueError):
      VirtualBrownianTree.create(k, t0=0.0, t1=float('inf'), tol=1e-3)
    with self.assertRaises(ValueError):
      VirtualBrownianTree.create(k, t0=0.0, t1=1.0, tol=float('nan'))
    with self.assertRaises((TypeError, ValueError)):
      VirtualBrownianTree.create(k, t0=0.0, t1=1.0, tol=1e-3, shape=(True,))
    with self.assertRaises(ValueError):
      vbt1.increment(0.1, jnp.array([0.5, 0.6]))


if __name__ == '__main__':
  if 'JAX_ENABLE_X64' not in os.environ:
    jax.config.update('jax_enable_x64', True)
  absltest.main()
