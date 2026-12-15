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

"""Tests for Stratonovich Euler-Heun SDE integration and adjoint gradients."""

import functools
import os
from typing import Any, Literal

from absl.testing import absltest
import jax
from jax import grad
from jax import sharding
from jax.experimental import checkify
from jax.experimental.ode import odeint
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.sde.sdeint import AdaptiveStats
from swirl_fem.sde.sdeint import brownian_increment
from swirl_fem.sde.sdeint import brownian_path
from swirl_fem.sde.sdeint import coerce_like_state
from swirl_fem.sde.sdeint import ito_to_stratonovich
from swirl_fem.sde.sdeint import ravel_first_arg
from swirl_fem.sde.sdeint import sdeint
from swirl_fem.sde.sdeint import sdeint_adaptive
from swirl_fem.sde.sdeint import sdeint_stateless
from swirl_fem.sde.sdeint import solve_sde
from swirl_fem.sde.sdeint import VirtualBrownianTree

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class SdeintTest(absltest.TestCase):

  def test_drift_simple(self) -> None:
    n = 512
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(1.0, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)

    def f(y: jax.Array, t: jax.Array) -> jax.Array:
      del t
      return y

    def fg(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, float]:
      del dw_step
      return f(y, t), 0.0

    y1 = sdeint(fg, y0, ts, dw)
    _, expected_y1 = odeint(f, y0, ts)
    np.testing.assert_allclose(expected_y1, y1, atol=1e-3, rtol=1e-3)

  def test_drift_multiple_timepoints(self) -> None:
    n = 512
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(1.0, dtype=jnp.float64)
    ts = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64)

    def f(y: jax.Array, t: jax.Array) -> jax.Array:
      del t
      return y

    def fg(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, float]:
      del dw_step
      return f(y, t), 0.0

    ys = sdeint(fg, y0, ts, dw)
    expected_ys = odeint(f, y0, ts)
    np.testing.assert_allclose(expected_ys[1:], ys, atol=1e-3, rtol=1e-3)

  def test_diffusion_simple(self) -> None:
    n = 512
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(1.0, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    alpha = 0.2

    def f(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[float, jax.Array]:
      del t
      return 0.0, alpha * y * dw_step

    y1 = sdeint(f, y0, ts, dw)
    np.testing.assert_allclose(
        y0 * jnp.exp(alpha * dw.sum()), y1, atol=1e-3, rtol=1e-3
    )

  def test_linear_drift_and_diffusion(self) -> None:
    n = 512
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(1.0, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mu = 1.5
    sigma = 0.25

    def f(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return mu * y, sigma * y * dw_step

    y1 = sdeint(f, y0, ts, dw)
    np.testing.assert_allclose(
        y0 * jnp.exp(mu + sigma * dw.sum()), y1, atol=1e-3, rtol=1e-2
    )

  def test_grad_wrt_state(self) -> None:
    n = 512
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(2.0, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mu = 1.5
    sigma = 0.25

    def f(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return mu * y, sigma * y * dw_step

    grad_wrt_y = grad(lambda z: sdeint(f, z, ts, dw)[0])(y0)
    np.testing.assert_allclose(
        jnp.exp(mu + sigma * dw.sum()), grad_wrt_y, atol=1e-3, rtol=1e-2
    )

  def test_grad_wrt_params(self) -> None:
    n = 1024
    dw = brownian_path(rng=jax.random.key(42), n=n, dtype=jnp.float64)
    y0 = jnp.array(1.5, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    mu = 1.2
    sigma = 0.1

    def f(
        theta: list[jax.Array],
        y: jax.Array,
        t: jax.Array,
        dw_step: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return theta[0] * y, theta[1] * y * dw_step

    grad_wrt_theta = grad(
        lambda theta: sdeint(functools.partial(f, theta), y0, ts, dw)[0]
    )([mu, sigma])

    w1 = dw.sum()
    expected = jnp.array(
        [y0 * jnp.exp(mu + sigma * w1), y0 * w1 * jnp.exp(mu + sigma * w1)]
    )
    np.testing.assert_allclose(expected, grad_wrt_theta, atol=1e-3, rtol=1e-2)

  def test_multivariate_grad_wrt_params(self) -> None:
    n = 1024
    rng = jax.random.key(42)
    y0 = jnp.array([1.0, 1.5], dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    theta0 = jnp.array([[1.0, 2.0], [0.3, 0.4]], dtype=jnp.float64)
    dw = jax.vmap(
        functools.partial(brownian_path, n=n, dtype=jnp.float64), out_axes=-1
    )(jax.random.split(rng, 2))

    def f(
        theta: jax.Array, y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return theta[0] @ y, (theta[1] @ y) * dw_step

    def loss(theta: jax.Array) -> jax.Array:
      diag_theta = jax.vmap(jnp.diag)(theta)
      y1 = sdeint(functools.partial(f, diag_theta), y0, ts, dw)[0]
      return y1.sum()

    grad_wrt_theta = grad(loss)(theta0)
    w1 = dw.sum(axis=0)
    exp_term = jnp.exp(theta0[0] + theta0[1] * w1)
    expected = jnp.stack([y0 * exp_term, y0 * w1 * exp_term])
    np.testing.assert_allclose(expected, grad_wrt_theta, atol=1e-3, rtol=1e-2)

  def test_input_validation(self) -> None:
    dw = brownian_path(rng=jax.random.key(0), n=10)
    with self.assertRaisesRegex(ValueError, 'at least 2'):
      sdeint(lambda y, t, w: (y, y * w), jnp.array(1.0), jnp.array([0.0]), dw)
    with self.assertRaisesRegex(ValueError, 'positive multiple'):
      sdeint(
          lambda y, t, w: (y, y * w),
          jnp.array(1.0),
          jnp.array([0.0, 0.3, 0.6, 1.0]),
          dw,
      )

  def test_nondiff_args_mixed_dtypes_pytree_tracer_leaks_and_ravel(
      self,
  ) -> None:
    dw = brownian_path(rng=jax.random.key(7), n=128, dtype=jnp.float32)
    ts = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64)

    # Non-inexact `*args` (bool, int32, typed PRNG key) and closed-over values.
    def dyn_nondiff(
        y: jax.Array,
        t: jax.Array,
        dw_step: jax.Array,
        theta: jax.Array,
        negate: jax.Array,
        power: jax.Array,
        rng_arg: jax.Array,
        closed_scale: jax.Array,
        closed_flag: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      del t
      sign = jnp.where(negate ^ closed_flag, -1.0, 1.0).astype(y.dtype)
      mult = jnp.asarray(power, dtype=y.dtype) * closed_scale.astype(y.dtype)
      jitter = jnp.float32(0.0) * jax.random.uniform(
          rng_arg, (), dtype=jnp.float32
      )
      drift = (sign * mult * theta.astype(y.dtype) + jitter.astype(y.dtype)) * y
      return drift, jnp.float32(0.1).astype(y.dtype) * y * dw_step.astype(
          y.dtype
      )

    def raw_loss(
        y0: jax.Array,
        theta: jax.Array,
        closed_scale: jax.Array,
        negate: jax.Array,
        power: jax.Array,
        rng_arg: jax.Array,
        closed_flag: jax.Array,
    ) -> jax.Array:
      fn = lambda y, t, w, th, ng, pw, rk: dyn_nondiff(
          y, t, w, th, ng, pw, rk, closed_scale, closed_flag
      )
      ys = sdeint(fn, y0, ts, dw, theta, negate, power, rng_arg)
      return jnp.sum(ys[-1])

    static_flag = jnp.bool_(False)

    def explicit_loss(
        y0: jax.Array,
        theta: jax.Array,
        closed_scale: jax.Array,
        negate: jax.Array,
        power: jax.Array,
        rng_arg: jax.Array,
    ) -> jax.Array:
      return raw_loss(
          y0, theta, closed_scale, negate, power, rng_arg, static_flag
      )

    jit_loss = jax.jit(explicit_loss)
    y0_f32 = jnp.array([1.0, 2.0], dtype=jnp.float32)
    theta_f64 = jnp.array(0.5, dtype=jnp.float64)
    scale_f32 = jnp.array(1.5, dtype=jnp.float32)
    with jax.check_tracer_leaks(True):
      # Verify eager `grad`, `jit(grad(...))`, and `grad(jit(...))` with
      # non-inexact `*args` (bool, int32, typed key), closed-over bool/float,
      # and mixed float32/float64 leaves.
      gy0, gth0, gsc0 = jax.grad(explicit_loss, argnums=(0, 1, 2))(
          y0_f32,
          theta_f64,
          scale_f32,
          jnp.bool_(False),
          jnp.int32(2),
          jax.random.key(9),
      )
      gy, gth, gsc = jax.jit(jax.grad(explicit_loss, argnums=(0, 1, 2)))(
          y0_f32,
          theta_f64,
          scale_f32,
          jnp.bool_(False),
          jnp.int32(2),
          jax.random.key(9),
      )
      gy2, gth2, gsc2 = jax.grad(jit_loss, argnums=(0, 1, 2))(
          y0_f32,
          theta_f64,
          scale_f32,
          jnp.bool_(False),
          jnp.int32(2),
          jax.random.key(9),
      )
    np.testing.assert_allclose(np.asarray(gy0), np.asarray(gy), atol=1e-6)
    np.testing.assert_allclose(np.asarray(gth0), np.asarray(gth), atol=1e-6)
    np.testing.assert_allclose(np.asarray(gsc0), np.asarray(gsc), atol=1e-6)
    np.testing.assert_allclose(np.asarray(gy), np.asarray(gy2), atol=1e-6)
    np.testing.assert_allclose(np.asarray(gth), np.asarray(gth2), atol=1e-6)
    np.testing.assert_allclose(np.asarray(gsc), np.asarray(gsc2), atol=1e-6)
    self.assertEqual(gy.dtype, jnp.float32)
    self.assertEqual(gth.dtype, theta_f64.dtype)
    self.assertEqual(gsc.dtype, jnp.float32)
    # Effective drift is 2 * 1.5 * 0.5 = 1.5, sigma = 0.1.
    w_tot = float(dw.sum())
    exp_factor = np.exp(1.5 + 0.1 * w_tot)
    np.testing.assert_allclose(
        np.asarray(gy), np.full((2,), exp_factor), rtol=2e-2
    )
    np.testing.assert_allclose(float(gth), 3.0 * 3.0 * exp_factor, rtol=2e-2)

    # Multi-leaf mixed-dtype PyTree state with scalar diffusion broadcast.
    pytree_y0 = {
        'fast': jnp.array([1.0, -0.5], dtype=jnp.float32),
        'slow': jnp.array([2.0], dtype=jnp.float64),
    }
    ys_tree = sdeint(
        lambda y, t, w: (
            jax.tree.map(lambda a: jnp.asarray(0.5, dtype=a.dtype) * a, y),
            0.0,
        ),
        pytree_y0,
        ts,
        dw,
    )
    self.assertEqual(ys_tree['fast'].dtype, jnp.float32)
    self.assertEqual(ys_tree['slow'].dtype, pytree_y0['slow'].dtype)
    np.testing.assert_allclose(
        np.asarray(ys_tree['fast'][-1]),
        np.asarray(pytree_y0['fast']) * np.exp(0.5),
        rtol=5e-3,
    )

    # Public `ravel_first_arg` remains available and functional.
    flat_y0, unravel = ravel_pytree({'u': jnp.array([1.0, 3.0])})
    wrapped = ravel_first_arg(lambda s, c: ({'u': c * s['u']}, 0.0), unravel)
    d_flat, g_flat = wrapped(flat_y0, jnp.asarray(2.0, dtype=flat_y0.dtype))
    np.testing.assert_allclose(np.asarray(d_flat), [2.0, 6.0])
    np.testing.assert_allclose(np.asarray(g_flat), [0.0, 0.0])

  def test_2d_manual_shard_map_and_no_auto_pcast(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)

    def _check_axis_type(axis_type: jax.sharding.AxisType) -> None:
      mesh = make_mesh(
          (2, 2), ('batch', 'domain'), axis_types=(axis_type, axis_type)
      )
      b_spec = jax.sharding.PartitionSpec('batch')
      rep_spec = jax.sharding.PartitionSpec()
      y0 = jax.device_put(
          jnp.array([1.0, 2.0], dtype=jnp.float32),
          jax.sharding.NamedSharding(mesh, b_spec),
      )
      theta = jax.device_put(
          jnp.float32(0.4), jax.sharding.NamedSharding(mesh, rep_spec)
      )
      ts = jax.device_put(
          jnp.array([0.0, 1.0], dtype=jnp.float32),
          jax.sharding.NamedSharding(mesh, rep_spec),
      )
      dw = jax.device_put(
          jnp.zeros((64,), dtype=jnp.float32),
          jax.sharding.NamedSharding(mesh, rep_spec),
      )

      def shard_step(
          y_loc: jax.Array, th: jax.Array, t_loc: jax.Array, dw_loc: jax.Array
      ) -> jax.Array:
        def fn(
            y: jax.Array, t: jax.Array, w: jax.Array, p: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
          del t
          return p * y, y * w

        out = sdeint(fn, jnp.squeeze(y_loc, 0), t_loc, dw_loc, th)
        return out[-1][None]

      with set_test_device_count.disable_auto_pcast():
        # `domain` remains untainted so `out_specs=b_spec` passes check_vma.
        y1 = jax.shard_map(
            shard_step,
            mesh=mesh,
            in_specs=(b_spec, rep_spec, rep_spec, rep_spec),
            out_specs=b_spec,
            check_vma=True,
        )(y0, theta, ts, dw)
        np.testing.assert_allclose(
            np.asarray(y1), np.array([1.0, 2.0]) * np.exp(0.4), rtol=5e-3
        )

        def sharded_loss(th: jax.Array) -> jax.Array:
          return jax.shard_map(
              lambda y_l, p, t_l, w_l: jax.lax.psum(
                  jnp.sum(shard_step(y_l, p, t_l, w_l)), 'batch'
              ),
              mesh=mesh,
              in_specs=(b_spec, rep_spec, rep_spec, rep_spec),
              out_specs=rep_spec,
              check_vma=True,
          )(y0, th, ts, dw)

        with jax.set_mesh(mesh):
          g_th = float(jax.grad(sharded_loss)(theta))
        np.testing.assert_allclose(g_th, 3.0 * np.exp(0.4), rtol=5e-3)

    _check_axis_type(jax.sharding.AxisType.Auto)
    _check_axis_type(jax.sharding.AxisType.Explicit)

  def test_large_t0_float32_does_not_drop_steps(self) -> None:
    # Regression for cumulative `t + dt` with `t < t1` previously dropped
    # 2 of 10 steps on [1000.0, 1000.001] in float32 (returning ~0.8 vs 1.0).
    t0 = jnp.float32(1000.0)
    t1 = jnp.float32(1000.001)
    n = 10
    dw = jnp.full((n,), 0.1, dtype=jnp.float32)
    ts = jnp.array([t0, t1], dtype=jnp.float32)
    y0 = jnp.float32(0.0)

    def pure_diff(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del y, t
      return jnp.float32(0.0), dw_step

    y1 = sdeint(pure_diff, y0, ts, dw)
    np.testing.assert_allclose(float(y1[0]), 1.0, atol=1e-6)

  def test_fused_adjoint_evaluates_shared_backbone_once_per_stage(self) -> None:
    # Regression for `_aug_f` should invoke `jax.vjp` once on the combined
    # `(drift, diff)` function rather than evaluating `f` twice per stage.
    y0 = jnp.array(1.0, dtype=jnp.float32)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float32)
    dw = brownian_path(rng=jax.random.key(0), n=4, dtype=jnp.float32)
    theta0 = jnp.array(0.5, dtype=jnp.float32)

    def shared_backbone_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      h = jnp.tanh(th * y)
      return h, jnp.float32(0.2) * h * dw_step

    def grad_loss(th: jax.Array) -> jax.Array:
      return jax.grad(lambda p: sdeint(shared_backbone_sde, y0, ts, dw, p)[0])(
          th
      )

    jaxpr_text = str(jax.make_jaxpr(grad_loss)(theta0))
    # Forward scan has 2 stages (tanh=2); fused backward scan has 2 stages
    # (tanh=2) instead of evaluating `_drift_fn` and `_diff_fn` separately (3+).
    # Verify tanh primal evaluations inside the whole grad jaxpr <= 4.
    tanh_count = jaxpr_text.count('tanh ')
    self.assertLessEqual(tanh_count, 4, msg=jaxpr_text)
    self.assertTrue(np.isfinite(float(grad_loss(theta0))))

  def test_sdeint_stateless_matches_materialized_forward_and_grad(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    tol = 1e-13 if jax.config.jax_enable_x64 else 1e-6
    rng = jax.random.key(123)
    ts = jnp.array([0.0, 0.5, 1.0], dtype=dtype)
    steps_per_segment = 16
    noise_shape = (2,)
    y0 = jnp.array([1.2, -0.7], dtype=dtype)
    theta0 = jnp.array([0.6, -0.3], dtype=dtype)

    # Materialize the exact same `fold_in` increments for reference parity.
    dt_seg = jnp.asarray(0.5 / steps_per_segment, dtype=dtype)
    total_steps = 2 * steps_per_segment
    dw_mat = jnp.stack([
        brownian_increment(rng, k, dt_seg, noise_shape, dtype)
        for k in range(total_steps)
    ])

    def dyn(
        y: jax.Array, t: jax.Array, dw_step: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      offset = jnp.asarray(0.1, dtype=y.dtype)
      return (
          th[0] * y + jnp.sin(t) * jnp.ones_like(y),
          (th[1] * y + offset) * dw_step,
      )

    ys_ref = sdeint(dyn, y0, ts, dw_mat, theta0)
    ys_stateless = sdeint_stateless(
        dyn,
        y0,
        ts,
        rng,
        steps_per_segment,
        theta0,
        noise_shape=noise_shape,
        noise_dtype=dtype,
    )
    np.testing.assert_allclose(
        np.asarray(ys_stateless), np.asarray(ys_ref), atol=tol, rtol=tol
    )

    g_ref = jax.grad(
        lambda z, p: jnp.sum(sdeint(dyn, z, ts, dw_mat, p)[-1]),
        argnums=(0, 1),
    )(y0, theta0)
    with jax.check_tracer_leaks(True):
      g_stateless = jax.grad(
          lambda z, p: jnp.sum(
              sdeint_stateless(
                  dyn,
                  z,
                  ts,
                  rng,
                  steps_per_segment,
                  p,
                  noise_shape=noise_shape,
                  noise_dtype=dtype,
              )[-1]
          ),
          argnums=(0, 1),
      )(y0, theta0)
    np.testing.assert_allclose(
        np.asarray(g_stateless[0]), np.asarray(g_ref[0]), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.asarray(g_stateless[1]), np.asarray(g_ref[1]), atol=tol, rtol=tol
    )

    # Input validation on `brownian_increment` and `sdeint_stateless`.
    with self.assertRaisesRegex(ValueError, 'step_idx'):
      brownian_increment(rng, -1, 0.1)
    with self.assertRaisesRegex(ValueError, 'step_idx'):
      brownian_increment(rng, True, 0.1)
    with self.assertRaisesRegex(ValueError, 'dt_step'):
      brownian_increment(rng, 0, -0.1)
    with self.assertRaisesRegex(ValueError, 'steps_per_segment'):
      sdeint_stateless(dyn, y0, ts, rng, True, theta0)

    # Varying `step_idx` with unvarying `rng` works under `auto_pcast(False)`.
    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',))
    part = sharding.PartitionSpec('i')
    idxs = jax.device_put(
        jnp.arange(_NUM_DEVICES, dtype=jnp.uint32),
        sharding.NamedSharding(jax_mesh, part),
    )
    with set_test_device_count.disable_auto_pcast():
      sharded_dw = jax.shard_map(
          lambda idx: brownian_increment(
              rng, jnp.squeeze(idx, axis=0), 0.25, shape=(2,), dtype=dtype
          )[None, :],
          mesh=jax_mesh,
          in_specs=part,
          out_specs=part,
          check_vma=True,
      )(idxs)
    expected_dw = np.stack([
        np.asarray(brownian_increment(rng, k, 0.25, (2,), dtype))
        for k in range(_NUM_DEVICES)
    ])
    np.testing.assert_allclose(np.asarray(sharded_dw), expected_dw, atol=tol)

  def test_adaptive_ode_ou_and_gbm_accuracy(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    # 1. Pure ODE limit (sigma = 0): dY/dt = -2 Y + cos(t).
    ts_ode = jnp.array([0.0, 0.5, 1.5], dtype=dtype)
    y0_ode = jnp.asarray(1.25, dtype=dtype)
    vbt_ode = VirtualBrownianTree.create(
        jax.random.key(0),
        ts_ode[0],
        ts_ode[-1],
        jnp.asarray(1e-4, dtype=dtype),
        dtype=dtype,
    )

    def ode_rhs(y: jax.Array, t: jax.Array) -> jax.Array:
      return jnp.asarray(-2.0, dtype=y.dtype) * y + jnp.cos(t).astype(y.dtype)

    def ode_as_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, float]:
      del dw_step
      return ode_rhs(y, t), 0.0

    ys_ode, stats_ode = sdeint_adaptive(
        ode_as_sde,
        y0_ode,
        ts_ode,
        vbt_ode,
        rtol=1e-4,
        atol=1e-6,
        return_stats=True,
    )
    ref_ode = odeint(ode_rhs, y0_ode, ts_ode, rtol=1e-8, atol=1e-10)[1:]
    np.testing.assert_allclose(
        np.asarray(ys_ode), np.asarray(ref_ode), atol=5e-4, rtol=5e-4
    )
    self.assertIsInstance(stats_ode, AdaptiveStats)
    self.assertEqual(stats_ode.num_steps.dtype, jnp.int32)
    self.assertEqual(
        int(stats_ode.num_steps),
        int(stats_ode.num_accepted) + int(stats_ode.num_rejected),
    )

    # 2. Additive-noise Ornstein-Uhlenbeck SDE compared against fine reference
    # on the exact same VirtualBrownianTree path.
    ts_ou = jnp.array([0.0, 1.0], dtype=dtype)
    vbt_ou = VirtualBrownianTree.create(
        jax.random.key(17),
        ts_ou[0],
        ts_ou[-1],
        jnp.asarray(1.0 / 2048.0, dtype=dtype),
        dtype=dtype,
    )
    lam = jnp.asarray(1.5, dtype=dtype)
    sig_ou = jnp.asarray(0.4, dtype=dtype)
    y0_ou = jnp.asarray(0.8, dtype=dtype)

    def ou_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return -lam * y, sig_ou * dw_step

    grid_ref = jnp.linspace(0.0, 1.0, 1025, dtype=dtype)
    dw_ref = jax.vmap(vbt_ou.increment)(grid_ref[:-1], grid_ref[1:])
    y_ou_ref = sdeint(ou_sde, y0_ou, ts_ou, dw_ref)
    y_ou_adapt = sdeint_adaptive(
        ou_sde, y0_ou, ts_ou, vbt_ou, rtol=1e-3, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(y_ou_adapt), np.asarray(y_ou_ref), atol=5e-3, rtol=5e-3
    )

    # 3. Multiplicative Stratonovich GBM (single & multi-segment) vs closed-form
    # Y(t) = Y_0 * exp(mu * t + sigma * W(t)).
    ts_gbm = jnp.array([0.0, 0.3, 0.7, 1.0], dtype=dtype)
    vbt_gbm = VirtualBrownianTree.create(
        jax.random.key(99),
        ts_gbm[0],
        ts_gbm[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    y0_gbm = jnp.asarray(1.5, dtype=dtype)
    mu = jnp.asarray(0.8, dtype=dtype)
    sigma = jnp.asarray(0.35, dtype=dtype)

    def gbm_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return mu * y, sigma * y * dw_step

    ys_gbm = sdeint_adaptive(
        gbm_sde, y0_gbm, ts_gbm, vbt_gbm, rtol=1e-3, atol=1e-5
    )
    ws_gbm = jax.vmap(vbt_gbm.evaluate)(ts_gbm[1:])
    expected_gbm = y0_gbm * jnp.exp(mu * ts_gbm[1:] + sigma * ws_gbm)
    np.testing.assert_allclose(
        np.asarray(ys_gbm), np.asarray(expected_gbm), atol=5e-3, rtol=5e-3
    )

  def test_adaptive_strong_convergence_and_stiff_pulse_rejections(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ts = jnp.array([0.0, 1.0], dtype=dtype)
    vbt = VirtualBrownianTree.create(
        jax.random.key(5),
        ts[0],
        ts[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    y0 = jnp.asarray(1.0, dtype=dtype)
    mu = jnp.asarray(0.6, dtype=dtype)
    sigma = jnp.asarray(0.4, dtype=dtype)
    w1 = vbt.evaluate(ts[-1])
    exact_y1 = float(y0 * jnp.exp(mu + sigma * w1))

    def gbm(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return mu * y, sigma * y * dw_step

    errors = []
    step_counts = []
    for rtol in (1e-1, 1e-2, 1e-3):
      y1, stats = sdeint_adaptive(
          gbm,
          y0,
          ts,
          vbt,
          rtol=rtol,
          atol=rtol * 1e-2,
          dt0=jnp.asarray(0.25, dtype=dtype),
          return_stats=True,
      )
      errors.append(abs(float(y1[0]) - exact_y1))
      step_counts.append(int(stats.num_steps))
    self.assertLess(errors[-1], errors[0])
    self.assertGreater(step_counts[-1], step_counts[0])

    # Localized stiff pulse at t = 0.5: dY = 20 * sech^2(20 * (t - 0.5)) dt.
    # Exact integral over [0, 1] is 2 * tanh(10).
    beta = jnp.asarray(20.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    def pulse_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del y, dw_step
      sech = jnp.asarray(1.0, dtype=t.dtype) / jnp.cosh(beta * (t - half))
      return beta * sech * sech, jnp.zeros((), dtype=t.dtype)

    y_pulse, stats_pulse = sdeint_adaptive(
        pulse_sde,
        jnp.asarray(0.0, dtype=dtype),
        ts,
        vbt,
        rtol=1e-3,
        atol=1e-4,
        dt0=jnp.asarray(0.1, dtype=dtype),
        dt_max=jnp.asarray(0.1, dtype=dtype),
        return_stats=True,
    )
    expected_pulse = float(2.0 * np.tanh(10.0))
    np.testing.assert_allclose(float(y_pulse[0]), expected_pulse, atol=5e-3)
    self.assertGreater(int(stats_pulse.num_rejected), 0)
    self.assertEqual(
        int(stats_pulse.num_steps),
        int(stats_pulse.num_accepted) + int(stats_pulse.num_rejected),
    )

  def test_adaptive_adjoint_gradients(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ts = jnp.array([0.0, 0.4, 1.0], dtype=dtype)
    vbt = VirtualBrownianTree.create(
        jax.random.key(31),
        ts[0],
        ts[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    y0 = jnp.asarray(1.4, dtype=dtype)
    theta0 = jnp.array([0.9, 0.25], dtype=dtype)
    closed_bias = jnp.asarray(0.15, dtype=dtype)

    # Multi-segment loss with closed-over tracer, explicit params, and
    # non-inexact `*args` (bool, int32, typed PRNG key).
    def gbm_with_extras(
        y: jax.Array,
        t: jax.Array,
        dw_step: jax.Array,
        theta: jax.Array,
        negate: jax.Array,
        scale_int: jax.Array,
        rng_arg: jax.Array,
        closed_s: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      del t
      sign = jnp.where(negate, -1.0, 1.0).astype(y.dtype)
      mult = jnp.asarray(scale_int, dtype=y.dtype)
      zero_jitter = jnp.asarray(0.0, dtype=y.dtype) * jax.random.uniform(
          rng_arg, (), dtype=jnp.float32
      ).astype(y.dtype)
      mu_eff = sign * mult * theta[0].astype(y.dtype) + closed_s.astype(y.dtype)
      sig_eff = theta[1].astype(y.dtype) + zero_jitter
      return mu_eff * y, sig_eff * y * dw_step.astype(y.dtype)

    def multi_seg_loss(
        z0: jax.Array,
        th: jax.Array,
        c_bias: jax.Array,
        negate: jax.Array,
        scale_int: jax.Array,
        rng_arg: jax.Array,
    ) -> jax.Array:
      fn = lambda y, t, w, p, ng, si, rk: gbm_with_extras(
          y, t, w, p, ng, si, rk, c_bias
      )
      ys, _ = sdeint_adaptive(
          fn,
          z0,
          ts,
          vbt,
          th,
          negate,
          scale_int,
          rng_arg,
          rtol=1e-4,
          atol=1e-6,
          return_stats=True,
      )
      return jnp.sum(ys)

    jit_loss = jax.jit(multi_seg_loss)
    nondiff_inputs = (jnp.bool_(False), jnp.int32(1), jax.random.key(8))
    with jax.check_tracer_leaks(True):
      g_eager = jax.grad(multi_seg_loss, argnums=(0, 1, 2))(
          y0, theta0, closed_bias, *nondiff_inputs
      )
      g_jit_grad = jax.jit(jax.grad(multi_seg_loss, argnums=(0, 1, 2)))(
          y0, theta0, closed_bias, *nondiff_inputs
      )
      g_grad_jit = jax.grad(jit_loss, argnums=(0, 1, 2))(
          y0, theta0, closed_bias, *nondiff_inputs
      )

    for a, b, c in zip(g_eager, g_jit_grad, g_grad_jit, strict=True):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-6)
      np.testing.assert_allclose(np.asarray(b), np.asarray(c), atol=1e-6)

    # Exact closed-form analytical derivatives of sum_{k=1,2} Y(t_k).
    ws = jax.vmap(vbt.evaluate)(ts[1:])
    mu_tot = theta0[0] + closed_bias
    exps = jnp.exp(mu_tot * ts[1:] + theta0[1] * ws)
    expected_gy0 = jnp.sum(exps)
    expected_gmu = jnp.sum(y0 * ts[1:] * exps)
    expected_gsig = jnp.sum(y0 * ws * exps)
    np.testing.assert_allclose(
        float(g_eager[0]), float(expected_gy0), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(g_eager[1]),
        np.array([float(expected_gmu), float(expected_gsig)]),
        rtol=1e-2,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        float(g_eager[2]), float(expected_gmu), rtol=1e-2, atol=1e-2
    )

    # Verify `jax.vjp` with respect to `vbt` propagates zero/None cotangents
    # cleanly without error.
    @jax.jit
    def _vbt_vjp(tree: VirtualBrownianTree) -> VirtualBrownianTree:
      _, vjp_fn = jax.vjp(
          lambda tr: sdeint_adaptive(
              lambda y, t, w: (theta0[0] * y, theta0[1] * y * w),
              y0,
              ts,
              tr,
              rtol=1e-3,
              atol=1e-5,
          ),
          tree,
      )
      (cot,) = vjp_fn(jnp.ones((2,), dtype=dtype))
      return cot

    vbt_cot = _vbt_vjp(vbt)
    self.assertEqual(float(vbt_cot.t0), 0.0)
    self.assertEqual(float(vbt_cot.t1), 0.0)

  def test_adaptive_seminorm_and_fused_vjp(self) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ts = jnp.array([0.0, 0.4, 1.0], dtype=dtype)
    vbt = VirtualBrownianTree.create(
        jax.random.key(31),
        ts[0],
        ts[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    y0 = jnp.asarray(1.4, dtype=dtype)
    theta0 = jnp.array([0.9, 0.25], dtype=dtype)
    ws = jax.jit(jax.vmap(vbt.evaluate))(ts[1:])

    # Adjoint seminorm non-dilution: 10k unused dummy parameters must not dilute
    # state/adjoint error control when `adjoint_seminorm=True`.
    dummy_params = jnp.zeros((10_000,), dtype=dtype)

    def gbm_with_dummies(
        y: jax.Array,
        t: jax.Array,
        dw_step: jax.Array,
        th: jax.Array,
        dummies: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
      del t
      zero_sum = jnp.asarray(0.0, dtype=y.dtype) * jnp.sum(dummies)
      return (th[0] + zero_sum) * y, th[1] * y * dw_step

    def grad_with_seminorm(
        dummies: jax.Array, use_seminorm: bool
    ) -> tuple[jax.Array, jax.Array]:
      return jax.jit(
          jax.grad(
              lambda z, p: jnp.sum(
                  sdeint_adaptive(
                      gbm_with_dummies,
                      z,
                      ts,
                      vbt,
                      p,
                      dummies,
                      rtol=1e-3,
                      atol=1e-5,
                      adjoint_seminorm=use_seminorm,
                  )
              ),
              argnums=(0, 1),
          )
      )(y0, theta0)

    gy_no_dummy, gth_no_dummy = grad_with_seminorm(
        jnp.zeros((1,), dtype=dtype), True
    )
    gy_semi, gth_semi = grad_with_seminorm(dummy_params, True)
    gy_full, gth_full = grad_with_seminorm(dummy_params, False)
    self.assertTrue(bool(jnp.isfinite(gy_full)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(gth_full))))
    # With `adjoint_seminorm=True`, adding 10k dummy parameters yields the exact
    # same step sequence and gradients as having 1 dummy parameter.
    semi_tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(
        float(gy_semi), float(gy_no_dummy), rtol=semi_tol, atol=semi_tol
    )
    np.testing.assert_allclose(
        np.asarray(gth_semi),
        np.asarray(gth_no_dummy),
        rtol=semi_tol,
        atol=semi_tol,
    )
    # Seminorm gradient also matches exact analytical derivative.
    exps_plain = jnp.exp(theta0[0] * ts[1:] + theta0[1] * ws)
    np.testing.assert_allclose(
        float(gy_semi), float(jnp.sum(exps_plain)), rtol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(gth_semi),
        np.array([
            float(jnp.sum(y0 * ts[1:] * exps_plain)),
            float(jnp.sum(y0 * ws * exps_plain)),
        ]),
        rtol=2e-2,
    )

    # Fused single-VJP NFE check via `make_jaxpr`: 2 fwd + 2 bwd stages.
    y0_f32 = jnp.float32(1.0)
    ts_f32 = jnp.array([0.0, 1.0], dtype=jnp.float32)
    vbt_f32 = VirtualBrownianTree.create(
        jax.random.key(0),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(1e-3),
        dtype=jnp.float32,
    )

    def shared_backbone_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      h = jnp.tanh(th * y)
      return h, jnp.float32(0.2) * h * dw_step

    def grad_shared(th: jax.Array) -> jax.Array:
      return jax.grad(
          lambda p: sdeint_adaptive(
              shared_backbone_sde, y0_f32, ts_f32, vbt_f32, p
          )[0]
      )(th)

    jaxpr_text = str(jax.make_jaxpr(grad_shared)(jnp.float32(0.5)))
    self.assertLessEqual(jaxpr_text.count('tanh '), 4, msg=jaxpr_text)
    self.assertTrue(np.isfinite(float(grad_shared(jnp.float32(0.5)))))

  def test_adaptive_mixed_pytree_complex_prng_parity_edge_cases_and_validation(
      self,
  ) -> None:
    # 1. PRNG key auto-VBT parity with explicit VirtualBrownianTree.
    key = jax.random.key(12)
    ts_f32 = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    y0_vec = jnp.array([1.0, -0.5], dtype=jnp.float32)
    dt_min_explicit = jnp.float32(1e-4)
    vbt_explicit = VirtualBrownianTree.create(
        key,
        ts_f32[0],
        ts_f32[-1],
        jnp.float32(0.5) * dt_min_explicit,
        shape=(2,),
        dtype=jnp.float32,
    )

    def vec_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return jnp.float32(0.3) * y, jnp.float32(0.2) * y * dw_step

    ys_from_key = sdeint_adaptive(
        vec_sde,
        y0_vec,
        ts_f32,
        key,
        dt_min=dt_min_explicit,
        noise_shape=(2,),
        noise_dtype=jnp.float32,
    )
    ys_from_vbt = sdeint_adaptive(
        vec_sde, y0_vec, ts_f32, vbt_explicit, dt_min=dt_min_explicit
    )
    np.testing.assert_array_equal(
        np.asarray(ys_from_key), np.asarray(ys_from_vbt)
    )

    # 2. Zero-error dynamics under JAX_DEBUG_NANS=1 (must not divide by 0).
    y_const, stats_const = sdeint_adaptive(
        lambda y, t, w: (jnp.zeros_like(y), jnp.zeros_like(y)),
        y0_vec,
        ts_f32,
        key,
        noise_shape=(2,),
        return_stats=True,
    )
    np.testing.assert_array_equal(np.asarray(y_const[-1]), np.asarray(y0_vec))
    self.assertGreater(int(stats_const.num_accepted), 0)

    # 3. Overflow recovery on an aggressive initial trial step (no NaNs).
    def stiff_decay(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t, dw_step
      return jnp.float32(-1e3) * y, jnp.zeros_like(y)

    y_stiff, stats_stiff = sdeint_adaptive(
        stiff_decay,
        jnp.float32(1.0),
        jnp.array([0.0, 0.05], dtype=jnp.float32),
        key,
        dt0=jnp.float32(0.05),
        rtol=1e-2,
        atol=1e-4,
        return_stats=True,
    )
    self.assertTrue(bool(jnp.isfinite(y_stiff[0])))
    self.assertGreater(int(stats_stiff.num_rejected), 0)
    np.testing.assert_allclose(float(y_stiff[0]), np.exp(-50.0), atol=1e-3)

    # 4. Mixed-dtype & complex PyTree state (strict-promotion & complex safe).
    pytree_y0 = {
        'f32': jnp.array([1.0], dtype=jnp.float32),
        'c64': jnp.array([1.0 + 0.5j], dtype=jnp.complex64),
    }
    ys_tree = sdeint_adaptive(
        lambda y, t, w: (
            {
                'f32': jnp.float32(0.5) * y['f32'],
                'c64': jnp.complex64(1j) * y['c64'],
            },
            0.0,
        ),
        pytree_y0,
        jnp.array([0.0, 1.0], dtype=jnp.float32),
        key,
        rtol=1e-4,
        atol=1e-6,
    )
    self.assertEqual(ys_tree['f32'].dtype, jnp.float32)
    self.assertEqual(ys_tree['c64'].dtype, jnp.complex64)
    np.testing.assert_allclose(
        np.asarray(ys_tree['f32'][0]), [np.exp(0.5)], rtol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(ys_tree['c64'][0]),
        [(1.0 + 0.5j) * np.exp(1j)],
        rtol=1e-3,
    )

    # 5. Shifted high-magnitude interval [1000.0, 1000.001] in float32.
    ts_shift = jnp.array([1000.0, 1000.001], dtype=jnp.float32)
    vbt_shift = VirtualBrownianTree.create(
        key, ts_shift[0], ts_shift[1], jnp.float32(1e-6), dtype=jnp.float32
    )
    y_shift = sdeint_adaptive(
        lambda y, t, w: (jnp.float32(0.0), w),
        jnp.float32(0.0),
        ts_shift,
        vbt_shift,
    )
    np.testing.assert_allclose(
        float(y_shift[0]),
        float(vbt_shift.increment(ts_shift[0], ts_shift[1])),
        atol=1e-5,
    )

    # 6. Input validation checks.
    trivial = lambda y, t, w: (y, y * w)
    with self.assertRaisesRegex(ValueError, 'at least 2'):
      sdeint_adaptive(trivial, jnp.float32(1.0), jnp.array([0.0]), key)
    with self.assertRaisesRegex(ValueError, 'real floating-point'):
      sdeint_adaptive(trivial, jnp.float32(1.0), jnp.array([False, True]), key)
    with self.assertRaisesRegex(ValueError, 'strictly increasing'):
      sdeint_adaptive(trivial, jnp.float32(1.0), jnp.array([0.0, 0.0]), key)
    with self.assertRaisesRegex(ValueError, 'rtol'):
      sdeint_adaptive(
          trivial, jnp.float32(1.0), ts_f32, key, rtol=0.0, atol=0.0
      )
    with self.assertRaisesRegex(ValueError, 'max_steps'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, max_steps=0)
    with self.assertRaisesRegex(ValueError, 'max_steps'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, max_steps=2**31)
    with self.assertRaisesRegex(ValueError, 'safety'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, safety=1.5)
    with self.assertRaisesRegex(ValueError, 'factormin'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, factormin=1.0)
    with self.assertRaisesRegex(ValueError, 'factormax'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, factormax=0.5)
    with self.assertRaisesRegex(ValueError, 'pcoeff'):
      sdeint_adaptive(
          trivial,
          jnp.float32(1.0),
          ts_f32,
          key,
          pcoeff=0.0,
          icoeff=0.0,
          dcoeff=0.0,
      )
    with self.assertRaisesRegex(ValueError, 'error_order'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, key, error_order=0.0)
    with self.assertRaisesRegex(ValueError, 'dt_max'):
      sdeint_adaptive(
          trivial, jnp.float32(1.0), ts_f32, key, dt_min=0.2, dt_max=0.1
      )
    with self.assertRaisesRegex(ValueError, 'dt0'):
      jax.jit(
          lambda d: sdeint_adaptive(
              trivial, jnp.float32(1.0), ts_f32, key, dt0=d
          )
      )(jnp.array([0.1, 0.2], dtype=jnp.float32))
    vbt_short = VirtualBrownianTree.create(
        key, jnp.float32(0.0), jnp.float32(0.5), jnp.float32(1e-3)
    )
    with self.assertRaisesRegex(ValueError, 'does not cover'):
      sdeint_adaptive(trivial, jnp.float32(1.0), ts_f32, vbt_short)

  def test_adaptive_scale_invariance_pid_bfloat16_and_truncation(self) -> None:
    key = jax.random.key(61)
    # 1. Scale-invariant small interval [0, 1e-6] in float32 must adapt (not
    # clamp dt_min to O(eps * 1.0) > span).
    ts_micro = jnp.array([0.0, 1e-6], dtype=jnp.float32)
    y_micro, stats_micro = sdeint_adaptive(
        lambda y, t, w: (jnp.float32(-2e6) * y, jnp.zeros_like(y)),
        jnp.float32(1.0),
        ts_micro,
        key,
        rtol=1e-3,
        atol=1e-5,
        return_stats=True,
    )
    self.assertGreater(int(stats_micro.num_accepted), 5)
    np.testing.assert_allclose(float(y_micro[0]), np.exp(-2.0), rtol=5e-3)

    # 2. Explicit dt_max smaller than default dt_min when dt_min=None, plus
    # max_steps truncation boundary.
    ts_long = jnp.array([0.0, 10.0], dtype=jnp.float32)
    y_trunc, stats_trunc = sdeint_adaptive(
        lambda y, t, w: (jnp.float32(1.0), jnp.zeros_like(y)),
        jnp.float32(0.0),
        ts_long,
        key,
        dt_max=jnp.float32(5e-6),
        max_steps=4,
        return_stats=True,
    )
    self.assertTrue(bool(jnp.isfinite(y_trunc[0])))
    self.assertEqual(int(stats_trunc.num_steps), 4)
    self.assertEqual(
        int(stats_trunc.num_accepted) + int(stats_trunc.num_rejected), 4
    )
    np.testing.assert_array_equal(
        np.asarray(stats_trunc.reached_end), np.array([False])
    )
    np.testing.assert_array_equal(
        np.asarray(stats_trunc.had_non_finite), np.array([False])
    )
    with self.assertRaisesRegex(RuntimeError, 'failed to reach segment end'):
      sdeint_adaptive(
          lambda y, t, w: (jnp.float32(1.0), jnp.zeros_like(y)),
          jnp.float32(0.0),
          ts_long,
          key,
          dt_max=jnp.float32(5e-6),
          max_steps=4,
          throw=True,
      )
    checked_fn = jax.jit(
        checkify.checkify(
            lambda y0_in: sdeint_adaptive(
                lambda y, t, w: (jnp.float32(1.0), jnp.zeros_like(y)),
                y0_in,
                ts_long,
                key,
                dt_max=jnp.float32(5e-6),
                max_steps=4,
                throw=True,
            )
        )
    )
    err, _ = checked_fn(jnp.float32(0.0))
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, 'failed to reach segment end'
    ):
      err.throw()

    # Forward reaches t1 in 1 step (y(t) == 0 with dt0=1.0), while stiff
    # backward adjoint hits max_steps=2; throw=True must report adjoint
    # truncation via checkify.
    _, fwd_adj_stats = sdeint_adaptive(
        lambda y, t, w: (jnp.float32(-20.0) * y, jnp.zeros_like(y)),
        jnp.float32(0.0),
        jnp.array([0.0, 1.0], dtype=jnp.float32),
        key,
        rtol=1e-4,
        atol=1e-6,
        dt0=jnp.float32(1.0),
        max_steps=2,
        return_stats=True,
        throw=True,
    )
    np.testing.assert_array_equal(
        np.asarray(fwd_adj_stats.reached_end), np.array([True])
    )

    def _adj_trunc_loss(y0_in: jax.Array) -> jax.Array:
      ys_adj = sdeint_adaptive(
          lambda y, t, w: (jnp.float32(-20.0) * y, jnp.zeros_like(y)),
          y0_in,
          jnp.array([0.0, 1.0], dtype=jnp.float32),
          key,
          rtol=1e-4,
          atol=1e-6,
          dt0=jnp.float32(1.0),
          max_steps=2,
          throw=True,
      )
      return ys_adj[-1]

    checked_grad = jax.jit(checkify.checkify(jax.grad(_adj_trunc_loss)))
    adj_err, _ = checked_grad(jnp.float32(0.0))
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, 'adjoint failed to reach segment end'
    ):
      adj_err.throw()

    # Sharded throw=True under shard_map(..., check_vma=True) +
    # disable_auto_pcast() reduces varying reached_end before checkify.check
    # so the checkify Error is replicated (out_specs=P()) even on Explicit mesh.
    mesh_sh = jax.make_mesh(
        (_NUM_DEVICES,), ('i',), axis_types=(sharding.AxisType.Explicit,)
    )
    part_spec = sharding.PartitionSpec('i')
    rep_spec = sharding.PartitionSpec()
    y0_sh = jax.device_put(
        jnp.zeros((_NUM_DEVICES,), dtype=jnp.float32),
        sharding.NamedSharding(mesh_sh, part_spec),
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh_sh):
      sh_ok_fn = jax.jit(
          jax.shard_map(
              checkify.checkify(
                  lambda y_loc: sdeint_adaptive(
                      lambda y, t, w: (
                          jnp.ones_like(y),
                          jnp.zeros_like(y),
                      ),
                      y_loc,
                      jnp.array([0.0, 0.1], dtype=jnp.float32),
                      key,
                      max_steps=16,
                      throw=True,
                  )
              ),
              mesh=mesh_sh,
              in_specs=part_spec,
              out_specs=(rep_spec, part_spec),
              check_vma=True,
          )
      )
      sh_err_ok, sh_ys_ok = sh_ok_fn(y0_sh)
      sh_err_ok.throw()
      np.testing.assert_allclose(np.asarray(sh_ys_ok), 0.1, atol=1e-4)

      sh_fail_fn = jax.jit(
          jax.shard_map(
              checkify.checkify(
                  lambda y_loc: sdeint_adaptive(
                      lambda y, t, w: (
                          jnp.ones_like(y),
                          jnp.zeros_like(y),
                      ),
                      y_loc,
                      ts_long,
                      key,
                      dt_max=jnp.float32(5e-6),
                      max_steps=4,
                      throw=True,
                  )
              ),
              mesh=mesh_sh,
              in_specs=part_spec,
              out_specs=(rep_spec, part_spec),
              check_vma=True,
          )
      )
      sh_err_fail, _ = sh_fail_fn(y0_sh)
      with self.assertRaisesRegex(
          checkify.JaxRuntimeError, 'failed to reach segment end'
      ):
        sh_err_fail.throw()

    # 3. Non-zero PID dcoeff and factormin > min(safety, 0.9) on rejections.
    y_pid, stats_pid = sdeint_adaptive(
        lambda y, t, w: (jnp.float32(-50.0) * y, jnp.zeros_like(y)),
        jnp.float32(1.0),
        jnp.array([0.0, 0.2], dtype=jnp.float32),
        key,
        dt0=jnp.float32(0.2),
        rtol=1e-3,
        atol=1e-5,
        safety=0.5,
        factormin=0.8,
        pcoeff=0.1,
        icoeff=0.3,
        dcoeff=0.05,
        return_stats=True,
    )
    self.assertGreater(int(stats_pid.num_rejected), 0)
    np.testing.assert_allclose(float(y_pid[0]), np.exp(-10.0), atol=1e-3)

    # 4. Low-precision bfloat16 and float16 adaptive solves run without NaNs.
    for low_dt in (jnp.bfloat16, jnp.float16):
      ts_low = jnp.array([0.0, 0.5], dtype=low_dt)
      y_low = sdeint_adaptive(
          lambda y, t, w, dt=low_dt: (
              jnp.asarray(-0.5, dtype=dt) * y,
              jnp.asarray(0.1, dtype=dt) * y * w,
          ),
          jnp.asarray(1.0, dtype=low_dt),
          ts_low,
          key,
          rtol=5e-2,
          atol=5e-2,
      )
      self.assertEqual(y_low.dtype, low_dt)
      self.assertTrue(bool(jnp.all(jnp.isfinite(y_low))))

  def test_adaptive_nonautonomous_negative_time_vmap_and_second_order(
      self,
  ) -> None:
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    # 1. Explicitly time-dependent drift & diffusion on negative/zero-straddling
    # interval [-1.5, -0.5, 0.5], verified against finite differences.
    ts = jnp.array([-1.5, -0.5, 0.5], dtype=dtype)
    vbt = VirtualBrownianTree.create(
        jax.random.key(73),
        ts[0],
        ts[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    y0 = jnp.asarray(1.3, dtype=dtype)
    theta0 = jnp.array([0.5, 0.25], dtype=dtype)

    def nonauto_sde(
        y: jax.Array, t: jax.Array, dw_step: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      one = jnp.asarray(1.0, dtype=y.dtype)
      c = jnp.asarray(0.3, dtype=y.dtype)
      t_y = t.astype(y.dtype)
      return th[0] * t_y * y, th[1] * (one + c * t_y) * y * dw_step

    def nonauto_loss(
        z0: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, AdaptiveStats]:
      ys, stats = sdeint_adaptive(
          nonauto_sde,
          z0,
          ts,
          vbt,
          th,
          rtol=1e-4,
          atol=1e-6,
          return_stats=True,
      )
      return jnp.sum(ys), stats

    (val, stats), (gy0, gth) = jax.jit(
        jax.value_and_grad(nonauto_loss, argnums=(0, 1), has_aux=True)
    )(y0, theta0)
    self.assertTrue(bool(jnp.isfinite(val)))
    self.assertGreater(int(stats.num_accepted), 0)

    # Compare against fine-grid fixed-step `sdeint` on the exact same VBT path
    # (and exact linearity identity dL/dy0 == L / y0).
    steps_per_seg = 1024
    seg0_grid = jnp.linspace(ts[0], ts[1], steps_per_seg + 1, dtype=dtype)
    seg1_grid = jnp.linspace(ts[1], ts[2], steps_per_seg + 1, dtype=dtype)
    dw_fine = jnp.concatenate([
        jax.vmap(vbt.increment)(seg0_grid[:-1], seg0_grid[1:]),
        jax.vmap(vbt.increment)(seg1_grid[:-1], seg1_grid[1:]),
    ])
    val_ref, (gy0_ref, gth_ref) = jax.jit(
        jax.value_and_grad(
            lambda z0, th: jnp.sum(sdeint(nonauto_sde, z0, ts, dw_fine, th)),
            argnums=(0, 1),
        )
    )(y0, theta0)
    np.testing.assert_allclose(float(val), float(val_ref), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(
        float(gy0), float(val / y0), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(float(gy0), float(gy0_ref), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(
        np.asarray(gth), np.asarray(gth_ref), rtol=2e-2, atol=2e-2
    )

    # 2. Trailing segment with zero cotangent (loss uses only ys[0]).
    g_first_only = jax.jit(
        jax.grad(
            lambda z0: sdeint_adaptive(
                nonauto_sde, z0, ts, vbt, theta0, rtol=1e-4, atol=1e-6
            )[0]
        )
    )(y0)
    g_single_seg = jax.jit(
        jax.grad(
            lambda z0: sdeint_adaptive(
                nonauto_sde, z0, ts[:2], vbt, theta0, rtol=1e-4, atol=1e-6
            )[0]
        )
    )(y0)
    np.testing.assert_allclose(
        float(g_first_only), float(g_single_seg), rtol=1e-4, atol=1e-4
    )

    # 3. Second-order reverse-over-reverse AD (`grad(grad(...))`) on GBM.
    ts_gbm = jnp.array([0.0, 1.0], dtype=dtype)
    vbt_gbm = VirtualBrownianTree.create(
        jax.random.key(77),
        ts_gbm[0],
        ts_gbm[-1],
        jnp.asarray(1e-5, dtype=dtype),
        dtype=dtype,
    )
    w1 = vbt_gbm.evaluate(ts_gbm[-1])
    mu0 = jnp.asarray(0.7, dtype=dtype)
    sig0 = jnp.asarray(0.2, dtype=dtype)

    def gbm_scalar_loss(mu_val: jax.Array) -> jax.Array:
      return sdeint_adaptive(
          lambda y, t, w, m: (m * y, sig0 * y * w),
          jnp.asarray(1.5, dtype=dtype),
          ts_gbm,
          vbt_gbm,
          mu_val,
          rtol=1e-4,
          atol=1e-6,
      )[0]

    d2_mu = jax.jit(jax.grad(jax.grad(gbm_scalar_loss)))(mu0)
    expected_d2 = float(
        jnp.asarray(1.5, dtype=dtype) * jnp.exp(mu0 + sig0 * w1)
    )
    np.testing.assert_allclose(float(d2_mu), expected_d2, rtol=3e-2, atol=3e-2)

    # 4. vmap over y0, rng, ts, and vmap(grad(...)), plus mixed-dtype PyTree.
    keys_b = jax.random.split(jax.random.key(81), 3)
    y0_b = jnp.array([0.8, 1.2, 1.6], dtype=jnp.float32)
    t_ends_b = jnp.array([0.5, 0.8, 1.0], dtype=jnp.float32)
    ys_vmap = jax.jit(
        jax.vmap(
            lambda z, k, te: sdeint_adaptive(
                lambda y, t, w: (
                    jnp.float32(0.4) * y,
                    jnp.float32(0.15) * y * w,
                ),
                z,
                jnp.stack([jnp.float32(0.0), te]),
                k,
                rtol=1e-3,
                atol=1e-5,
            )[0]
        )
    )(y0_b, keys_b, t_ends_b)
    self.assertEqual(ys_vmap.shape, (3,))
    self.assertTrue(bool(jnp.all(jnp.isfinite(ys_vmap))))

    gs_vmap = jax.jit(
        jax.vmap(
            jax.grad(
                lambda z, k: sdeint_adaptive(
                    lambda y, t, w: (
                        jnp.float32(0.4) * y,
                        jnp.float32(0.15) * y * w,
                    ),
                    z,
                    jnp.array([0.0, 1.0], dtype=jnp.float32),
                    k,
                    rtol=1e-3,
                    atol=1e-5,
                )[0]
            )
        )
    )(y0_b, keys_b)
    self.assertEqual(gs_vmap.shape, (3,))
    self.assertTrue(bool(jnp.all(jnp.isfinite(gs_vmap))))

    if jax.config.jax_enable_x64:
      mix_y0 = {
          'f32': jnp.array([1.0], dtype=jnp.float32),
          'f64': jnp.array([2.0], dtype=jnp.float64),
      }

      def _mix_loss(z: dict[str, jax.Array]) -> jax.Array:
        ys_mix = sdeint_adaptive(
            lambda y, t, w: (
                jax.tree.map(lambda a: jnp.asarray(0.5, dtype=a.dtype) * a, y),
                0.0,
            ),
            z,
            jnp.array([0.0, 1.0], dtype=jnp.float64),
            jax.random.key(83),
            rtol=1e-4,
            atol=1e-6,
        )
        return jnp.sum(ys_mix['f32']).astype(jnp.float64) + jnp.sum(
            ys_mix['f64']
        )

      g_mix = jax.jit(jax.grad(_mix_loss))(mix_y0)
      self.assertEqual(g_mix['f32'].dtype, jnp.float32)
      self.assertEqual(g_mix['f64'].dtype, jnp.float64)
      np.testing.assert_allclose(
          np.asarray(g_mix['f32']), [np.exp(0.5)], rtol=1e-2
      )
      np.testing.assert_allclose(
          np.asarray(g_mix['f64']), [np.exp(0.5)], rtol=1e-3
      )

  def test_adaptive_2d_manual_shard_map_and_no_auto_pcast(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)

    def _check_axis_type(axis_type: jax.sharding.AxisType) -> None:
      mesh = make_mesh(
          (2, 2), ('batch', 'domain'), axis_types=(axis_type, axis_type)
      )
      b_spec = sharding.PartitionSpec('batch')
      rep_spec = sharding.PartitionSpec()
      # Distinct scales across shards force different adaptive step counts.
      y0 = jax.device_put(
          jnp.array([1.0, 3.0], dtype=jnp.float32),
          sharding.NamedSharding(mesh, b_spec),
      )
      theta = jax.device_put(
          jnp.float32(0.4), sharding.NamedSharding(mesh, rep_spec)
      )
      ts = jax.device_put(
          jnp.array([0.0, 1.0], dtype=jnp.float32),
          sharding.NamedSharding(mesh, rep_spec),
      )
      vbt = VirtualBrownianTree.create(
          jax.device_put(
              jax.random.key(44), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(0.0), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(1.0), sharding.NamedSharding(mesh, rep_spec)
          ),
          jax.device_put(
              jnp.float32(1e-4), sharding.NamedSharding(mesh, rep_spec)
          ),
          dtype=jnp.float32,
      )
      w1 = float(vbt.evaluate(jnp.float32(1.0)))

      def shard_step(
          y_loc: jax.Array,
          th: jax.Array,
          t_loc: jax.Array,
          tree: VirtualBrownianTree,
      ) -> jax.Array:
        def fn(
            y: jax.Array, t: jax.Array, w: jax.Array, p: jax.Array, s: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
          del t
          return p * y, s * y * w

        out = sdeint_adaptive(
            fn,
            jnp.squeeze(y_loc, 0),
            t_loc,
            tree,
            th,
            jnp.float32(0.15),
            rtol=1e-4,
            atol=1e-6,
        )
        return out[-1][None]

      with set_test_device_count.disable_auto_pcast():
        # `domain` remains untainted so `out_specs=b_spec` passes check_vma.
        y1 = jax.shard_map(
            shard_step,
            mesh=mesh,
            in_specs=(b_spec, rep_spec, rep_spec, rep_spec),
            out_specs=b_spec,
            check_vma=True,
        )(y0, theta, ts, vbt)
        expected_factor = np.exp(0.4 + 0.15 * w1)
        np.testing.assert_allclose(
            np.asarray(y1),
            np.array([1.0, 3.0]) * expected_factor,
            rtol=5e-3,
        )

        def sharded_loss(th: jax.Array) -> jax.Array:
          return jax.shard_map(
              lambda y_l, p, t_l, tr: jax.lax.psum(
                  jnp.sum(shard_step(y_l, p, t_l, tr)), 'batch'
              ),
              mesh=mesh,
              in_specs=(b_spec, rep_spec, rep_spec, rep_spec),
              out_specs=rep_spec,
              check_vma=True,
          )(y0, th, ts, vbt)

        with jax.set_mesh(mesh):
          g_th = float(jax.grad(sharded_loss)(theta))
        np.testing.assert_allclose(g_th, 4.0 * expected_factor, rtol=1e-2)

        # Closed-over tracer varying on extra manual axis `domain` promotes
        # scan carry cleanly without VMA errors, alongside `return_stats=True`.
        bd_spec = sharding.PartitionSpec('batch', 'domain')
        dom_bias = jax.device_put(
            jnp.array([[0.1, 0.2], [0.1, 0.2]], dtype=jnp.float32),
            sharding.NamedSharding(mesh, bd_spec),
        )

        def shard_closed_extra_axis(
            y_l: jax.Array,
            d_l: jax.Array,
            t_l: jax.Array,
            tr: VirtualBrownianTree,
        ) -> tuple[jax.Array, jax.Array]:
          bias_scalar = jnp.squeeze(d_l, (0, 1))

          def fn_closed(
              y: jax.Array, t: jax.Array, w: jax.Array, s: jax.Array
          ) -> tuple[jax.Array, jax.Array]:
            del t
            return bias_scalar * y, s * y * w

          ys_out, st_out = sdeint_adaptive(
              fn_closed,
              jnp.squeeze(y_l, 0),
              t_l,
              tr,
              jnp.float32(0.1),
              rtol=1e-3,
              atol=1e-5,
              return_stats=True,
          )
          return ys_out[-1][None, None], st_out.num_accepted[None, None]

        y_bd, acc_bd = jax.shard_map(
            shard_closed_extra_axis,
            mesh=mesh,
            in_specs=(b_spec, bd_spec, rep_spec, rep_spec),
            out_specs=(bd_spec, bd_spec),
            check_vma=True,
        )(y0, dom_bias, ts, vbt)
        expected_bd = np.outer(
            np.array([1.0, 3.0]), np.exp(np.array([0.1, 0.2]) + 0.1 * w1)
        )
        np.testing.assert_allclose(np.asarray(y_bd), expected_bd, rtol=1e-2)
        self.assertTrue(bool(jnp.all(acc_bd > 0)))

    _check_axis_type(sharding.AxisType.Auto)
    _check_axis_type(sharding.AxisType.Explicit)

  def test_single_scan_fused_adjoint_multi_method_ts_dw_and_backward_time(
      self,
  ) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    exact_tol = 1e-12 if is_x64 else 3e-5

    # 1. Single-scan fused `euler_heun` continuous adjoint eliminates BOTH the
    #    wasted predictor drift VJP AND duplicate dw_bar scan: on separate
    #    `tanh` drift and `sin` diffusion, live (DCE'd) jaxpr counts satisfy
    #    tanh <= 2, sin <= 4, cos <= 2, scan <= 2.
    def _count_live_prim(
        jaxpr: Any, name: str, used_out_mask: list[bool] | None = None
    ) -> int:
      if used_out_mask is None:
        used_vars = {v for v in jaxpr.outvars if not hasattr(v, 'val')}
      else:
        used_vars = {
            v
            for v, keep in zip(jaxpr.outvars, used_out_mask, strict=True)
            if keep and not hasattr(v, 'val')
        }
      live_eqns: list[tuple[Any, list[bool]]] = []
      for eqn in reversed(jaxpr.eqns):
        out_mask = [v in used_vars for v in eqn.outvars]
        if any(out_mask):
          live_eqns.append((eqn, out_mask))
          for inv in eqn.invars:
            if not hasattr(inv, 'val'):
              used_vars.add(inv)
      total = 0
      for eqn, out_mask in live_eqns:
        if eqn.primitive.name == name:
          total += 1
        for key, val in eqn.params.items():
          inner = getattr(val, 'jaxpr', val)
          if hasattr(inner, 'eqns'):
            if key in ('jaxpr', 'call_jaxpr') and len(inner.outvars) == len(
                out_mask
            ):
              sub_mask = out_mask
            else:
              sub_mask = None
            total += _count_live_prim(inner, name, sub_mask)
      return total

    def _sep_sde(
        y: jax.Array, t: jax.Array, w: jax.Array, a: jax.Array, b: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return jnp.tanh(a * y), jnp.sin(b * y) * w

    dw_small = brownian_path(jax.random.key(7), 8, dtype=dt)
    ts_unit = jnp.array([0.0, 1.0], dtype=dt)
    y0_s = jnp.asarray(0.7, dtype=dt)
    a0 = jnp.asarray(0.4, dtype=dt)
    b0 = jnp.asarray(0.3, dtype=dt)
    jaxpr_eh = jax.make_jaxpr(
        jax.grad(
            lambda y, t, w, a, b: sdeint(
                _sep_sde,
                y,
                t,
                w,
                a,
                b,
                method='euler_heun',
                adjoint='continuous',
            )[-1],
            argnums=(0, 1, 2, 3, 4),
        )
    )(y0_s, ts_unit, dw_small, a0, b0)
    self.assertLessEqual(_count_live_prim(jaxpr_eh.jaxpr, 'tanh'), 2)
    self.assertLessEqual(_count_live_prim(jaxpr_eh.jaxpr, 'sin'), 4)
    self.assertLessEqual(_count_live_prim(jaxpr_eh.jaxpr, 'cos'), 2)
    self.assertLessEqual(_count_live_prim(jaxpr_eh.jaxpr, 'scan'), 2)

    # 2. Exact `y0`, `ts`, `dw`, `*args` gradients across methods & adjoints.
    dw_64 = brownian_path(jax.random.key(11), 64, dtype=dt)
    ts_2 = jnp.array([0.0, 0.4, 1.0], dtype=dt)
    y0_2 = jnp.array([1.1, -0.6], dtype=dt)

    def _dyn(
        y: jax.Array, t: jax.Array, w: jax.Array, a: jax.Array, b: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      c02 = jnp.asarray(0.2, dtype=y.dtype)
      c01 = jnp.asarray(0.1, dtype=y.dtype)
      return -a * jnp.tanh(y) + c02 * t, (b * jnp.cos(y) + c01 * t) * w

    def _loss(
        y: jax.Array,
        t: jax.Array,
        w: jax.Array,
        a: jax.Array,
        b: jax.Array,
        *,
        method: Literal['euler_heun', 'heun', 'reversible_heun'],
        adjoint: Literal['continuous', 'reversible', 'checkpoint', 'direct'],
    ) -> jax.Array:
      ys = sdeint(_dyn, y, t, w, a, b, method=method, adjoint=adjoint)
      return jnp.sum(ys * ys)

    ref_eh = jax.grad(
        functools.partial(_loss, method='euler_heun', adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    cont_eh = jax.grad(
        functools.partial(_loss, method='euler_heun', adjoint='continuous'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    ckpt_eh = jax.grad(
        functools.partial(_loss, method='euler_heun', adjoint='checkpoint'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    for g_c, g_r in zip(cont_eh, ref_eh, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_c), np.asarray(g_r), rtol=3e-2, atol=2e-2
      )
    for g_k, g_r in zip(ckpt_eh, ref_eh, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_k), np.asarray(g_r), rtol=exact_tol, atol=exact_tol
      )

    ref_h = jax.grad(
        functools.partial(_loss, method='heun', adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    cont_h = jax.grad(
        functools.partial(_loss, method='heun', adjoint='continuous'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    for g_c, g_r in zip(cont_h, ref_h, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_c), np.asarray(g_r), rtol=2e-2, atol=2e-2
      )

    ref_rh = jax.grad(
        functools.partial(_loss, method='reversible_heun', adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    rev_rh = jax.grad(
        functools.partial(
            _loss, method='reversible_heun', adjoint='reversible'
        ),
        argnums=(0, 1, 2, 3, 4),
    )(y0_2, ts_2, dw_64, a0, b0)
    for g_v, g_r in zip(rev_rh, ref_rh, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_v), np.asarray(g_r), rtol=exact_tol, atol=exact_tol
      )

    # 3. Backward-time (`t1 < t0`) and stationary (`t1 == t0`) with nonzero dw.
    ode_fn = lambda y, t, w, a: (a * y, jnp.zeros_like(y))
    y_bwd = sdeint(
        ode_fn,
        jnp.asarray(2.0, dtype=dt),
        jnp.array([1.0, 0.0], dtype=dt),
        jnp.zeros((256,), dtype=dt),
        jnp.asarray(0.5, dtype=dt),
        method='heun',
    )
    np.testing.assert_allclose(float(y_bwd[-1]), 2.0 * np.exp(-0.5), rtol=1e-4)
    g_bwd_y0, g_bwd_ts, _, g_bwd_a = jax.grad(
        lambda y, t_arr, w_arr, a: sdeint(
            ode_fn, y, t_arr, w_arr, a, method='heun'
        )[-1],
        argnums=(0, 1, 2, 3),
    )(
        jnp.asarray(2.0, dtype=dt),
        jnp.array([1.0, 0.0], dtype=dt),
        jnp.zeros((256,), dtype=dt),
        jnp.asarray(0.5, dtype=dt),
    )
    np.testing.assert_allclose(float(g_bwd_y0), np.exp(-0.5), rtol=1e-4)
    np.testing.assert_allclose(
        np.asarray(g_bwd_ts),
        [-0.5 * 2.0 * np.exp(-0.5), 0.5 * 2.0 * np.exp(-0.5)],
        rtol=1e-3,
    )
    np.testing.assert_allclose(float(g_bwd_a), -2.0 * np.exp(-0.5), rtol=1e-4)

    y_eq, (gy_eq, gts_eq) = jax.value_and_grad(
        lambda y, t_arr: sdeint(
            ode_fn,
            y,
            t_arr,
            jnp.zeros((4,), dtype=dt),
            jnp.asarray(3.0, dtype=dt),
        )[-1],
        argnums=(0, 1),
    )(jnp.asarray(2.0, dtype=dt), jnp.array([0.5, 0.5], dtype=dt))
    np.testing.assert_allclose(float(y_eq), 2.0, atol=exact_tol)
    np.testing.assert_allclose(float(gy_eq), 1.0, atol=exact_tol)
    np.testing.assert_allclose(np.asarray(gts_eq), [-6.0, 6.0], atol=exact_tol)

    # Zero-span `t1 == t0` with nonzero `dw` for both `euler_heun` & `heun`.
    dw_zs = jnp.asarray(0.05, dtype=dt) * jax.random.normal(
        jax.random.key(73), (32,), dtype=dt
    )
    c01 = jnp.asarray(0.1, dtype=dt)
    c02 = jnp.asarray(0.2, dtype=dt)
    fz = lambda y, t, w, p: (-p * jnp.sin(y) + c02 * t, (c02 * y + c01 * t) * w)
    ts_zs = jnp.asarray([0.4, 0.4], dtype=dt)
    zs_methods: tuple[Literal['euler_heun', 'heun'], ...] = (
        'euler_heun',
        'heun',
    )
    for mth in zs_methods:

      def _zs_fn(
          t: jax.Array,
          *,
          m: Literal['euler_heun', 'heun'] = mth,
          adj: Literal['continuous', 'direct'] = 'continuous',
      ) -> jax.Array:
        return jnp.sum(
            jnp.sin(sdeint(fz, 0.9, t, dw_zs, 0.7, method=m, adjoint=adj))
        )

      gc_zs = jax.grad(functools.partial(_zs_fn, adj='continuous'))(ts_zs)
      gd_zs = jax.grad(functools.partial(_zs_fn, adj='direct'))(ts_zs)
      np.testing.assert_allclose(gc_zs, gd_zs, atol=5e-3, rtol=5e-3)

    # 4. Regression for `sdeint_stateless` on backward time `ts=[1.0, 0.0]`
    #    must draw nonzero negated Brownian increments matching `sdeint`.
    rng_bwd = jax.random.key(88)
    n_bwd = 32
    ts_rev = jnp.array([1.0, 0.0], dtype=dt)
    dt_abs = jnp.asarray(1.0 / n_bwd, dtype=dt)
    dw_rev_mat = jnp.stack(
        [-brownian_increment(rng_bwd, k, dt_abs, (), dt) for k in range(n_bwd)]
    )
    gbm_bwd = lambda y, t, w, p: (p[0] * y, p[1] * y * w)
    theta_bwd = jnp.array([0.4, 0.3], dtype=dt)
    y_st_bwd = sdeint_stateless(
        gbm_bwd,
        jnp.asarray(1.5, dtype=dt),
        ts_rev,
        rng_bwd,
        n_bwd,
        theta_bwd,
        noise_dtype=dt,
    )
    y_ref_bwd = sdeint(
        gbm_bwd, jnp.asarray(1.5, dtype=dt), ts_rev, dw_rev_mat, theta_bwd
    )
    y_zero_bwd = sdeint(
        gbm_bwd,
        jnp.asarray(1.5, dtype=dt),
        ts_rev,
        jnp.zeros_like(dw_rev_mat),
        theta_bwd,
    )
    np.testing.assert_allclose(
        np.asarray(y_st_bwd), np.asarray(y_ref_bwd), atol=exact_tol
    )
    self.assertGreater(abs(float(y_st_bwd[0]) - float(y_zero_bwd[0])), 1e-2)
    g_st_bwd = jax.grad(
        lambda y, p: sdeint_stateless(
            gbm_bwd, y, ts_rev, rng_bwd, n_bwd, p, noise_dtype=dt
        )[0],
        argnums=(0, 1),
    )(jnp.asarray(1.5, dtype=dt), theta_bwd)
    g_ref_bwd = jax.grad(
        lambda y, p: sdeint(gbm_bwd, y, ts_rev, dw_rev_mat, p)[0],
        argnums=(0, 1),
    )(jnp.asarray(1.5, dtype=dt), theta_bwd)
    np.testing.assert_allclose(
        np.asarray(g_st_bwd[0]), np.asarray(g_ref_bwd[0]), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(g_st_bwd[1]), np.asarray(g_ref_bwd[1]), atol=1e-5, rtol=1e-5
    )

    # 5. Scalar coercion (`coerce_like_state`) and `brownian_path` validation
    #    with sharded `auto_pcast(False)` and bfloat16.
    coerced = coerce_like_state(1.0, 2.0)
    self.assertIsInstance(coerced, jax.Array)
    assert isinstance(coerced, jax.Array)
    self.assertEqual(coerced.shape, ())
    np.testing.assert_allclose(float(coerced), 1.0)
    for bad_dt_tot in (float('nan'), float('inf'), -1.0, True):
      bad_any: Any = bad_dt_tot
      with self.assertRaisesRegex(ValueError, 'finite and positive'):
        brownian_path(jax.random.key(0), 4, dt_total=bad_any)
    bad_n: Any = True
    with self.assertRaisesRegex(ValueError, 'not bool'):
      brownian_path(jax.random.key(0), bad_n)

    mesh_bp = make_mesh((2,), ('b',), axis_types=(sharding.AxisType.Explicit,))
    b_sp = sharding.PartitionSpec('b')
    keys_bp = jax.device_put(
        jax.random.split(jax.random.key(5), 2),
        sharding.NamedSharding(mesh_bp, b_sp),
    )
    with set_test_device_count.disable_auto_pcast():
      for bp_dtype in (jnp.bfloat16, jnp.float32):
        sh_dw = jax.shard_map(
            lambda k, dt_bp=bp_dtype: brownian_path(k[0], 8, dtype=dt_bp)[
                None, :
            ],
            mesh=mesh_bp,
            in_specs=b_sp,
            out_specs=b_sp,
            check_vma=True,
        )(keys_bp)
        ref_bp = jnp.stack([
            brownian_path(keys_bp[0], 8, dtype=bp_dtype),
            brownian_path(keys_bp[1], 8, dtype=bp_dtype),
        ])
        np.testing.assert_array_equal(np.asarray(sh_dw), np.asarray(ref_bp))

  def test_ito_to_stratonovich_solve_sde_fsal_vbt_and_stiff(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    exact_tol = 1e-12 if is_x64 else 5e-5

    # 1. Exact pathwise Itô vs Stratonovich GBM with `VirtualBrownianTree`.
    vbt = VirtualBrownianTree.create(
        jax.random.key(23),
        jnp.asarray(0.0, dtype=dt),
        jnp.asarray(1.0, dtype=dt),
        jnp.asarray(2**-8, dtype=dt),
        shape=(),
        dtype=dt,
    )
    w1 = float(vbt.evaluate(1.0))
    mu_c = jnp.asarray(0.3, dtype=dt)
    sig_c = jnp.asarray(0.6, dtype=dt)
    y0_gbm = jnp.asarray(1.5, dtype=dt)
    ts_1 = jnp.array([0.0, 1.0], dtype=dt)
    gbm_f = lambda y, t, m, s: m * y
    gbm_g = lambda y, t, m, s: s * y

    y_strat = solve_sde(
        gbm_f,
        gbm_g,
        y0_gbm,
        ts_1,
        vbt,
        mu_c,
        sig_c,
        sde_type='stratonovich',
        noise_type='scalar',
        method='reversible_heun',
        num_steps=128,
    )[-1]
    y_ito = solve_sde(
        gbm_f,
        gbm_g,
        y0_gbm,
        ts_1,
        vbt,
        mu_c,
        sig_c,
        sde_type='ito',
        noise_type='scalar',
        method='reversible_heun',
        num_steps=128,
    )[-1]
    np.testing.assert_allclose(
        float(y_strat), 1.5 * np.exp(0.3 + 0.6 * w1), rtol=5e-3
    )
    np.testing.assert_allclose(
        float(y_ito), 1.5 * np.exp((0.3 - 0.5 * 0.36) + 0.6 * w1), rtol=5e-3
    )

    # 2. Coupled diagonal Itô correction excludes cross-coordinate derivatives.
    coupled_f = lambda y, t: jnp.zeros_like(y)
    coupled_g = lambda y, t: jnp.stack(
        [y[0] + jnp.asarray(3.0, dtype=y.dtype) * y[1], y[1] ** 2]
    )
    conv_f = ito_to_stratonovich(coupled_f, coupled_g, noise_type='diagonal')
    y_pt_arr = jnp.array([2.0, 5.0], dtype=dt)
    np.testing.assert_allclose(
        np.asarray(conv_f(y_pt_arr, jnp.asarray(0.0, dtype=dt))),
        [-8.5, -125.0],
        atol=exact_tol,
    )

    # 3. General 2D state x 3D Brownian Itô + FSAL ReversibleHeun exact VJP
    #    and N + 1 forward NFEs.
    bm_gen = jax.random.normal(jax.random.key(31), (16, 3), dtype=dt) * (
        jnp.asarray(0.25, dtype=dt)
    )
    b_mat = jnp.array([[0.2, -0.1, 0.15], [0.05, 0.25, -0.1]], dtype=dt)
    y0_2 = jnp.array([1.0, -0.5], dtype=dt)
    gen_f = (
        lambda y, t, b: -jnp.asarray(0.4, dtype=y.dtype) * y
        + jnp.asarray(0.1, dtype=y.dtype) * t
    )
    gen_g = lambda y, t, b: jnp.tanh(y)[:, None] * b

    def _gen_loss(
        y: jax.Array,
        t_arr: jax.Array,
        w: jax.Array,
        b: jax.Array,
        adj: Literal['reversible', 'direct'],
    ) -> jax.Array:
      ys = solve_sde(
          gen_f,
          gen_g,
          y,
          t_arr,
          w,
          b,
          sde_type='ito',
          noise_type='general',
          method='reversible_heun',
          adjoint=adj,
      )
      return jnp.sum(ys[-1] ** 2)

    g_fsal = jax.grad(
        functools.partial(_gen_loss, adj='reversible'), argnums=(0, 1, 2, 3)
    )(y0_2, ts_1, bm_gen, b_mat)
    g_ref = jax.grad(
        functools.partial(_gen_loss, adj='direct'), argnums=(0, 1, 2, 3)
    )(y0_2, ts_1, bm_gen, b_mat)
    for gv, gr in zip(g_fsal, g_ref, strict=True):
      np.testing.assert_allclose(
          np.asarray(gv), np.asarray(gr), rtol=exact_tol, atol=exact_tol
      )

    fsal_jaxpr = jax.make_jaxpr(
        lambda y, w: solve_sde(
            lambda s, t: -jnp.cos(s),
            lambda s, t: jnp.asarray(0.1, dtype=s.dtype) * jnp.sin(s),
            y,
            ts_1,
            w,
            noise_type='diagonal',
            method='reversible_heun',
        )
    )(
        y0_2,
        jax.random.normal(jax.random.key(5), (16, 2), dtype=dt)
        * jnp.asarray(0.25, dtype=dt),
    )

    def _count_prim_list(jaxpr: Any, name: str) -> list[int]:
      top = sum(1 for e in jaxpr.eqns if e.primitive.name == name)
      sub: list[int] = []
      for e in jaxpr.eqns:
        for val in e.params.values():
          inner = getattr(val, 'jaxpr', val)
          if hasattr(inner, 'eqns'):
            sub.extend(_count_prim_list(inner, name))
      return [top, *sub]

    self.assertEqual(
        [c for c in _count_prim_list(fsal_jaxpr.jaxpr, 'cos') if c > 0], [1, 1]
    )
    self.assertEqual(
        [c for c in _count_prim_list(fsal_jaxpr.jaxpr, 'sin') if c > 0], [1, 1]
    )

  def test_stiff_checkpoint_jvp_hessian_and_pytree_solve_sde(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    exact_tol = 1e-12 if is_x64 else 5e-5
    ts_1 = jnp.array([0.0, 1.0], dtype=dt)
    mu_c = jnp.asarray(0.3, dtype=dt)

    # 4. Stiff SDE (lambda = 25) with `method='heun', adjoint='checkpoint'`
    #    stays bounded and matches `jax.jvp` == `jax.grad`.
    stiff_dw = brownian_path(jax.random.key(41), 128, dtype=dt)
    stiff_run = lambda lam: solve_sde(
        lambda y, t, c: -c * y,
        lambda y, t, c: jnp.asarray(0.1, dtype=y.dtype) * jnp.ones_like(y),
        jnp.asarray(1.0, dtype=dt),
        ts_1,
        stiff_dw,
        lam,
        noise_type='additive',
        method='heun',
        adjoint='checkpoint',
    )[-1]
    lam0 = jnp.asarray(25.0, dtype=dt)
    y_stiff, dy_jvp = jax.jvp(stiff_run, (lam0,), (jnp.ones_like(lam0),))
    dy_grad = jax.grad(stiff_run)(lam0)
    self.assertTrue(np.isfinite(float(y_stiff)))
    np.testing.assert_allclose(
        float(dy_jvp), float(dy_grad), rtol=exact_tol, atol=exact_tol
    )

    # 5. 2nd-order AD: `grad(grad(...))` on continuous & `hessian` on ckpt,
    #    plus 2nd-order ODE limit of `heun` vs `euler_heun`.
    hess_dw = brownian_path(jax.random.key(41), 16, dtype=dt)
    h_fn = lambda a: sdeint(
        lambda y, t, w, c: (c * y, jnp.asarray(0.15, dtype=y.dtype) * y * w),
        jnp.asarray(1.0, dtype=dt),
        ts_1,
        hess_dw,
        a,
        method='heun',
        adjoint='continuous',
    )[-1]
    h_ref = lambda a: sdeint(
        lambda y, t, w, c: (c * y, jnp.asarray(0.15, dtype=y.dtype) * y * w),
        jnp.asarray(1.0, dtype=dt),
        ts_1,
        hess_dw,
        a,
        method='heun',
        adjoint='direct',
    )[-1]
    h_ckpt = lambda a: sdeint(
        lambda y, t, w, c: (c * y, jnp.asarray(0.15, dtype=y.dtype) * y * w),
        jnp.asarray(1.0, dtype=dt),
        ts_1,
        hess_dw,
        a,
        method='heun',
        adjoint='checkpoint',
    )[-1]
    ref_d2 = float(jax.jit(jax.hessian(h_ref))(mu_c))
    np.testing.assert_allclose(
        float(jax.jit(jax.grad(jax.grad(h_fn)))(mu_c)), ref_d2, rtol=3e-2
    )
    np.testing.assert_allclose(
        float(jax.jit(jax.hessian(h_ckpt))(mu_c)),
        ref_d2,
        rtol=exact_tol,
        atol=exact_tol,
    )
    if is_x64:
      zero_16 = jnp.zeros((16,), dtype=dt)
      ode = lambda y, t, w: (-y, jnp.zeros_like(y))
      err_eh = abs(
          float(
              sdeint(ode, jnp.float64(1.0), ts_1, zero_16, method='euler_heun')[
                  -1
              ]
          )
          - np.exp(-1.0)
      )
      err_h = abs(
          float(sdeint(ode, jnp.float64(1.0), ts_1, zero_16, method='heun')[-1])
          - np.exp(-1.0)
      )
      self.assertLess(err_h * 15.0, err_eh)

    # 6. Multi-leaf PyTree coupled Itô diagonal + scalar-noise rejection +
    #    identical `drift_fn is diffusion_fn` + `(N, 1)` scalar noise on 0D.
    shared_fn = lambda y, t, p: -p * y
    ts2 = jnp.asarray([0.0, 0.5], dtype=dt)
    dw2 = jnp.asarray(
        [[0.1, -0.2], [-0.05, 0.15], [0.08, -0.1], [0.02, 0.04]], dtype=dt
    )
    np.testing.assert_allclose(
        solve_sde(
            shared_fn,
            shared_fn,
            1.0,
            ts2,
            dw2[:, :1],
            0.5,
            noise_type='scalar',
            adjoint='reversible',
        ),
        solve_sde(
            shared_fn,
            shared_fn,
            1.0,
            ts2,
            dw2[:, :1],
            0.5,
            noise_type='scalar',
            adjoint='direct',
        ),
        atol=exact_tol,
    )
    y_pt = {
        'a': jnp.asarray(1.1, dtype=dt),
        'b': jnp.asarray([0.5, -0.3], dtype=dt),
    }
    bm_pt = {
        'a': (
            jnp.asarray(0.05, dt)
            * jax.random.normal(jax.random.key(1), (6,), dtype=dt)
        ),
        'b': (
            jnp.asarray(0.05, dt)
            * jax.random.normal(jax.random.key(2), (6, 2), dtype=dt)
        ),
    }
    c01 = jnp.asarray(0.1, dtype=dt)
    c02 = jnp.asarray(0.2, dtype=dt)
    f_pt = lambda y, t, p: {
        'a': -p * y['a'] + c01 * y['b'][0],
        'b': -p * y['b'] + c01 * y['a'],
    }
    g_pt = lambda y, t, p: {
        'a': c02 * y['a'] + c01 * y['b'][1],
        'b': c02 * jnp.sin(y['b']) * p,
    }
    ts_pt = jnp.asarray([0.0, 0.3, 0.7], dtype=dt)

    def _pt_loss(adj: Literal['reversible', 'direct']) -> Any:
      def _loss_inner(y: Any, t: jax.Array, w: Any, p: float) -> jax.Array:
        ys = solve_sde(
            f_pt,
            g_pt,
            y,
            t,
            w,
            p,
            sde_type='ito',
            noise_type='diagonal',
            adjoint=adj,
        )
        return jnp.sum(ys['a'] * ys['a']) + jnp.sum(ys['b'] * ys['b'])

      return _loss_inner

    gr_pt = jax.grad(_pt_loss('reversible'), argnums=(0, 1, 2, 3))(
        y_pt, ts_pt, bm_pt, 0.8
    )
    gd_pt = jax.grad(_pt_loss('direct'), argnums=(0, 1, 2, 3))(
        y_pt, ts_pt, bm_pt, 0.8
    )
    for gr, gd in zip(
        jax.tree.leaves(gr_pt), jax.tree.leaves(gd_pt), strict=True
    ):
      np.testing.assert_allclose(gr, gd, atol=exact_tol, rtol=exact_tol)
    with self.assertRaisesRegex(ValueError, 'Multi-leaf PyTree'):
      solve_sde(
          f_pt,
          g_pt,
          y_pt,
          ts2,
          jnp.zeros((4,), dtype=dt),
          0.8,
          noise_type='diagonal',
      )

  def test_sharded_solve_sde_fsal_and_checkpoint_no_auto_pcast(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    ts_1 = jnp.array([0.0, 1.0], dtype=dt)

    # Sharded `solve_sde` (FSAL VBT + non-square checkpoint) under
    # `check_vma=True` and `auto_pcast(False)` on an Explicit mesh.
    exp_mesh = make_mesh((2,), ('b',), axis_types=(sharding.AxisType.Explicit,))
    b_sp = sharding.PartitionSpec('b')
    r_sp = sharding.PartitionSpec()
    y_sh = jax.device_put(
        jnp.array([[1.0, -0.5], [0.5, 0.8]], dtype=dt),
        sharding.NamedSharding(exp_mesh, b_sp),
    )
    keys_sh = jax.device_put(
        jax.random.split(jax.random.key(55), 2),
        sharding.NamedSharding(exp_mesh, b_sp),
    )
    p_sh = jax.device_put(
        jnp.asarray(0.3, dtype=dt), sharding.NamedSharding(exp_mesh, r_sp)
    )
    ts_sh = jax.device_put(ts_1, sharding.NamedSharding(exp_mesh, r_sp))
    dw_sh = jax.device_put(
        jax.random.normal(jax.random.key(66), (2, 10, 2), dtype=dt)
        * jnp.asarray(0.1, dtype=dt),
        sharding.NamedSharding(exp_mesh, b_sp),
    )

    def _sharded_vbt_loss(param: jax.Array) -> jax.Array:
      def _per_shard(
          y_s: jax.Array,
          k_s: jax.Array,
          dw_s: jax.Array,
          p_s: jax.Array,
          t_s: jax.Array,
      ) -> jax.Array:
        local_vbt = VirtualBrownianTree.create(
            k_s[0],
            jnp.asarray(0.0, dtype=dt),
            jnp.asarray(1.0, dtype=dt),
            jnp.asarray(2**-6, dtype=dt),
            shape=(2,),
            dtype=dt,
        )
        ys_fsal = solve_sde(
            lambda y, t, c: -c * y,
            lambda y, t, c: c * jnp.sin(y),
            y_s[0],
            t_s,
            local_vbt,
            p_s,
            noise_type='elementwise_diagonal',
            method='reversible_heun',
            num_steps=8,
        )
        # Non-square `length=10` exercises `_checkpoint_scan`'s VMA-safe slice.
        ys_ckpt = solve_sde(
            lambda y, t, c: -c * y,
            lambda y, t, c: c * jnp.sin(y),
            y_s[0],
            t_s,
            dw_s[0],
            p_s,
            sde_type='ito',
            noise_type='elementwise_diagonal',
            method='heun',
            adjoint='checkpoint',
        )
        return jax.lax.psum(
            jnp.sum(ys_fsal[-1] * ys_fsal[-1])
            + jnp.sum(ys_ckpt[-1] * ys_ckpt[-1]),
            'b',
        )

      return jax.shard_map(
          _per_shard,
          mesh=exp_mesh,
          in_specs=(b_sp, b_sp, b_sp, r_sp, r_sp),
          out_specs=r_sp,
          check_vma=True,
      )(y_sh, keys_sh, dw_sh, param, ts_sh)

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(exp_mesh):
      g_sh = float(jax.grad(_sharded_vbt_loss)(p_sh))
    self.assertTrue(np.isfinite(g_sh))

    # Sharded `ts` gradients on 1-segment `ts=[0, 1]` under `auto_pcast(False)`
    # plus coupled Itô `diagonal` and `general` inside `shard_map`.
    dw_gen_sh = jax.device_put(
        jax.random.normal(jax.random.key(67), (2, 6, 3), dtype=dt)
        * jnp.asarray(0.1, dtype=dt),
        sharding.NamedSharding(exp_mesh, b_sp),
    )
    b_gen = jax.device_put(
        jnp.array([[0.2, -0.1, 0.15], [0.05, 0.25, -0.1]], dtype=dt),
        sharding.NamedSharding(exp_mesh, r_sp),
    )

    def _sharded_ts_and_ito_loss(t_in: jax.Array, p_in: jax.Array) -> jax.Array:
      def _per_shard_ts(
          y_s: jax.Array,
          dw_s: jax.Array,
          dw_g: jax.Array,
          t_s: jax.Array,
          p_s: jax.Array,
          bm_mat: jax.Array,
      ) -> jax.Array:
        ys_s = sdeint(
            lambda y, t, w, c: (-c * y + t, c * jnp.cos(y) * w),
            y_s[0],
            t_s,
            dw_s[0],
            p_s,
            method='heun',
            adjoint='continuous',
        )
        ys_d = solve_sde(
            lambda y, t, c: -c * y + t,
            lambda y, t, c: c * (jnp.sin(y) + jnp.flip(y)),
            y_s[0],
            t_s,
            dw_s[0],
            p_s,
            sde_type='ito',
            noise_type='diagonal',
            method='reversible_heun',
            adjoint='reversible',
        )
        ys_g = solve_sde(
            lambda y, t, c, bm_m: -c * y + t,
            lambda y, t, c, bm_m: c * jnp.sin(y)[:, None] * bm_m,
            y_s[0],
            t_s,
            dw_g[0],
            p_s,
            bm_mat,
            sde_type='ito',
            noise_type='general',
            method='reversible_heun',
            adjoint='reversible',
        )
        return jax.lax.psum(
            jnp.sum(ys_s * ys_s) + jnp.sum(ys_d * ys_d) + jnp.sum(ys_g * ys_g),
            'b',
        )

      return jax.shard_map(
          _per_shard_ts,
          mesh=exp_mesh,
          in_specs=(b_sp, b_sp, b_sp, r_sp, r_sp, r_sp),
          out_specs=r_sp,
          check_vma=True,
      )(y_sh, dw_sh, dw_gen_sh, t_in, p_in, b_gen)

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(exp_mesh):
      gt_sh, gp_sh = jax.grad(_sharded_ts_and_ito_loss, argnums=(0, 1))(
          ts_sh, p_sh
      )
    self.assertTrue(bool(jnp.all(jnp.isfinite(gt_sh))))
    self.assertTrue(np.isfinite(float(gp_sh)))

  def test_complex_state_vjp_parity_and_general_0d_validation(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    rdt = jnp.float64 if is_x64 else jnp.float32
    cdt = jnp.complex128 if is_x64 else jnp.complex64
    exact_tol = 1e-11 if is_x64 else 1e-4

    ts = jnp.array([0.0, 0.5], dtype=rdt)
    y0_c = jnp.array([1.0 + 0.5j, -0.4 + 0.8j], dtype=cdt)
    a_c = jnp.asarray(0.3 - 0.6j, dtype=cdt)
    b_c = jnp.asarray(0.2 + 0.4j, dtype=cdt)
    dw_diag = jnp.asarray(0.1, dtype=rdt) * jax.random.normal(
        jax.random.key(91), (8, 2), dtype=rdt
    )
    dw_scal = jnp.asarray(0.1, dtype=rdt) * jax.random.normal(
        jax.random.key(92), (8,), dtype=rdt
    )
    dw_gen = jnp.asarray(0.1, dtype=rdt) * jax.random.normal(
        jax.random.key(93), (8, 3), dtype=rdt
    )
    mat_c = jnp.array(
        [
            [0.2 + 0.1j, -0.1 + 0.3j, 0.15 - 0.05j],
            [0.05 - 0.2j, 0.25 + 0.1j, -0.1 + 0.2j],
        ],
        dtype=cdt,
    )

    def _loss_sdeint(
        y: jax.Array,
        t_arr: jax.Array,
        w: jax.Array,
        a: jax.Array,
        b: jax.Array,
        *,
        method: Literal['heun', 'reversible_heun'],
        adjoint: Literal['continuous', 'reversible', 'direct'],
    ) -> jax.Array:
      def _f(
          st: jax.Array,
          ti: jax.Array,
          wi: jax.Array,
          aa: jax.Array,
          bb: jax.Array,
      ) -> tuple[jax.Array, jax.Array]:
        return (
            aa * st + jnp.asarray(0.2j, dtype=cdt) * ti.astype(cdt),
            bb * st * wi.astype(cdt),
        )

      ys = sdeint(_f, y, t_arr, w, a, b, method=method, adjoint=adjoint)
      # Real loss depending on both real and imaginary parts asymmetrically.
      return jnp.sum(
          jnp.real(ys[-1]) ** 2
          + jnp.asarray(2.5, dtype=rdt) * jnp.imag(ys[-1]) ** 2
      )

    g_rh_rev = jax.grad(
        functools.partial(
            _loss_sdeint, method='reversible_heun', adjoint='reversible'
        ),
        argnums=(0, 1, 2, 3, 4),
    )(y0_c, ts, dw_diag, a_c, b_c)
    g_rh_dir = jax.grad(
        functools.partial(
            _loss_sdeint, method='reversible_heun', adjoint='direct'
        ),
        argnums=(0, 1, 2, 3, 4),
    )(y0_c, ts, dw_diag, a_c, b_c)
    for gr, gd in zip(g_rh_rev, g_rh_dir, strict=True):
      np.testing.assert_allclose(
          np.asarray(gr), np.asarray(gd), rtol=exact_tol, atol=exact_tol
      )

    g_h_cont = jax.grad(
        functools.partial(_loss_sdeint, method='heun', adjoint='continuous'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_c, ts, dw_diag, a_c, b_c)
    g_h_dir = jax.grad(
        functools.partial(_loss_sdeint, method='heun', adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0_c, ts, dw_diag, a_c, b_c)
    for gr, gd in zip(g_h_cont, g_h_dir, strict=True):
      np.testing.assert_allclose(
          np.asarray(gr), np.asarray(gd), rtol=5e-2, atol=5e-2
      )

    for nt, bm_in in (
        ('diagonal', dw_diag),
        ('scalar', dw_scal),
        ('general', dw_gen),
    ):

      def _loss_solve(
          y: jax.Array,
          t_arr: jax.Array,
          w: jax.Array,
          a: jax.Array,
          b: jax.Array,
          *,
          noise_type: Literal['diagonal', 'scalar', 'general'] = nt,
          adjoint: Literal['reversible', 'direct'] = 'reversible',
      ) -> jax.Array:
        def _dr(
            st: jax.Array, ti: jax.Array, aa: jax.Array, bb: jax.Array
        ) -> jax.Array:
          del bb
          return aa * st + jnp.asarray(0.2j, dtype=cdt) * ti.astype(cdt)

        def _df(
            st: jax.Array, ti: jax.Array, aa: jax.Array, bb: jax.Array
        ) -> jax.Array:
          del ti, aa
          if noise_type == 'general':
            return (bb * st)[:, None] * mat_c
          return bb * st

        ys = solve_sde(
            _dr,
            _df,
            y,
            t_arr,
            w,
            a,
            b,
            sde_type='stratonovich',
            noise_type=noise_type,
            method='reversible_heun',
            adjoint=adjoint,
        )
        return jnp.sum(
            jnp.real(ys[-1]) ** 2
            + jnp.asarray(2.5, dtype=rdt) * jnp.imag(ys[-1]) ** 2
        )

      g_fsal_c = jax.grad(
          functools.partial(_loss_solve, adjoint='reversible'),
          argnums=(0, 1, 2, 3, 4),
      )(y0_c, ts, bm_in, a_c, b_c)
      g_dir_c = jax.grad(
          functools.partial(_loss_solve, adjoint='direct'),
          argnums=(0, 1, 2, 3, 4),
      )(y0_c, ts, bm_in, a_c, b_c)
      for gr, gd in zip(g_fsal_c, g_dir_c, strict=True):
        np.testing.assert_allclose(
            np.asarray(gr),
            np.asarray(gd),
            rtol=exact_tol,
            atol=exact_tol,
            err_msg=f'Complex VJP mismatch for noise_type={nt!r}',
        )

    # `ito_to_stratonovich(..., noise_type='general')` rejects 0D diffusion.
    bad_gen = ito_to_stratonovich(
        lambda y, t: y,
        lambda y, t: jnp.asarray(1.0, dtype=rdt),
        noise_type='general',
    )
    with self.assertRaisesRegex(ValueError, "noise_type='general'"):
      bad_gen(jnp.asarray(1.0, dtype=rdt), jnp.asarray(0.0, dtype=rdt))

  def test_sdeint_stateless_stationary_and_mixed_direction_oracle(self) -> None:
    def f(
        y: jax.Array, t: jax.Array, dw_step: jax.Array, theta: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return theta[0] * y, theta[1] * y * dw_step

    y0 = jnp.array([1.2, -0.7], dtype=jnp.float64)
    theta = jnp.array([0.3, 0.25], dtype=jnp.float64)
    key = jax.random.key(901)

    # Stationary segment [0.5, 0.5]: identity primal and unit y0 gradient.
    y_stat = sdeint_stateless(f, y0, jnp.array([0.5, 0.5]), key, 4, theta)
    np.testing.assert_allclose(y_stat[0], y0, atol=1e-14)
    g_y0 = jax.grad(
        lambda y: jnp.sum(
            sdeint_stateless(f, y, jnp.array([0.5, 0.5]), key, 4, theta)
        )
    )(y0)
    np.testing.assert_allclose(g_y0, jnp.ones_like(y0), atol=1e-14)

    # Multi-segment mixed direction [0.0, 0.6, 0.2].
    ts = jnp.array([0.0, 0.6, 0.2], dtype=jnp.float64)
    y_mixed = sdeint_stateless(f, y0, ts, key, 6, theta)
    self.assertEqual(y_mixed.shape, (2, 2))
    self.assertTrue(bool(jnp.all(jnp.isfinite(y_mixed))))
    g_y, g_th = jax.grad(
        lambda y, th: jnp.sum(sdeint_stateless(f, y, ts, key, 6, th) ** 2),
        argnums=(0, 1),
    )(y0, theta)
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_y))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_th))))

  def test_sdeint_adaptive_kubo_oscillator_norm_and_traced_bounds(self) -> None:
    omega = jnp.float64(1.3)
    sigma = jnp.float64(0.45)

    def kubo(
        y: jax.Array, t: jax.Array, dw_step: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      jy = jnp.array([-y[1], y[0]], dtype=y.dtype)
      return omega * jy, sigma * jy * dw_step

    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    vbt = VirtualBrownianTree.create(
        jax.random.key(2026),
        t0=0.0,
        t1=1.0,
        tol=1e-4,
        shape=(),
        dtype=jnp.float64,
    )
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    y_out, stats = sdeint_adaptive(
        kubo,
        y0,
        ts,
        vbt,
        rtol=1e-3,
        atol=1e-5,
        dt0=0.05,
        max_steps=4096,
        return_stats=True,
    )
    self.assertLess(int(np.asarray(stats.num_steps)), 4096)
    self.assertGreater(int(np.asarray(stats.num_accepted)), 0)
    angle = omega * 1.0 + sigma * vbt.evaluate(1.0)
    exact = jnp.array([jnp.cos(angle), jnp.sin(angle)], dtype=jnp.float64)
    np.testing.assert_allclose(y_out[0], exact, atol=5e-3)
    self.assertAlmostEqual(float(jnp.linalg.norm(y_out[0])), 1.0, places=3)

    # Traced scalar dt0/dt_min/dt_max/brownian_tol inside jit match concrete.
    @jax.jit
    def solve_traced(
        dt0: jax.Array,
        dt_min: jax.Array,
        dt_max: jax.Array,
        btol: jax.Array,
    ) -> jax.Array:
      return sdeint_adaptive(
          kubo,
          y0,
          ts,
          jax.random.key(2026),
          rtol=1e-3,
          atol=1e-5,
          dt0=dt0,
          dt_min=dt_min,
          dt_max=dt_max,
          brownian_tol=btol,
          max_steps=512,
      )

    y_traced = solve_traced(
        jnp.float64(0.05),
        jnp.float64(1e-5),
        jnp.float64(0.5),
        jnp.float64(1e-3),
    )
    y_concrete = sdeint_adaptive(
        kubo,
        y0,
        ts,
        jax.random.key(2026),
        rtol=1e-3,
        atol=1e-5,
        dt0=0.05,
        dt_min=1e-5,
        dt_max=0.5,
        brownian_tol=1e-3,
        max_steps=512,
    )
    rtol = 1e-7 if jax.config.x64_enabled else 1e-3
    atol = 1e-12 if jax.config.x64_enabled else 1e-3
    np.testing.assert_allclose(y_traced, y_concrete, rtol=rtol, atol=atol)

  def test_stateless_and_adaptive_cotangent_vma_reduction_on_unvarying_inputs(
      self,
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = make_mesh((_NUM_DEVICES,), ('i',))
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    weights = jax.device_put(
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        sharding.NamedSharding(mesh, part),
    )
    rng_keys = jax.device_put(
        jax.random.split(jax.random.key(99), _NUM_DEVICES),
        sharding.NamedSharding(mesh, part),
    )
    y0_rep = jax.device_put(
        np.float32(1.2), sharding.NamedSharding(mesh, rep)
    )
    th_rep = jax.device_put(
        np.float32(-0.4), sharding.NamedSharding(mesh, rep)
    )
    ts = jnp.array([0.0, 0.5], dtype=jnp.float32)

    def linear_sde(
        y: jax.Array, t: jax.Array, dw: jax.Array, th: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      del t
      return th * y, th * y * dw

    def _loss_stateless(
        y_in: jax.Array,
        th_in: jax.Array,
        k_shard: jax.Array,
        w_shard: jax.Array,
    ) -> jax.Array:
      ys = sdeint_stateless(linear_sde, y_in, ts, k_shard[0], 16, th_in)
      return jax.lax.psum(jnp.sum(w_shard * ys[0]), 'i')

    def _loss_adaptive(
        y_in: jax.Array,
        th_in: jax.Array,
        k_shard: jax.Array,
        w_shard: jax.Array,
    ) -> jax.Array:
      ys = sdeint_adaptive(
          linear_sde, y_in, ts, k_shard[0], th_in, rtol=1e-4, atol=1e-6
      )
      return jax.lax.psum(jnp.sum(w_shard * ys[0]), 'i')

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(mesh):
      g_stateless = jax.shard_map(
          jax.grad(_loss_stateless, argnums=(0, 1)),
          mesh=mesh,
          in_specs=(rep, rep, part, part),
          out_specs=(rep, rep),
          check_vma=True,
      )(y0_rep, th_rep, rng_keys, weights)
      g_adaptive = jax.shard_map(
          jax.grad(_loss_adaptive, argnums=(0, 1)),
          mesh=mesh,
          in_specs=(rep, rep, part, part),
          out_specs=(rep, rep),
          check_vma=True,
      )(y0_rep, th_rep, rng_keys, weights)

    keys_host = jax.random.split(jax.random.key(99), _NUM_DEVICES)
    w_host = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    ref_st = jax.grad(
        lambda y_i, th_i: jnp.sum(
            w_host
            * jax.vmap(
                lambda k: sdeint_stateless(linear_sde, y_i, ts, k, 16, th_i)[0]
            )(keys_host)
        ),
        argnums=(0, 1),
    )(jnp.float32(1.2), jnp.float32(-0.4))
    ref_ad = jax.grad(
        lambda y_i, th_i: jnp.sum(
            w_host
            * jax.vmap(
                lambda k: sdeint_adaptive(
                    linear_sde, y_i, ts, k, th_i, rtol=1e-4, atol=1e-6
                )[0]
            )(keys_host)
        ),
        argnums=(0, 1),
    )(jnp.float32(1.2), jnp.float32(-0.4))
    for got_g, ref_g in zip(g_stateless, ref_st, strict=True):
      np.testing.assert_allclose(float(got_g), float(ref_g), rtol=1e-5)
    for got_g, ref_g in zip(g_adaptive, ref_ad, strict=True):
      np.testing.assert_allclose(float(got_g), float(ref_g), rtol=1e-5)

  def test_adaptive_non_finite_abort_and_large_float16_rms_error(self) -> None:
    key = jax.random.key(101)
    # 1. Persistent NaN candidate at dt_min aborts without overwriting y with
    # NaN and flags had_non_finite=True, reached_end=False.
    with jax.debug_nans(False):
      y_nf, stats_nf = sdeint_adaptive(
          lambda y, t, w: (jnp.full_like(y, jnp.nan), jnp.zeros_like(y)),
          jnp.float32(2.5),
          jnp.array([0.0, 1.0], dtype=jnp.float32),
          key,
          dt0=jnp.float32(0.1),
          dt_min=jnp.float32(0.1),
          max_steps=16,
          return_stats=True,
      )
    self.assertTrue(bool(jnp.isfinite(y_nf[0])))
    np.testing.assert_allclose(float(y_nf[0]), 2.5)
    np.testing.assert_array_equal(
        np.asarray(stats_nf.reached_end), np.array([False])
    )
    np.testing.assert_array_equal(
        np.asarray(stats_nf.had_non_finite), np.array([True])
    )
    self.assertEqual(int(stats_nf.num_accepted), 0)

    # 2. Large float16 state (N = 20000 > 16376) accumulates RMS error in
    # float32 so inaccurate steps are rejected instead of capped below 1.0.
    y0_f16 = jnp.ones((20000,), dtype=jnp.float16)
    ts_f16 = jnp.array([0.0, 0.2], dtype=jnp.float16)
    y_f16, stats_f16 = sdeint_adaptive(
        lambda y, t, w: (jnp.float16(-20.0) * y, jnp.zeros_like(y)),
        y0_f16,
        ts_f16,
        key,
        dt0=jnp.float16(0.2),
        rtol=5e-2,
        atol=5e-2,
        return_stats=True,
    )
    self.assertEqual(y_f16.dtype, jnp.float16)
    self.assertTrue(bool(jnp.all(jnp.isfinite(y_f16))))
    self.assertGreater(int(stats_f16.num_rejected), 0)
    np.testing.assert_array_equal(
        np.asarray(stats_f16.reached_end), np.array([True])
    )
    np.testing.assert_allclose(
        float(y_f16[0, 0]), np.exp(-4.0), rtol=1e-1, atol=2e-2
    )


if __name__ == '__main__':
  if 'JAX_ENABLE_X64' not in os.environ:
    jax.config.update('jax_enable_x64', True)
  absltest.main()
