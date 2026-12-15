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

"""Tests for Flax Linen lifted SDE integration and reverse-mode gradients."""

from collections.abc import Sequence
import os
from typing import Any

from absl.testing import absltest
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from swirl_fem.sde.flax_nn_sde import nn_sdeint
from swirl_fem.sde.flax_nn_sde import nn_sdeint_adaptive
from swirl_fem.sde.sdeint import AdaptiveStats
from swirl_fem.sde.sdeint import brownian_path
from swirl_fem.sde.sdeint import VirtualBrownianTree


class _DriftDiffusionMLP(nn.Module):
  features: Sequence[int]

  @nn.compact
  def __call__(
      self, x: jax.Array, t: jax.Array, dw: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    h = jnp.concatenate([x, t[None]], axis=0)
    for feat in self.features[:-1]:
      h = nn.tanh(nn.Dense(feat)(h))
    h = nn.Dense(self.features[-1])(h)
    if self.has_rng('extra'):
      noise_scale = 1e-4 * jax.random.uniform(
          self.make_rng('extra'), h.shape, dtype=h.dtype
      )
      h = h + noise_scale
    drift = h
    diffusion = dw * jnp.sqrt(jnp.square(h) + 1e-4)
    return drift, diffusion


class _IntegratedMLP(nn.Module):
  features: Sequence[int]

  def setup(self) -> None:
    self.mlp = nn_sdeint(_DriftDiffusionMLP)(self.features)

  def __call__(self, x: jax.Array, dw: jax.Array) -> jax.Array:
    ts = jnp.array([0.0, 1.0], dtype=x.dtype)
    return self.mlp(x, ts, dw)


class FlaxNNSdeTest(absltest.TestCase):

  def test_lifted_sdeint_forward_and_grad_with_rngs(self) -> None:
    key1, key2, key3, key4 = jax.random.split(jax.random.key(0), 4)
    x = jax.random.normal(key1, (3,), dtype=jnp.float32)
    dw = brownian_path(rng=key2, n=64, dtype=jnp.float32)

    model = _IntegratedMLP((32, 3))
    variables = model.init(key3, x, dw)
    output = model.apply(variables, x, dw, rngs={'extra': key4})
    assert isinstance(output, jax.Array)
    self.assertEqual(output.shape, (1, 3))

    def loss_fn(var_dict: Any, x0: jax.Array) -> jax.Array:
      out = model.apply(var_dict, x0, dw, rngs={'extra': key4})
      return jnp.sum(jnp.square(jnp.asarray(out)))

    grad_vars, grad_x = jax.grad(loss_fn, argnums=(0, 1))(variables, x)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_x))))
    for leaf in jax.tree.leaves(grad_vars):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_jit_grad_with_traced_typed_and_legacy_rngs(self) -> None:
    def _check_dtype(dtype: Any) -> None:
      x = jax.random.normal(jax.random.key(1), (3,), dtype=dtype)
      dw = brownian_path(rng=jax.random.key(2), n=16, dtype=dtype)

      class _TypedMLP(nn.Module):

        @nn.compact
        def __call__(
            self, state: jax.Array, t: jax.Array, dw_step: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
          h = nn.tanh(
              nn.Dense(8, dtype=dtype, param_dtype=dtype)(
                  jnp.concatenate([state, t[None]], axis=0)
              )
          )
          out = nn.Dense(3, dtype=dtype, param_dtype=dtype)(h)
          if self.has_rng('extra'):
            eps = jax.random.uniform(
                self.make_rng('extra'), out.shape, dtype=dtype
            )
            out = out + jnp.asarray(1e-3, dtype=dtype) * eps
          return out, dw_step * out

      class _Outer(nn.Module):

        @nn.compact
        def __call__(self, x0: jax.Array, dw_path: jax.Array) -> jax.Array:
          ts = jnp.array([0.0, 1.0], dtype=dtype)
          return nn_sdeint(_TypedMLP)()(x0, ts, dw_path)

      model = _Outer()
      params = model.init(jax.random.key(3), x, dw)

      @jax.jit
      def grad_step(
          v: Any, x0: jax.Array, traced_rng: jax.Array
      ) -> tuple[Any, jax.Array]:
        def _loss(var_dict: Any, init_x: jax.Array) -> jax.Array:
          out = model.apply(var_dict, init_x, dw, rngs={'extra': traced_rng})
          return jnp.sum(jnp.square(jnp.asarray(out)))

        return jax.grad(_loss, argnums=(0, 1))(v, x0)

      @jax.jit
      def jitted_loss(
          v: Any, init_x: jax.Array, traced_rng: jax.Array
      ) -> jax.Array:
        out = model.apply(v, init_x, dw, rngs={'extra': traced_rng})
        return jnp.sum(jnp.square(jnp.asarray(out)))

      with jax.check_tracer_leaks(True):
        for rng_key in (jax.random.key(4), jax.random.PRNGKey(4)):
          gv, gx = grad_step(params, x, rng_key)
          gv2, gx2 = jax.grad(jitted_loss, argnums=(0, 1))(params, x, rng_key)
          self.assertEqual(gx.dtype, dtype)
          self.assertTrue(bool(jnp.all(jnp.isfinite(gx))))
          self.assertTrue(bool(jnp.all(jnp.isfinite(gx2))))
          for leaf, leaf2 in zip(
              jax.tree.leaves(gv), jax.tree.leaves(gv2), strict=True
          ):
            self.assertEqual(leaf.dtype, dtype)
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf2))))

    _check_dtype(jnp.float32)
    if jax.config.jax_enable_x64:
      _check_dtype(jnp.float64)

  def test_pytree_state_with_scalar_zero_diffusion(self) -> None:
    class PyTreeZeroDiff(nn.Module):

      @nn.compact
      def __call__(
          self, x: Any, t: jax.Array, dw: jax.Array, flag: Any
      ) -> tuple[Any, float]:
        del t, dw
        dense = nn.Dense(2)
        _ = self.make_rng('noise')
        head = jnp.where(flag, dense(x['a']), -dense(x['a']))
        return {'a': head, 'b': 0.5 * x['b']}, 0.0

    lifted = nn_sdeint(PyTreeZeroDiff)()
    x0 = {
        'a': jnp.ones((2,), dtype=jnp.float32),
        'b': jnp.array([2.0], dtype=jnp.float32),
    }
    ts = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    dw = jnp.zeros((4,), dtype=jnp.float32)
    variables = lifted.init(
        {'params': jax.random.key(0), 'noise': jax.random.key(1)},
        x0,
        ts,
        dw,
        True,
    )

    @jax.jit
    def grad_fn(params: Any, key: jax.Array, flag: jax.Array) -> Any:
      def _loss(p: Any) -> jax.Array:
        ys = lifted.apply({'params': p}, x0, ts, dw, flag, rngs={'noise': key})
        return jnp.sum(ys['a']) + jnp.sum(ys['b'])

      return jax.grad(_loss)(params)

    grads = grad_fn(variables['params'], jax.random.key(2), jnp.bool_(True))
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_lifted_sdeint_adaptive_vbt_and_prng_key(self) -> None:
    def _check_dtype(dtype: Any) -> None:
      x = jax.random.normal(jax.random.key(10), (3,), dtype=dtype)
      ts = jnp.array([0.0, 0.5, 1.0], dtype=dtype)
      vbt = VirtualBrownianTree.create(
          jax.random.key(11),
          ts[0],
          ts[-1],
          jnp.asarray(1e-3, dtype=dtype),
          dtype=dtype,
      )

      class _TypedAdaptiveMLP(nn.Module):

        @nn.compact
        def __call__(
            self, state: jax.Array, t: jax.Array, dw_step: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
          h = nn.tanh(
              nn.Dense(8, dtype=dtype, param_dtype=dtype)(
                  jnp.concatenate([state, t[None]], axis=0)
              )
          )
          out = nn.Dense(3, dtype=dtype, param_dtype=dtype)(h)
          if self.has_rng('extra'):
            eps = jax.random.uniform(
                self.make_rng('extra'), out.shape, dtype=dtype
            )
            out = out + jnp.asarray(1e-3, dtype=dtype) * eps
          return out, jnp.asarray(0.2, dtype=dtype) * dw_step * out

      class _OuterAdaptive(nn.Module):

        @nn.compact
        def __call__(
            self, x0: jax.Array, brownian: Any, *, return_stats: bool = False
        ) -> Any:
          return nn_sdeint_adaptive(
              _TypedAdaptiveMLP, rtol=1e-2, atol=1e-4, max_steps=256
          )()(x0, ts, brownian, return_stats=return_stats)

      model = _OuterAdaptive()
      params_vbt = model.init(jax.random.key(12), x, vbt)
      params_key = model.init(
          jax.random.key(12), x, jax.random.key(11), return_stats=True
      )
      for a, b in zip(
          jax.tree.leaves(params_vbt), jax.tree.leaves(params_key), strict=True
      ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

      out_stats = model.apply(
          params_vbt,
          x,
          vbt,
          return_stats=True,
          rngs={'extra': jax.random.key(13)},
      )
      ys_vbt, stats_vbt = out_stats
      self.assertEqual(ys_vbt.shape, (2, 3))
      self.assertEqual(ys_vbt.dtype, dtype)
      self.assertIsInstance(stats_vbt, AdaptiveStats)
      self.assertGreater(int(stats_vbt.num_accepted), 0)

      @jax.jit
      def grad_step(
          v: Any, x0: jax.Array, br: Any, traced_rng: jax.Array
      ) -> tuple[Any, jax.Array]:
        def _loss(var_dict: Any, init_x: jax.Array) -> jax.Array:
          out = model.apply(var_dict, init_x, br, rngs={'extra': traced_rng})
          return jnp.sum(jnp.square(jnp.asarray(out)))

        return jax.grad(_loss, argnums=(0, 1))(v, x0)

      @jax.jit
      def jitted_loss(
          v: Any, init_x: jax.Array, br: Any, traced_rng: jax.Array
      ) -> jax.Array:
        out = model.apply(v, init_x, br, rngs={'extra': traced_rng})
        return jnp.sum(jnp.square(jnp.asarray(out)))

      with jax.check_tracer_leaks(True):
        gv, gx = grad_step(params_vbt, x, vbt, jax.random.key(14))
        gv2, gx2 = jax.grad(jitted_loss, argnums=(0, 1))(
            params_vbt, x, vbt, jax.random.key(14)
        )
        self.assertEqual(gx.dtype, dtype)
        self.assertTrue(bool(jnp.all(jnp.isfinite(gx))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(gx2))))
        for leaf, leaf2 in zip(
            jax.tree.leaves(gv), jax.tree.leaves(gv2), strict=True
        ):
          self.assertEqual(leaf.dtype, dtype)
          self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
          self.assertTrue(bool(jnp.all(jnp.isfinite(leaf2))))

        if dtype == jnp.float32:
          for br_input, rng_key in (
              (jax.random.key(11), jax.random.key(14)),
              (vbt, jax.random.PRNGKey(14)),
          ):
            gv_extra, gx_extra = grad_step(params_vbt, x, br_input, rng_key)
            self.assertEqual(gx_extra.dtype, dtype)
            self.assertTrue(bool(jnp.all(jnp.isfinite(gx_extra))))
            for leaf in jax.tree.leaves(gv_extra):
              self.assertEqual(leaf.dtype, dtype)
              self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

    _check_dtype(jnp.float32)
    if jax.config.jax_enable_x64:
      _check_dtype(jnp.float64)

  def test_adaptive_pytree_state_with_scalar_zero_diffusion(self) -> None:
    class _PyTreeAdaptive(nn.Module):

      @nn.compact
      def __call__(
          self, x: Any, t: jax.Array, dw: jax.Array, flag: Any
      ) -> tuple[Any, float]:
        del t, dw
        dense = nn.Dense(2)
        _ = self.make_rng('noise')
        head = jnp.where(flag, dense(x['a']), -dense(x['a']))
        return {'a': head, 'b': jnp.float32(0.5) * x['b']}, 0.0

    lifted = nn_sdeint_adaptive(_PyTreeAdaptive, rtol=1e-2, atol=1e-4)()
    x0 = {
        'a': jnp.ones((2,), dtype=jnp.float32),
        'b': jnp.array([2.0], dtype=jnp.float32),
    }
    ts = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    vbt = VirtualBrownianTree.create(
        jax.random.key(20), ts[0], ts[-1], jnp.float32(1e-3), dtype=jnp.float32
    )
    variables = lifted.init(
        {'params': jax.random.key(0), 'noise': jax.random.key(1)},
        x0,
        ts,
        vbt,
        True,
    )

    @jax.jit
    def grad_fn(params: Any, key: jax.Array, flag: jax.Array) -> Any:
      def _loss(p: Any) -> jax.Array:
        ys = lifted.apply({'params': p}, x0, ts, vbt, flag, rngs={'noise': key})
        return jnp.sum(ys['a']) + jnp.sum(ys['b'])

      return jax.grad(_loss)(params)

    with jax.check_tracer_leaks(True):
      grads = grad_fn(variables['params'], jax.random.key(2), jnp.bool_(True))
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_adaptive_parameterless_module_kwarg_override_and_int_ts(
      self,
  ) -> None:
    # Parameterless modules must integrate during `apply({})` (not re-run init).
    class _LinearDecay(nn.Module):
      rate: float = 0.5

      def __call__(
          self, x: jax.Array, t: jax.Array, dw: jax.Array
      ) -> tuple[jax.Array, float]:
        del t, dw
        return jnp.asarray(-self.rate, dtype=x.dtype) * x, 0.0

    lifted_adapt = nn_sdeint_adaptive(_LinearDecay, rtol=1e-1, atol=1e-2)()
    x0 = jnp.array([2.0], dtype=jnp.float32)
    ts_int = [0, 1]
    key = jax.random.key(30)
    variables = lifted_adapt.init(key, x0, ts_int, key)
    self.assertEqual(variables, {})
    # Call-time rtol/atol overrides lift-time defaults.
    ys_tight, stats_tight = lifted_adapt.apply(
        variables,
        x0,
        ts_int,
        key,
        rtol=1e-4,
        atol=1e-6,
        return_stats=True,
    )
    self.assertGreater(int(stats_tight.num_accepted), 1)
    np.testing.assert_allclose(
        np.asarray(ys_tight[0]), [2.0 * np.exp(-0.5)], rtol=5e-3
    )
    # Parameterless apply(..., mutable=True) must integrate, not take the init
    # placeholder path.
    ys_mut, _ = lifted_adapt.apply(
        variables, x0, ts_int, key, rtol=1e-4, atol=1e-6, mutable=True
    )
    np.testing.assert_allclose(
        np.asarray(ys_mut[0]), [2.0 * np.exp(-0.5)], rtol=5e-3
    )

    # Fixed-step parameterless module also integrates properly during apply({}).
    lifted_fixed = nn_sdeint(_LinearDecay)()
    dw_zero = jnp.zeros((64,), dtype=jnp.float32)
    vars_fixed = lifted_fixed.init(key, x0, ts_int, dw_zero)
    ys_fixed = lifted_fixed.apply(vars_fixed, x0, ts_int, dw_zero)
    np.testing.assert_allclose(
        np.asarray(ys_fixed[0]), [2.0 * np.exp(-0.5)], rtol=2e-2
    )
    ys_fixed_mut, _ = lifted_fixed.apply(
        vars_fixed, x0, ts_int, dw_zero, mutable=True
    )
    np.testing.assert_allclose(
        np.asarray(ys_fixed_mut[0]), [2.0 * np.exp(-0.5)], rtol=2e-2
    )

    # Method-level `@nn_sdeint_adaptive` lifting.
    class _MethodLifted(nn.Module):

      @nn_sdeint_adaptive
      @nn.compact
      def integrate(
          self, x: jax.Array, t: jax.Array, dw: jax.Array
      ) -> tuple[jax.Array, jax.Array]:
        del t
        scale = self.param(
            'scale', lambda k, s: jnp.full(s, 0.4, dtype=x.dtype), (1,)
        )
        return scale * x, jnp.asarray(0.1, dtype=x.dtype) * x * dw

    mod = _MethodLifted()
    ts_f32 = jnp.array([0.0, 1.0], dtype=jnp.float32)
    vbt = VirtualBrownianTree.create(
        jax.random.key(31), ts_f32[0], ts_f32[1], jnp.float32(1e-4)
    )
    m_vars = mod.init(jax.random.key(32), x0, ts_f32, vbt, method=mod.integrate)
    ys_m = mod.apply(
        m_vars, x0, ts_f32, vbt, rtol=1e-4, atol=1e-6, method=mod.integrate
    )
    w1 = float(vbt.evaluate(ts_f32[1]))
    np.testing.assert_allclose(
        np.asarray(ys_m[0]), [2.0 * np.exp(0.4 + 0.1 * w1)], rtol=1e-2
    )

  def test_python_scalar_init_and_method_adjoint_vbt_forwarding(self) -> None:
    class _ScalarSDE(nn.Module):

      @nn.compact
      def __call__(
          self, x: jax.Array, t: jax.Array, dw: jax.Array
      ) -> tuple[jax.Array, jax.Array]:
        rate = self.param(
            'rate', lambda k, s: jnp.full(s, 0.3, dtype=x.dtype), ()
        )
        return rate * x + jnp.asarray(0.05, dtype=x.dtype) * t.astype(
            x.dtype
        ), (jnp.asarray(0.15, dtype=x.dtype) * x * dw.astype(x.dtype))

    # Python float `x0 = 1.5` initializes cleanly in both `nn_sdeint` and
    # `nn_sdeint_adaptive` without AttributeError in `coerce_like_state`.
    ts = jnp.array([0.0, 1.0], dtype=jnp.float32)
    vbt = VirtualBrownianTree.create(
        jax.random.key(40), ts[0], ts[1], jnp.float32(1e-3), dtype=jnp.float32
    )
    lifted_rev = nn_sdeint(
        _ScalarSDE, method='reversible_heun', adjoint='reversible', num_steps=16
    )()
    vars_rev = lifted_rev.init(jax.random.key(41), 1.5, ts, vbt)
    ys_rev = lifted_rev.apply(vars_rev, 1.5, ts, vbt)
    self.assertEqual(ys_rev.shape, (1,))
    self.assertTrue(bool(jnp.all(jnp.isfinite(ys_rev))))

    lifted_ckpt = nn_sdeint(
        _ScalarSDE, method='heun', adjoint='checkpoint', num_steps=16
    )()
    vars_ckpt = lifted_ckpt.init(jax.random.key(41), 1.5, ts, vbt)
    x_dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    _, jvp_out = jax.jvp(
        lambda x0: lifted_ckpt.apply(vars_ckpt, x0, ts, vbt)[0],
        (jnp.asarray(1.5, dtype=x_dt),),
        (jnp.asarray(1.0, dtype=x_dt),),
    )
    grad_x0 = jax.grad(lambda x0: lifted_ckpt.apply(vars_ckpt, x0, ts, vbt)[0])(
        jnp.asarray(1.5, dtype=x_dt)
    )
    np.testing.assert_allclose(float(jvp_out), float(grad_x0), rtol=1e-5)

    # Adaptive init also accepts Python float `x0 = 1.5`.
    lifted_ad = nn_sdeint_adaptive(_ScalarSDE, rtol=1e-2, atol=1e-4)()
    vars_ad = lifted_ad.init(jax.random.key(42), 1.5, ts, vbt)
    ys_ad = lifted_ad.apply(vars_ad, 1.5, ts, vbt)
    self.assertEqual(ys_ad.shape, (1,))
    self.assertTrue(bool(jnp.all(jnp.isfinite(ys_ad))))

  def test_analytical_gbm_grad_oracle_fixed_and_adaptive(self) -> None:
    class LinearGbmField(nn.Module):

      @nn.compact
      def __call__(
          self, y: jax.Array, t: jax.Array, dw: jax.Array
      ) -> tuple[jax.Array, jax.Array]:
        del t
        mu = self.param('mu', lambda _k: jnp.array(0.25, dtype=y.dtype))
        sigma = self.param('sigma', lambda _k: jnp.array(0.3, dtype=y.dtype))
        return mu * y, sigma * y * dw

    class ReversibleWrapper(nn.Module):

      @nn.compact
      def __call__(
          self, x0: jax.Array, ts: jax.Array, vbt: VirtualBrownianTree
      ) -> jax.Array:
        return nn_sdeint(
            LinearGbmField,
            method='reversible_heun',
            adjoint='reversible',
            num_steps=32,
        )(name='field')(x0, ts, vbt)

    class DirectWrapper(nn.Module):

      @nn.compact
      def __call__(
          self, x0: jax.Array, ts: jax.Array, vbt: VirtualBrownianTree
      ) -> jax.Array:
        return nn_sdeint(
            LinearGbmField,
            method='reversible_heun',
            adjoint='direct',
            num_steps=32,
        )(name='field')(x0, ts, vbt)

    class AdaptiveWrapper(nn.Module):

      @nn.compact
      def __call__(
          self, x0: jax.Array, ts: jax.Array, vbt: VirtualBrownianTree
      ) -> jax.Array:
        return nn_sdeint_adaptive(
            LinearGbmField, rtol=1e-3, atol=1e-5, dt0=0.05
        )(name='field')(x0, ts, vbt)

    x0 = jnp.array(1.4, dtype=jnp.float64)
    ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
    vbt = VirtualBrownianTree.create(
        jax.random.key(55),
        t0=0.0,
        t1=1.0,
        tol=1e-4,
        shape=(),
        dtype=jnp.float64,
    )
    rev_mod = ReversibleWrapper()
    dir_mod = DirectWrapper()
    adp_mod = AdaptiveWrapper()
    params = rev_mod.init(jax.random.key(0), x0, ts, vbt)

    g_rev_p, g_rev_x = jax.grad(
        lambda p, x: rev_mod.apply(p, x, ts, vbt)[0], argnums=(0, 1)
    )(params, x0)
    g_dir_p, g_dir_x = jax.grad(
        lambda p, x: dir_mod.apply(p, x, ts, vbt)[0], argnums=(0, 1)
    )(params, x0)
    # Discrete reversible adjoint matches direct AD to machine precision.
    tol = 1e-10 if jax.config.x64_enabled else 1e-5
    np.testing.assert_allclose(g_rev_x, g_dir_x, rtol=tol, atol=tol)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=tol, atol=tol),
        g_rev_p,
        g_dir_p,
    )

    # Analytical Stratonovich GBM derivatives at t=1.
    w1 = float(vbt.evaluate(1.0))
    exp_factor = float(np.exp(0.25 + 0.3 * w1))
    g_adp_p, g_adp_x = jax.grad(
        lambda p, x: adp_mod.apply(p, x, ts, vbt)[0], argnums=(0, 1)
    )(params, x0)
    np.testing.assert_allclose(float(g_adp_x), exp_factor, rtol=2e-2)
    np.testing.assert_allclose(
        float(g_adp_p['params']['field']['mu']),
        float(x0) * exp_factor,
        rtol=2e-2,
    )
    np.testing.assert_allclose(
        float(g_adp_p['params']['field']['sigma']),
        float(x0) * w1 * exp_factor,
        rtol=3e-2,
    )

  def test_vmap_batch_training_and_multicollection_lifting(self) -> None:
    class ScaledField(nn.Module):

      @nn.compact
      def __call__(
          self, y: jax.Array, t: jax.Array, dw: jax.Array
      ) -> tuple[jax.Array, jax.Array]:
        del t
        scale = self.variable('constants', 'scale', lambda: jnp.float64(0.5))
        w = self.param('w', lambda _k: jnp.float64(0.2))
        return -scale.value * y + w, 0.1 * y * dw

    class BatchModel(nn.Module):

      @nn.compact
      def __call__(
          self, x0: jax.Array, ts: jax.Array, dw: jax.Array
      ) -> jax.Array:
        return nn_sdeint(ScaledField, variables=['params', 'constants'])(
            name='field'
        )(x0, ts, dw)

    model = BatchModel()
    ts = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64)
    dw_one = jnp.zeros((4,), dtype=jnp.float64)
    variables = model.init(
        jax.random.key(1), jnp.ones((2,), dtype=jnp.float64), ts, dw_one
    )
    self.assertIn('constants', variables)

    x_batch = jnp.array(
        [[1.0, 2.0], [3.0, -1.0], [0.5, 0.5]], dtype=jnp.float64
    )
    dw_batch = (
        jax.random.normal(jax.random.key(2), (3, 4), dtype=jnp.float64) * 0.05
    )

    def batch_loss(v: Any) -> jax.Array:
      ys = jnp.asarray(
          jax.vmap(lambda x, d: model.apply(v, x, ts, d))(x_batch, dw_batch)
      )
      return jnp.sum(ys * ys)

    g_batch = jax.grad(batch_loss)(variables)['params']
    g_sum = jax.tree.map(
        lambda *gs: sum(gs),
        *[
            jax.grad(
                lambda v, i=idx: jnp.sum(
                    jnp.asarray(model.apply(v, x_batch[i], ts, dw_batch[i]))
                    ** 2
                )
            )(variables)['params']
            for idx in range(3)
        ],
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10),
        g_batch,
        g_sum,
    )


if __name__ == '__main__':
  if 'JAX_ENABLE_X64' not in os.environ:
    jax.config.update('jax_enable_x64', True)
  absltest.main()
