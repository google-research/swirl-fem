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

"""Unit tests for fixed-step Stratonovich/Itô SDE solvers and adjoints."""

import functools
import os
from typing import Any, Literal

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.communication import jit_distributed
from swirl_fem.communication import set_test_device_count
from swirl_fem.sde import brownian_tree
from swirl_fem.sde import solvers

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _count_prim_in_scans(jaxpr: Any, prim_name: str) -> tuple[int, list[int]]:
  """Returns (top-level count, per-scan-body counts) for ``prim_name``."""
  top = 0
  scan_counts: list[int] = []

  def _count_all(inner: Any) -> int:
    total = 0
    for eqn in inner.eqns:
      if eqn.primitive.name == prim_name:
        total += 1
      for val in eqn.params.values():
        sub = getattr(val, 'jaxpr', val)
        if hasattr(sub, 'eqns'):
          total += _count_all(sub)
    return total

  for eqn in jaxpr.eqns:
    if eqn.primitive.name == prim_name:
      top += 1
    elif eqn.primitive.name == 'scan':
      scan_counts.append(_count_all(eqn.params['jaxpr'].jaxpr))
    else:
      for val in eqn.params.values():
        sub = getattr(val, 'jaxpr', val)
        if hasattr(sub, 'eqns'):
          sub_top, sub_scans = _count_prim_in_scans(sub, prim_name)
          top += sub_top
          scan_counts.extend(sub_scans)
  return top, scan_counts


def _wirtinger_fd_grad(loss_fn: Any, x: jax.Array, eps: float) -> np.ndarray:
  """Computes JAX Wirtinger gradient ``dL/dx - i dL/dy`` via central FD."""
  x_np = np.asarray(x)
  out = np.zeros_like(x_np)
  flat_x = x_np.reshape(-1)
  flat_out = out.reshape(-1)
  is_complex = np.issubdtype(x_np.dtype, np.complexfloating)
  for idx in range(flat_x.size):
    re_plus = flat_x.copy()
    re_minus = flat_x.copy()
    re_plus[idx] += eps
    re_minus[idx] -= eps
    d_re = (
        float(loss_fn(jnp.asarray(re_plus.reshape(x_np.shape), dtype=x.dtype)))
        - float(
            loss_fn(jnp.asarray(re_minus.reshape(x_np.shape), dtype=x.dtype))
        )
    ) / (2.0 * eps)
    if is_complex:
      im_plus = flat_x.copy()
      im_minus = flat_x.copy()
      im_plus[idx] += 1j * eps
      im_minus[idx] -= 1j * eps
      d_im = (
          float(
              loss_fn(jnp.asarray(im_plus.reshape(x_np.shape), dtype=x.dtype))
          )
          - float(
              loss_fn(jnp.asarray(im_minus.reshape(x_np.shape), dtype=x.dtype))
          )
      ) / (2.0 * eps)
      # JAX `grad` uses Wirtinger convention `dL/dx - i dL/dy`.
      flat_out[idx] = d_re - 1j * d_im
    else:
      flat_out[idx] = d_re
  return out


class SolversTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='diagonal', case='diagonal'),
      dict(testcase_name='elementwise_diagonal', case='elementwise_diagonal'),
      dict(testcase_name='scalar', case='scalar'),
      dict(testcase_name='additive', case='additive'),
      dict(testcase_name='general', case='general'),
      dict(testcase_name='general_pytree', case='general_pytree'),
  )
  def test_ito_to_stratonovich_analytical_correction(self, case: str) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    tol = 1e-12 if is_x64 else 1e-5
    t0 = jnp.asarray(0.4, dtype=dt)

    if case == 'diagonal':
      # Coupled sigma_i(y) proves off-diagonal d(sigma_i)/dy_j is excluded.
      y = jnp.array([2.0, 5.0], dtype=dt)
      drift_fn = lambda s, t: jnp.stack([
          jnp.asarray(0.5, dtype=dt) * s[0],
          jnp.asarray(-0.3, dtype=dt) * s[1],
      ])
      diff_fn = lambda s, t: jnp.stack([
          s[0] + jnp.asarray(3.0, dtype=dt) * s[1],
          s[1] ** 2 + jnp.asarray(2.0, dtype=dt) * s[0],
      ])
      strat_fn = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='diagonal'
      )
      expected = np.array([-7.5, -146.5])
      np.testing.assert_allclose(
          np.asarray(strat_fn(y, t0)), expected, rtol=tol, atol=tol
      )
    elif case == 'elementwise_diagonal':
      y = jnp.array([2.0, 3.0], dtype=dt)
      drift_fn = lambda s, t: jnp.array([1.0, -2.0], dtype=dt)
      diff_fn = lambda s, t: jnp.stack([
          jnp.asarray(0.4, dtype=dt) * (s[0] ** 2),
          jnp.asarray(0.5, dtype=dt) * (s[1] ** 3),
      ])
      strat_elem = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='elementwise_diagonal'
      )
      strat_diag = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='diagonal'
      )
      expected = np.array([-0.28, -93.125])
      np.testing.assert_allclose(
          np.asarray(strat_elem(y, t0)), expected, rtol=tol, atol=tol
      )
      np.testing.assert_allclose(
          np.asarray(strat_elem(y, t0)),
          np.asarray(strat_diag(y, t0)),
          rtol=tol,
          atol=tol,
      )
    elif case == 'scalar':
      # Shared 1D Brownian motion includes all off-diagonal Jacobian couplings.
      y = jnp.array([2.0, 5.0], dtype=dt)
      drift_fn = lambda s, t: jnp.stack([
          jnp.asarray(0.5, dtype=dt) * s[0],
          jnp.asarray(-0.3, dtype=dt) * s[1],
      ])
      diff_fn = lambda s, t: jnp.stack([
          s[0] + jnp.asarray(3.0, dtype=dt) * s[1],
          s[1] ** 2 + jnp.asarray(2.0, dtype=dt) * s[0],
      ])
      strat_fn = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='scalar'
      )
      expected = np.array([-51.0, -163.5])
      np.testing.assert_allclose(
          np.asarray(strat_fn(y, t0)), expected, rtol=tol, atol=tol
      )
    elif case == 'additive':
      y = jnp.array([1.5, -2.5], dtype=dt)
      drift_fn = lambda s, t: jnp.asarray(-0.5, dtype=dt) * s + t
      diff_fn = lambda s, t: jnp.stack([jnp.cos(t), jnp.sin(t)])
      strat_fn = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='additive'
      )
      self.assertIs(strat_fn, drift_fn)
      np.testing.assert_allclose(
          np.asarray(strat_fn(y, t0)),
          np.asarray(drift_fn(y, t0)),
          rtol=tol,
          atol=tol,
      )
    elif case == 'general':
      y = jnp.array([2.0, 3.0], dtype=dt)
      drift_fn = lambda s, t: jnp.array([0.5, -0.25], dtype=dt)
      diff_fn = lambda s, t: jnp.stack([
          jnp.stack([s[0], s[1], s[0] * s[1]]),
          jnp.stack([
              jnp.asarray(2.0, dtype=dt) * s[1],
              s[0] ** 2,
              s[0] + s[1],
          ]),
      ])
      strat_fn = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='general'
      )
      expected = np.array([-16.5, -17.75])
      np.testing.assert_allclose(
          np.asarray(strat_fn(y, t0)), expected, rtol=tol, atol=tol
      )
    else:
      self.assertEqual(case, 'general_pytree')
      y = {
          'u': jnp.asarray(2.0, dtype=dt),
          'v': jnp.array([3.0, -1.0], dtype=dt),
      }
      drift_fn = lambda s, t: {
          'u': jnp.asarray(1.0, dtype=dt),
          'v': jnp.array([0.5, -0.5], dtype=dt),
      }
      diff_fn = lambda s, t: {
          'u': jnp.stack([s['u'] * s['v'][0], s['v'][1] ** 2]),
          'v': jnp.stack([
              jnp.stack([s['u'] ** 2, s['v'][0]]),
              jnp.stack([s['u'] + s['v'][1], s['u'] * s['v'][1]]),
          ]),
      }
      strat_fn = solvers.ito_to_stratonovich(
          drift_fn, diff_fn, noise_type='general'
      )
      out = strat_fn(y, t0)
      np.testing.assert_allclose(float(out['u']), -14.0, rtol=tol, atol=tol)
      np.testing.assert_allclose(
          np.asarray(out['v']), np.array([-13.0, -1.5]), rtol=tol, atol=tol
      )

  def test_ito_to_stratonovich_guards_and_additive_zero_oracle(self) -> None:
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y0 = jnp.asarray(1.0, dtype=dt)
    t0 = jnp.asarray(0.0, dtype=dt)

    # 0D general diffusion raises ValueError.
    bad_general_0d = solvers.ito_to_stratonovich(
        lambda y, t: y,
        lambda y, t: jnp.asarray(1.0, dtype=dt),
        noise_type='general',
    )
    with self.assertRaisesRegex(ValueError, "noise_type='general'"):
      bad_general_0d(y0, t0)

    # Shape-mismatched general diffusion leaf raises ValueError.
    bad_general_shape = solvers.ito_to_stratonovich(
        lambda y, t: y,
        lambda y, t: jnp.ones((2,), dtype=dt),
        noise_type='general',
    )
    with self.assertRaisesRegex(ValueError, "noise_type='general'"):
      bad_general_shape(jnp.ones((2,), dtype=dt), t0)

    # Unknown noise_type raises ValueError.
    bad_noise: Any = 'commutative'
    with self.assertRaisesRegex(ValueError, 'Unknown noise_type'):
      solvers.ito_to_stratonovich(
          lambda y, t: y, lambda y, t: y, noise_type=bad_noise
      )

    # State-independent additive noise produces zero correction across
    # diagonal, scalar, and general converters as well as additive fast path.
    const_drift = lambda y, t: jnp.asarray(-0.7, dtype=dt) * y + t
    y_vec = jnp.array([1.2, -0.8], dtype=dt)
    noise_types: tuple[solvers.NoiseType, ...] = (
        'additive',
        'diagonal',
        'elementwise_diagonal',
        'scalar',
    )
    for nt in noise_types:
      strat = solvers.ito_to_stratonovich(
          const_drift,
          lambda y, t: jnp.array([0.3, -0.4], dtype=dt) + jnp.cos(t),
          noise_type=nt,
      )
      np.testing.assert_allclose(
          np.asarray(strat(y_vec, t0)),
          np.asarray(const_drift(y_vec, t0)),
          atol=1e-6,
      )
    strat_gen = solvers.ito_to_stratonovich(
        const_drift,
        lambda y, t: jnp.ones((2, 3), dtype=dt) * jnp.asarray(0.2, dtype=dt),
        noise_type='general',
    )
    np.testing.assert_allclose(
        np.asarray(strat_gen(y_vec, t0)),
        np.asarray(const_drift(y_vec, t0)),
        atol=1e-6,
    )

  def test_fsal_reversible_heun_nfe_count_vs_two_stage(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    tol = 1e-12 if is_x64 else 1e-5
    y0 = jnp.array([0.8, -0.4], dtype=dt)
    ts = jnp.array([0.0, 1.0], dtype=dt)
    dw = jnp.asarray(0.1, dtype=dt) * jax.random.normal(
        jax.random.key(5), (12, 2), dtype=dt
    )

    drift_fn = lambda y, t: -jnp.cos(y)
    diff_fn = lambda y, t: jnp.asarray(0.15, dtype=dt) * jnp.sin(y)

    fsal_fn = lambda y, w: solvers.solve_sde(
        drift_fn,
        diff_fn,
        y,
        ts,
        w,
        noise_type='diagonal',
        method='reversible_heun',
        adjoint='reversible',
    )
    non_fsal_fn = lambda y, w: solvers.solve_sde(
        drift_fn,
        diff_fn,
        y,
        ts,
        w,
        noise_type='diagonal',
        method='reversible_heun',
        adjoint='direct',
    )
    heun_fn = lambda y, w: solvers.solve_sde(
        drift_fn,
        diff_fn,
        y,
        ts,
        w,
        noise_type='diagonal',
        method='heun',
        adjoint='direct',
    )

    fsal_jaxpr = jax.make_jaxpr(fsal_fn)(y0, dw).jaxpr
    non_fsal_jaxpr = jax.make_jaxpr(non_fsal_fn)(y0, dw).jaxpr
    heun_jaxpr = jax.make_jaxpr(heun_fn)(y0, dw).jaxpr

    # FSAL evaluates drift & diffusion once before the scan + once per step.
    fsal_top_cos, fsal_scan_cos = _count_prim_in_scans(fsal_jaxpr, 'cos')
    fsal_top_sin, fsal_scan_sin = _count_prim_in_scans(fsal_jaxpr, 'sin')
    self.assertEqual(fsal_top_cos, 1)
    self.assertEqual(fsal_scan_cos, [1])
    self.assertEqual(fsal_top_sin, 1)
    self.assertEqual(fsal_scan_sin, [1])

    # Non-FSAL ReversibleHeun and Heun evaluate drift & diffusion twice/step.
    _, non_fsal_scan_cos = _count_prim_in_scans(non_fsal_jaxpr, 'cos')
    _, non_fsal_scan_sin = _count_prim_in_scans(non_fsal_jaxpr, 'sin')
    self.assertEqual(non_fsal_scan_cos, [2])
    self.assertEqual(non_fsal_scan_sin, [2])

    _, heun_scan_cos = _count_prim_in_scans(heun_jaxpr, 'cos')
    _, heun_scan_sin = _count_prim_in_scans(heun_jaxpr, 'sin')
    self.assertEqual(heun_scan_cos, [2])
    self.assertEqual(heun_scan_sin, [2])

    # Forward outputs of FSAL and non-FSAL ReversibleHeun agree to precision.
    np.testing.assert_allclose(
        np.asarray(fsal_fn(y0, dw)),
        np.asarray(non_fsal_fn(y0, dw)),
        rtol=tol,
        atol=tol,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='stratonovich_vbt',
          sde_type='stratonovich',
          use_vbt=True,
      ),
      dict(testcase_name='ito_vbt', sde_type='ito', use_vbt=True),
      dict(
          testcase_name='stratonovich_arr',
          sde_type='stratonovich',
          use_vbt=False,
      ),
      dict(testcase_name='ito_arr', sde_type='ito', use_vbt=False),
  )
  def test_closed_form_gbm_oracle(
      self, sde_type: Literal['stratonovich', 'ito'], use_vbt: bool
  ) -> None:
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y0 = jnp.asarray(1.4, dtype=dt)
    mu = jnp.asarray(0.45, dtype=dt)
    sigma = jnp.asarray(0.5, dtype=dt)
    ts = jnp.array([0.0, 0.5, 1.0], dtype=dt)
    n_steps = 128

    if use_vbt:
      bm: Any = brownian_tree.VirtualBrownianTree.create(
          jax.random.key(17),
          ts[0],
          ts[-1],
          jnp.asarray(2**-9, dtype=dt),
          shape=(),
          dtype=dt,
      )
      w_ts = jnp.stack([bm.evaluate(ts[1]), bm.evaluate(ts[2])])
      vbt_steps: int | None = n_steps
    else:
      bm = solvers.brownian_path(jax.random.key(17), n_steps, dtype=dt)
      w_ts = jnp.stack([jnp.sum(bm[: n_steps // 2]), jnp.sum(bm)])
      vbt_steps = None

    ys = solvers.solve_sde(
        lambda y, t, m, s: m * y,
        lambda y, t, m, s: s * y,
        y0,
        ts,
        bm,
        mu,
        sigma,
        sde_type=sde_type,
        noise_type='scalar',
        method='reversible_heun',
        num_steps=vbt_steps,
    )
    half = jnp.asarray(0.5, dtype=dt)
    eff_mu = mu - half * sigma**2 if sde_type == 'ito' else mu
    expected = y0 * jnp.exp(eff_mu * ts[1:] + sigma * w_ts)
    np.testing.assert_allclose(
        np.asarray(ys), np.asarray(expected), rtol=5e-3, atol=5e-3
    )

  def test_closed_form_ornstein_uhlenbeck_oracle(self) -> None:
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y0 = jnp.asarray(1.8, dtype=dt)
    theta = jnp.asarray(1.2, dtype=dt)
    mean = jnp.asarray(0.5, dtype=dt)
    sigma = jnp.asarray(0.35, dtype=dt)
    t_end = jnp.asarray(1.0, dtype=dt)
    ts = jnp.array([0.0, 1.0], dtype=dt)
    n_steps = 256
    dw = solvers.brownian_path(jax.random.key(29), n_steps, dtype=dt)

    drift_fn = lambda y, t: -theta * (y - mean)
    diff_fn = lambda y, t: sigma * jnp.ones_like(y)

    y_strat = solvers.solve_sde(
        drift_fn,
        diff_fn,
        y0,
        ts,
        dw,
        sde_type='stratonovich',
        noise_type='additive',
        method='heun',
    )[-1]
    y_ito = solvers.solve_sde(
        drift_fn,
        diff_fn,
        y0,
        ts,
        dw,
        sde_type='ito',
        noise_type='additive',
        method='heun',
    )[-1]
    np.testing.assert_array_equal(np.asarray(y_ito), np.asarray(y_strat))

    # Exact pathwise variation-of-constants integral via midpoint weights.
    step_dt = t_end / n_steps
    half = jnp.asarray(0.5, dtype=dt)
    t_mids = (jnp.arange(n_steps, dtype=dt) + half) * step_dt
    exact_ou = (
        mean
        + (y0 - mean) * jnp.exp(-theta * t_end)
        + sigma * jnp.sum(jnp.exp(-theta * (t_end - t_mids)) * dw)
    )
    np.testing.assert_allclose(
        float(y_strat), float(exact_ou), rtol=1e-3, atol=1e-3
    )

  @parameterized.named_parameters(
      dict(testcase_name='stratonovich_kubo', sde_type='stratonovich'),
      dict(testcase_name='ito_kubo', sde_type='ito'),
  )
  def test_closed_form_kubo_oscillator_oracle(
      self, sde_type: Literal['stratonovich', 'ito']
  ) -> None:
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y0 = jnp.array([1.2, -0.5], dtype=dt)
    omega = jnp.asarray(1.3, dtype=dt)
    sigma = jnp.asarray(0.45, dtype=dt)
    ts = jnp.array([0.0, 0.5, 1.0], dtype=dt)
    n_steps = 256
    dw = solvers.brownian_path(jax.random.key(43), n_steps, dtype=dt)

    # Rotation generator J y = (-y[1], y[0]) with J^2 = -I.
    rot = lambda y: jnp.stack([-y[1], y[0]])
    drift_fn = lambda y, t: omega * rot(y)
    diff_fn = lambda y, t: sigma * rot(y)

    ys = solvers.solve_sde(
        drift_fn,
        diff_fn,
        y0,
        ts,
        dw,
        sde_type=sde_type,
        noise_type='scalar',
        method='heun',
    )
    w_ts = jnp.stack([jnp.sum(dw[: n_steps // 2]), jnp.sum(dw)])
    phi = omega * ts[1:] + sigma * w_ts
    amp = (
        jnp.exp(jnp.asarray(0.5, dtype=dt) * (sigma**2) * ts[1:])
        if sde_type == 'ito'
        else jnp.ones_like(ts[1:])
    )
    cos_p, sin_p = jnp.cos(phi), jnp.sin(phi)
    expected = amp[:, None] * jnp.stack(
        [cos_p * y0[0] - sin_p * y0[1], sin_p * y0[0] + cos_p * y0[1]],
        axis=-1,
    )
    np.testing.assert_allclose(
        np.asarray(ys), np.asarray(expected), rtol=5e-3, atol=5e-3
    )
    # Stratonovich preserves exact L2 norm; Itô grows by exp(+0.5 sigma^2 t).
    norms = jnp.linalg.norm(ys, axis=-1)
    expected_norms = amp * jnp.linalg.norm(y0)
    np.testing.assert_allclose(
        np.asarray(norms), np.asarray(expected_norms), rtol=5e-3, atol=5e-3
    )

  @parameterized.named_parameters(
      dict(testcase_name='complex64', is_double=False),
      dict(testcase_name='complex128', is_double=True),
  )
  def test_complex_wirtinger_vjp_finite_difference_parity(
      self, is_double: bool
  ) -> None:
    if is_double and not jax.config.jax_enable_x64:
      self.skipTest('complex128 requires jax_enable_x64=True')

    rdt = jnp.float64 if is_double else jnp.float32
    cdt = jnp.complex128 if is_double else jnp.complex64
    fd_eps = 1e-6 if is_double else 2e-3
    fd_tol = 1e-5 if is_double else 2e-2
    vjp_tol = 1e-11 if is_double else 2e-4

    ts = jnp.array([0.0, 0.5], dtype=rdt)
    y0 = jnp.array([0.9 + 0.4j, -0.3 + 0.7j], dtype=cdt)
    a0 = jnp.asarray(0.25 - 0.55j, dtype=cdt)
    b0 = jnp.asarray(0.15 + 0.35j, dtype=cdt)
    dw_diag = jnp.asarray(0.08, dtype=rdt) * jax.random.normal(
        jax.random.key(61), (6, 2), dtype=rdt
    )
    dw_gen = jnp.asarray(0.08, dtype=rdt) * jax.random.normal(
        jax.random.key(62), (6, 2), dtype=rdt
    )
    mat_c = jnp.array(
        [[0.2 + 0.1j, -0.15 + 0.25j], [0.1 - 0.2j, 0.3 + 0.05j]], dtype=cdt
    )

    def _asym_real_loss(y_end: jax.Array) -> jax.Array:
      re = jnp.real(y_end)
      im = jnp.imag(y_end)
      return jnp.sum(
          re * re
          + jnp.asarray(2.5, dtype=rdt) * im * im
          + jnp.asarray(0.7, dtype=rdt) * re * im
      )

    # 1. Coupled `sdeint` with `reversible_heun` + `reversible` vs FD & direct.
    def _sdeint_loss(
        y: jax.Array,
        t_arr: jax.Array,
        w: jax.Array,
        a: jax.Array,
        b: jax.Array,
        *,
        adjoint: Literal['reversible', 'direct'],
    ) -> jax.Array:
      def _dyn(
          st: jax.Array,
          ti: jax.Array,
          wi: jax.Array,
          aa: jax.Array,
          bb: jax.Array,
      ) -> tuple[jax.Array, jax.Array]:
        return (
            aa * st + jnp.asarray(0.15j, dtype=cdt) * ti.astype(cdt),
            bb * st * wi.astype(cdt),
        )

      ys = solvers.sdeint(
          _dyn,
          y,
          t_arr,
          w,
          a,
          b,
          method='reversible_heun',
          adjoint=adjoint,
      )
      return _asym_real_loss(ys[-1])

    g_rev = jax.grad(
        functools.partial(_sdeint_loss, adjoint='reversible'),
        argnums=(0, 1, 2, 3, 4),
    )(y0, ts, dw_diag, a0, b0)
    g_dir = jax.grad(
        functools.partial(_sdeint_loss, adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0, ts, dw_diag, a0, b0)
    for gr, gd in zip(g_rev, g_dir, strict=True):
      np.testing.assert_allclose(
          np.asarray(gr), np.asarray(gd), rtol=vjp_tol, atol=vjp_tol
      )

    fd_y0 = _wirtinger_fd_grad(
        lambda z: _sdeint_loss(z, ts, dw_diag, a0, b0, adjoint='reversible'),
        y0,
        fd_eps,
    )
    fd_a = _wirtinger_fd_grad(
        lambda p: _sdeint_loss(y0, ts, dw_diag, p, b0, adjoint='reversible'),
        a0,
        fd_eps,
    )
    fd_ts = _wirtinger_fd_grad(
        lambda t_in: _sdeint_loss(
            y0, t_in, dw_diag, a0, b0, adjoint='reversible'
        ),
        ts,
        fd_eps,
    )
    np.testing.assert_allclose(
        np.asarray(g_rev[0]), fd_y0, rtol=fd_tol, atol=fd_tol
    )
    np.testing.assert_allclose(
        np.asarray(g_rev[3]), fd_a, rtol=fd_tol, atol=fd_tol
    )
    np.testing.assert_allclose(
        np.asarray(g_rev[1]), fd_ts, rtol=fd_tol, atol=fd_tol
    )

    # 2. Decoupled `solve_sde` FSAL ReversibleHeun on `general` complex noise.
    def _solve_gen_loss(
        y: jax.Array,
        t_arr: jax.Array,
        w: jax.Array,
        a: jax.Array,
        b: jax.Array,
        *,
        adjoint: Literal['reversible', 'direct'],
    ) -> jax.Array:
      ys = solvers.solve_sde(
          lambda st, ti, aa, bb: aa * st
          + jnp.asarray(0.2j, dtype=cdt) * ti.astype(cdt),
          lambda st, ti, aa, bb: (bb * st)[:, None] * mat_c,
          y,
          t_arr,
          w,
          a,
          b,
          sde_type='stratonovich',
          noise_type='general',
          method='reversible_heun',
          adjoint=adjoint,
      )
      return _asym_real_loss(ys[-1])

    g_fsal = jax.grad(
        functools.partial(_solve_gen_loss, adjoint='reversible'),
        argnums=(0, 1, 2, 3, 4),
    )(y0, ts, dw_gen, a0, b0)
    g_fsal_dir = jax.grad(
        functools.partial(_solve_gen_loss, adjoint='direct'),
        argnums=(0, 1, 2, 3, 4),
    )(y0, ts, dw_gen, a0, b0)
    for gr, gd in zip(g_fsal, g_fsal_dir, strict=True):
      np.testing.assert_allclose(
          np.asarray(gr), np.asarray(gd), rtol=vjp_tol, atol=vjp_tol
      )
    fd_b = _wirtinger_fd_grad(
        lambda p: _solve_gen_loss(y0, ts, dw_gen, a0, p, adjoint='reversible'),
        b0,
        fd_eps,
    )
    np.testing.assert_allclose(
        np.asarray(g_fsal[4]), fd_b, rtol=fd_tol, atol=fd_tol
    )

  @parameterized.named_parameters(
      dict(testcase_name='auto_mesh', axis_type=sharding.AxisType.Auto),
      dict(testcase_name='explicit_mesh', axis_type=sharding.AxisType.Explicit),
  )
  def test_one_segment_vma_slicing_and_shard_map(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    mesh = jit_distributed.make_mesh(
        (2, 2), ('batch', 'domain'), axis_types=(axis_type, axis_type)
    )
    b_spec = sharding.PartitionSpec('batch')
    r_spec = sharding.PartitionSpec()

    y0 = jax.device_put(
        jnp.array([[1.0, -0.5], [0.6, 0.9]], dtype=jnp.float32),
        sharding.NamedSharding(mesh, b_spec),
    )
    ts = jax.device_put(
        jnp.array([0.0, 1.0], dtype=jnp.float32),
        sharding.NamedSharding(mesh, r_spec),
    )
    theta = jax.device_put(
        jnp.float32(0.35), sharding.NamedSharding(mesh, r_spec)
    )
    dw = jax.device_put(
        jnp.asarray(0.08, dtype=jnp.float32)
        * jax.random.normal(jax.random.key(71), (2, 10, 2), dtype=jnp.float32),
        sharding.NamedSharding(mesh, b_spec),
    )

    def _per_shard_forward(
        y_l: jax.Array, dw_l: jax.Array, t_l: jax.Array, p_l: jax.Array
    ) -> jax.Array:
      # 1-segment `ts` exercises `_first_slice_vma(touts)` and leaves
      # unvarying `domain` untainted (`out_specs=b_spec`).
      y_s = solvers.sdeint(
          lambda y, t, w, p: (-p * y + t, p * jnp.cos(y) * w),
          y_l[0],
          t_l,
          dw_l[0],
          p_l,
          method='heun',
          adjoint='continuous',
      )
      y_f = solvers.solve_sde(
          lambda y, t, p: -p * y + t,
          lambda y, t, p: p * (jnp.sin(y) + jnp.flip(y)),
          y_l[0],
          t_l,
          dw_l[0],
          p_l,
          sde_type='ito',
          noise_type='diagonal',
          method='reversible_heun',
          adjoint='reversible',
      )
      y_c = solvers.solve_sde(
          lambda y, t, p: -p * y + t,
          lambda y, t, p: p * jnp.sin(y),
          y_l[0],
          t_l,
          dw_l[0],
          p_l,
          sde_type='ito',
          noise_type='elementwise_diagonal',
          method='heun',
          adjoint='checkpoint',
      )
      return (y_s[-1] + y_f[-1] + y_c[-1])[None, :]

    with set_test_device_count.disable_auto_pcast():
      out = jax.shard_map(
          _per_shard_forward,
          mesh=mesh,
          in_specs=(b_spec, b_spec, r_spec, r_spec),
          out_specs=b_spec,
          check_vma=True,
      )(y0, dw, ts, theta)
      self.assertEqual(out.shape, (2, 2))
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))

      def _shard_energy(
          yl: jax.Array, wl: jax.Array, tl: jax.Array, pl: jax.Array
      ) -> jax.Array:
        val = _per_shard_forward(yl, wl, tl, pl)
        return jax.lax.psum(jnp.sum(val * val), 'batch')

      def _sharded_loss(t_in: jax.Array, p_in: jax.Array) -> jax.Array:
        return jax.shard_map(
            _shard_energy,
            mesh=mesh,
            in_specs=(b_spec, b_spec, r_spec, r_spec),
            out_specs=r_spec,
            check_vma=True,
        )(y0, dw, t_in, p_in)

      with jax.set_mesh(mesh):
        g_ts, g_p = jax.grad(_sharded_loss, argnums=(0, 1))(ts, theta)
      self.assertTrue(bool(jnp.all(jnp.isfinite(g_ts))))
      self.assertTrue(np.isfinite(float(g_p)))

  def test_adjoint_mode_parity_on_nonlinear_pytree(self) -> None:
    is_x64 = bool(jax.config.jax_enable_x64)
    dt = jnp.float64 if is_x64 else jnp.float32
    exact_tol = 1e-11 if is_x64 else 5e-5

    y0 = {
        'a': jnp.asarray(1.1, dtype=dt),
        'b': jnp.array([0.6, -0.4], dtype=dt),
    }
    ts = jnp.array([0.0, 0.4, 1.0], dtype=dt)
    bm_pt = {
        'a': (
            jnp.asarray(0.06, dtype=dt)
            * jax.random.normal(jax.random.key(81), (16,), dtype=dt)
        ),
        'b': (
            jnp.asarray(0.06, dtype=dt)
            * jax.random.normal(jax.random.key(82), (16, 2), dtype=dt)
        ),
    }
    theta = jnp.array([0.5, 0.25], dtype=dt)
    negate = jnp.bool_(False)
    scale_i = jnp.int32(2)
    dummy_key = jax.random.key(83)

    def _drift(
        y: dict[str, jax.Array],
        t: jax.Array,
        p: jax.Array,
        neg: jax.Array,
        mult: jax.Array,
        rk: jax.Array,
    ) -> dict[str, jax.Array]:
      sign = jnp.where(neg, -1.0, 1.0).astype(dt)
      zero_jit = jnp.asarray(0.0, dtype=dt) * jax.random.uniform(
          rk, (), dtype=jnp.float32
      ).astype(dt)
      c = sign * jnp.asarray(mult, dtype=dt) * p[0] + zero_jit
      return {
          'a': -c * jnp.tanh(y['a']) + jnp.asarray(0.1, dtype=dt) * y['b'][0],
          'b': -c * jnp.sin(y['b']) + jnp.asarray(0.15, dtype=dt) * t,
      }

    def _diff(
        y: dict[str, jax.Array],
        t: jax.Array,
        p: jax.Array,
        neg: jax.Array,
        mult: jax.Array,
        rk: jax.Array,
    ) -> dict[str, jax.Array]:
      del neg, mult, rk
      one = jnp.asarray(1.0, dtype=dt)
      c01 = jnp.asarray(0.1, dtype=dt)
      c005 = jnp.asarray(0.05, dtype=dt)
      return {
          'a': p[1] * jnp.cos(y['a']) + c005 * y['b'][1],
          'b': p[1] * (one + c01 * t) * jnp.tanh(y['b']),
      }

    def _solve_loss(
        y: dict[str, jax.Array],
        t_arr: jax.Array,
        w: dict[str, jax.Array],
        p: jax.Array,
        *,
        method: solvers.SdeMethod,
        adjoint: solvers.AdjointMode,
    ) -> jax.Array:
      ys = solvers.solve_sde(
          _drift,
          _diff,
          y,
          t_arr,
          w,
          p,
          negate,
          scale_i,
          dummy_key,
          sde_type='ito',
          noise_type='diagonal',
          method=method,
          adjoint=adjoint,
      )
      return jnp.sum(ys['a'] ** 2) + jnp.sum(ys['b'] ** 2)

    with jax.check_tracer_leaks(True):
      # ReversibleHeun: reversible == checkpoint == direct to precision.
      g_rh_dir = jax.grad(
          functools.partial(
              _solve_loss, method='reversible_heun', adjoint='direct'
          ),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      g_rh_rev = jax.grad(
          functools.partial(
              _solve_loss, method='reversible_heun', adjoint='reversible'
          ),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      g_rh_ckpt = jax.grad(
          functools.partial(
              _solve_loss, method='reversible_heun', adjoint='checkpoint'
          ),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      for a_l, b_l in zip(
          jax.tree.leaves(g_rh_rev), jax.tree.leaves(g_rh_dir), strict=True
      ):
        np.testing.assert_allclose(
            np.asarray(a_l), np.asarray(b_l), rtol=exact_tol, atol=exact_tol
        )
      for a_l, b_l in zip(
          jax.tree.leaves(g_rh_ckpt), jax.tree.leaves(g_rh_dir), strict=True
      ):
        np.testing.assert_allclose(
            np.asarray(a_l), np.asarray(b_l), rtol=exact_tol, atol=exact_tol
        )

      # Heun: checkpoint == direct to precision; continuous tracks both.
      g_h_dir = jax.grad(
          functools.partial(_solve_loss, method='heun', adjoint='direct'),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      g_h_ckpt = jax.grad(
          functools.partial(_solve_loss, method='heun', adjoint='checkpoint'),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      g_h_cont = jax.grad(
          functools.partial(_solve_loss, method='heun', adjoint='continuous'),
          argnums=(0, 1, 2, 3),
      )(y0, ts, bm_pt, theta)
      for a_l, b_l in zip(
          jax.tree.leaves(g_h_ckpt), jax.tree.leaves(g_h_dir), strict=True
      ):
        np.testing.assert_allclose(
            np.asarray(a_l), np.asarray(b_l), rtol=exact_tol, atol=exact_tol
        )
      for a_l, b_l in zip(
          jax.tree.leaves(g_h_cont), jax.tree.leaves(g_h_dir), strict=True
      ):
        np.testing.assert_allclose(
            np.asarray(a_l), np.asarray(b_l), rtol=5e-2, atol=5e-2
        )

  def test_brownian_increment_coerce_like_state_and_validation(self) -> None:
    rng = jax.random.key(99)
    # Stateless `brownian_increment`: deterministic, zero dt -> 0.
    inc_a = solvers.brownian_increment(
        rng, 3, 0.25, shape=(2, 3), dtype=jnp.float32
    )
    inc_b = solvers.brownian_increment(
        rng, 3, 0.25, shape=(2, 3), dtype=jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(inc_a), np.asarray(inc_b))
    self.assertEqual(inc_a.shape, (2, 3))
    self.assertEqual(inc_a.dtype, jnp.float32)
    inc_zero = solvers.brownian_increment(
        rng, 3, 0.0, shape=(2,), dtype=jnp.float32
    )
    np.testing.assert_array_equal(
        np.asarray(inc_zero), np.zeros((2,), dtype=jnp.float32)
    )

    # `coerce_like_state`: Python scalar, scalar broadcast onto PyTree, and
    # mixed-dtype PyTree preservation.
    coerced_scalar = solvers.coerce_like_state(2.0, 1.0)
    self.assertIsInstance(coerced_scalar, jax.Array)
    assert isinstance(coerced_scalar, jax.Array)
    self.assertEqual(coerced_scalar.shape, ())
    np.testing.assert_allclose(float(coerced_scalar), 2.0)

    ref_tree = {
        'f32': jnp.zeros((2,), dtype=jnp.float32),
        'c64': jnp.zeros((1, 2), dtype=jnp.complex64),
    }
    coerced_bc = solvers.coerce_like_state(0.5, ref_tree)
    self.assertEqual(coerced_bc['f32'].shape, (2,))
    self.assertEqual(coerced_bc['f32'].dtype, jnp.float32)
    self.assertEqual(coerced_bc['c64'].shape, (1, 2))
    self.assertEqual(coerced_bc['c64'].dtype, jnp.complex64)
    np.testing.assert_allclose(np.asarray(coerced_bc['f32']), [0.5, 0.5])

    # Validation `ValueError` branches across public entry points.
    bad_bool: Any = True
    with self.assertRaisesRegex(ValueError, 'not bool'):
      solvers.brownian_path(rng, bad_bool)
    with self.assertRaisesRegex(ValueError, 'at least 1'):
      solvers.brownian_path(rng, 0)
    with self.assertRaisesRegex(ValueError, 'finite and positive'):
      solvers.brownian_path(rng, 4, dt_total=0.0)
    with self.assertRaisesRegex(ValueError, 'step_idx'):
      solvers.brownian_increment(rng, -1, 0.1)
    with self.assertRaisesRegex(ValueError, 'step_idx'):
      solvers.brownian_increment(rng, bad_bool, 0.1)
    with self.assertRaisesRegex(ValueError, 'dt_step'):
      solvers.brownian_increment(rng, 0, -0.1)
    with self.assertRaisesRegex(ValueError, 'dt_step'):
      solvers.brownian_increment(rng, 0, float('nan'))

    ts_ok = jnp.array([0.0, 1.0], dtype=jnp.float32)
    dw_ok = jnp.zeros((4,), dtype=jnp.float32)
    vbt_ok = brownian_tree.VirtualBrownianTree.create(
        rng, jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1e-2)
    )
    trivial = lambda y, t, w: (y, y * w)
    bad_method: Any = 'milstein'
    bad_adj: Any = 'symbolic'
    bad_sde: Any = 'fisk'
    with self.assertRaisesRegex(ValueError, 'Unknown method'):
      solvers.sdeint(trivial, jnp.float32(1.0), ts_ok, dw_ok, method=bad_method)
    with self.assertRaisesRegex(ValueError, 'Unknown adjoint'):
      solvers.sdeint(trivial, jnp.float32(1.0), ts_ok, dw_ok, adjoint=bad_adj)
    with self.assertRaisesRegex(
        ValueError, "requires method='reversible_heun'"
    ):
      solvers.sdeint(
          trivial,
          jnp.float32(1.0),
          ts_ok,
          dw_ok,
          method='heun',
          adjoint='reversible',
      )
    with self.assertRaisesRegex(ValueError, "not 'continuous'"):
      solvers.sdeint(
          trivial,
          jnp.float32(1.0),
          ts_ok,
          dw_ok,
          method='reversible_heun',
          adjoint='continuous',
      )
    with self.assertRaisesRegex(ValueError, 'only valid when dw is a Virtual'):
      solvers.sdeint(trivial, jnp.float32(1.0), ts_ok, dw_ok, num_steps=4)
    with self.assertRaisesRegex(ValueError, 'at most one of dt or num_steps'):
      solvers.sdeint(
          trivial, jnp.float32(1.0), ts_ok, vbt_ok, dt=0.1, num_steps=4
      )
    with self.assertRaisesRegex(ValueError, 'Either dt or num_steps'):
      solvers.sdeint(trivial, jnp.float32(1.0), ts_ok, vbt_ok)
    with self.assertRaisesRegex(ValueError, 'does not cover'):
      solvers.sdeint(
          trivial,
          jnp.float32(1.0),
          jnp.array([0.0, 2.0], dtype=jnp.float32),
          vbt_ok,
          num_steps=4,
      )
    with self.assertRaisesRegex(ValueError, 'finite time values'):
      solvers.sdeint(
          trivial,
          jnp.float32(1.0),
          jnp.array([0.0, float('nan')], dtype=jnp.float32),
          vbt_ok,
          num_steps=4,
      )

    # `ito_to_stratonovich` accepts Python scalar states across all noise types.
    mu_s = lambda y, t: 0.5 * y
    sig_s = lambda y, t: 0.4 * y
    for nt in ('diagonal', 'elementwise_diagonal', 'scalar'):
      drift_c = solvers.ito_to_stratonovich(mu_s, sig_s, noise_type=nt)
      val_py = drift_c(2.0, jnp.float32(0.0))
      # mu - 0.5*sig*d(sig)/dy = 0.5*2 - 0.5*(0.4*2)*0.4 = 1.0 - 0.16 = 0.84.
      np.testing.assert_allclose(float(val_py), 0.84, rtol=1e-6)
    drift_gen = solvers.ito_to_stratonovich(
        mu_s, lambda y, t: jnp.array([0.4 * y, 0.3 * y]), noise_type='general'
    )
    # 0.5*2 - 0.5*(0.16*2 + 0.09*2) = 1.0 - 0.25 = 0.75.
    np.testing.assert_allclose(
        float(drift_gen(2.0, jnp.float32(0.0))), 0.75, rtol=1e-6
    )
    with self.assertRaisesRegex(ValueError, 'Unknown sde_type'):
      solvers.solve_sde(
          lambda y, t: y,
          lambda y, t: y,
          jnp.float32(1.0),
          ts_ok,
          dw_ok,
          sde_type=bad_sde,
      )
    with self.assertRaisesRegex(ValueError, "noise_type='general' requires 1D"):
      solvers.solve_sde(
          lambda y, t: y,
          lambda y, t: y,
          jnp.float32(1.0),
          ts_ok,
          dw_ok,
          noise_type='general',
      )
    with self.assertRaisesRegex(ValueError, "noise_type='scalar' requires"):
      solvers.solve_sde(
          lambda y, t: y,
          lambda y, t: y,
          jnp.ones((2,), dtype=jnp.float32),
          ts_ok,
          jnp.zeros((4, 2), dtype=jnp.float32),
          noise_type='scalar',
      )
    with self.assertRaisesRegex(ValueError, 'requires Brownian noise shape'):
      solvers.solve_sde(
          lambda y, t: y,
          lambda y, t: y,
          jnp.ones((2,), dtype=jnp.float32),
          ts_ok,
          dw_ok,
          noise_type='diagonal',
      )

  def test_reversible_heun_multi_segment_invariance_forward_and_vjp(
      self,
  ) -> None:
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    y0 = jnp.array([0.7, -0.4], dtype=dt)
    theta = jnp.array([0.35, 0.25], dtype=dt)
    dw = (
        jnp.asarray(0.1, dtype=dt)
        * jax.random.normal(jax.random.key(42), (8, 2), dtype=dt)
    )
    ts_one = jnp.array([0.0, 1.0], dtype=dt)
    ts_two = jnp.array([0.0, 0.5, 1.0], dtype=dt)

    def drift(y: jax.Array, t: jax.Array, p: jax.Array) -> jax.Array:
      return -p[0] * jnp.sin(y) + jnp.asarray(0.1, dtype=dt) * t

    def diff(y: jax.Array, t: jax.Array, p: jax.Array) -> jax.Array:
      return p[1] * jnp.cos(y) * (jnp.asarray(1.0, dtype=dt) + 0.05 * t)

    def coupled(
        y: jax.Array, t: jax.Array, w: jax.Array, p: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      return drift(y, t, p), diff(y, t, p) * w

    # 1. FSAL solve_sde (reversible, checkpoint, direct) forward & VJP parity.
    for adj in ('reversible', 'checkpoint', 'direct'):
      y_one = solvers.solve_sde(
          drift,
          diff,
          y0,
          ts_one,
          dw,
          theta,
          method='reversible_heun',
          adjoint=adj,
      )[-1]
      y_two = solvers.solve_sde(
          drift,
          diff,
          y0,
          ts_two,
          dw,
          theta,
          method='reversible_heun',
          adjoint=adj,
      )[-1]
      np.testing.assert_allclose(
          np.asarray(y_two), np.asarray(y_one), rtol=tol, atol=tol
      )

      def _end_loss(
          y_in: jax.Array,
          w_in: jax.Array,
          p_in: jax.Array,
          t_grid: jax.Array,
          a_mode: solvers.AdjointMode = adj,
      ) -> jax.Array:
        out = solvers.solve_sde(
            drift,
            diff,
            y_in,
            t_grid,
            w_in,
            p_in,
            method='reversible_heun',
            adjoint=a_mode,
        )
        return jnp.sum(out[-1] ** 2)

      g_one = jax.grad(_end_loss, argnums=(0, 1, 2))(y0, dw, theta, ts_one)
      g_two = jax.grad(_end_loss, argnums=(0, 1, 2))(y0, dw, theta, ts_two)
      for a_g, b_g in zip(g_one, g_two, strict=True):
        np.testing.assert_allclose(
            np.asarray(b_g), np.asarray(a_g), rtol=tol, atol=tol
        )

    # 2. Coupled sdeint (reversible, direct) forward & VJP parity.
    for adj in ('reversible', 'direct'):
      c_one = solvers.sdeint(
          coupled,
          y0,
          ts_one,
          dw,
          theta,
          method='reversible_heun',
          adjoint=adj,
      )[-1]
      c_two = solvers.sdeint(
          coupled,
          y0,
          ts_two,
          dw,
          theta,
          method='reversible_heun',
          adjoint=adj,
      )[-1]
      np.testing.assert_allclose(
          np.asarray(c_two), np.asarray(c_one), rtol=tol, atol=tol
      )
      gc_one = jax.grad(
          lambda y_i, w_i, p_i, a_mode=adj: jnp.sum(
              solvers.sdeint(
                  coupled,
                  y_i,
                  ts_one,
                  w_i,
                  p_i,
                  method='reversible_heun',
                  adjoint=a_mode,
              )[-1]
              ** 2
          ),
          argnums=(0, 1, 2),
      )(y0, dw, theta)
      gc_two = jax.grad(
          lambda y_i, w_i, p_i, a_mode=adj: jnp.sum(
              solvers.sdeint(
                  coupled,
                  y_i,
                  ts_two,
                  w_i,
                  p_i,
                  method='reversible_heun',
                  adjoint=a_mode,
              )[-1]
              ** 2
          ),
          argnums=(0, 1, 2),
      )(y0, dw, theta)
      for a_g, b_g in zip(gc_one, gc_two, strict=True):
        np.testing.assert_allclose(
            np.asarray(b_g), np.asarray(a_g), rtol=tol, atol=tol
        )


if __name__ == '__main__':
  if 'JAX_ENABLE_X64' not in os.environ:
    jax.config.update('jax_enable_x64', True)
  absltest.main()
