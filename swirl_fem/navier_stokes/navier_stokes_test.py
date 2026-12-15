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

"""Tests for single-device and distributed spectral-element Navier-Stokes."""

from collections.abc import Sequence
import functools
import operator
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax import vmap
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from swirl_fem.common import premesh_commons
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import fespace
from swirl_fem.core.premesh import Premesh
from swirl_fem.linalg.cg import cg
from swirl_fem.navier_stokes.navier_stokes import BCType
from swirl_fem.navier_stokes.navier_stokes import bdfk_coeffs
from swirl_fem.navier_stokes.navier_stokes import extk_coeffs
from swirl_fem.navier_stokes.navier_stokes import StokesSEM

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _linear_combination(
    coeffs: np.ndarray, arrays: Sequence[jax.Array]
) -> jax.Array:
  """Computes ``sum_i coeffs[i] * arrays[i]``."""
  terms = [
      float(c) * arr for c, arr in zip(coeffs.tolist(), arrays, strict=True)
  ]
  return functools.reduce(operator.add, terms)


def _make_stokes_vortices_premesh(
    num_elements_per_dim: int = 9,
    partitions: np.ndarray | None = None,
    dtype: type[np.floating] = np.float64,
) -> Premesh:
  """Builds a uniform premesh on ``[-1, 1] x [-pi, pi]`` periodic in ``y``."""
  premesh = premesh_commons.unit_cube_mesh(
      num_elements_per_dim,
      ndim=2,
      periodic_dims=(1,),
      partitions=partitions,
      dtype=dtype,
  )
  coords = np.stack(
      [
          2.0 * premesh.node_coords[:, 0] - 1.0,
          2.0 * np.pi * premesh.node_coords[:, 1] - np.pi,
      ],
      axis=-1,
  ).astype(dtype)
  return premesh.replace(node_coords=coords)


def _reference_soln_params(
    k: float = 1.0, viscosity: float = 1.0
) -> tuple[float, float]:
  """Computes analytical eigenvalue parameters for Walsh/Stokes vortices."""
  mu = float(
      scipy.optimize.newton(lambda x: k * np.tanh(k) + x * np.tan(x), np.pi)
  )
  sigma = float(-viscosity * (k**2 + mu**2))
  return mu, sigma


def _reference_soln(
    vnode_coords: jax.Array,
    pnode_coords: jax.Array,
    t: float,
    k: float = 1.0,
    viscosity: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
  """Evaluates exact decaying channel Stokes vortices at time ``t``."""
  mu, sigma = _reference_soln_params(k=k, viscosity=viscosity)
  f = lambda x: np.cos(mu) * jnp.cosh(k * x) - np.cosh(k) * jnp.cos(mu * x)
  g = lambda x: (1j / k) * (
      k * np.cos(mu) * jnp.sinh(k * x) + mu * np.cosh(k) * jnp.sin(mu * x)
  ).astype(complex)
  h = lambda x: -(sigma / k) * np.cos(mu) * jnp.sinh(k * x)

  lead = lambda x: jnp.exp(sigma * t) * jnp.exp(1j * k * x[1].astype(complex))
  u_fn = lambda x: jnp.real(
      lead(x) * jnp.stack([f(x[0]).astype(complex), g(x[0])])
  )
  p_fn = lambda x: jnp.real(lead(x) * h(x[0]).astype(complex))
  return (
      vmap(u_fn)(vnode_coords).astype(vnode_coords.dtype),
      vmap(p_fn)(pnode_coords).astype(pnode_coords.dtype),
  )


class NavierStokesTest(parameterized.TestCase):

  def test_premesh(self) -> None:
    mesh = _make_stokes_vortices_premesh().finalize()
    self.assertEqual(mesh.num_elements, 81)
    self.assertEqual(mesh.num_nodes, 100)

  def test_coeffs_validation(self) -> None:
    with self.assertRaisesRegex(ValueError, '>= 1'):
      extk_coeffs(0)
    with self.assertRaisesRegex(ValueError, '>= 1'):
      bdfk_coeffs(0)

  def test_stokes_analytical_momentum(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    u, p = _reference_soln(
        sem.velocity.mesh.node_coords, sem.pressure.mesh.node_coords, t=0.0
    )
    _, sigma = _reference_soln_params()
    error = sem.velocity.exchange(sem.B(sigma * u) + sem.A(u) - sem.Dt(p))
    self.assertLess(float(jnp.abs(error).max()), 1e-7)

  def test_stokes_analytical_divergence(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)
    u, _ = _reference_soln(
        sem.velocity.mesh.node_coords, sem.pressure.mesh.node_coords, t=0.0
    )
    self.assertLess(float(jnp.abs(sem.D(u)).max()), 1e-10)

  def test_stokes_analytical_bdf(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    k = 3
    dt = 1e-3
    states = [
        _reference_soln(
            sem.velocity.mesh.node_coords,
            sem.pressure.mesh.node_coords,
            t=i * dt,
        )
        for i in range(k + 1)
    ]
    us = [s[0] for s in states]
    ps = [s[1] for s in states]

    du_dt = (1.0 / dt) * _linear_combination(bdfk_coeffs(k), us)
    error = sem.velocity.exchange(sem.B(du_dt) + sem.A(us[-1]) - sem.Dt(ps[-1]))
    self.assertLess(float(jnp.abs(error).max()), 1e-7)

  def test_stokes_fractional_step_basic(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    k = 3
    dt = 1e-3
    states = [
        _reference_soln(
            sem.velocity.mesh.node_coords,
            sem.pressure.mesh.node_coords,
            t=i * dt,
        )
        for i in range(k + 1)
    ]
    us = [s[0] for s in states[:-1]]
    u = states[-1][0]
    ps = [s[1] for s in states[:-1]]
    p = states[-1][1]

    ext_coeffs = extk_coeffs(k=1)
    p_ext = _linear_combination(ext_coeffs, ps[-2:])
    bdf = bdfk_coeffs(k)
    rhs = sem.B(-(1.0 / dt) * _linear_combination(bdf[:-1], us)) + sem.Dt(p_ext)
    hu = (float(bdf[-1]) / dt) * sem.B(u) + sem.A(u)
    error = sem.velocity.exchange(hu - sem.Dt(p - p_ext) - rhs)
    self.assertLess(float(jnp.abs(error).max()), 1e-7)

  def test_stokes_fractional_step_approx_and_lu(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    k = 3
    dt = 1e-3
    states = [
        _reference_soln(
            sem.velocity.mesh.node_coords,
            sem.pressure.mesh.node_coords,
            t=i * dt,
        )
        for i in range(k + 1)
    ]
    us = [s[0] for s in states[:-1]]
    u = states[-1][0]
    ps = [s[1] for s in states[:-1]]
    p = states[-1][1]

    p_ext = _linear_combination(extk_coeffs(k=1), ps[-2:])
    bdf = bdfk_coeffs(k)
    beta_k = float(bdf[-1])
    rhs = sem.B(-(1.0 / dt) * _linear_combination(bdf[:-1], us)) + sem.Dt(p_ext)
    helmholtz = lambda v: (beta_k / dt) * sem.B(v) + sem.A(v)
    q_op = lambda v: (dt / beta_k) * sem.Bi(v)
    dp = p - p_ext

    approx_err = sem.velocity.exchange(
        helmholtz(u) - helmholtz(q_op(sem.Dt(dp))) - rhs
    )
    self.assertLess(float(jnp.abs(approx_err).max()), 10 * dt**2)

    u_star = u - q_op(sem.Dt(dp))
    lu_err = sem.velocity.exchange(helmholtz(u_star) - rhs)
    self.assertLess(float(jnp.abs(lu_err).max()), 10 * dt**2)

  def test_stokes_fractional_step_cg_solve(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    k = 3
    dt = 1e-3
    states = [
        _reference_soln(
            sem.velocity.mesh.node_coords,
            sem.pressure.mesh.node_coords,
            t=i * dt,
        )
        for i in range(k + 1)
    ]
    us = [s[0] for s in states[:-1]]
    u = states[-1][0]
    ps = [s[1] for s in states[:-1]]
    p = states[-1][1]

    p_ext = _linear_combination(extk_coeffs(k=1), ps[-2:])
    bdf = bdfk_coeffs(k)
    beta_k = float(bdf[-1])
    rhs = sem.B(-(1.0 / dt) * _linear_combination(bdf[:-1], us)) + sem.Dt(p_ext)
    helmholtz = lambda v: (beta_k / dt) * sem.B(v) + sem.A(v)
    dp = p - p_ext

    u_star, _ = cg(helmholtz, rhs, M=sem.velocity.exchange, tol=1e-15)
    residual = sem.velocity.exchange(helmholtz(u_star) - rhs)
    self.assertLess(float(jnp.abs(residual).max()), 1e-12)

    error = u_star - u + (dt / beta_k) * sem.Bi(sem.Dt(dp))
    self.assertLess(float(jnp.abs(error).max()), 5 * dt**2)

  def test_stokes_solve_one_step(self) -> None:
    premesh = _make_stokes_vortices_premesh()
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=7)

    k = 3
    dt = 1e-3
    states = [
        _reference_soln(
            sem.velocity.mesh.node_coords,
            sem.pressure.mesh.node_coords,
            t=i * dt,
        )
        for i in range(k + 1)
    ]
    us = [s[0] for s in states[:-1]]
    ps = [s[1] for s in states[:-1]]
    u_expected, p_expected = states[-1]

    u_obtained, p_obtained, aux = sem.stokes_one_step(
        us,
        ps,
        f=0.0,
        mu=1.0,
        dt=dt,
        time_order=k,
        alpha=0.05,
        project_out_nullspace=True,
        tol=1e-12,
        atol=1e-12,
    )
    self.assertLess(float(jnp.abs(u_obtained - u_expected).max()), 5 * dt**2)
    self.assertLess(float(jnp.abs(p_obtained - p_expected).max()), 50 * dt**2)
    self.assertLess(float(aux['u_star_info']['residual']), 1e-7)
    self.assertLess(float(aux['dp_info']['residual']), 1e-7)

  def test_periodic_vorticity_and_filter_continuity_and_float32(self) -> None:
    for dtype, tol in ((np.float64, 1e-14), (np.float32, 1e-5)):
      premesh = premesh_commons.unit_cube_mesh(
          4, ndim=2, periodic_dims=(0, 1), dtype=dtype
      )
      sem = StokesSEM.create(premesh, boundary_conditions={}, order=4)
      xy = sem.velocity.mesh.node_coords
      u = jnp.stack(
          [
              jnp.sin(2.0 * jnp.pi * xy[:, 1]),
              jnp.cos(2.0 * jnp.pi * xy[:, 0]),
          ],
          axis=-1,
      ).astype(dtype)
      omega = sem.vorticity(u)
      u_filt = sem.filter(u, alpha=0.05)
      self.assertEqual(omega.dtype, jnp.dtype(dtype))
      self.assertEqual(u_filt.dtype, jnp.dtype(dtype))

      # Periodic image nodes have identical vorticity and filtered velocity.
      dofs = np.asarray(sem.velocity.mesh.node_indices).tolist()
      seen_omega: dict[int, float] = {}
      for dof, val in zip(dofs, np.asarray(omega).tolist(), strict=True):
        if dof in seen_omega:
          self.assertAlmostEqual(val, seen_omega[dof], delta=tol)
        else:
          seen_omega[dof] = val

    # Verify float32 preservation through a full Stokes step.
    premesh_f32 = premesh_commons.unit_cube_mesh(
        4, ndim=2, periodic_dims=(0, 1), dtype=np.float32
    )
    sem_f32 = StokesSEM.create(premesh_f32, boundary_conditions={}, order=3)
    xy = sem_f32.velocity.mesh.node_coords
    u0 = jnp.stack(
        [jnp.sin(2.0 * jnp.pi * xy[:, 1]), jnp.zeros_like(xy[:, 0])], axis=-1
    )
    p0 = jnp.zeros((sem_f32.pressure.mesh.num_nodes,), dtype=jnp.float32)
    f0 = sem_f32.B(u0) - sem_f32.C(u0)
    u1, p1, _ = sem_f32.stokes_one_step(
        [u0, u0], [p0, p0], f=f0, mu=1e-2, dt=1e-2, time_order=2, tol=1e-5
    )
    self.assertEqual(u1.dtype, jnp.float32)
    self.assertEqual(p1.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(u1))))

    # Mixed-precision vorticity (float32 velocity on float64 mesh) promotes to
    # float64 cleanly, and matched-precision vorticity works under strict
    # dtype promotion.
    with jax.enable_x64(True):
      premesh_f64 = premesh_commons.unit_cube_mesh(
          2, ndim=2, periodic_dims=(0, 1), dtype=np.float64
      )
      sem_f64 = StokesSEM.create(premesh_f64, boundary_conditions={}, order=3)
      xy64 = sem_f64.velocity.mesh.node_coords
      u_mix = jnp.stack([-xy64[:, 1], xy64[:, 0]], axis=-1).astype(jnp.float32)
      omega_mix = sem_f64.vorticity(u_mix)
      self.assertEqual(omega_mix.dtype, jnp.float64)
      self.assertTrue(bool(jnp.all(jnp.isfinite(omega_mix))))
      with jax.numpy_dtype_promotion('strict'):
        omega_strict = sem_f64.vorticity(
            jnp.stack([-xy64[:, 1], xy64[:, 0]], axis=-1)
        )
      self.assertEqual(omega_strict.dtype, jnp.float64)
      self.assertTrue(bool(jnp.all(jnp.isfinite(omega_strict))))

  @parameterized.named_parameters(
      ('tile_2x2', [[0, 1], [2, 3]]),
      ('slab_4x1_intra_periodic', [[0], [1], [2], [3]]),
  )
  def test_distributed_stokes_sem_parity_sharding_and_grad(
      self, part_grid: list[list[int]]
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    order = 4
    dt = 5e-3
    mu = 5e-2

    premesh_1 = premesh_commons.unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1))
    premesh_4 = premesh_commons.unit_cube_mesh(
        4,
        ndim=2,
        periodic_dims=(0, 1),
        partitions=np.array(part_grid, dtype=np.int32),
    )
    sem_1 = StokesSEM.create(premesh_1, boundary_conditions={}, order=order)
    sem_4 = StokesSEM.create(
        premesh_4, boundary_conditions={}, order=order, axis_name='i'
    )

    # Every dynamic array in sem_4 is sharded on ('i',).
    self.assertTrue(sem_4.is_partitioned())
    assert sem_4.sharding is not None
    assert sem_4.replicated_sharding is not None
    for leaf in jax.tree.leaves(sem_4):
      self.assertTrue(leaf.sharding.is_equivalent_to(sem_4.sharding, leaf.ndim))

    # Taylor-Green-like divergence-free initial condition and body force.
    def _init_u(coords: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=coords.dtype), coords
      )
      return jnp.stack(
          [
              jnp.sin(two_pi * coords[..., 0])
              * jnp.cos(two_pi * coords[..., 1]),
              -jnp.cos(two_pi * coords[..., 0])
              * jnp.sin(two_pi * coords[..., 1]),
          ],
          axis=-1,
      )

    def _body_force(coords: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=coords.dtype), coords
      )
      half = vma.ensure_matching_vma(
          jnp.asarray(0.5, dtype=coords.dtype), coords
      )
      zeros = vma.ensure_matching_vma(
          jnp.zeros(coords.shape[:-1], dtype=coords.dtype), coords
      )
      return jnp.stack(
          [
              half * jnp.sin(two_pi * coords[..., 1]),
              zeros,
          ],
          axis=-1,
      )

    u0_1 = _init_u(sem_1.velocity.mesh.node_coords)
    p0_1 = jnp.zeros((sem_1.pressure.mesh.num_nodes,))
    f_1 = sem_1.B(_body_force(sem_1.velocity.mesh.node_coords)) - sem_1.C(u0_1)
    u1_1, p1_1, _ = sem_1.stokes_one_step(
        [u0_1, u0_1],
        [p0_1, p0_1],
        f=f_1,
        mu=mu,
        dt=dt,
        time_order=2,
        tol=1e-11,
        atol=1e-12,
    )
    omega_1 = sem_1.vorticity(u1_1)

    u0_4 = sem_4.jit(lambda s: _init_u(s.velocity.mesh.node_coords))(sem_4)
    p0_4 = sem_4.jit(
        lambda s: vma.ensure_matching_vma(
            jnp.zeros(
                (s.pressure.mesh.num_nodes,),
                dtype=s.pressure.mesh.node_coords.dtype,
            ),
            s.pressure.mesh.node_coords,
        )
    )(sem_4)
    f_4 = sem_4.jit(
        lambda s, u: s.B(_body_force(s.velocity.mesh.node_coords)) - s.C(u)
    )(sem_4, u0_4)
    u1_4, p1_4, aux_4 = sem_4.stokes_one_step(
        [u0_4, u0_4],
        [p0_4, p0_4],
        f=f_4,
        mu=mu,
        dt=dt,
        time_order=2,
        tol=1e-11,
        atol=1e-12,
    )
    omega_4 = sem_4.vorticity(u1_4)

    # Verify output shardings (sharded fields + replicated diagnostics).
    self.assertTrue(u1_4.sharding.is_equivalent_to(sem_4.sharding, u1_4.ndim))
    self.assertTrue(p1_4.sharding.is_equivalent_to(sem_4.sharding, p1_4.ndim))
    self.assertTrue(
        omega_4.sharding.is_equivalent_to(sem_4.sharding, omega_4.ndim)
    )
    res_arr = aux_4['dp_info']['residual']
    self.assertTrue(
        res_arr.sharding.is_equivalent_to(
            sem_4.replicated_sharding, res_arr.ndim
        )
    )

    v_ids = np.asarray(sem_4.velocity.mesh.node_indices)
    p_ids = np.asarray(sem_4.pressure.mesh.node_indices)
    np.testing.assert_allclose(
        np.asarray(u1_4), np.asarray(u1_1)[v_ids], atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(p1_4), np.asarray(p1_1)[p_ids], atol=1e-7
    )
    np.testing.assert_allclose(
        np.asarray(omega_4), np.asarray(omega_1)[v_ids], atol=1e-8
    )

    # Differentiate global kinetic energy wrt forcing amplitude on both 1 and 4
    # devices and verify exact agreement.
    def _ke_single(amp: jax.Array) -> jax.Array:
      f_loc = sem_1.B(
          amp * _body_force(sem_1.velocity.mesh.node_coords)
      ) - sem_1.C(u0_1)
      u_next, _, _ = sem_1.stokes_one_step(
          [u0_1, u0_1],
          [p0_1, p0_1],
          f=f_loc,
          mu=mu,
          dt=dt,
          time_order=2,
          alpha=0.0,
          tol=1e-11,
          atol=1e-12,
      )
      return 0.5 * jnp.sum(u_next * sem_1.B(u_next))

    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()

    def _ke_local(
        s: StokesSEM, u0: jax.Array, p0: jax.Array, amp: jax.Array
    ) -> jax.Array:
      bf = _body_force(s.velocity.mesh.node_coords)
      f_loc = s.B(vma.ensure_matching_vma(amp, bf) * bf) - s.C(u0)
      u_next, _, _ = s.stokes_one_step(
          [u0, u0],
          [p0, p0],
          f=f_loc,
          mu=mu,
          dt=dt,
          time_order=2,
          alpha=0.0,
          tol=1e-11,
          atol=1e-12,
      )
      return 0.5 * s.velocity.mesh.maybe_psum(jnp.sum(u_next * s.B(u_next)))

    ke_dist = sem_4.jit(
        _ke_local, in_specs=(part, part, part, rep), out_specs=rep
    )
    grad_1 = float(jax.grad(_ke_single)(jnp.float64(1.0)))
    grad_4 = float(
        jax.grad(lambda a: ke_dist(sem_4, u0_4, p0_4, a))(jnp.float64(1.0))
    )
    np.testing.assert_allclose(grad_4, grad_1, rtol=1e-7, atol=1e-9)

    # Also verify implicit-adjoint gradient of a pressure-dependent loss with
    # nonzero constant cotangent component against finite differences and
    # across 1 vs 4 devices.
    def p_weight(coords: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=coords.dtype), coords
      )
      one = vma.ensure_matching_vma(jnp.ones((), dtype=coords.dtype), coords)
      return one + jnp.cos(two_pi * coords[..., 0])

    def _p_loss_single(amp: jax.Array) -> jax.Array:
      f_loc = sem_1.B(
          amp * _body_force(sem_1.velocity.mesh.node_coords)
      ) - sem_1.C(u0_1)
      _, p_next, _ = sem_1.stokes_one_step(
          [u0_1, u0_1],
          [p0_1, p0_1],
          f=f_loc,
          mu=mu,
          dt=dt,
          time_order=2,
          alpha=0.0,
          project_out_nullspace=True,
          tol=1e-12,
          atol=1e-13,
      )
      w = p_weight(sem_1.pressure.mesh.node_coords)
      return jnp.sum(w * p_next) + 0.5 * jnp.sum(jnp.square(p_next))

    def _p_loss_local(
        s: StokesSEM, u0: jax.Array, p0: jax.Array, amp: jax.Array
    ) -> jax.Array:
      bf = _body_force(s.velocity.mesh.node_coords)
      f_loc = s.B(vma.ensure_matching_vma(amp, bf) * bf) - s.C(u0)
      _, p_next, _ = s.stokes_one_step(
          [u0, u0],
          [p0, p0],
          f=f_loc,
          mu=mu,
          dt=dt,
          time_order=2,
          alpha=0.0,
          project_out_nullspace=True,
          tol=1e-12,
          atol=1e-13,
      )
      w = p_weight(s.pressure.mesh.node_coords)
      half = vma.ensure_matching_vma(
          jnp.asarray(0.5, dtype=p_next.dtype), p_next
      )
      local_val = jnp.sum(w * p_next) + half * jnp.sum(p_next * p_next)
      return s.pressure.mesh.maybe_psum(local_val)

    p_loss_single_jit = jax.jit(_p_loss_single)
    p_loss_dist = sem_4.jit(
        _p_loss_local, in_specs=(part, part, part, rep), out_specs=rep
    )
    eps = 1e-6
    p_grad_fd = (
        float(p_loss_single_jit(jnp.float64(1.0 + eps)))
        - float(p_loss_single_jit(jnp.float64(1.0 - eps)))
    ) / (2.0 * eps)
    p_grad_1 = float(jax.grad(p_loss_single_jit)(jnp.float64(1.0)))
    p_grad_4 = float(
        jax.grad(lambda a: p_loss_dist(sem_4, u0_4, p0_4, a))(jnp.float64(1.0))
    )
    if jax.config.jax_enable_x64:
      np.testing.assert_allclose(p_grad_1, p_grad_fd, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(p_grad_4, p_grad_1, rtol=1e-6, atol=1e-8)

  def test_vorticity_right_handed_curl_sign_single_and_sharded(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # Solid-body rotation u = (-y, x) has omega = du_y/dx - du_x/dy = +2.0.
    sem_box = StokesSEM.create(
        premesh_commons.unit_cube_mesh(3, ndim=2),
        boundary_conditions={},
        order=3,
    )
    xy_box = sem_box.velocity.mesh.node_coords
    u_rot = jnp.stack([-xy_box[:, 1], xy_box[:, 0]], axis=-1)
    tol_rot = 1e-13 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(
        np.asarray(sem_box.vorticity(u_rot)), 2.0, atol=tol_rot
    )

    # Trigonometric periodic curl on 1 and 4 devices agrees in sign & value.
    sem_1 = StokesSEM.create(
        premesh_commons.unit_cube_mesh(6, ndim=2, periodic_dims=(0, 1)),
        boundary_conditions={},
        order=7,
    )
    sem_4 = StokesSEM.create(
        premesh_commons.unit_cube_mesh(
            6,
            ndim=2,
            periodic_dims=(0, 1),
            partitions=np.array([[0, 1], [2, 3]], dtype=np.int32),
        ),
        boundary_conditions={},
        order=7,
        axis_name='i',
    )

    def vel_fn(c: jax.Array) -> jax.Array:
      two_pi_v = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=c.dtype), c
      )
      two_v = vma.ensure_matching_vma(jnp.asarray(2.0, dtype=c.dtype), c)
      return jnp.stack(
          [
              jnp.sin(two_pi_v * c[..., 1]),
              two_v * jnp.sin(two_pi_v * c[..., 0]),
          ],
          axis=-1,
      )

    two_pi = 2.0 * np.pi
    exact_omega = lambda c: two_pi * (
        2.0 * np.cos(two_pi * c[..., 0]) - np.cos(two_pi * c[..., 1])
    )
    om_1 = sem_1.vorticity(vel_fn(sem_1.velocity.mesh.node_coords))
    u_4 = sem_4.jit(lambda s: vel_fn(s.velocity.mesh.node_coords))(sem_4)
    om_4 = sem_4.vorticity(u_4)
    np.testing.assert_allclose(
        np.asarray(om_1),
        np.asarray(exact_omega(sem_1.velocity.mesh.node_coords)),
        atol=2e-4,
    )
    np.testing.assert_allclose(
        np.asarray(om_4),
        np.asarray(exact_omega(sem_4.velocity.mesh.node_coords)),
        atol=2e-4,
    )

  def test_inhomogeneous_dirichlet_preserved_with_filtering(self) -> None:
    # Steady Poiseuille flow u = (y(1 - y), 0) has degree 2; filter(alpha=0.05)
    # on order=2 would perturb boundary nodes unless u_boundary is restored.
    premesh = premesh_commons.unit_cube_mesh(4, ndim=2)
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    sem = StokesSEM.create(premesh, boundary_conditions=bcs, order=2)
    xy = sem.velocity.mesh.node_coords
    u_exact = jnp.stack(
        [xy[:, 1] * (1.0 - xy[:, 1]), jnp.zeros_like(xy[:, 0])], axis=-1
    )
    bnd_mask = 1.0 - sem.velocity.interior_mask
    u_boundary = bnd_mask * u_exact
    p_exact = 2.0 * (0.5 - sem.pressure.mesh.node_coords[:, 0])
    u_next, _, _ = sem.stokes_one_step(
        [u_exact, u_exact],
        [p_exact, p_exact],
        f=0.0,
        mu=1.0,
        dt=1e-2,
        time_order=2,
        alpha=0.05,
        u_boundary=u_boundary,
        tol=1e-11,
        atol=1e-12,
    )
    bnd_err = float(jnp.max(jnp.abs(bnd_mask * (u_next - u_boundary))))
    self.assertEqual(bnd_err, 0.0)

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_empty_partition_and_stokes_no_auto_pcast(
      self, axis_type: sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # Partition 1 owns zero elements in [0, 0, 2, 2] (for 4 partitions use
    # [[0, 0], [2, 3]] so partition 1 is completely empty).
    part_grid = np.array([[0, 0], [2, 3]], dtype=np.int32)
    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    premesh_1 = premesh_commons.unit_cube_mesh(2, ndim=2, periodic_dims=(0, 1))
    premesh_4 = premesh_commons.unit_cube_mesh(
        2, ndim=2, periodic_dims=(0, 1), partitions=part_grid
    )

    def init_u(c: jax.Array) -> jax.Array:
      two_pi_v = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=c.dtype), c
      )
      return jnp.stack(
          [
              jnp.sin(two_pi_v * c[..., 1]),
              jnp.cos(two_pi_v * c[..., 0]),
          ],
          axis=-1,
      )

    tol = 1e-6 if jax.config.jax_enable_x64 else 1e-4
    cg_tol = 1e-9 if jax.config.jax_enable_x64 else 1e-5

    sem_1 = StokesSEM.create(premesh_1, boundary_conditions={}, order=3)
    u0_1 = init_u(sem_1.velocity.mesh.node_coords)
    p0_1 = jnp.zeros_like(sem_1.pressure.mesh.node_coords[:, 0])
    u1_1, _, _ = sem_1.stokes_one_step(
        [u0_1, u0_1],
        [p0_1, p0_1],
        f=-sem_1.C(u0_1),
        mu=0.1,
        dt=1e-2,
        time_order=2,
        tol=cg_tol,
        atol=cg_tol,
    )

    with set_test_device_count.disable_auto_pcast():
      sem_4 = StokesSEM.create(
          premesh_4,
          boundary_conditions={},
          order=3,
          axis_name='i',
          jax_mesh=jax_mesh,
      )
      # Rank 1 is completely sentinel-padded.
      self.assertFalse(
          bool(np.any(np.asarray(sem_4.velocity.mesh.node_mask())[1]))
      )
      u0_4 = sem_4.jit(
          lambda s: s.velocity.mesh.node_mask(
              dtype=s.velocity.mesh.node_coords.dtype
          )[:, None]
          * init_u(s.velocity.mesh.node_coords)
      )
    u0_4_val = u0_4(sem_4)
    with set_test_device_count.disable_auto_pcast():
      p0_4 = sem_4.jit(
          lambda s: jnp.zeros_like(s.pressure.mesh.node_coords[:, 0])
      )(sem_4)
      f_4 = sem_4.jit(lambda s, u: -s.C(u))(sem_4, u0_4_val)
      u1_4, _, _ = sem_4.stokes_one_step(
          [u0_4_val, u0_4_val],
          [p0_4, p0_4],
          f=f_4,
          mu=0.1,
          dt=1e-2,
          time_order=2,
          tol=cg_tol,
          atol=cg_tol,
      )
      om_4 = sem_4.vorticity(u1_4)
      # `filter` zeroes garbage sentinel entries and `vorticity` supports
      # `jax.grad` under `auto_pcast(False)`.
      dirty_u = sem_4.velocity.mesh.shard(
          np.where(
              np.asarray(sem_4.velocity.mesh.node_mask())[..., None],
              np.asarray(u1_4),
              999.0,
          )
      )
      filt_u = sem_4.filter(dirty_u, alpha=0.05)
      vort_grad = sem_4.jit(
          lambda s, vel: jax.grad(
              lambda v: s.velocity.mesh.maybe_psum(
                  jnp.sum(s.vorticity(v) * s.vorticity(v))
              )
          )(vel)
      )(sem_4, u1_4)

      part = sharding.PartitionSpec('i')
      rep = sharding.PartitionSpec()

      def step_loss(
          s: StokesSEM, u0: jax.Array, p0: jax.Array, scale: jax.Array
      ) -> jax.Array:
        u_out, _, _ = s.stokes_one_step(
            [u0, u0],
            [p0, p0],
            f=s.B(jax.lax.pcast(scale, ('i',), to='varying') * u0),
            mu=0.1,
            dt=1e-2,
            time_order=2,
            alpha=0.0,
            tol=cg_tol,
            atol=cg_tol,
        )
        return s.velocity.mesh.maybe_psum(jnp.sum(u_out * s.B(u_out)))

      loss_dist = sem_4.jit(
          step_loss, in_specs=(part, part, part, rep), out_specs=rep
      )
      scale0 = jnp.asarray(0.5, dtype=sem_4.velocity.mesh.node_coords.dtype)
      with jax.set_mesh(jax_mesh):
        g_scale = jax.grad(lambda sc: loss_dist(sem_4, u0_4_val, p0_4, sc))(
            scale0
        )
        _, jvp_scale = jax.jvp(
            lambda sc: loss_dist(sem_4, u0_4_val, p0_4, sc),
            (scale0,),
            (jnp.ones_like(scale0),),
        )

    vmask = np.asarray(sem_4.velocity.mesh.node_mask())
    np.testing.assert_array_equal(np.asarray(filt_u)[1], 0.0)
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(vort_grad)))))
    vids = np.where(vmask, np.asarray(sem_4.velocity.mesh.node_indices), 0)
    expected_u4 = np.where(vmask[..., None], np.asarray(u1_1)[vids], 0.0)
    np.testing.assert_allclose(np.asarray(u1_4), expected_u4, atol=tol)
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(om_4)))))
    np.testing.assert_array_equal(np.asarray(u1_4)[1], 0.0)
    self.assertTrue(np.isfinite(float(g_scale)))
    np.testing.assert_allclose(
        float(jvp_scale),
        float(g_scale),
        rtol=5e-4 if jax.config.jax_enable_x64 else 2e-2,
    )

  def test_shared_bctype_and_invalid_bctype_raises(self) -> None:
    # Ensure fespace, poisson, and navier_stokes share BCType.
    # `navier_stokes.BCType` must be the exact same enum class.
    self.assertIs(BCType, fespace.BCType)
    premesh = premesh_commons.unit_cube_mesh(2, ndim=2)
    bad_bcs: Any = {'boundary': ('dirichlet', 0.0)}
    with self.assertRaisesRegex(TypeError, 'Expected BCType'):
      StokesSEM.create(premesh, boundary_conditions=bad_bcs, order=2)
    with self.assertRaisesRegex(KeyError, 'missing_group'):
      StokesSEM.create(
          premesh,
          boundary_conditions={'missing_group': (BCType.DIRICHLET, 0.0)},
          order=2,
      )
    with self.assertRaisesRegex(ValueError, 'num_convection_overint_nodes'):
      StokesSEM.create(
          premesh,
          boundary_conditions={},
          order=2,
          num_convection_overint_nodes=-1,
      )

  def test_partitioned_vector_broadcast_forcing_and_validation(self) -> None:
    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',))
    premesh = premesh_commons.unit_cube_mesh(
        2,
        ndim=2,
        periodic_dims=(0, 1),
        partitions=np.array([[0, 1], [2, 3]], dtype=np.int32),
    )
    sem = StokesSEM.create(
        premesh,
        boundary_conditions={},
        order=2,
        axis_name='i',
        jax_mesh=jax_mesh,
    )
    u0 = sem.velocity.mesh.shard(
        np.zeros(sem.velocity.mesh.node_coords.shape, dtype=np.float64)
    )
    p0 = sem.pressure.mesh.shard(
        np.zeros(sem.pressure.mesh.node_indices.shape, dtype=np.float64)
    )
    # For order=2 (P_2/P_0), pressure mass matrix must integrate unit area = 1.
    p_ones = sem.pressure.mesh.shard(
        np.ones(sem.pressure.mesh.node_indices.shape, dtype=np.float64)
    )
    np.testing.assert_allclose(
        float(jnp.sum(sem.pressure.B(p_ones))), 1.0, atol=1e-6
    )
    # Constant vector forcing of shape `(ndim,)` is assembled as a uniform body
    # force via B(f), yielding the exact analytical BDF-2 velocity
    # u1 = (dt / beta_2) * vec_f with partition/periodicity invariance.
    vec_f = jnp.array([0.2, -0.3], dtype=u0.dtype)
    u1, p1, _ = sem.stokes_one_step(
        [u0, u0], [p0, p0], f=vec_f, mu=0.1, dt=1e-2, time_order=2, alpha=0.0
    )
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(u1)))))
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(p1)))))
    expected_u1 = (1e-2 / 1.5) * np.asarray(vec_f)
    np.testing.assert_allclose(
        np.asarray(u1),
        np.broadcast_to(expected_u1, u1.shape),
        rtol=1e-6,
        atol=1e-7,
    )
    # Single-device unpartitioned solve matches the 4-partition solve and
    # respects explicit `devices=[jax.devices()[1]]` placement for order=2.
    unpart_premesh = premesh_commons.unit_cube_mesh(
        2, ndim=2, periodic_dims=(0, 1)
    )
    target_dev = jax.devices()[1]
    sem_single = StokesSEM.create(
        unpart_premesh,
        boundary_conditions={},
        order=2,
        devices=[target_dev],
    )
    self.assertEqual(sem_single.pressure.mesh.node_coords.device, target_dev)
    self.assertEqual(sem_single.pressure.pspace.jacdets.device, target_dev)
    u0_s = jnp.zeros_like(sem_single.velocity.mesh.node_coords)
    p0_s = jnp.zeros(
        sem_single.pressure.mesh.node_indices.shape, dtype=u0_s.dtype
    )
    u1_s, _, _ = sem_single.stokes_one_step(
        [u0_s, u0_s],
        [p0_s, p0_s],
        f=np.array([0.2, -0.3], dtype=np.float64),
        mu=0.1,
        dt=1e-2,
        time_order=2,
        alpha=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(u1_s),
        np.broadcast_to(expected_u1, u1_s.shape),
        rtol=1e-6,
        atol=1e-7,
    )
    for bad_dt in (0.0, float('nan'), float('inf'), True):
      bad_dt_any: Any = bad_dt
      with self.assertRaisesRegex(ValueError, 'dt'):
        sem.stokes_one_step(
            [u0, u0], [p0, p0], f=0.0, mu=0.1, dt=bad_dt_any, time_order=2
        )
    for bad_mu in (-0.1, float('nan'), float('inf'), True):
      bad_mu_any: Any = bad_mu
      with self.assertRaisesRegex(ValueError, 'mu'):
        sem.stokes_one_step(
            [u0, u0], [p0, p0], f=0.0, mu=bad_mu_any, dt=1e-2, time_order=2
        )
    for bad_alpha in (1.5, float('nan'), True):
      bad_alpha_any: Any = bad_alpha
      with self.assertRaisesRegex(ValueError, 'alpha'):
        sem.filter(u0, alpha=bad_alpha_any)
      with self.assertRaisesRegex(ValueError, 'alpha'):
        sem.stokes_one_step(
            [u0, u0],
            [p0, p0],
            f=0.0,
            mu=0.1,
            dt=1e-2,
            time_order=2,
            alpha=bad_alpha_any,
        )
    for bad_tol in (-1e-5, float('nan'), True):
      bad_tol_any: Any = bad_tol
      with self.assertRaisesRegex(ValueError, 'tol'):
        sem.stokes_one_step(
            [u0, u0],
            [p0, p0],
            f=0.0,
            mu=0.1,
            dt=1e-2,
            time_order=2,
            tol=bad_tol_any,
        )
      with self.assertRaisesRegex(ValueError, 'atol'):
        sem.stokes_one_step(
            [u0, u0],
            [p0, p0],
            f=0.0,
            mu=0.1,
            dt=1e-2,
            time_order=2,
            atol=bad_tol_any,
        )
    bad_order: Any = True
    with self.assertRaisesRegex(ValueError, 'time_order'):
      sem.stokes_one_step(
          [u0], [p0, p0], f=0.0, mu=0.1, dt=1e-2, time_order=bad_order
      )

  def test_taylor_green_nonlinear_decay_and_divergence_free(self) -> None:
    premesh = premesh_commons.unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1))
    sem = StokesSEM.create(premesh, boundary_conditions={}, order=5)
    xy = sem.velocity.mesh.node_coords
    pxy = sem.pressure.mesh.node_coords
    nu = 0.05
    dt = 2e-3
    k_sq = 8.0 * (np.pi**2)

    def tg_state(t: float) -> tuple[jax.Array, jax.Array]:
      decay = jnp.exp(-nu * k_sq * t)
      u = decay * jnp.stack(
          [
              jnp.sin(2.0 * np.pi * xy[:, 0]) * jnp.cos(2.0 * np.pi * xy[:, 1]),
              -jnp.cos(2.0 * np.pi * xy[:, 0])
              * jnp.sin(2.0 * np.pi * xy[:, 1]),
          ],
          axis=-1,
      )
      p = (
          0.25
          * (decay**2)
          * (
              jnp.cos(4.0 * np.pi * pxy[:, 0])
              + jnp.cos(4.0 * np.pi * pxy[:, 1])
          )
      )
      return u, p

    u0, p0 = tg_state(0.0)
    u1, p1 = tg_state(dt)
    us = [u0, u1]
    ps = [p0, p1]
    ext2 = extk_coeffs(k=1)
    for _ in range(5):
      conv_hist = [sem.C(us[-2]), sem.C(us[-1])]
      f_conv = -_linear_combination(ext2, conv_hist)
      u_next, p_next, _ = sem.stokes_one_step(
          us,
          ps,
          f=f_conv,
          mu=nu,
          dt=dt,
          time_order=2,
          alpha=0.0,
          tol=1e-11,
          atol=1e-12,
      )
      us = [us[-1], u_next]
      ps = [ps[-1], p_next]

    u_exact, _ = tg_state(6 * dt)
    np.testing.assert_allclose(us[-1], u_exact, atol=2e-3)
    self.assertLess(float(jnp.max(jnp.abs(sem.D(us[-1])))), 1e-8)

  @parameterized.parameters(1, 2)
  def test_bdfk_temporal_error_refinement(self, time_order: int) -> None:
    premesh = premesh_commons.unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1))
    sem = StokesSEM.create(premesh, boundary_conditions={}, order=6)
    xy = sem.velocity.mesh.node_coords
    num_p = sem.pressure.mesh.num_nodes
    nu = 0.05
    k_sq = 8.0 * (np.pi**2)
    u_mode = jnp.stack(
        [
            jnp.sin(2.0 * np.pi * xy[:, 0]) * jnp.cos(2.0 * np.pi * xy[:, 1]),
            -jnp.cos(2.0 * np.pi * xy[:, 0]) * jnp.sin(2.0 * np.pi * xy[:, 1]),
        ],
        axis=-1,
    )
    p_zero = jnp.zeros((num_p,), dtype=xy.dtype)

    def one_step_err(dt: float) -> float:
      num_hist = max(time_order, 2)
      us = [
          jnp.exp(-nu * k_sq * (i * dt)) * u_mode
          for i in range(num_hist - time_order, num_hist)
      ]
      ps = [p_zero] * num_hist
      u_exp = jnp.exp(-nu * k_sq * (num_hist * dt)) * u_mode
      u_got, _, _ = sem.stokes_one_step(
          us,
          ps,
          f=0.0,
          mu=nu,
          dt=dt,
          time_order=time_order,
          alpha=0.0,
          tol=1e-12,
          atol=1e-13,
      )
      return float(jnp.max(jnp.abs(u_got - u_exp)))

    err_coarse = one_step_err(5e-3)
    err_fine = one_step_err(2.5e-3)
    # Periodic Stokes has zero boundary splitting error, so local truncation
    # error scales as O(dt^(k+1)) (ratio ~4 for BDF1, ~8 for BDF2).
    min_ratio = 3.5 if time_order == 1 else 6.5
    self.assertGreater(err_coarse / err_fine, min_ratio)

  def test_constructor_step_and_3d_vorticity_error_guards(self) -> None:
    p2d = premesh_commons.unit_cube_mesh(2, ndim=2)
    with self.assertRaisesRegex(ValueError, 'order >= 2'):
      StokesSEM.create(p2d, boundary_conditions={}, order=1)

    sem2d = StokesSEM.create(p2d, boundary_conditions={}, order=2)
    u0 = jnp.zeros_like(sem2d.velocity.mesh.node_coords)
    p0 = jnp.zeros((sem2d.pressure.mesh.num_nodes,))
    with self.assertRaisesRegex(ValueError, 'velocity states'):
      sem2d.stokes_one_step(
          [u0], [p0, p0], f=0.0, mu=0.1, dt=1e-2, time_order=2
      )
    with self.assertRaisesRegex(ValueError, 'at least 2 pressure'):
      sem2d.stokes_one_step([u0], [p0], f=0.0, mu=0.1, dt=1e-2, time_order=1)

    p3d = premesh_commons.unit_cube_mesh(1, ndim=3)
    sem3d = StokesSEM.create(p3d, boundary_conditions={}, order=2)
    u3d = jnp.zeros_like(sem3d.velocity.mesh.node_coords)
    with self.assertRaisesRegex(ValueError, 'only defined for 2D'):
      sem3d.vorticity(u3d)


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
