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

"""Tests for FiniteElementSpace on single-device and sharded meshes."""

import dataclasses
import itertools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax import vmap
import jax.numpy as jnp
import numpy as np
import scipy.integrate
from swirl_fem.common.premesh_commons import unit_cube_mesh
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core.fespace import div
from swirl_fem.core.fespace import FiniteElementSpace
from swirl_fem.core.fespace import grad
from swirl_fem.core.fespace import QFunction
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.interpolation import Quadrature1D
from swirl_fem.core.mesh import Mesh
from swirl_fem.core.mesh_refiner import refine_premesh
from swirl_fem.core.premesh import Premesh

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _make_unit_interval_mesh(num_elements: int, order: int) -> Mesh:
  num_nodes = 1 + order * num_elements
  node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
  elements = np.array([
      list(range(order * i, order * (i + 1) + 1)) for i in range(num_elements)
  ])
  return Mesh.create(node_coords=node_coords, elements=elements)


class FespaceTest(parameterized.TestCase):

  def test_integrate_linear_function_1d(self) -> None:
    mesh = _make_unit_interval_mesh(num_elements=8, order=1)
    quadrature = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)
    integral = float(fespace.integrate(lambda x: 1.0 + 5.0 * x[0]))
    self.assertAlmostEqual(integral, 3.5)

  @parameterized.parameters(itertools.product(range(1, 4), range(1, 5)))
  def test_integrate_single_element(self, ndim: int, order: int) -> None:
    num_nodes = (order + 1) ** ndim
    node_coords_per_dim = np.linspace(0.0, 1.0, num=order + 1)
    coord_grids = np.meshgrid(*([node_coords_per_dim] * ndim), indexing='ij')
    node_coords = np.stack(coord_grids, axis=-1).reshape(num_nodes, ndim)
    elements = np.arange(num_nodes, dtype=np.int32).reshape((1, num_nodes))
    mesh = Mesh.create(node_coords=node_coords, elements=elements)

    quadrature = Quadrature1D.create(
        num_points=order + 1, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)
    f = lambda x: jnp.sum(x**order)
    self.assertAlmostEqual(float(fespace.integrate(f)), ndim / (1 + order))

    u_local = jax.vmap(jax.vmap(f))(mesh.element_coords())
    nodal_f = fespace.scalar_function(u_local)
    self.assertAlmostEqual(
        float(fespace.integrate(nodal_f)), ndim / (1 + order)
    )

  @parameterized.parameters(itertools.product(range(1, 4), range(1, 5)))
  def test_integrate_grad_single_element(self, ndim: int, order: int) -> None:
    num_nodes = (order + 1) ** ndim
    node_coords_per_dim = np.linspace(0.0, 1.0, num=order + 1)
    coord_grids = np.meshgrid(*([node_coords_per_dim] * ndim), indexing='ij')
    node_coords = np.stack(coord_grids, axis=-1).reshape(num_nodes, ndim)
    elements = np.arange(num_nodes, dtype=np.int32).reshape((1, num_nodes))
    mesh = Mesh.create(node_coords=node_coords, elements=elements)

    quadrature = Quadrature1D.create(
        num_points=order + 1, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)
    f = lambda x: jnp.sum(x**order)
    self.assertAlmostEqual(
        float(fespace.integrate(lambda x: grad(f)(x)[0])), 1.0
    )

    u_local = jax.vmap(jax.vmap(f))(mesh.element_coords())
    nodal_f = fespace.scalar_function(u_local)
    self.assertAlmostEqual(
        float(fespace.integrate(lambda x: grad(nodal_f)(x)[0])), 1.0
    )

  def test_integrate_grad_and_float32_generic_quad(self) -> None:
    node_coords = np.array([[0, 0], [0, 1], [1, 0], [1, 2]], dtype=np.float32)
    elements = np.arange(4, dtype=np.int32).reshape((1, 4))
    mesh = Mesh.create(node_coords=node_coords, elements=elements)
    quadrature = Quadrature1D.create(
        num_points=2, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)
    self.assertEqual(fespace.jacdets.dtype, jnp.float32)
    self.assertEqual(fespace.invjacs.dtype, jnp.float32)

    f = lambda x: 2 * x[0] - x[1] + 1
    u_local = jax.vmap(jax.vmap(f))(mesh.element_coords())
    nodal_f = fespace.scalar_function(u_local)

    area = 1.5
    int_dx = fespace.integrate(lambda x: grad(nodal_f)(x)[0])
    int_dy = fespace.integrate(lambda x: grad(nodal_f)(x)[1])
    self.assertEqual(int_dx.dtype, jnp.float32)
    self.assertAlmostEqual(float(int_dx), 2 * area, places=5)
    self.assertAlmostEqual(float(int_dy), -area, places=5)

  def test_integrate_divergence_generic_quad(self) -> None:
    node_coords = np.array([[0, 0], [0, 1], [1, 0], [1, 2]], dtype=np.float32)
    elements = np.arange(4, dtype=np.int32).reshape((1, 4))
    mesh = Mesh.create(node_coords=node_coords, elements=elements)
    quadrature = Quadrature1D.create(
        num_points=2, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)

    f = lambda x: jnp.array([2 * x[0] - x[1], 3 * x[1]])
    u_local = jax.vmap(jax.vmap(f))(mesh.element_coords())
    nodal_f = fespace.vector_function(u_local)
    self.assertAlmostEqual(
        float(fespace.integrate(div(nodal_f))), 5 * 1.5, places=5
    )
    self.assertAlmostEqual(float(fespace.integrate(div(f))), 5 * 1.5, places=5)

  @parameterized.parameters(range(1, 4))
  def test_integrate_nodal_function_unit_interval(self, order: int) -> None:
    mesh = _make_unit_interval_mesh(num_elements=8, order=order)
    quadrature = Quadrature1D.create(
        num_points=order + 1, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)

    ones_local = jnp.ones_like(mesh.element_coords()[..., 0])
    self.assertAlmostEqual(
        float(fespace.integrate(fespace.scalar_function(ones_local))), 1.0
    )

    u_local = mesh.element_coords()[..., 0] ** order
    self.assertAlmostEqual(
        float(fespace.integrate(fespace.scalar_function(u_local))),
        1.0 / (order + 1),
    )

  @parameterized.parameters(range(1, 3))
  def test_covector_single_element_2d(self, order: int) -> None:
    ndim = 2
    num_nodes = (order + 1) ** ndim
    node_coords_per_dim = np.linspace(0.0, 1.0, num=order + 1)
    coord_grids = np.meshgrid(*([node_coords_per_dim] * ndim), indexing='ij')
    node_coords = np.stack(coord_grids, axis=-1).reshape(num_nodes, ndim)
    elements = np.arange(num_nodes, dtype=np.int32).reshape((1, num_nodes))
    mesh = Mesh.create(node_coords=node_coords, elements=elements)

    quadrature = Quadrature1D.create(
        num_points=order + 1, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fespace = FiniteElementSpace.create(mesh, quadrature)

    def form(u: QFunction, v: QFunction) -> QFunction:
      return lambda x: u(x) * v(x)

    f = lambda x: (x[0] + 2 * x[1]) ** (order // 2)
    g = lambda x: (3 * x[0] - x[1]) ** ((order + 1) // 2)
    f_local = vmap(vmap(f))(mesh.element_coords())
    g_local = vmap(vmap(g))(mesh.element_coords())

    cov = fespace.local_covector(
        form, (fespace.scalar_function(f_local), fespace.scalar_function(None))
    )
    expected_integral, _ = scipy.integrate.dblquad(
        lambda y, x: float(f((x, y)) * g((x, y))), 0.0, 1.0, 0.0, 1.0
    )
    obtained_integral = float(
        jnp.vdot(mesh.scatter(cov), mesh.scatter(g_local))
    )
    self.assertAlmostEqual(expected_integral, obtained_integral)

  def test_distributed_fespace_with_padding_and_grad(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # 6 elements unevenly split across 4 partitions (2, 2, 1, 1) -> padded
    # sentinel elements on devices 2 and 3.
    num_elements = 6
    node_coords = np.linspace(0.0, 1.0, num_elements + 1).reshape((-1, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 3], dtype=np.int32)
    premesh = refine_premesh(
        Premesh.create(
            node_coords=node_coords, elements=elements, partitions=partitions
        ),
        Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE),
    )
    mesh = premesh.finalize(axis_name='i')
    quadrature = Quadrature1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)
    fespace = FiniteElementSpace.create(mesh, quadrature)

    assert mesh.sharding is not None
    assert mesh.replicated_sharding is not None
    for arr in (fespace.invjacs, fespace.jacdets, fespace.quad_coords):
      self.assertTrue(arr.sharding.is_equivalent_to(mesh.sharding, arr.ndim))
      self.assertTrue(bool(jnp.all(jnp.isfinite(arr))))

    # Integrate x^3 over [0, 1] -> exact value 0.25 with replicated sharding.
    integral = fespace.integrate(lambda x: x[0] * x[0] * x[0])
    self.assertTrue(
        integral.sharding.is_equivalent_to(
            mesh.replicated_sharding, integral.ndim
        )
    )
    self.assertAlmostEqual(float(integral), 0.25, places=13)

    # Differentiate global Dirichlet energy across padded partitions.
    u_sharded = mesh.jit(
        lambda m: (m.node_coords[:, 0] * m.node_coords[:, 0])
        * m.node_mask(dtype=m.node_coords.dtype)
    )(mesh)
    energy_fn = mesh.jit(
        lambda fes, u: 0.5
        * fes.integrate(
            lambda x: jnp.vdot(
                grad(fes.scalar_function(fes.mesh.gather(u)))(x),
                grad(fes.scalar_function(fes.mesh.gather(u)))(x),
            )
        ),
        out_specs=sharding.PartitionSpec(),
    )
    # 0.5 * int_0^1 (2x)^2 dx = 2/3.
    self.assertAlmostEqual(float(energy_fn(fespace, u_sharded)), 2.0 / 3.0)
    grad_u = jax.grad(energy_fn, argnums=1)(fespace, u_sharded)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_u))))
    # Padded node slots have exact zero gradient.
    np.testing.assert_allclose(
        np.asarray(grad_u)[~np.asarray(mesh.node_mask())], 0.0
    )

    # Top-level sharded local_covector and composed NodalQFunction closures
    # raise actionable ValueErrors guiding callers to `mesh.jit`.
    with self.assertRaisesRegex(ValueError, 'mesh.jit'):
      fespace.local_covector(
          lambda u, v: lambda x: u(x) * v(x),
          (fespace.scalar_function(None),),
      )
    sharded_u_local = mesh.jit(lambda m, u: m.gather(u))(mesh, u_sharded)
    sharded_fn = fespace.scalar_function(sharded_u_local)
    self.assertAlmostEqual(float(fespace.integrate(sharded_fn)), 1.0 / 3.0)
    with self.assertRaisesRegex(ValueError, 'mesh.jit'):
      fespace.integrate(lambda x: sharded_fn(x) ** 2)

  def test_distributed_2d_fespace_matches_single_device(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    gridpoints = Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)
    quadrature = Quadrature1D.create(4, NodeType.GAUSS_LEGENDRE)
    mesh_1 = refine_premesh(
        unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1)), gridpoints
    ).finalize()
    mesh_4 = refine_premesh(
        unit_cube_mesh(
            4,
            ndim=2,
            periodic_dims=(0, 1),
            partitions=np.array([[0, 1], [2, 3]]),
        ),
        gridpoints,
    ).finalize(axis_name='i')

    fes_1 = FiniteElementSpace.create(mesh_1, quadrature)
    fes_4 = FiniteElementSpace.create(mesh_4, quadrature)

    def fn(x: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=x.dtype), x
      )
      return jnp.exp(x[0]) * jnp.sin(two_pi * x[1]) + x[0] * x[0]

    np.testing.assert_allclose(
        float(fes_4.integrate(fn)), float(fes_1.integrate(fn)), atol=1e-14
    )

  def test_vector_analytic_grad_matches_nodal_jacobian(self) -> None:
    mesh = refine_premesh(
        unit_cube_mesh(2, ndim=2),
        Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize()
    fespace = FiniteElementSpace.create(
        mesh, Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    )
    vec_fn = lambda x: jnp.stack(
        [2.0 * x[0] - 3.0 * x[1], 5.0 * x[0] + x[1] ** 2]
    )
    u_local = vmap(vmap(vec_fn))(mesh.element_coords())
    nodal_fn = fespace.vector_function(u_local)
    analytic_jac = fespace.evaluate(grad(vec_fn))
    nodal_jac = fespace.evaluate(grad(nodal_fn))
    np.testing.assert_allclose(analytic_jac, nodal_jac, atol=1e-6)
    # Entry [j, k] = df_k / dx_j -> df_1/dx_0 = 5, df_0/dx_1 = -3.
    np.testing.assert_allclose(analytic_jac[..., 0, 1], 5.0, atol=1e-6)
    np.testing.assert_allclose(analytic_jac[..., 1, 0], -3.0, atol=1e-6)

  @parameterized.parameters(1, 2, 3)
  def test_fespace_create_and_grad_no_auto_pcast(self, ndim: int) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    jax_mesh = make_mesh((2,), ('i',), axis_types=(sharding.AxisType.Explicit,))
    part_shape = (2,) + (1,) * (ndim - 1)
    partitions = np.arange(2, dtype=np.int32).reshape(part_shape)
    mesh = refine_premesh(
        unit_cube_mesh(2, ndim=ndim, partitions=partitions),
        Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize(axis_name='i', jax_mesh=jax_mesh)
    quad = Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5

    with set_test_device_count.disable_auto_pcast():
      fes = FiniteElementSpace.create(mesh, quad)
      vol = float(fes.integrate(lambda x: jnp.ones_like(x[0])))
      self.assertAlmostEqual(vol, 1.0, delta=tol)

      # Differentiate geometry creation (invjacs & jacdets) w.r.t. coordinates.
      def geom_loss(coords: jax.Array) -> jax.Array:
        m = mesh.replace(node_coords=coords)

        def _local_dirichlet(lm: Mesh) -> jax.Array:
          lfes = FiniteElementSpace.create(lm, quad)
          u_loc = jnp.sum(lm.element_coords(), axis=-1)
          u_fn = lfes.scalar_function(u_loc)
          return lfes.integrate(
              lambda x: jnp.vdot(grad(u_fn)(x), grad(u_fn)(x))
          )

        return m.jit(_local_dirichlet, out_specs=sharding.PartitionSpec())(m)

      with jax.set_mesh(jax_mesh):
        g_coords = jax.grad(geom_loss)(mesh.node_coords)
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(g_coords)))))

  def test_local_covector_2d_manual_mesh_vma_preservation(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    jax_mesh = make_mesh((2, 2), ('batch', 'domain'))
    mesh = refine_premesh(
        unit_cube_mesh(
            2, ndim=2, partitions=np.array([0, 1], dtype=np.int32).reshape(2, 1)
        ),
        Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize(axis_name='domain', jax_mesh=jax_mesh)
    quad = Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    dom_spec = sharding.PartitionSpec('domain')
    batch_spec = sharding.PartitionSpec('batch')
    both_spec = sharding.PartitionSpec('batch', 'domain')

    mass_form = lambda u, v: lambda x: u(x) * v(x)

    with set_test_device_count.disable_auto_pcast():
      # Domain-only integrand keeps batch axis invariant (`out_specs=dom_spec`).
      def domain_only(m: Mesh) -> jax.Array:
        lm = jax.tree.map(lambda a: jnp.squeeze(a, axis=0), m)
        fes = FiniteElementSpace.create(lm, quad)
        cov = fes.local_covector(
            mass_form,
            (lambda x: x[0] + x[1], fes.scalar_function(None)),
        )
        return jnp.expand_dims(lm.scatter(cov), axis=0)

      cov_dom = jax.shard_map(
          domain_only,
          mesh=jax_mesh,
          in_specs=dom_spec,
          out_specs=dom_spec,
          check_vma=True,
      )(mesh)
      self.assertAlmostEqual(float(np.sum(np.asarray(cov_dom))), 1.0, places=6)

      # Closed-over batch-varying scale upgrades covector to (batch, domain).
      scales = jax.device_put(
          jnp.array([2.0, -3.0], dtype=mesh.node_coords.dtype),
          sharding.NamedSharding(jax_mesh, batch_spec),
      )

      def batch_closed_explicit(m: Mesh, s: jax.Array) -> jax.Array:
        lm = jax.tree.map(lambda a: jnp.squeeze(a, axis=0), m)
        scale = jax.lax.pcast(jnp.squeeze(s, axis=0), ('domain',), to='varying')
        fes = FiniteElementSpace.create(lm, quad)
        cov = fes.local_covector(
            mass_form,
            (
                lambda x: scale
                * jax.lax.pcast(x[0] + x[1], ('batch',), to='varying'),
                fes.scalar_function(None),
            ),
        )
        return lm.scatter(cov)[None, None, :]

      cov_bd = jax.shard_map(
          batch_closed_explicit,
          mesh=jax_mesh,
          in_specs=(dom_spec, batch_spec),
          out_specs=both_spec,
          check_vma=True,
      )(mesh, scales)
      np.testing.assert_allclose(
          np.sum(np.asarray(cov_bd), axis=(1, 2)), [2.0, -3.0], atol=1e-6
      )

    # With `auto_pcast(True)`, closed-over batch-varying callables also
    # upgrade `local_covector` automatically without user `pcast`.
    def batch_closed_auto(m: Mesh, s: jax.Array) -> jax.Array:
      lm = jax.tree.map(lambda a: jnp.squeeze(a, axis=0), m)
      scale = jnp.squeeze(s, axis=0)
      fes = FiniteElementSpace.create(lm, quad)
      cov = fes.local_covector(
          mass_form,
          (lambda x: scale * (x[0] + x[1]), fes.scalar_function(None)),
      )
      return lm.scatter(cov)[None, None, :]

    auto_pcast = getattr(jax, 'auto_pcast', None)
    if auto_pcast is not None:
      with auto_pcast(True):
        cov_auto = jax.shard_map(
            batch_closed_auto,
            mesh=jax_mesh,
            in_specs=(dom_spec, batch_spec),
            out_specs=both_spec,
            check_vma=True,
        )(mesh, scales)
      np.testing.assert_allclose(
          np.sum(np.asarray(cov_auto), axis=(1, 2)), [2.0, -3.0], atol=1e-6
      )

  def test_orientation_reversed_element_positive_volume_and_exact_grad(
      self,
  ) -> None:
    # Swapping x-endpoints reverses Jacobian determinant sign; `|det J|` keeps
    # quadrature measure positive while `J^{-1}` keeps physical grad exact.
    coords = np.array(
        [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float64
    )
    elems = np.array([[0, 1, 2, 3]], dtype=np.int32)
    mesh = Premesh.create(node_coords=coords, elements=elems).finalize()
    quad = Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    fes = FiniteElementSpace.create(mesh, quad)
    vol = float(fes.integrate(lambda x: jnp.ones((), dtype=x.dtype)))
    np.testing.assert_allclose(vol, 1.0, atol=1e-6)
    u = 3.0 * mesh.node_coords[:, 0] - 2.0 * mesh.node_coords[:, 1]
    u_grad = grad(fes.scalar_function(mesh.gather(u)))
    g_x = float(fes.integrate(lambda x: u_grad(x)[..., 0]))
    g_y = float(fes.integrate(lambda x: u_grad(x)[..., 1]))
    np.testing.assert_allclose(g_x, 3.0, atol=1e-6)
    np.testing.assert_allclose(g_y, -2.0, atol=1e-6)

  @parameterized.parameters(2, 3)
  def test_divergence_theorem_on_unit_cube(self, ndim: int) -> None:
    mesh = refine_premesh(
        unit_cube_mesh(2, ndim=ndim),
        Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize()
    fespace = FiniteElementSpace.create(
        mesh, Quadrature1D.create(4, NodeType.GAUSS_LEGENDRE)
    )

    # F(x) = (x_0^2, x_1^3, ...): flux across x_d = 1 is 1 per axis, 0 at 0.
    def flux_field(x: jax.Array) -> jax.Array:
      return jnp.stack([x[d] ** (d + 2) for d in range(ndim)])

    u_local = vmap(vmap(flux_field))(mesh.element_coords())
    nodal_vec = fespace.vector_function(u_local)
    expected_boundary_flux = float(ndim)
    self.assertAlmostEqual(
        float(fespace.integrate(div(nodal_vec))),
        expected_boundary_flux,
        places=12,
    )
    self.assertAlmostEqual(
        float(fespace.integrate(div(flux_field))),
        expected_boundary_flux,
        places=12,
    )

  def test_jacobian_coordinate_autodiff_matches_finite_differences(
      self,
  ) -> None:
    mesh = refine_premesh(
        unit_cube_mesh(2, ndim=2),
        Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize()
    quad = Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    # Perturb interior nodes slightly so Jacobians are non-trivial.
    rng = np.random.default_rng(19)
    coords0 = mesh.node_coords + 0.03 * jnp.asarray(
        rng.standard_normal(mesh.node_coords.shape)
    )
    u_nodal = jnp.sin(coords0[:, 0]) + jnp.cos(coords0[:, 1])

    def dirichlet_energy(coords: jax.Array) -> jax.Array:
      m = mesh.replace(node_coords=coords)
      fes = FiniteElementSpace.create(m, quad)
      u_fn = fes.scalar_function(m.gather(u_nodal))
      return 0.5 * fes.integrate(
          lambda x: jnp.vdot(grad(u_fn)(x), grad(u_fn)(x))
      )

    grad_ad = jax.grad(dirichlet_energy)(coords0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_ad))))

    direction = jnp.asarray(rng.standard_normal(coords0.shape))
    eps = 1e-6
    fd = float(
        dirichlet_energy(coords0 + eps * direction)
        - dirichlet_energy(coords0 - eps * direction)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        float(jnp.sum(grad_ad * direction)), fd, rtol=1e-6, atol=1e-7
    )

  def test_padded_singular_integrand_and_mixed_precision_grad_promotion(
      self,
  ) -> None:
    # Domain [1, 2]^2 excludes the origin; pad a sentinel element and also
    # test an all-padded empty partition so integrands singular at 0 stay
    # finite in forward and reverse mode.
    base = unit_cube_mesh(2, ndim=2, a=1.0, b=2.0, dtype=np.float64)
    unpadded = base.finalize()
    padded = Mesh.create(
        node_coords=jnp.pad(unpadded.node_coords, ((0, 1), (0, 0))),
        elements=jnp.pad(
            unpadded.elements, ((0, 1), (0, 0)), constant_values=-1
        ),
        node_indices=jnp.pad(
            unpadded.node_indices, (0, 1), constant_values=-1
        ),
        gridpoints_1d=unpadded.gridpoints_1d,
    )
    quad = Quadrature1D.create(3, NodeType.GAUSS_LEGENDRE)
    fes_clean = FiniteElementSpace.create(unpadded, quad)
    fes_pad = FiniteElementSpace.create(padded, quad)

    def singular_fn(x: jax.Array) -> jax.Array:
      r2 = jnp.sum(x * x)
      return jnp.log(r2) + 1.0 / r2

    val_clean = float(fes_clean.integrate(singular_fn))
    val_pad = float(fes_pad.integrate(singular_fn))
    self.assertTrue(np.isfinite(val_pad))
    np.testing.assert_allclose(val_pad, val_clean, rtol=1e-13)

    # Reverse-mode AD w.r.t. coordinates stays finite on the padded mesh.
    def padded_loss(coords: jax.Array) -> jax.Array:
      m = padded.replace(node_coords=coords)
      return FiniteElementSpace.create(m, quad).integrate(singular_fn)

    def clean_loss(coords: jax.Array) -> jax.Array:
      m = unpadded.replace(node_coords=coords)
      return FiniteElementSpace.create(m, quad).integrate(singular_fn)

    grad_clean = jax.grad(clean_loss)(unpadded.node_coords)
    grad_coords = jax.grad(padded_loss)(padded.node_coords)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_coords))))
    np.testing.assert_allclose(np.asarray(grad_coords[-1]), 0.0, atol=0.0)
    np.testing.assert_allclose(
        np.asarray(grad_coords[:-1]), np.asarray(grad_clean), rtol=1e-13
    )

    # All-empty trailing partitions (2 partitions on a 4-device mesh) remain
    # NaN-free even when `quad_coords` falls back to 0 on empty partitions.
    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',))
    two_part = unit_cube_mesh(
        2, ndim=1, a=1.0, b=2.0, partitions=np.array([0, 1], dtype=np.int32)
    ).finalize(axis_name='i', jax_mesh=jax_mesh)
    fes_part = FiniteElementSpace.create(two_part, quad)
    with jax.debug_nans(False):
      val_part = float(fes_part.integrate(lambda x: 1.0 / (x[0] * x[0])))
    # Exact integral of 1/x^2 on [1, 2] is [-1/x]_1^2 = 0.5.
    np.testing.assert_allclose(val_part, 0.5, rtol=1e-5)

    # Float32 field on a float64 mesh promotes gradients to float64 (matching
    # integrate_local) instead of demoting invjacs to float32.
    elem_coords = unpadded.element_coords()
    u_s32 = elem_coords[..., 0].astype(jnp.float32)
    u_v32 = elem_coords.astype(jnp.float32)
    sg = fes_clean.evaluate(grad(fes_clean.scalar_function(u_s32)))
    vg = fes_clean.evaluate(grad(fes_clean.vector_function(u_v32)))
    self.assertEqual(sg.dtype, jnp.float64)
    self.assertEqual(vg.dtype, jnp.float64)
    np.testing.assert_allclose(
        np.asarray(sg),
        np.broadcast_to([1.0, 0.0], sg.shape),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(vg),
        np.broadcast_to(np.eye(2), vg.shape),
        rtol=1e-6,
        atol=1e-6,
    )

    # Directly constructed rank-3 Mesh with axis_name=None raises ValueError
    # instead of recursing infinitely in FiniteElementSpace.create/integrate.
    bad_rank3_mesh = Mesh(
        node_coords=unpadded.node_coords[None, ...],
        elements=unpadded.elements[None, ...],
        node_indices=unpadded.node_indices[None, ...],
        order=unpadded.order,
        gridpoints_1d=unpadded.gridpoints_1d,
        axis_name=None,
    )
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      FiniteElementSpace.create(bad_rank3_mesh, quad)
    bad_fes = FiniteElementSpace(
        mesh=bad_rank3_mesh,
        quadrature=quad,
        interpolator=fes_clean.interpolator,
        invjacs=fes_clean.invjacs[None, ...],
        jacdets=fes_clean.jacdets[None, ...],
        quad_coords=fes_clean.quad_coords[None, ...],
    )
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      bad_fes.integrate(lambda x: jnp.ones((), dtype=x.dtype))
    with self.assertRaisesRegex(ValueError, 'evaluate operates on'):
      bad_fes.evaluate(lambda x: x[0])
    with self.assertRaisesRegex(ValueError, 'integrate_local operates on'):
      bad_fes.integrate_local(lambda x: jnp.ones((), dtype=x.dtype))

    # 1. Scalar grad(f) preserves per-shard values across extra manual axes
    #    (does not sum across the batch axis via VJP transpose of pvary).
    m2d = make_mesh((2, 2), ('b', 'd'))
    b_scale = jax.device_put(
        jnp.array([1.0, 5.0], dtype=jnp.float64),
        sharding.NamedSharding(m2d, sharding.PartitionSpec('b')),
    )
    x_dom = jax.device_put(
        jnp.array([[2.0, 3.0], [4.0, 5.0]], dtype=jnp.float64),
        sharding.NamedSharding(m2d, sharding.PartitionSpec('d')),
    )
    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(m2d):
      def _batched_grad(s: jax.Array, pt: jax.Array) -> jax.Array:
        s0 = s[0]
        pt0 = pt[0]

        def _f(x: jax.Array) -> jax.Array:
          xv = vma.ensure_matching_vma(x, s0)
          sv = vma.ensure_matching_vma(s0, x)
          return sv * jnp.sum(xv * xv)

        return grad(_f)(pt0)[None, None, :]

      g_bd = jax.shard_map(
          _batched_grad,
          mesh=m2d,
          in_specs=(sharding.PartitionSpec('b'), sharding.PartitionSpec('d')),
          out_specs=sharding.PartitionSpec('b', 'd'),
          check_vma=True,
      )(b_scale, x_dom)
    expected_g_bd = 2.0 * np.asarray(b_scale)[:, None, None] * np.asarray(
        x_dom
    )[None, :, :]
    np.testing.assert_allclose(np.asarray(g_bd), expected_g_bd, rtol=1e-12)

    # 2. All-padded empty partition inherits an in-domain donor coordinate so
    #    singular integrands remain NaN-free in forward and reverse-mode AD.
    pm_empty_part = unit_cube_mesh(
        num_elements_per_dim=2,
        ndim=1,
        a=1.0,
        b=3.0,
        partitions=np.array([0, 1], dtype=np.int32),
    )
    jax_mesh_4 = make_mesh((_NUM_DEVICES,), ('x',))
    mesh_empty_part = pm_empty_part.finalize(
        axis_name='x', jax_mesh=jax_mesh_4, num_partitions=_NUM_DEVICES
    )
    fes_empty_part = FiniteElementSpace.create(mesh_empty_part, quad)
    self.assertTrue(bool(jnp.all(fes_empty_part.quad_coords > 0.0)))

    def _empty_part_loss(coeff: jax.Array) -> jax.Array:
      def _local(fes: FiniteElementSpace, c: jax.Array) -> jax.Array:
        return fes.integrate(
            lambda x: vma.ensure_matching_vma(c, x) / jnp.sum(x * x)
        )

      return mesh_empty_part.jit(
          _local,
          in_specs=(sharding.PartitionSpec('x'), sharding.PartitionSpec()),
          out_specs=sharding.PartitionSpec(),
      )(fes_empty_part, coeff)

    with jax.debug_nans(True):
      val_ep, grad_ep = jax.value_and_grad(_empty_part_loss)(jnp.float64(2.0))
    # Integral of 2 / x^2 over [1, 3] = 2 * (1 - 1/3) = 4/3; d/dc = 2/3.
    np.testing.assert_allclose(float(val_ep), 4.0 / 3.0, rtol=1e-3)
    np.testing.assert_allclose(float(grad_ep), 2.0 / 3.0, rtol=1e-3)

    # 3. Partitioned integrate rejects NodalQFunction bound to an incompatible
    #    FiniteElementSpace (e.g. different quadrature rule).
    quad_other = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    fes_other = FiniteElementSpace.create(mesh_empty_part, quad_other)
    u_other = jnp.ones(
        (
            _NUM_DEVICES,
            fes_other.num_elements,
            fes_other.mesh.num_nodes_per_element,
        ),
        dtype=jnp.float64,
    )
    with self.assertRaisesRegex(ValueError, 'incompatible FiniteElementSpace'):
      fes_empty_part.integrate(fes_other.scalar_function(u_other))

    # 4. FiniteElementSpace.create aligns donor_idx VMA when mesh arrays vary
    #    over an extra manual axis besides mesh.axis_name with auto_pcast off.
    pm_2part = unit_cube_mesh(
        num_elements_per_dim=1,
        ndim=1,
        a=1.0,
        b=2.0,
        partitions=np.array([0], dtype=np.int32),
    )
    mesh_2part = pm_2part.finalize(
        axis_name='d', jax_mesh=make_mesh((2,), ('d',)), num_partitions=2
    )
    batched_coords = jax.device_put(
        jnp.stack(
            [mesh_2part.node_coords, 2.0 * mesh_2part.node_coords], axis=0
        ),
        sharding.NamedSharding(m2d, sharding.PartitionSpec('b', 'd')),
    )
    batched_elems = jax.device_put(
        jnp.broadcast_to(
            mesh_2part.elements[None], (2,) + mesh_2part.elements.shape
        ),
        sharding.NamedSharding(m2d, sharding.PartitionSpec('b', 'd')),
    )
    batched_nidx = jax.device_put(
        jnp.broadcast_to(
            mesh_2part.node_indices[None],
            (2,) + mesh_2part.node_indices.shape,
        ),
        sharding.NamedSharding(m2d, sharding.PartitionSpec('b', 'd')),
    )

    def _create_batched_fes(
        nc: jax.Array, el: jax.Array, ni: jax.Array
    ) -> jax.Array:
      local_m = dataclasses.replace(
          mesh_2part,
          node_coords=nc[0, 0],
          elements=el[0, 0],
          node_indices=ni[0, 0],
          physical_masks={},
          exchange_gather_indices=None,
          exchange_unique_indices=None,
      )
      return FiniteElementSpace.create(local_m, quad).quad_coords[None, None]

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(m2d):
      qc_bd = jax.shard_map(
          _create_batched_fes,
          mesh=m2d,
          in_specs=(
              sharding.PartitionSpec('b', 'd'),
              sharding.PartitionSpec('b', 'd'),
              sharding.PartitionSpec('b', 'd'),
          ),
          out_specs=sharding.PartitionSpec('b', 'd'),
          check_vma=True,
      )(batched_coords, batched_elems, batched_nidx)
    self.assertTrue(bool(jnp.all(qc_bd > 0.0)))
    np.testing.assert_allclose(
        np.asarray(qc_bd[0, 1]), np.asarray(qc_bd[0, 0]), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(qc_bd[1, 1]), np.asarray(qc_bd[1, 0]), rtol=1e-12
    )

    # 5. Analytic scalar grad handles Python float return values cleanly.
    const_qfn: Any = lambda x: 1.0
    g_const = grad(const_qfn)(jnp.array([1.0, 2.0], dtype=jnp.float64))
    np.testing.assert_array_equal(np.asarray(g_const), np.zeros((2,)))


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
