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

"""Tests for single-device, periodic, and distributed Poisson solver."""

import functools
import itertools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
from jax import vmap
import jax.numpy as jnp
import more_itertools
import numpy as np
from swirl_fem.common.premesh_commons import unit_cube_mesh
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import fespace
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.mesh import Mesh
from swirl_fem.core.mesh_refiner import refine_premesh
from swirl_fem.core.premesh import Premesh
from swirl_fem.examples.poisson import BCType
from swirl_fem.examples.poisson import solve_poisson

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _square_mesh(num_elements_per_dim: int) -> Premesh:
  """Returns a uniform first-order mesh over ``[-1, 1]^2``."""
  ndim = 2
  num_nodes_per_dim = num_elements_per_dim + 1
  num_nodes = num_nodes_per_dim**ndim
  node_coords_per_dim = np.linspace(-1.0, 1.0, num=num_nodes_per_dim)
  coord_grids = np.meshgrid(*([node_coords_per_dim] * ndim), indexing='ij')
  node_coords = np.stack(coord_grids, axis=-1).reshape(num_nodes, ndim)

  elements = []
  elements_per_dim = list(more_itertools.pairwise(range(num_nodes_per_dim)))
  ravel = functools.partial(
      np.ravel_multi_index, dims=[num_nodes_per_dim] * ndim
  )
  for element_tuple in itertools.product(elements_per_dim, repeat=ndim):
    element_nd = itertools.product(*element_tuple)
    elements.append([int(ravel(idx)) for idx in element_nd])

  boundary_nodes_1d = {0, num_nodes_per_dim - 1}
  boundary_nodes = [
      int(ravel(node))
      for node in itertools.product(range(num_nodes_per_dim), repeat=ndim)
      if any(i in boundary_nodes_1d for i in node)
  ]
  return Premesh.create(
      node_coords=node_coords,
      elements=np.array(elements, dtype=np.int32),
      physical_groups={'boundary': np.array(boundary_nodes, dtype=np.int32)},
  )


def _unit_circle_mesh(num_elements_per_dim: int) -> Premesh:
  """Returns a Coons-patch quadrilateral mesh on the unit disk."""
  square_mesh = _square_mesh(num_elements_per_dim)
  rsqrt2 = 1.0 / np.sqrt(2.0)

  def coons_patch(x: jax.Array) -> jax.Array:
    return jnp.array([
        x[0] * (jnp.cos(np.pi * x[1] / 4) - rsqrt2) + jnp.sin(np.pi * x[0] / 4),
        x[1] * (jnp.cos(np.pi * x[0] / 4) - rsqrt2) + jnp.sin(np.pi * x[1] / 4),
    ])

  node_coords = np.asarray(
      vmap(coons_patch)(jnp.asarray(square_mesh.node_coords))
  )
  return Premesh.create(
      node_coords=node_coords,
      elements=square_mesh.elements,
      physical_groups=square_mesh.physical_groups,
  )


class PoissonTest(parameterized.TestCase):

  def test_1d_unit_forcing_and_float32_preservation(self) -> None:
    num_elements = 32
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    physical_groups = {
        'boundary': np.array([[0, num_nodes - 1]], dtype=np.int32)
    }
    mesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        physical_groups=physical_groups,
    ).finalize()

    forcing = jnp.ones(num_nodes, dtype=jnp.float32)
    boundary_conditions = {'boundary': (BCType.DIRICHLET, 0.0)}
    u = solve_poisson(mesh, forcing, boundary_conditions=boundary_conditions)
    expected = 0.5 * (mesh.node_coords[:, 0] - mesh.node_coords[:, 0] ** 2)
    np.testing.assert_allclose(u, expected)

    mesh_f32 = Premesh.create(
        node_coords=node_coords.astype(np.float32),
        elements=elements,
        physical_groups=physical_groups,
    ).finalize()
    u_f32 = solve_poisson(
        mesh_f32, forcing, boundary_conditions=boundary_conditions, rtol=1e-5
    )
    self.assertEqual(u_f32.dtype, jnp.float32)
    np.testing.assert_allclose(u_f32, expected, atol=1e-4)

  def test_1d_homogeneous_neumann(self) -> None:
    num_elements = 128
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    mesh = Premesh.create(node_coords=node_coords, elements=elements).finalize()

    forcing = -0.5 * (np.pi**2) * jnp.cos(np.pi * mesh.node_coords[:, 0])
    u = solve_poisson(mesh, forcing, boundary_conditions={}, rtol=1e-7)
    expected = jnp.square(jnp.sin(0.5 * np.pi * mesh.node_coords[:, 0])) - 0.5
    np.testing.assert_allclose(u, expected, rtol=1e-4, atol=1e-5)

  def test_1d_linear_forcing(self) -> None:
    num_elements = 32
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    physical_groups = {
        'boundary': np.array([[0, num_nodes - 1]], dtype=np.int32)
    }
    mesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        physical_groups=physical_groups,
    ).finalize()

    forcing = 6.0 * mesh.node_coords[:, 0]
    boundary_conditions = {'boundary': (BCType.DIRICHLET, 0.0)}
    u = solve_poisson(mesh, forcing, boundary_conditions=boundary_conditions)
    expected = mesh.node_coords[:, 0] - mesh.node_coords[:, 0] ** 3
    np.testing.assert_allclose(u, expected)

  def test_square(self) -> None:
    mesh = _square_mesh(num_elements_per_dim=32).finalize()
    forcing = jnp.ones(mesh.num_nodes)
    boundary_conditions = {'boundary': (BCType.DIRICHLET, 0.0)}
    u = solve_poisson(mesh, forcing, boundary_conditions=boundary_conditions)

    def expected_u(x: jax.Array, num_terms: int = 5) -> jax.Array:
      series = jnp.zeros_like(x[0])
      for k in range(1, 2 * num_terms, 2):
        const_term = 1.0 / ((k**3) * jnp.sinh(k * np.pi))
        sin_term = jnp.sin(k * np.pi * (1.0 + x[0]) / 2.0)
        sinh_term = jnp.sinh(k * np.pi * (1.0 - x[1]) / 2.0) + jnp.sinh(
            k * np.pi * (1.0 + x[1]) / 2.0
        )
        series = series + const_term * sin_term * sinh_term
      return (1.0 - jnp.square(x[0])) / 2.0 - (16.0 / (np.pi**3)) * series

    expected = vmap(expected_u)(mesh.node_coords)
    np.testing.assert_allclose(u, expected, rtol=1e-6, atol=1e-3)

  def test_unit_circle(self) -> None:
    mesh = _unit_circle_mesh(num_elements_per_dim=32).finalize()
    forcing = jnp.ones(mesh.num_nodes)
    boundary_conditions = {'boundary': (BCType.DIRICHLET, 0.0)}
    u = solve_poisson(mesh, forcing, boundary_conditions=boundary_conditions)
    expected = vmap(lambda x: 0.25 * (1.0 - jnp.sum(jnp.square(x))))(
        mesh.node_coords
    )
    np.testing.assert_allclose(u, expected, rtol=1e-6, atol=1e-4)

  @parameterized.named_parameters(
      ('dirichlet_2x2', (), [[0, 1], [2, 3]]),
      ('doubly_periodic_2x2', (0, 1), [[0, 1], [2, 3]]),
      ('doubly_periodic_4x1_slab', (0, 1), [[0], [1], [2], [3]]),
  )
  def test_distributed_2d_poisson_matches_single_device(
      self, periodic_dims: tuple[int, ...], part_grid: list[list[int]]
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    gridpoints = Nodes1D.create(5, NodeType.GAUSS_LOBATTO_LEGENDRE)
    mesh_1 = refine_premesh(
        unit_cube_mesh(4, ndim=2, periodic_dims=periodic_dims), gridpoints
    ).finalize()
    mesh_4 = refine_premesh(
        unit_cube_mesh(
            4,
            ndim=2,
            periodic_dims=periodic_dims,
            partitions=np.array(part_grid, dtype=np.int32),
        ),
        gridpoints,
    ).finalize(axis_name='i')

    if periodic_dims:

      def exact_fn(xy: jax.Array) -> jax.Array:
        two_pi = vma.ensure_matching_vma(
            jnp.asarray(2.0 * np.pi, dtype=xy.dtype), xy
        )
        return jnp.sin(two_pi * xy[..., 0]) * jnp.cos(two_pi * xy[..., 1])

      def forcing_fn(xy: jax.Array) -> jax.Array:
        c = vma.ensure_matching_vma(
            jnp.asarray(8.0 * (np.pi**2), dtype=xy.dtype), xy
        )
        return c * exact_fn(xy)

      bcs = {}
    else:

      def exact_fn(xy: jax.Array) -> jax.Array:
        pi_v = vma.ensure_matching_vma(jnp.asarray(np.pi, dtype=xy.dtype), xy)
        return jnp.sin(pi_v * xy[..., 0]) * jnp.sin(pi_v * xy[..., 1])

      def forcing_fn(xy: jax.Array) -> jax.Array:
        c = vma.ensure_matching_vma(
            jnp.asarray(2.0 * (np.pi**2), dtype=xy.dtype), xy
        )
        return c * exact_fn(xy)

      bcs = {'boundary': (BCType.DIRICHLET, 0.0)}

    u_1 = solve_poisson(
        mesh_1, forcing_fn(mesh_1.node_coords), bcs, rtol=1e-10, atol=1e-12
    )
    f_4 = mesh_4.jit(lambda m: forcing_fn(m.node_coords))(mesh_4)
    u_4 = solve_poisson(mesh_4, f_4, bcs, rtol=1e-10, atol=1e-12)

    assert mesh_4.sharding is not None
    self.assertTrue(u_4.sharding.is_equivalent_to(mesh_4.sharding, u_4.ndim))
    np.testing.assert_allclose(
        np.asarray(u_4),
        np.asarray(exact_fn(jnp.asarray(np.asarray(mesh_4.node_coords)))),
        atol=1e-4,
    )
    # Distributed solution matches single-device solution to machine/CG tol,
    # and periodic solutions have exact zero mean across unique global DOFs.
    np.testing.assert_allclose(
        np.asarray(u_4),
        np.asarray(u_1)[np.asarray(mesh_4.node_indices)],
        atol=1e-11,
    )
    if periodic_dims:
      _, first_pos = np.unique(
          np.asarray(mesh_1.node_indices), return_index=True
      )
      self.assertAlmostEqual(
          float(np.mean(np.asarray(u_1)[first_pos])), 0.0, places=12
      )

  def test_distributed_1d_poisson_with_uneven_padding(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    # 6 elements unevenly divided across 4 devices -> padded nodes & elements.
    num_elements = 6
    coords = np.linspace(0.0, 1.0, num_elements + 1).reshape((-1, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 3], dtype=np.int32)
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    mesh = refine_premesh(
        Premesh.create(
            node_coords=coords,
            elements=elements,
            partitions=partitions,
            physical_groups={'boundary': np.array([[0], [num_elements]])},
        ),
        Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize(axis_name='i')

    forcing = mesh.jit(
        lambda m: vma.ensure_matching_vma(
            jnp.asarray(6.0, dtype=m.node_coords.dtype), m.node_coords
        )
        * m.node_coords[:, 0]
        * m.node_mask(dtype=m.node_coords.dtype)
    )(mesh)
    u = solve_poisson(mesh, forcing, bcs, rtol=1e-11, atol=1e-12)
    x = np.asarray(mesh.node_coords)[..., 0]
    mask = np.asarray(mesh.node_mask())
    expected = np.where(mask, x - x**3, 0.0)
    np.testing.assert_allclose(np.asarray(u), expected, atol=1e-10)

    # Also verify uneven padded periodic 1D Poisson (symmetric nullspace CG).
    per_mesh_1 = refine_premesh(
        Premesh.create(
            node_coords=coords,
            elements=elements,
            periodic_links=np.array([[[0], [num_elements]]], dtype=np.int32),
        ),
        Nodes1D.create(5, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize()
    per_mesh_4 = refine_premesh(
        Premesh.create(
            node_coords=coords,
            elements=elements,
            partitions=partitions,
            periodic_links=np.array([[[0], [num_elements]]], dtype=np.int32),
        ),
        Nodes1D.create(5, NodeType.GAUSS_LOBATTO_LEGENDRE),
    ).finalize(axis_name='i')

    def rhs_fn(s: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=s.dtype), s
      )
      return (two_pi * two_pi) * jnp.sin(two_pi * s)

    u_per_1 = solve_poisson(
        per_mesh_1,
        rhs_fn(per_mesh_1.node_coords[:, 0]),
        {},
        rtol=1e-11,
        atol=1e-12,
    )
    f_per_4 = per_mesh_4.jit(
        lambda m: rhs_fn(m.node_coords[:, 0])
        * m.node_mask(dtype=m.node_coords.dtype)
    )(per_mesh_4)
    u_per_4 = solve_poisson(per_mesh_4, f_per_4, {}, rtol=1e-11, atol=1e-12)
    per_mask = np.asarray(per_mesh_4.node_mask())
    safe_ids = np.where(per_mask, np.asarray(per_mesh_4.node_indices), 0)
    expected_per_4 = np.where(per_mask, np.asarray(u_per_1)[safe_ids], 0.0)
    np.testing.assert_allclose(np.asarray(u_per_4), expected_per_4, atol=1e-11)

  @parameterized.named_parameters(
      ('auto', jax.sharding.AxisType.Auto),
      ('explicit', jax.sharding.AxisType.Explicit),
  )
  def test_distributed_poisson_and_grad_no_auto_pcast(
      self, axis_type: jax.sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    gridpoints = Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)

    def _run_case(
        periodic_dims: tuple[int, ...],
        bcs: dict[str, tuple[BCType, float]],
    ) -> None:
      mesh = refine_premesh(
          unit_cube_mesh(
              4,
              ndim=2,
              periodic_dims=periodic_dims,
              partitions=np.array([[0], [1], [2], [3]], dtype=np.int32),
          ),
          gridpoints,
      ).finalize(axis_name='i', jax_mesh=jax_mesh)

      def _local_rhs(m: Mesh) -> jax.Array:
        two_pi = vma.ensure_matching_vma(
            jnp.asarray(2.0 * np.pi, dtype=m.node_coords.dtype), m.node_coords
        )
        return jnp.sin(two_pi * m.node_coords[:, 0]) * jnp.sin(
            two_pi * m.node_coords[:, 1]
        )

      rhs = mesh.jit(_local_rhs)(mesh)
      with set_test_device_count.disable_auto_pcast():
        tol = 1e-9 if jax.config.jax_enable_x64 else 1e-5
        u = solve_poisson(mesh, rhs, bcs, rtol=tol, atol=tol)

        def _loss_local(m: Mesh, f: jax.Array) -> jax.Array:
          sol = solve_poisson(m, f, bcs, rtol=tol, atol=tol)
          return m.maybe_psum(jnp.vdot(sol, sol))

        loss_fn = mesh.jit(_loss_local, out_specs=jax.sharding.PartitionSpec())
        with jax.set_mesh(jax_mesh):
          grad_f = jax.grad(lambda f: loss_fn(mesh, f))(rhs)
          val = float(loss_fn(mesh, rhs))
          dval = float(jnp.sum(grad_f * rhs))
          _, jvp_val = jax.jvp(lambda f: loss_fn(mesh, f), (rhs,), (rhs,))
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(u)))))
      check_tol = 1e-5 if jax.config.jax_enable_x64 else 2e-3
      np.testing.assert_allclose(dval, 2.0 * val, rtol=check_tol, atol=1e-6)
      np.testing.assert_allclose(
          float(jvp_val), 2.0 * val, rtol=check_tol, atol=1e-6
      )

    _run_case((), {'boundary': (BCType.DIRICHLET, 0.0)})
    _run_case((0, 1), {})

  @parameterized.named_parameters(
      ('auto', sharding.AxisType.Auto),
      ('explicit', sharding.AxisType.Explicit),
  )
  def test_periodic_grad_nonzero_mean_loss_and_forcing(
      self, axis_type: sharding.AxisType
  ) -> None:
    if not jax.config.jax_enable_x64:
      return
    jax_mesh = make_mesh((4,), ('i',), axis_types=(axis_type,))
    part = sharding.PartitionSpec('i')
    rep = sharding.PartitionSpec()
    nodes = Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE)
    parts = np.array([[0], [1], [2], [3]], dtype=np.int32)
    premesh = unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1), partitions=parts)
    mesh = refine_premesh(premesh, gridpoints_1d=nodes).finalize(
        axis_name='i', jax_mesh=jax_mesh
    )
    cm = np.asarray(mesh.node_coords)
    f = mesh.shard(
        0.8
        + np.sin(2.0 * np.pi * cm[..., 0]) * np.cos(2.0 * np.pi * cm[..., 1])
    )
    w = mesh.shard(
        1.7
        + np.sin(2.0 * np.pi * cm[..., 0]) * np.cos(2.0 * np.pi * cm[..., 1])
        + 0.3 * cm[..., 1]
    )

    def _local_loss(
        m: Mesh, rhs_f: jax.Array, wt: jax.Array, scale: jax.Array
    ) -> jax.Array:
      sc = jax.lax.pcast(scale, ('i',), to='varying')
      u = solve_poisson(
          m.replace(node_coords=m.node_coords * sc), rhs_f, {}, rtol=1e-12
      )
      return m.maybe_psum(jnp.sum(wt * u * m.node_mask(dtype=jnp.float64)))

    with set_test_device_count.disable_auto_pcast(), jax.set_mesh(jax_mesh):
      compiled = mesh.jit(
          _local_loss, in_specs=(part, part, part, rep), out_specs=rep
      )
      one = mesh.shard(1.0, replicated=True)
      grad_ad = float(
          np.asarray(jax.grad(lambda s: compiled(mesh, f, w, s))(one))
      )
      eps = 1e-6
      grad_fd = float(
          np.asarray(compiled(mesh, f, w, 1.0 + eps))
          - np.asarray(compiled(mesh, f, w, 1.0 - eps))
      ) / (2.0 * eps)
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-8)

  def test_shared_bctype_and_invalid_bctype_raises_type_error(self) -> None:
    self.assertIs(BCType, fespace.BCType)
    mesh = _square_mesh(num_elements_per_dim=2).finalize()
    forcing = jnp.ones(mesh.num_nodes)
    bad_bcs: Any = {'boundary': ('dirichlet', 0.0)}
    with self.assertRaisesRegex(TypeError, 'Expected BCType'):
      solve_poisson(mesh, forcing, boundary_conditions=bad_bcs)
    # Python bool `False` is rejected (not silently treated as scalar 0).
    with self.assertRaisesRegex(NotImplementedError, 'homogeneous'):
      solve_poisson(
          mesh,
          forcing,
          boundary_conditions={'boundary': (BCType.DIRICHLET, False)},
      )
    # 0D JAX scalar zero is accepted.
    u_zero = solve_poisson(
        mesh,
        forcing,
        boundary_conditions={'boundary': (BCType.DIRICHLET, jnp.array(0.0))},
    )
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(u_zero)))))
    # Negative, non-finite, and boolean tolerances raise ValueError.
    for bad in (-1e-5, float('nan'), float('inf'), True, np.bool_(True)):
      bad_any: Any = bad
      with self.assertRaisesRegex(ValueError, 'rtol'):
        solve_poisson(mesh, forcing, {}, rtol=bad_any)
      with self.assertRaisesRegex(ValueError, 'atol'):
        solve_poisson(mesh, forcing, {}, atol=bad_any)
    # Forward-mode JVP works through implicit_symmetric_cg.
    tol = 1e-10 if jax.config.jax_enable_x64 else 1e-5
    u_primal, du = jax.jvp(
        lambda f: solve_poisson(
            mesh, f, {'boundary': (BCType.DIRICHLET, 0.0)}, rtol=tol, atol=tol
        ),
        (forcing,),
        (forcing,),
    )
    np.testing.assert_allclose(
        np.asarray(du), np.asarray(u_primal), rtol=1e-4, atol=1e-5
    )

  def test_mms_spectral_p_convergence_2d(self) -> None:
    base = unit_cube_mesh(2, ndim=2)
    bcs = {'boundary': (BCType.DIRICHLET, 0.0)}
    errors: list[float] = []
    for order in (2, 4, 6):
      mesh = refine_premesh(
          base, Nodes1D.create(order + 1, NodeType.GAUSS_LOBATTO_LEGENDRE)
      ).finalize()
      xy = mesh.node_coords
      exact = jnp.sin(jnp.pi * xy[:, 0]) * jnp.sin(jnp.pi * xy[:, 1])
      forcing = 2.0 * (np.pi**2) * exact
      sol = solve_poisson(mesh, forcing, bcs, rtol=1e-12, atol=1e-13)
      errors.append(float(jnp.max(jnp.abs(sol - exact))))

    self.assertLess(errors[1], 1e-2 * errors[0])
    self.assertLess(errors[2], 1e-2 * errors[1])
    self.assertLess(errors[2], 1e-7)

  def test_mixed_dirichlet_and_neumann_1d(self) -> None:
    # -u'' = (pi/2)^2 sin(pi/2 x) on [0, 1], u(0) = 0 (Dirichlet),
    # u'(1) = 0 (natural homogeneous Neumann) => exact u(x) = sin(pi/2 x).
    num_elements = 4
    coords = np.linspace(0.0, 1.0, num_elements + 1).reshape((-1, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)], np.int32)
    premesh = Premesh.create(
        node_coords=coords,
        elements=elements,
        physical_groups={
            'left': np.array([[0]], dtype=np.int32),
            'right': np.array([[num_elements]], dtype=np.int32),
        },
    )
    mesh = refine_premesh(
        premesh, Nodes1D.create(5, NodeType.GAUSS_LOBATTO_LEGENDRE)
    ).finalize()
    x = mesh.node_coords[:, 0]
    exact = jnp.sin(0.5 * np.pi * x)
    forcing = (0.5 * np.pi) ** 2 * exact
    bcs = {
        'left': (BCType.DIRICHLET, 0.0),
        'right': (BCType.NEUMANN, 0.0),
    }
    sol = solve_poisson(mesh, forcing, bcs, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sol, exact, atol=1e-8)
    self.assertAlmostEqual(float(sol[0]), 0.0, places=12)


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
