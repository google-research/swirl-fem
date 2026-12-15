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

"""Tests for interpolation and quadrature on reference elements."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import scipy.special as sp
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.interpolation import Quadrature1D


def _tensor_product_flat(xs: np.ndarray, ndim: int) -> np.ndarray:
  """Returns a lexicographically ordered ``ndim``-fold tensor product."""
  xs_outer = np.stack(np.meshgrid(*([xs] * ndim), indexing='ij'), axis=-1)
  return xs_outer.reshape((len(xs) ** ndim, ndim))


class InterpolationTest(parameterized.TestCase):

  def test_nodes_uniform(self) -> None:
    num_points = 3
    gridpoints = Nodes1D.create(
        num_points=num_points, node_type=NodeType.NEWTON_COTES
    )
    np.testing.assert_equal(
        np.linspace(-1.0, 1.0, num=num_points), gridpoints.node_values
    )
    self.assertFalse(gridpoints.node_values.flags.writeable)

  def test_nodes_and_quadrature_hashable(self) -> None:
    n1 = Nodes1D.create(num_points=4, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE)
    n2 = Nodes1D.create(num_points=4, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE)
    self.assertEqual(n1, n2)
    self.assertEqual(hash(n1), hash(n2))
    self.assertNotEqual(n1, 'not-a-nodes1d')

    s1 = Nodes1D.create_single_point(-0.0)
    s2 = Nodes1D.create_single_point(0.0)
    self.assertEqual(s1, s2)
    self.assertEqual(hash(s1), hash(s2))

    q1 = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    q2 = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    self.assertEqual(q1, q2)
    self.assertEqual(hash(q1), hash(q2))

  def test_nodes_gauss_legendre(self) -> None:
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.GAUSS_LEGENDRE)
    np.testing.assert_allclose(
        [-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)], gridpoints.node_values
    )

  @parameterized.parameters(1, 4)
  def test_nodes_gauss_lobatto_legendre(self, order: int) -> None:
    gridpoints = Nodes1D.create(
        num_points=order + 1, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    expected = {
        1: [-1.0, 1.0],
        4: [-1.0, -np.sqrt(21) / 7, 0.0, np.sqrt(21) / 7, 1.0],
    }[order]
    np.testing.assert_allclose(expected, gridpoints.node_values, atol=1e-15)

  def test_nodes_continuous(self) -> None:
    order = 3
    with self.subTest('newton_cotes'):
      gridpoints = Nodes1D.create(
          num_points=order + 1, node_type=NodeType.NEWTON_COTES
      )
      self.assertTrue(gridpoints.is_continuous())
    with self.subTest('gauss_legendre'):
      gridpoints = Nodes1D.create(
          num_points=order + 1, node_type=NodeType.GAUSS_LEGENDRE
      )
      self.assertFalse(gridpoints.is_continuous())
    with self.subTest('gauss_lobatto_legendre'):
      gridpoints = Nodes1D.create(
          num_points=order + 1, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
      )
      self.assertTrue(gridpoints.is_continuous())

  def test_quadrature_polynomial(self) -> None:
    quad = Quadrature1D.create(
        num_points=2, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    xs = quad.nodes.node_values
    integral = float(np.einsum('q,q->', quad.weights, 3 * xs**2 - 4 * xs**3))
    self.assertAlmostEqual(2.0, integral, places=14)

  def test_quadrature_trigonometric(self) -> None:
    quad = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    integral = float(
        np.einsum('q,q->', quad.weights, np.cos(quad.nodes.node_values))
    )
    self.assertAlmostEqual(
        float(np.sin(1.0) - np.sin(-1.0)), integral, places=6
    )

  def test_quadrature_linear_gll(self) -> None:
    quad = Quadrature1D.create(
        num_points=2, quadrature_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    integral = float(
        np.einsum('q,q->', quad.weights, 1.0 - quad.nodes.node_values)
    )
    self.assertAlmostEqual(2.0, integral, places=6)

  def test_quadrature_trigonometric_gll(self) -> None:
    quad = Quadrature1D.create(
        num_points=5, quadrature_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    integral = float(
        np.einsum('q,q->', quad.weights, np.cos(quad.nodes.node_values))
    )
    self.assertAlmostEqual(
        float(np.sin(1.0) - np.sin(-1.0)), integral, places=6
    )

  @parameterized.parameters(1, 2, 3)
  def test_quadrature_weights_nd(self, ndim: int) -> None:
    quad = Quadrature1D.create(
        num_points=4, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    weights_nd = quad.weights_nd(ndim)
    shape = (quad.num_points,) * ndim
    self.assertEqual(weights_nd.shape, (int(np.prod(shape)),))
    for i, idx in enumerate(np.ndindex(*shape)):
      self.assertAlmostEqual(
          float(weights_nd[i]), float(np.prod(quad.weights[list(idx)]))
      )

  @parameterized.parameters(1, 2, 5, 8)
  def test_quadrature_chebyshev(self, n: int) -> None:
    quad = Quadrature1D.create(
        num_points=n + 1, quadrature_type=NodeType.GAUSS_LEGENDRE
    )
    values = np.square(sp.eval_chebyt(n, quad.nodes.node_values))
    integral = float(np.einsum('q,q->', quad.weights, values))
    self.assertAlmostEqual((4 * n * n - 2) / (4 * n * n - 1), integral)

  @parameterized.parameters(
      itertools.product(
          (3, 5, 7, 9),
          (
              NodeType.NEWTON_COTES,
              NodeType.GAUSS_LEGENDRE,
              NodeType.GAUSS_LOBATTO_LEGENDRE,
          ),
      )
  )
  def test_barycentric_weights(self, n: int, node_type: NodeType) -> None:
    gridpoints = Nodes1D.create(num_points=n, node_type=node_type)
    interpolator = BarycentricInterpolator(
        ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=gridpoints
    )

    def lagrange(x: jax.Array) -> jax.Array:
      return jnp.prod(jnp.stack([x - xi for xi in gridpoints.node_values]))

    analytical = 1.0 / jax.vmap(jax.grad(lagrange))(gridpoints.node_values)
    analytical /= jnp.max(jnp.abs(analytical))

    obtained = interpolator._barycentric_weights()
    obtained /= np.max(np.abs(obtained))
    np.testing.assert_allclose(analytical, obtained, rtol=1e-3, atol=1e-3)

  def test_interpolate_1d_and_float32_preservation(self) -> None:
    evalpoints = Nodes1D.create(
        num_points=3, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    interpolator = BarycentricInterpolator(
        ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
    )
    f = lambda x: 3 * x**2 + 2 * x
    nodal_values = f(gridpoints.node_values)
    interpolated = interpolator.interpolate(jnp.asarray(nodal_values))
    np.testing.assert_allclose(f(evalpoints.node_values), interpolated)

    x_f32 = jnp.asarray(nodal_values, dtype=jnp.float32)
    self.assertEqual(interpolator.interpolate(x_f32).dtype, jnp.float32)
    self.assertEqual(interpolator.interpolate_grad(x_f32).dtype, jnp.float32)

  def test_interpolate_2d(self) -> None:
    ndim = 2
    evalpoints = Nodes1D.create(num_points=3, node_type=NodeType.GAUSS_LEGENDRE)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    interpolator = BarycentricInterpolator(
        ndim=ndim, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
    )
    f = lambda x: x[0] ** 2 + x[1]
    gridpoints_2d = _tensor_product_flat(gridpoints.node_values, ndim)
    nodal_values = np.array([f(x) for x in gridpoints_2d])
    interpolated = np.einsum(
        'qi,i->q', interpolator.interpolation_matrix(), nodal_values
    )
    evalpoints_2d = _tensor_product_flat(evalpoints.node_values, ndim)
    np.testing.assert_allclose([f(x) for x in evalpoints_2d], interpolated)

  def test_interpolate_1d_grad(self) -> None:
    evalpoints = Nodes1D.create(num_points=2, node_type=NodeType.GAUSS_LEGENDRE)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    interpolator = BarycentricInterpolator(
        ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
    )
    nodal_values = 3 * gridpoints.node_values**2 + 2 * gridpoints.node_values
    interpolated = np.einsum(
        'qid,i->qd', interpolator.interpolation_matrix_grad(), nodal_values
    )
    expected = (6 * evalpoints.node_values + 2).reshape(
        (evalpoints.num_points, 1)
    )
    np.testing.assert_allclose(expected, interpolated)

  def test_interpolate_2d_grad(self) -> None:
    ndim = 2
    evalpoints = Nodes1D.create(num_points=3, node_type=NodeType.GAUSS_LEGENDRE)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    interpolator = BarycentricInterpolator(
        ndim=ndim, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
    )
    gridpoints_2d = _tensor_product_flat(gridpoints.node_values, ndim)
    nodal_values = np.array([x[0] ** 2 + x[1] for x in gridpoints_2d])
    interpolated = np.einsum(
        'qid,i->qd', interpolator.interpolation_matrix_grad(), nodal_values
    )
    evalpoints_2d = _tensor_product_flat(evalpoints.node_values, ndim)
    expected = np.array([(2 * x[0], 1.0) for x in evalpoints_2d])
    np.testing.assert_allclose(expected, interpolated)

  @parameterized.parameters(1, 2, 3, 4)
  def test_bdf(self, order: int) -> None:
    gridpoints = Nodes1D.create(
        num_points=order + 1, node_type=NodeType.NEWTON_COTES
    )
    evalpoints = Nodes1D.create_single_point(node_value=1.0)
    interpolator = BarycentricInterpolator(
        ndim=1, gridpoints_1d=gridpoints, evalpoints_1d=evalpoints
    )
    h = 2.0 / order
    coeffs = interpolator.interpolation_matrix_grad().reshape((-1,)) * h
    expected_coeffs = {
        1: [-1.0, 1.0],
        2: [0.5, -2.0, 1.5],
        3: [-2 / 6, 9 / 6, -18 / 6, 11 / 6],
        4: [3 / 12, -16 / 12, 36 / 12, -48 / 12, 25 / 12],
    }
    np.testing.assert_allclose(coeffs, expected_coeffs[order])

  def test_invalid_arguments(self) -> None:
    with self.assertRaisesRegex(ValueError, 'num_points'):
      Nodes1D.create(num_points=1, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE)
    with self.assertRaisesRegex(ValueError, 'num_points'):
      Nodes1D.create(num_points=0, node_type=NodeType.GAUSS_LEGENDRE)
    with self.assertRaisesRegex(ValueError, 'scalar'):
      Nodes1D.create_single_point(np.array([0.0, 1.0]))

  def test_sum_factorization_3d_high_order_and_single_point(self) -> None:
    # 3D sum-factorized interpolate & interpolate_grad match Kronecker matrices.
    grid = Nodes1D.create(
        num_points=3, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    ev = Nodes1D.create(num_points=4, node_type=NodeType.GAUSS_LEGENDRE)
    interp = BarycentricInterpolator(
        ndim=3, gridpoints_1d=grid, evalpoints_1d=ev
    )
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    pts = _tensor_product_flat(grid.node_values, 3)
    vals = jnp.asarray(
        [p[0] ** 2 + 2.0 * p[1] - 3.0 * p[2] ** 2 for p in pts], dtype=dtype
    )
    val_sf = interp.interpolate(vals)
    val_mat = jnp.asarray(interp.interpolation_matrix(), dtype=dtype) @ vals
    np.testing.assert_allclose(
        np.asarray(val_sf), np.asarray(val_mat), atol=tol
    )

    grad_sf = interp.interpolate_grad(vals)
    grad_mat = jnp.einsum(
        'qnd,n->qd',
        jnp.asarray(interp.interpolation_matrix_grad(), dtype=dtype),
        vals,
    )
    np.testing.assert_allclose(
        np.asarray(grad_sf), np.asarray(grad_mat), atol=tol
    )

    # High-order Newton-Cotes (order=80) avoids float64 binomial overflow.
    nc_high = Nodes1D.create(num_points=81, node_type=NodeType.NEWTON_COTES)
    ev_mid = Nodes1D.create_single_point(0.0)
    hi_interp = BarycentricInterpolator(
        ndim=1, gridpoints_1d=nc_high, evalpoints_1d=ev_mid
    )
    mat_hi = hi_interp.interpolation_matrix()
    self.assertTrue(bool(np.all(np.isfinite(mat_hi))))
    np.testing.assert_allclose(np.sum(mat_hi), 1.0, atol=1e-12)

    # Single-point gridpoints broadcast cleanly with zero gradient.
    single_node = Nodes1D.create_single_point(0.25)
    sp_interp = BarycentricInterpolator(
        ndim=2, gridpoints_1d=single_node, evalpoints_1d=ev
    )
    x_sp = jnp.asarray([3.5], dtype=dtype)
    np.testing.assert_allclose(
        np.asarray(sp_interp.interpolate(x_sp)), np.full((16,), 3.5)
    )
    np.testing.assert_array_equal(
        np.asarray(sp_interp.interpolate_grad(x_sp)), np.zeros((16, 2))
    )

  @parameterized.parameters(
      (
          1,
          NodeType.GAUSS_LOBATTO_LEGENDRE,
          4,
          NodeType.GAUSS_LOBATTO_LEGENDRE,
          4,
      ),
      (2, NodeType.GAUSS_LOBATTO_LEGENDRE, 4, NodeType.GAUSS_LEGENDRE, 5),
      (3, NodeType.NEWTON_COTES, 3, NodeType.GAUSS_LOBATTO_LEGENDRE, 4),
  )
  def test_sum_factorization_matches_dense_kronecker_and_autodiff(
      self,
      ndim: int,
      src_type: NodeType,
      n_src: int,
      dst_type: NodeType,
      n_dst: int,
  ) -> None:
    src = Nodes1D.create(num_points=n_src, node_type=src_type)
    dst = Nodes1D.create(num_points=n_dst, node_type=dst_type)
    interp = BarycentricInterpolator(
        ndim=ndim, gridpoints_1d=src, evalpoints_1d=dst
    )
    rng = np.random.default_rng(42 + ndim)
    x_np = rng.standard_normal(n_src**ndim)
    v_np = rng.standard_normal(n_src**ndim)
    x = jnp.asarray(x_np)
    v = jnp.asarray(v_np)

    dense_val = jnp.asarray(interp.interpolation_matrix(), dtype=x.dtype)
    dense_grad = jnp.asarray(interp.interpolation_matrix_grad(), dtype=x.dtype)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5

    np.testing.assert_allclose(interp.interpolate(x), dense_val @ x, atol=tol)
    np.testing.assert_allclose(
        interp.interpolate_grad(x),
        jnp.einsum('qnd,n->qd', dense_grad, x),
        atol=tol,
    )
    # Forward-mode JVP and reverse-mode VJP match dense operator actions.
    _, jvp_g = jax.jvp(interp.interpolate_grad, (x,), (v,))
    np.testing.assert_allclose(
        jvp_g, jnp.einsum('qnd,n->qd', dense_grad, v), atol=tol
    )
    grad_sf = jax.grad(lambda u: jnp.sum(interp.interpolate_grad(u) ** 2))(x)
    grad_dn = jax.grad(
        lambda u: jnp.sum(jnp.einsum('qnd,n->qd', dense_grad, u) ** 2)
    )(x)
    np.testing.assert_allclose(grad_sf, grad_dn, atol=tol)

  @parameterized.parameters(
      (NodeType.GAUSS_LOBATTO_LEGENDRE, 5),
      (NodeType.GAUSS_LEGENDRE, 5),
      (NodeType.NEWTON_COTES, 5),
  )
  def test_lebesgue_kronecker_delta_and_polynomial_exactness(
      self, node_type: NodeType, num_points: int
  ) -> None:
    grid = Nodes1D.create(num_points=num_points, node_type=node_type)
    ev = Nodes1D.create(num_points=7, node_type=NodeType.GAUSS_LEGENDRE)
    self_interp = BarycentricInterpolator(
        ndim=1, gridpoints_1d=grid, evalpoints_1d=grid
    )
    cross_interp = BarycentricInterpolator(
        ndim=1, gridpoints_1d=grid, evalpoints_1d=ev
    )
    # Cardinality: l_j(x_i) == delta_{ij} and partition of unity sum_j l_j == 1.
    np.testing.assert_allclose(
        self_interp.interpolation_matrix(), np.eye(num_points), atol=1e-13
    )
    cross_mat = cross_interp.interpolation_matrix()
    np.testing.assert_allclose(np.sum(cross_mat, axis=1), 1.0, atol=1e-13)
    cross_grad = cross_interp.interpolation_matrix_grad()[..., 0]
    np.testing.assert_allclose(np.sum(cross_grad, axis=1), 0.0, atol=1e-12)

    # Exact polynomial reproduction & differentiation up to degree num_points-1.
    for deg in range(num_points):
      vals = jnp.asarray(grid.node_values**deg)
      expected_val = ev.node_values**deg
      expected_der = (
          np.zeros_like(ev.node_values)
          if deg == 0
          else deg * (ev.node_values ** (deg - 1))
      )
      np.testing.assert_allclose(
          cross_interp.interpolate(vals), expected_val, atol=1e-12
      )
      np.testing.assert_allclose(
          cross_interp.interpolate_grad(vals)[:, 0], expected_der, atol=1e-11
      )

  def test_integer_input_promotes_to_floating_point(self) -> None:
    grid = Nodes1D.create(
        num_points=3, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    ev = Nodes1D.create(num_points=4, node_type=NodeType.GAUSS_LEGENDRE)
    with jax.numpy_dtype_promotion('strict'):
      for ndim, eval_pts in ((1, ev), (2, ev), (2, grid)):
        interp = BarycentricInterpolator(
            ndim=ndim, gridpoints_1d=grid, evalpoints_1d=eval_pts
        )
        n = 3**ndim
        x_int = jnp.arange(1, n + 1, dtype=jnp.int32)
        x_flt = x_int.astype(jax.dtypes.canonicalize_dtype(jnp.float_))
        got_val = interp.interpolate(x_int)
        got_grad = interp.interpolate_grad(x_int)
        self.assertTrue(jnp.issubdtype(got_val.dtype, jnp.floating))
        self.assertTrue(jnp.issubdtype(got_grad.dtype, jnp.floating))
        np.testing.assert_allclose(
            np.asarray(got_val), np.asarray(interp.interpolate(x_flt))
        )
        np.testing.assert_allclose(
            np.asarray(got_grad), np.asarray(interp.interpolate_grad(x_flt))
        )

    # Unrepresentable high-order Newton-Cotes differentiation raises explicitly
    # instead of silently clamping log_ratio.
    huge_nc = Nodes1D.create(num_points=1040, node_type=NodeType.NEWTON_COTES)
    interp_huge = BarycentricInterpolator(
        ndim=1, gridpoints_1d=huge_nc, evalpoints_1d=huge_nc
    )
    with self.assertRaisesRegex(OverflowError, 'overflows float64'):
      interp_huge.interpolation_matrix_grad()


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
