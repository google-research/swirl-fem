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

"""Tests for Mesh operations and cross-order interpolation."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from swirl_fem.common.premesh_commons import unit_cube_mesh
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.mesh import Mesh
from swirl_fem.core.mesh_refiner import refine_premesh

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class MeshTest(parameterized.TestCase):

  def test_mesh_1d(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    mesh = Mesh.create(node_coords=node_coords, elements=elements)

    self.assertEqual(1, mesh.order)
    self.assertEqual(1, mesh.ndim)
    self.assertEqual(num_nodes, mesh.num_nodes)
    self.assertEqual(num_elements, mesh.num_elements)
    self.assertEqual(2, mesh.num_nodes_per_element)

    nodal_values = jnp.flip(jnp.arange(num_nodes, dtype=jnp.float32), axis=0)
    expected = jnp.array(
        [[nodal_values[i], nodal_values[i + 1]] for i in range(num_elements)],
        dtype=jnp.float32,
    )
    gathered = mesh.gather(nodal_values)
    self.assertEqual(gathered.dtype, jnp.float32)
    np.testing.assert_allclose(expected, gathered)
    np.testing.assert_allclose(node_coords[elements], mesh.element_coords())

  def test_mesh_2d(self) -> None:
    num_elements = 2
    num_nodes = 6
    node_coords = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]], dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    mesh = Mesh.create(node_coords=node_coords, elements=elements)

    self.assertEqual(1, mesh.order)
    self.assertEqual(2, mesh.ndim)
    self.assertEqual(num_nodes, mesh.num_nodes)
    self.assertEqual(num_elements, mesh.num_elements)
    self.assertEqual(4, mesh.num_nodes_per_element)

    nodal_values = jnp.arange(num_nodes, dtype=jnp.float32)
    expected = jnp.array(elements, jnp.float32)
    np.testing.assert_allclose(expected, mesh.gather(nodal_values))
    np.testing.assert_allclose(node_coords[elements], mesh.element_coords())

  @parameterized.parameters(np.float32, np.float64)
  def test_interpolate_gll_to_newton_cotes_periodic(
      self, dtype: type[np.floating]
  ) -> None:
    base = unit_cube_mesh(4, ndim=2, periodic_dims=(0, 1), dtype=dtype)
    gll_mesh = refine_premesh(
        base, Nodes1D.create(5, NodeType.GAUSS_LOBATTO_LEGENDRE)
    ).finalize()
    nc_mesh = refine_premesh(
        base, Nodes1D.create(4, NodeType.NEWTON_COTES)
    ).finalize()

    # Exact cubic polynomial on non-periodic case, and smooth periodic field on
    # doubly-periodic [0, 1]^2.
    def field(coords: jax.Array) -> jax.Array:
      return jnp.sin(2.0 * jnp.pi * coords[:, 0]) * jnp.cos(
          2.0 * jnp.pi * coords[:, 1]
      )

    u_src = field(gll_mesh.node_coords).astype(dtype)
    u_dst = nc_mesh.interpolate(u_src, source_mesh=gll_mesh)
    self.assertEqual(u_dst.dtype, jnp.dtype(dtype))
    np.testing.assert_allclose(u_dst, field(nc_mesh.node_coords), atol=3e-4)

    # Periodic image nodes agree to machine precision.
    seen: dict[int, float] = {}
    tol = 1e-6 if dtype == np.float32 else 1e-14
    for dof, val in zip(
        np.asarray(nc_mesh.node_indices).tolist(),
        np.asarray(u_dst).tolist(),
        strict=True,
    ):
      if dof in seen:
        self.assertAlmostEqual(val, seen[dof], delta=tol)
      else:
        seen[dof] = val

    # Differentiating through periodic `interpolate` yields finite gradients.
    grad_u = jax.grad(
        lambda u: jnp.sum(nc_mesh.interpolate(u, source_mesh=gll_mesh) ** 2)
    )(u_src)
    self.assertEqual(grad_u.dtype, jnp.dtype(dtype))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_u))))

  def test_interpolate_polynomial_exactness_and_sentinel_safety(self) -> None:
    base = unit_cube_mesh(3, ndim=2)
    src = refine_premesh(
        base, Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)
    ).finalize()
    dst = refine_premesh(
        base, Nodes1D.create(3, NodeType.NEWTON_COTES)
    ).finalize()
    poly = lambda xy: xy[:, 0] ** 3 - 2.0 * xy[:, 0] * xy[:, 1] ** 2 + 0.5
    np.testing.assert_allclose(
        dst.interpolate(poly(src.node_coords), source_mesh=src),
        poly(dst.node_coords),
        atol=1e-13,
    )

    # Pad one extra sentinel element and node to verify zero-division safety.
    padded_src = Mesh.create(
        node_coords=jnp.pad(src.node_coords, ((0, 1), (0, 0))),
        elements=jnp.pad(src.elements, ((0, 1), (0, 0)), constant_values=-1),
        node_indices=jnp.pad(src.node_indices, (0, 1), constant_values=-1),
        gridpoints_1d=src.gridpoints_1d,
    )
    padded_dst = Mesh.create(
        node_coords=jnp.pad(dst.node_coords, ((0, 1), (0, 0))),
        elements=jnp.pad(dst.elements, ((0, 1), (0, 0)), constant_values=-1),
        node_indices=jnp.pad(dst.node_indices, (0, 1), constant_values=-1),
        gridpoints_1d=dst.gridpoints_1d,
    )
    u_padded = jnp.pad(poly(src.node_coords), (0, 1))
    out = padded_dst.interpolate(u_padded, source_mesh=padded_src)
    self.assertEqual(float(out[-1]), 0.0)
    np.testing.assert_allclose(out[:-1], poly(dst.node_coords), atol=1e-13)

  def test_invalid_input(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    with self.assertRaisesRegex(ValueError, 'number of nodes'):
      Mesh.create(
          node_coords=node_coords, elements=elements, gridpoints_1d=gridpoints
      )

  def test_mesh_pytree_roundtrip_and_create_validation_guards(self) -> None:
    coords = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    elems = np.array([[0, 1, 2, 3]], dtype=np.int32)
    mesh = Mesh.create(
        node_coords=coords,
        elements=elems,
        exchange_gather_indices=np.array([0, 2], dtype=np.int32),
        exchange_unique_indices=np.array([0, 0], dtype=np.int32),
    )
    leaves, treedef = jax.tree_util.tree_flatten(mesh)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertEqual(restored.order, mesh.order)
    self.assertEqual(restored.gridpoints_1d, mesh.gridpoints_1d)
    self.assertEqual(
        restored.exchange_unique_indices, mesh.exchange_unique_indices
    )
    self.assertEqual(restored.exchange_unique_indices, (0, 0))
    self.assertEqual(hash(restored.exchange_unique_indices), hash((0, 0)))
    np.testing.assert_array_equal(
        np.asarray(restored.exchange_unique_indices),
        np.array([0, 0], dtype=np.int32),
    )

    with self.assertRaisesRegex(ValueError, 'rank 2 or 3'):
      Mesh.create(node_coords=np.zeros((4,)), elements=elems)
    with self.assertRaisesRegex(ValueError, 'signed integer dtype'):
      Mesh.create(node_coords=coords, elements=elems.astype(np.float32))
    with self.assertRaisesRegex(ValueError, 'signed integer dtype'):
      Mesh.create(node_coords=coords, elements=elems.astype(np.uint8))
    with self.assertRaisesRegex(ValueError, 'signed integer dtype'):
      Mesh.create(
          node_coords=coords,
          elements=elems,
          node_indices=np.arange(4, dtype=np.uint32),
      )
    with self.assertRaisesRegex(ValueError, 'signed integer dtype'):
      Mesh.create(
          node_coords=coords,
          elements=elems,
          node_indices=np.array([True, False, True, False]),
      )
    with self.assertRaisesRegex(ValueError, 'signed integer dtype'):
      Mesh.create(
          node_coords=coords,
          elements=elems,
          exchange_gather_indices=np.array([0, 1], dtype=np.uint32),
      )
    with self.assertRaisesRegex(ValueError, 'axis_name'):
      Mesh.create(
          node_coords=coords,
          elements=elems,
          jax_mesh=make_mesh((1,), ('i',)),
      )
    with self.assertRaisesRegex(ValueError, 'axis_name'):
      Mesh.create(
          node_coords=coords[None, ...],
          elements=elems[None, ...],
          node_indices=np.arange(4, dtype=np.int32)[None, ...],
          axis_name=None,
      )
    with self.assertRaisesRegex(ValueError, 'leading partition size'):
      Mesh.create(
          node_coords=np.broadcast_to(coords, (2, 4, 2)),
          elements=elems[None, ...],
          node_indices=np.broadcast_to(np.arange(4, dtype=np.int32), (2, 4)),
          axis_name='i',
      )
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      Mesh.create(
          node_coords=coords,
          elements=elems,
          exchange_gather_indices=np.array([0, 1], dtype=np.int32),
          exchange_unique_indices=np.array([0, -1], dtype=np.int32),
      )

    # Directly constructed rank-3 Mesh with axis_name=None raises ValueError
    # instead of recursing infinitely.
    bad_rank3 = Mesh(
        node_coords=jnp.asarray(coords[None, ...]),
        elements=jnp.asarray(elems[None, ...]),
        node_indices=jnp.arange(4, dtype=jnp.int32)[None, :],
        order=1,
        gridpoints_1d=Nodes1D.create(2, NodeType.NEWTON_COTES),
        axis_name=None,
    )
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      bad_rank3.nodal_multiplicity()
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      bad_rank3.element_coords()
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      bad_rank3.exchange(jnp.ones((1, 4)))
    with self.assertRaisesRegex(ValueError, 'axis_name=None'):
      bad_rank3.interpolate(jnp.ones((1, 4)), source_mesh=bad_rank3)

  @parameterized.named_parameters(
      ('auto', jax.sharding.AxisType.Auto),
      ('explicit', jax.sharding.AxisType.Explicit),
  )
  def test_device_mesh_inference_and_sharded_interpolate_no_auto_pcast(
      self, axis_type: jax.sharding.AxisType
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    jax_mesh = make_mesh((_NUM_DEVICES,), ('x',), axis_types=(axis_type,))
    base = unit_cube_mesh(
        4,
        ndim=2,
        periodic_dims=(0, 1),
        partitions=np.array([[0, 1], [2, 3]], dtype=np.int32),
    )
    src_full = refine_premesh(
        base, Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)
    ).finalize(axis_name='x', jax_mesh=jax_mesh)
    dst_full = refine_premesh(
        base, Nodes1D.create(3, NodeType.NEWTON_COTES)
    ).finalize(axis_name='x', jax_mesh=jax_mesh)

    # Construct partitioned Mesh via Mesh.create without passing `jax_mesh=`.
    src = Mesh.create(
        node_coords=src_full.node_coords,
        elements=src_full.elements,
        node_indices=src_full.node_indices,
        gridpoints_1d=src_full.gridpoints_1d,
        exchange_gather_indices=src_full.exchange_gather_indices,
        exchange_unique_indices=src_full.exchange_unique_indices,
        axis_name='x',
    )
    dst = Mesh.create(
        node_coords=dst_full.node_coords,
        elements=dst_full.elements,
        node_indices=dst_full.node_indices,
        gridpoints_1d=dst_full.gridpoints_1d,
        exchange_gather_indices=dst_full.exchange_gather_indices,
        exchange_unique_indices=dst_full.exchange_unique_indices,
        axis_name='x',
    )
    self.assertIsNone(src.jax_mesh)
    self.assertEqual(src.device_mesh, jax_mesh)
    self.assertEqual(src.num_partitions, _NUM_DEVICES)
    self.assertIsNotNone(src.sharding)

    u_src = src.jit(
        lambda m: jnp.sin(
            vma.ensure_matching_vma(
                jnp.asarray(2.0 * np.pi, dtype=m.node_coords.dtype),
                m.node_coords,
            )
            * m.node_coords[:, 0]
        )
    )(src)
    with set_test_device_count.disable_auto_pcast():
      u_dst = dst.interpolate(u_src, source_mesh=src)
      # Also works (including `shard`) when traced inside an outer `jax.jit`.
      with jax.set_mesh(jax_mesh):
        mult, rep_two = jax.jit(
            lambda m: (
                m.shard(m.nodal_multiplicity()),
                m.shard(jnp.int32(2), replicated=True),
            )
        )(dst)
    expected = np.sin(2.0 * np.pi * np.asarray(dst.node_coords)[..., 0])
    np.testing.assert_allclose(np.asarray(u_dst), expected, atol=5e-3)
    self.assertTrue(bool(np.all(np.asarray(mult) >= 1)))
    self.assertEqual(int(np.asarray(rep_two)), 2)
    # Partitioned Mesh.exchange rejects non-2D inputs cleanly.
    with self.assertRaisesRegex(ValueError, 'Expected 2D u'):
      dst.exchange(jnp.ones((dst.num_nodes,), dtype=jnp.float32))

if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
