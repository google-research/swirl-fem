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

"""Tests for Premesh and sharded Mesh finalization."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import sharding
import jax.numpy as jnp
import numpy as np
from swirl_fem.common.premesh_commons import unit_cube_mesh
from swirl_fem.communication import set_test_device_count
from swirl_fem.communication import vma
from swirl_fem.communication.jit_distributed import make_mesh
from swirl_fem.core import gather_scatter
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.mesh import Mesh
from swirl_fem.core.mesh_refiner import refine_premesh
from swirl_fem.core.premesh import Premesh

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


class PremeshTest(absltest.TestCase):

  def test_1d(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])

    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    self.assertEqual(premesh.ndim, 1)
    self.assertEqual(premesh.num_nodes, num_nodes)
    self.assertEqual(premesh.num_elements, num_elements)
    self.assertEqual(premesh.num_nodes_per_element, 2)
    self.assertFalse(premesh.is_partitioned())
    self.assertEqual(
        premesh.gridpoints_1d,
        Nodes1D.create(num_points=2, node_type=NodeType.NEWTON_COTES),
    )

    mesh = premesh.finalize()
    self.assertIsInstance(mesh, Mesh)
    self.assertFalse(mesh.is_partitioned())
    self.assertIsNone(mesh.sharding)
    self.assertEqual(mesh.num_partitions, 1)
    self.assertEqual(mesh.ndim, 1)
    self.assertEqual(mesh.num_nodes, num_nodes)
    self.assertEqual(mesh.num_elements, num_elements)
    self.assertEqual(mesh.num_nodes_per_element, 2)
    self.assertEqual(
        mesh.gridpoints_1d,
        Nodes1D.create(num_points=2, node_type=NodeType.NEWTON_COTES),
    )
    np.testing.assert_allclose(
        np.arange(num_nodes), mesh.exchange(jnp.arange(num_nodes))
    )

  def test_1d_periodic_and_jit_pytree_hashing(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    premesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        periodic_links=np.array([[[0], [num_nodes - 1]]], dtype=np.int32),
    )

    mesh = premesh.finalize()
    self.assertIsInstance(mesh.exchange_unique_indices, tuple)
    exchanged = jax.jit(lambda m, u: m.exchange(u))(
        mesh, 1 + jnp.arange(num_nodes, dtype=jnp.int32)
    )
    self.assertEqual(exchanged.dtype, jnp.int32)
    np.testing.assert_array_equal(
        exchanged, np.array([10, 2, 3, 4, 5, 6, 7, 8, 10], dtype=np.int32)
    )

  def test_2d(self) -> None:
    num_elements = 2
    num_nodes = 6
    node_coords = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [2, 1]], dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    mesh = premesh.finalize()
    self.assertEqual(mesh.node_coords.dtype, jnp.float32)
    self.assertEqual(mesh.ndim, 2)
    self.assertEqual(mesh.num_nodes, num_nodes)
    self.assertEqual(mesh.num_elements, num_elements)
    self.assertEqual(mesh.num_nodes_per_element, 4)
    np.testing.assert_array_equal(
        np.arange(num_nodes), mesh.exchange(jnp.arange(num_nodes))
    )

  def test_2d_periodic(self) -> None:
    num_nodes = 6
    node_coords = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [2, 1]], dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    premesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        periodic_links=np.array([[[0, 1], [4, 5]]], dtype=np.int32),
    )
    mesh = premesh.finalize()
    np.testing.assert_array_equal(
        np.array([6, 8, 3, 4, 6, 8], dtype=np.int32),
        mesh.exchange(1 + jnp.arange(num_nodes, dtype=jnp.int32)),
    )

  def test_2d_doubly_periodic(self) -> None:
    num_nodes = 6
    node_coords = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [2, 1]], dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    periodic_links = np.array(
        [[[0, 1], [4, 5]], [[0, 2], [1, 3]], [[2, 4], [3, 5]]], dtype=np.int32
    )
    mesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        periodic_links=periodic_links,
    ).finalize()
    np.testing.assert_allclose(
        np.array([4.0, 4.0, 2.0, 2.0, 4.0, 4.0]),
        mesh.exchange(jnp.ones(num_nodes)),
    )

  def test_physical_masks(self) -> None:
    node_coords = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [2, 1]], dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    physical_groups = {
        'left': np.array([[0, 1]]),
        'top': np.array([[1, 3], [3, 5]]),
    }
    mesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        physical_groups=physical_groups,
    ).finalize()
    self.assertIn('left', mesh.physical_masks)
    np.testing.assert_array_equal(
        mesh.physical_masks['left'], np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    )
    self.assertIn('top', mesh.physical_masks)
    np.testing.assert_array_equal(
        mesh.physical_masks['top'], np.array([0, 1, 0, 1, 0, 1], dtype=bool)
    )


class PremeshPartitionedTest(parameterized.TestCase):

  def _assert_mesh_leaves_sharded(self, mesh: Mesh) -> None:
    self.assertTrue(mesh.is_partitioned())
    self.assertIsNotNone(mesh.jax_mesh)
    expected = mesh.sharding
    self.assertIsNotNone(expected)
    assert expected is not None
    for leaf in jax.tree.leaves(mesh):
      self.assertIsInstance(leaf, jax.Array)
      self.assertTrue(leaf.sharding.is_equivalent_to(expected, leaf.ndim))

  @parameterized.named_parameters(
      ('default_mesh', None),
      ('explicit_auto_mesh', sharding.AxisType.Auto),
      ('explicit_mode_mesh', sharding.AxisType.Explicit),
  )
  def test_1d_basic_and_leaf_shardings(
      self, axis_type: sharding.AxisType | None
  ) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)

    premesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        partitions=partitions,
        physical_groups={'endpoints': np.array([[0], [num_nodes - 1]])},
    )
    jax_mesh = (
        None
        if axis_type is None
        else make_mesh((_NUM_DEVICES,), ('i',), axis_types=(axis_type,))
    )
    mesh = premesh.finalize(axis_name='i', jax_mesh=jax_mesh)
    self._assert_mesh_leaves_sharded(mesh)
    self.assertEqual(mesh.ndim, 1)
    self.assertEqual(mesh.num_partitions, _NUM_DEVICES)
    self.assertEqual(mesh.num_nodes, 3)
    self.assertEqual(mesh.num_elements, 2)
    self.assertEqual(mesh.num_nodes_per_element, 2)

  def test_2d_jax_mesh_replicates_orthogonal_batch_axis(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    jax_mesh = make_mesh((2, 2), ('batch', 'domain'))
    premesh = unit_cube_mesh(
        4, ndim=1, partitions=np.array([0, 1], dtype=np.int32)
    )
    mesh = premesh.finalize(axis_name='domain', jax_mesh=jax_mesh)
    self._assert_mesh_leaves_sharded(mesh)
    self.assertEqual(mesh.num_partitions, 2)
    u = mesh.shard(np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]))
    out = mesh.exchange(u)
    expected_sharding = sharding.NamedSharding(
        jax_mesh, sharding.PartitionSpec('domain')
    )
    self.assertTrue(out.sharding.is_equivalent_to(expected_sharding, out.ndim))
    np.testing.assert_allclose(
        np.asarray(out), [[1.0, 2.0, 6.0], [6.0, 4.0, 5.0]]
    )

  def test_1d_exchange(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)

    mesh = Premesh.create(
        node_coords=node_coords, elements=elements, partitions=partitions
    ).finalize(axis_name='i')
    self._assert_mesh_leaves_sharded(mesh)

    u_np = np.arange(num_nodes, dtype=np.float32)[np.asarray(mesh.node_indices)]
    u = mesh.shard(u_np)
    u_exchanged = mesh.jit(lambda m, x: m.exchange(x))(mesh, u)
    assert mesh.sharding is not None
    self.assertTrue(
        u_exchanged.sharding.is_equivalent_to(mesh.sharding, u_exchanged.ndim)
    )
    expected = np.array(
        [[0, 1, 4], [4, 3, 8], [8, 5, 12], [12, 7, 8]], dtype=np.float32
    )
    np.testing.assert_allclose(np.asarray(u_exchanged), expected)

  def test_1d_exchange_and_gather_with_padding(self) -> None:
    num_elements = 6
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 3], dtype=np.int32)

    mesh = Premesh.create(
        node_coords=node_coords, elements=elements, partitions=partitions
    ).finalize(axis_name='i')
    self._assert_mesh_leaves_sharded(mesh)

    # Padded node slots have zeroed coordinates and False node_mask.
    np.testing.assert_array_equal(
        np.asarray(mesh.node_mask()),
        [
            [True, True, True],
            [True, True, True],
            [True, True, False],
            [True, True, False],
        ],
    )
    self.assertEqual(float(np.asarray(mesh.node_coords)[2, 2, 0]), 0.0)

    u_global = np.arange(num_nodes, dtype=np.float32)
    u_p = mesh.shard(
        np.asarray(
            gather_scatter.gather(
                u_global, np.asarray(mesh.node_indices), fill_value=0.0
            )
        )
    )
    u_exchanged = mesh.exchange(u_p)
    np.testing.assert_allclose(
        np.asarray(u_p),
        np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0], [5, 6, 0]], np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(u_exchanged),
        np.array([[0, 1, 4], [4, 3, 8], [8, 10, 0], [10, 6, 0]], np.float32),
    )

    u_local = mesh.jit(lambda m, x: m.gather(x))(mesh, u_p)
    expected_local = np.array(
        [
            [[0, 1], [1, 2]],
            [[2, 3], [3, 4]],
            [[4, 5], [0, 0]],
            [[5, 6], [0, 0]],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(u_local), expected_local)

  def test_1d_exchange_nothing_to_exchange(self) -> None:
    num_elements = 4
    num_nodes = 8
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[2 * i, 2 * i + 1] for i in range(num_elements)])
    partitions = np.array([0, 1, 2, 3], dtype=np.int32)

    mesh = Premesh.create(
        node_coords=node_coords, elements=elements, partitions=partitions
    ).finalize(axis_name='i')
    self._assert_mesh_leaves_sharded(mesh)

    u_p = mesh.shard(np.arange(num_nodes, dtype=np.float32).reshape((4, 2)))
    u_exchanged = mesh.exchange(u_p)
    np.testing.assert_allclose(np.asarray(u_exchanged), np.asarray(u_p))

  def test_1d_periodic(self) -> None:
    num_elements = 8
    num_nodes = num_elements + 1
    node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
    elements = np.array([[i, i + 1] for i in range(num_elements)])
    partitions = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)

    jax_mesh = make_mesh((_NUM_DEVICES,), ('i',))
    # Infer axis_name from 1D jax_mesh when omitted.
    mesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        partitions=partitions,
        periodic_links=np.array([[[0], [num_nodes - 1]]], dtype=np.int32),
    ).finalize(jax_mesh=jax_mesh)
    self._assert_mesh_leaves_sharded(mesh)

    u = mesh.shard(
        (1 + np.arange(num_nodes, dtype=np.float32))[
            np.asarray(mesh.node_indices)
        ]
    )
    u_exchanged = mesh.exchange(u)
    expected = np.array(
        [[2, 2, 6], [6, 4, 10], [10, 6, 14], [14, 8, 2]], dtype=np.float32
    )
    np.testing.assert_allclose(np.asarray(u_exchanged), expected)

  def test_2d_slab_partitioned_doubly_periodic_interpolate(self) -> None:
    # 4x1 slab decomposition has intra-partition y-periodicity AND
    # inter-partition x-periodicity.
    base = unit_cube_mesh(
        4,
        ndim=2,
        periodic_dims=(0, 1),
        partitions=np.array([[0], [1], [2], [3]], dtype=np.int32),
    )
    gll_mesh = refine_premesh(
        base, Nodes1D.create(4, NodeType.GAUSS_LOBATTO_LEGENDRE)
    ).finalize(axis_name='i')
    nc_mesh = refine_premesh(
        base, Nodes1D.create(3, NodeType.NEWTON_COTES)
    ).finalize(axis_name='i', jax_mesh=gll_mesh.jax_mesh)
    self._assert_mesh_leaves_sharded(gll_mesh)
    self._assert_mesh_leaves_sharded(nc_mesh)
    self.assertIsNotNone(gll_mesh.exchange_unique_indices)

    # Periodic quadratic in x, y inside each slab; test continuous sin(2*pi*x).
    def fn(coords: jax.Array) -> jax.Array:
      two_pi = vma.ensure_matching_vma(
          jnp.asarray(2.0 * np.pi, dtype=coords.dtype), coords
      )
      return jnp.sin(two_pi * coords[..., 0]) + jnp.cos(two_pi * coords[..., 1])

    u_gll = gll_mesh.jit(lambda m: fn(m.node_coords))(gll_mesh)
    u_nc = nc_mesh.interpolate(u_gll, source_mesh=gll_mesh)
    assert nc_mesh.sharding is not None
    self.assertTrue(u_nc.sharding.is_equivalent_to(nc_mesh.sharding, u_nc.ndim))
    expected_nc = fn(jnp.asarray(np.asarray(nc_mesh.node_coords)))
    np.testing.assert_allclose(np.asarray(u_nc), expected_nc, atol=5e-3)

    # Periodic image nodes carry bit-identical interpolated values.
    node_ids = np.asarray(nc_mesh.node_indices)
    vals = np.asarray(u_nc)
    seen: dict[int, float] = {}
    for dof, val in zip(
        node_ids.ravel().tolist(), vals.ravel().tolist(), strict=True
    ):
      if dof in seen:
        self.assertAlmostEqual(val, seen[dof], places=13)
      else:
        seen[dof] = val

  def test_finalize_validation_errors(self) -> None:
    unpart = unit_cube_mesh(2, ndim=1)
    with self.assertRaisesRegex(ValueError, 'unpartitioned'):
      unpart.finalize(axis_name='i')

    part = unit_cube_mesh(4, ndim=1, partitions=np.array([0, 1, 2, 3]))
    with self.assertRaisesRegex(ValueError, 'axis_name'):
      part.finalize()
    wrong_mesh = make_mesh((2,), ('i',))
    with self.assertRaisesRegex(ValueError, 'partitions'):
      part.finalize(axis_name='i', jax_mesh=wrong_mesh)

    # Trailing empty partitions when jax_mesh exceeds max(partitions) + 1.
    two_part = unit_cube_mesh(2, ndim=1, partitions=np.array([0, 1]))
    four_mesh = make_mesh((_NUM_DEVICES,), ('i',))
    padded_mesh = two_part.finalize(axis_name='i', jax_mesh=four_mesh)
    self._assert_mesh_leaves_sharded(padded_mesh)
    self.assertEqual(padded_mesh.elements.shape[0], _NUM_DEVICES)
    np.testing.assert_array_equal(
        np.asarray(padded_mesh.element_mask())[2:], False
    )

    # Explicit num_partitions preserves trailing empty partitions when
    # jax_mesh=None and validates against explicit jax_mesh.
    padded_via_arg = two_part.finalize(
        axis_name='i', num_partitions=_NUM_DEVICES
    )
    self._assert_mesh_leaves_sharded(padded_via_arg)
    self.assertEqual(padded_via_arg.num_partitions, _NUM_DEVICES)
    np.testing.assert_array_equal(
        np.asarray(padded_via_arg.element_mask())[2:], False
    )
    with self.assertRaisesRegex(ValueError, 'num_partitions'):
      two_part.finalize(axis_name='i', num_partitions=1)
    with self.assertRaisesRegex(ValueError, 'num_partitions'):
      two_part.finalize(axis_name='i', jax_mesh=four_mesh, num_partitions=3)

    # Out-of-bounds and int64-wrapping indices fail loudly before int32 cast.
    with self.assertRaisesRegex(ValueError, 'node indices'):
      Premesh.create(
          node_coords=np.array([[0.0], [1.0]]),
          elements=np.array([[0, 5]], dtype=np.int32),
      )
    with self.assertRaisesRegex(ValueError, 'node indices'):
      Premesh.create(
          node_coords=np.array([[0.0], [1.0]]),
          elements=np.array([[0, 2**32 + 1]], dtype=np.int64),
      )
    with self.assertRaisesRegex(ValueError, 'node indices'):
      Premesh.create(
          node_coords=np.array([[0.0], [1.0]]),
          elements=np.array([[0, 1]], dtype=np.int32),
          physical_groups={'bdry': np.array([[2**32]], dtype=np.uint64)},
      )
    with self.assertRaisesRegex(ValueError, 'node indices'):
      Premesh.create(
          node_coords=np.array([[0.0], [1.0]]),
          elements=np.array([[0, 1]], dtype=np.int32),
          periodic_links=np.array([[[0], [2**32 + 1]]], dtype=np.int64),
      )
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      Premesh.create(
          node_coords=np.array([[0.0], [1.0]]),
          elements=np.array([[0, 1]], dtype=np.int32),
          partitions=np.array([2**32], dtype=np.int64),
      )
    # Premesh.replace and direct Premesh(...) enforce all invariants via
    # __post_init__.
    with self.assertRaisesRegex(ValueError, 'integer dtype'):
      two_part.replace(partitions=np.array([0.5, 1.5]))
    with self.assertRaisesRegex(ValueError, 'partitions shape'):
      two_part.replace(partitions=np.array([0], dtype=np.int32))
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      two_part.replace(partitions=np.array([0, 2**32], dtype=np.int64))
    with self.assertRaisesRegex(ValueError, 'must lie in'):
      Premesh(
          order=two_part.order,
          gridpoints_1d=two_part.gridpoints_1d,
          node_coords=two_part.node_coords,
          elements=np.array([[0, 99], [1, 2]], dtype=np.int32),
          physical_groups={},
      )

  def test_periodic_physical_mask_propagation_and_device_guards(self) -> None:
    coords = np.linspace(0.0, 1.0, 4).reshape((4, 1))
    elems = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    # Tag only node 0, but link node 0 <-> node 3 periodically.
    premesh = Premesh.create(
        node_coords=coords,
        elements=elems,
        physical_groups={'origin': np.array([[0]], dtype=np.int32)},
        periodic_links=np.array([[[0], [3]]], dtype=np.int32),
    )
    mesh = premesh.finalize(devices=[jax.devices()[0]])
    np.testing.assert_array_equal(
        mesh.physical_masks['origin'],
        np.array([True, False, False, True]),
    )

    with self.assertRaisesRegex(ValueError, 'non-empty'):
      premesh.finalize(devices=[])
    with self.assertRaisesRegex(ValueError, 'node indices'):
      Premesh.create(
          node_coords=coords,
          elements=elems,
          periodic_links=np.array([[[0], [9]]], dtype=np.int32),
      )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
