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

"""Tests for METIS mesh partitioning and end-to-end sharded finalization."""

import collections
import math

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax
import numpy as np
from swirl_fem.common import mesh_partitioner
from swirl_fem.common import mesh_reader
from swirl_fem.communication import set_test_device_count
from swirl_fem.core.premesh import Premesh

_NUM_DEVICES = 4


def setUpModule() -> None:
  set_test_device_count.set_host_platform_device_count(_NUM_DEVICES)


def _unit_interval_mesh(num_elements: int) -> Premesh:
  """Creates a first-order premesh on ``[0, 1]`` with ``num_elements`` cells."""
  num_nodes = 1 + num_elements
  node_coords = np.linspace(0.0, 1.0, num_nodes).reshape((num_nodes, 1))
  elements = np.array([[i, i + 1] for i in range(num_elements)])
  return Premesh.create(node_coords=node_coords, elements=elements)


class MeshPartitionerTest(parameterized.TestCase):

  @parameterized.parameters((4, 1), (2, 2), (8, 2), (16, 4), (15, 4), (35, 8))
  def test_partition_1d_mesh(
      self, num_elements: int, num_partitions: int
  ) -> None:
    partitioned = mesh_partitioner.partition(
        _unit_interval_mesh(num_elements), num_partitions=num_partitions
    )
    self.assertEqual(partitioned.num_nodes, num_elements + 1)
    self.assertEqual(partitioned.num_elements, num_elements)
    self.assertIsNotNone(partitioned.partitions)
    assert partitioned.partitions is not None
    self.assertIsInstance(partitioned.partitions, np.ndarray)
    self.assertEqual(partitioned.partitions.dtype, np.int32)
    self.assertLen(partitioned.partitions, num_elements)

    partition_counts = collections.Counter(partitioned.partitions.tolist())
    for partition_id, count in partition_counts.items():
      self.assertBetween(partition_id, 0, num_partitions - 1)
      self.assertBetween(
          count,
          math.floor(num_elements / num_partitions),
          math.ceil(num_elements / num_partitions),
      )

    for p in range(num_partitions):
      elems = {
          i for i, k in enumerate(partitioned.partitions.tolist()) if p == k
      }
      self.assertSetEqual(elems, set(range(min(elems), 1 + max(elems))))

  @parameterized.parameters(2, 4, 8)
  def test_partition_unit_cube(self, num_partitions: int) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/cube.msh'
    partitioned = mesh_partitioner.partition(
        mesh_reader.read(filepath, ndim=3), num_partitions=num_partitions
    )
    self.assertEqual(partitioned.node_coords.shape, (125, 3))
    self.assertEqual(partitioned.elements.shape, (64, 8))
    assert partitioned.partitions is not None

    partition_counts = collections.Counter(partitioned.partitions.tolist())
    for partition_id, count in partition_counts.items():
      self.assertBetween(partition_id, 0, num_partitions - 1)
      self.assertBetween(
          count,
          math.floor(partitioned.num_elements / num_partitions),
          math.ceil(partitioned.num_elements / num_partitions),
      )

  def test_partition_and_finalize_periodic_mesh(self) -> None:
    self.assertGreaterEqual(jax.device_count(), _NUM_DEVICES)
    filepath = epath.Path(__file__).parent.parent / 'testdata/kovasznay.msh'
    partitioned = mesh_partitioner.partition(
        mesh_reader.read(filepath, ndim=2), num_partitions=_NUM_DEVICES
    )
    mesh = partitioned.finalize(axis_name='i')
    self.assertEqual(mesh.num_partitions, _NUM_DEVICES)
    assert mesh.sharding is not None
    mult = mesh.nodal_multiplicity()
    self.assertTrue(mult.sharding.is_equivalent_to(mesh.sharding, mult.ndim))
    # Every active node belongs to at least one element; padded slots equal 0.
    valid = np.asarray(mesh.node_mask())
    self.assertTrue(bool(np.all(np.asarray(mult)[valid] >= 1)))
    self.assertTrue(bool(np.all(np.asarray(mult)[~valid] == 0)))

    # `include_periodic=True` produces a valid partition covering all ranks.
    part_per = mesh_partitioner.partition(
        mesh_reader.read(filepath, ndim=2),
        num_partitions=_NUM_DEVICES,
        include_periodic=True,
    )
    assert part_per.partitions is not None
    self.assertEqual(part_per.partitions.shape, (part_per.num_elements,))

    # Disconnected elements (isolated vertices in dual graph) partition cleanly.
    coords = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    elems = np.array([[0, 1], [2, 3]], dtype=np.int32)
    disconnected = Premesh.create(node_coords=coords, elements=elems)
    disc_part = mesh_partitioner.partition(disconnected, num_partitions=2)
    assert disc_part.partitions is not None
    self.assertEqual(set(disc_part.partitions.tolist()), {0, 1})

  def test_validation_guards_and_exact_element_partition_count(self) -> None:
    premesh = _unit_interval_mesh(4)
    with self.assertRaisesRegex(ValueError, 'at least 1'):
      mesh_partitioner.partition(premesh, num_partitions=0)
    with self.assertRaisesRegex(ValueError, 'cannot exceed'):
      mesh_partitioner.partition(premesh, num_partitions=5)

    one_per_elem = mesh_partitioner.partition(premesh, num_partitions=4)
    self.assertIsNotNone(one_per_elem.partitions)
    assert one_per_elem.partitions is not None
    self.assertEqual(set(one_per_elem.partitions.tolist()), {0, 1, 2, 3})

    # Periodic 1D ring with include_periodic=True still balances cleanly.
    ring = Premesh.create(
        node_coords=premesh.node_coords,
        elements=premesh.elements,
        periodic_links=np.array([[[0], [4]]], dtype=np.int32),
    )
    ring_part = mesh_partitioner.partition(
        ring, num_partitions=2, include_periodic=True
    )
    assert ring_part.partitions is not None
    self.assertEqual(
        collections.Counter(ring_part.partitions.tolist()), {0: 2, 1: 2}
    )


if __name__ == '__main__':
  jax.config.update('jax_enable_x64', True)
  absltest.main()
