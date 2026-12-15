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

"""Unit tests for structured unit-cube premesh generation."""

import collections
import itertools

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from swirl_fem.common.premesh_commons import unit_cube_mesh


class PremeshCommonsTest(parameterized.TestCase):

  @parameterized.parameters(itertools.product(range(1, 6), range(1, 4)))
  def test_num_nodes_and_elements(
      self, num_elements_per_dim: int, ndim: int
  ) -> None:
    premesh = unit_cube_mesh(num_elements_per_dim, ndim=ndim)
    self.assertEqual(premesh.num_elements, num_elements_per_dim**ndim)
    self.assertEqual(premesh.num_nodes, (num_elements_per_dim + 1) ** ndim)
    self.assertEqual(premesh.node_coords.dtype, np.float64)

  def test_dtype_float32(self) -> None:
    premesh = unit_cube_mesh(4, ndim=2, dtype=np.float32)
    self.assertEqual(premesh.node_coords.dtype, np.float32)

  @parameterized.parameters(range(1, 6))
  def test_periodic(self, num_elements_per_dim: int) -> None:
    premesh = unit_cube_mesh(num_elements_per_dim, ndim=2, periodic_dims=(0, 1))
    self.assertIsNotNone(premesh.periodic_links)
    assert premesh.periodic_links is not None
    self.assertEqual(
        premesh.periodic_links.shape, (2 * num_elements_per_dim, 2, 2)
    )

  def test_partitions(self) -> None:
    num_elements_per_dim = 12
    ndim = 2
    premesh = unit_cube_mesh(
        num_elements_per_dim,
        ndim=ndim,
        partitions=np.array([[0, 1], [2, 3]]),
    )
    self.assertIsNotNone(premesh.partitions)
    assert premesh.partitions is not None
    counter = collections.Counter(premesh.partitions.tolist())
    self.assertLen(counter, 4)
    for count in counter.values():
      self.assertEqual(count, (num_elements_per_dim // 2) ** ndim)

  def test_custom_bounds_partial_3d_periodicity_and_guards(self) -> None:
    premesh = unit_cube_mesh(
        2, ndim=3, a=-2.0, b=3.0, periodic_dims=(0, 2), dtype=np.float32
    )
    self.assertEqual(premesh.node_coords.dtype, np.float32)
    np.testing.assert_allclose(np.min(premesh.node_coords, axis=0), [-2.0] * 3)
    np.testing.assert_allclose(np.max(premesh.node_coords, axis=0), [3.0] * 3)
    # 2 periodic axes x (2*2) quad faces each = 8 periodic face pairs.
    self.assertIsNotNone(premesh.periodic_links)
    assert premesh.periodic_links is not None
    self.assertEqual(premesh.periodic_links.shape, (8, 2, 4))
    # 1 non-periodic axis x 2 sides x (2*2) quad faces = 8 boundary faces.
    self.assertEqual(premesh.physical_groups['boundary'].shape, (8, 4))

    with self.assertRaisesRegex(ValueError, 'num_elements_per_dim'):
      unit_cube_mesh(0, ndim=2)
    with self.assertRaisesRegex(ValueError, 'a < b'):
      unit_cube_mesh(2, ndim=2, a=1.0, b=1.0)
    with self.assertRaisesRegex(ValueError, 'a < b'):
      unit_cube_mesh(2, ndim=2, a=float('nan'), b=1.0)
    with self.assertRaisesRegex(ValueError, 'a < b'):
      unit_cube_mesh(2, ndim=2, a=0.0, b=float('inf'))
    with self.assertRaisesRegex(ValueError, 'floating-point'):
      unit_cube_mesh(2, ndim=2, dtype=np.int32)
    with self.assertRaisesRegex(ValueError, 'floating-point'):
      unit_cube_mesh(2, ndim=2, dtype=bool)
    with self.assertRaisesRegex(ValueError, 'periodic_dims'):
      unit_cube_mesh(2, ndim=2, periodic_dims=(2,))
    with self.assertRaisesRegex(ValueError, 'integer dtype'):
      unit_cube_mesh(2, ndim=2, partitions=[[0.5, 1.5], [2.5, 3.5]])
    with self.assertRaisesRegex(ValueError, 'integer dtype'):
      unit_cube_mesh(2, ndim=2, partitions=[[True, False], [False, True]])
    with self.assertRaisesRegex(ValueError, 'fit in int32'):
      unit_cube_mesh(
          2, ndim=2, partitions=np.array([[0, 2**32], [1, 2]], dtype=np.int64)
      )
    with self.assertRaisesRegex(ValueError, 'not divisible'):
      unit_cube_mesh(3, ndim=2, partitions=np.array([[0, 1], [2, 3]]))


if __name__ == '__main__':
  absltest.main()
