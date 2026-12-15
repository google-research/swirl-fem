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

"""Unit tests for hypercube facet slicing and orientation permutations."""

import collections
import itertools

from absl.testing import absltest
import numpy as np
from swirl_fem.common import facet_util
from swirl_fem.common.facet_util import FacetDimType


class FacetUtilTest(absltest.TestCase):

  def test_slice_from_facet_type_1d(self) -> None:
    element = np.arange(3, dtype=np.int32)
    np.testing.assert_array_equal(
        element[
            facet_util.slice_from_facet_type(
                (FacetDimType.FIRST,), interior_nodes_only=False
            )
        ],
        [0],
    )
    np.testing.assert_array_equal(
        element[
            facet_util.slice_from_facet_type(
                (FacetDimType.INNER,), interior_nodes_only=False
            )
        ],
        [0, 1, 2],
    )
    np.testing.assert_array_equal(
        element[
            facet_util.slice_from_facet_type(
                (FacetDimType.INNER,), interior_nodes_only=True
            )
        ],
        [1],
    )
    np.testing.assert_array_equal(
        element[
            facet_util.slice_from_facet_type(
                (FacetDimType.LAST,), interior_nodes_only=False
            )
        ],
        [2],
    )

  def test_slice_from_facet_type_2d(self) -> None:
    element = np.arange(9, dtype=np.int32).reshape((3, 3))
    facet_slice = facet_util.slice_from_facet_type(
        (FacetDimType.INNER, FacetDimType.FIRST), interior_nodes_only=False
    )
    np.testing.assert_array_equal(element[facet_slice], [0, 3, 6])

  def test_slice_from_facet_type_interior(self) -> None:
    element = np.arange(9, dtype=np.int32).reshape((3, 3))
    facet_slice = facet_util.slice_from_facet_type(
        (FacetDimType.INNER, FacetDimType.FIRST), interior_nodes_only=True
    )
    np.testing.assert_array_equal(element[facet_slice], [3])

  def test_slice_from_facet_type_disjoint_union(self) -> None:
    element = np.arange(9, dtype=np.int32).reshape((3, 3))
    node_count: collections.Counter[int] = collections.Counter()
    for facet_type in itertools.product(
        (FacetDimType.FIRST, FacetDimType.INNER, FacetDimType.LAST), repeat=2
    ):
      facet_slice = facet_util.slice_from_facet_type(
          facet_type, interior_nodes_only=True
      )
      for node in element[facet_slice].reshape((-1,)).tolist():
        node_count[node] += 1

    self.assertLen(node_count, 9)
    for i in range(9):
      self.assertEqual(node_count[i], 1)

  def test_slice_from_facet_type_3d(self) -> None:
    element = np.arange(8, dtype=np.int32).reshape((2, 2, 2))
    facet_slice = facet_util.slice_from_facet_type(
        (FacetDimType.FIRST, FacetDimType.INNER, FacetDimType.LAST),
        interior_nodes_only=False,
    )
    np.testing.assert_array_equal(element[facet_slice], [1, 3])

  def test_get_facet_types_len(self) -> None:
    for ndim in (1, 2, 3):
      self.assertLen(facet_util.get_facet_types(ndim), 3**ndim)

  def test_get_facet_types_1d(self) -> None:
    facet_types = set(facet_util.get_facet_types(ndim=1))
    self.assertLen(facet_types, 3)
    self.assertContainsSubset(
        [(FacetDimType.FIRST,), (FacetDimType.INNER,), (FacetDimType.LAST,)],
        facet_types,
    )

  def test_get_facet_types_facet_ndim(self) -> None:
    facet_types = set(facet_util.get_facet_types(ndim=2, facet_ndim=1))
    self.assertLen(facet_types, 4)
    self.assertContainsSubset(
        [
            (FacetDimType.FIRST, FacetDimType.INNER),
            (FacetDimType.INNER, FacetDimType.FIRST),
            (FacetDimType.LAST, FacetDimType.INNER),
            (FacetDimType.INNER, FacetDimType.LAST),
        ],
        facet_types,
    )

  def test_orderings_map_2d_num_points_2(self) -> None:
    orderings = facet_util.get_orderings_mapping(ndim=2, num_points_1d=2)
    self.assertLen(orderings, 8)
    for key, perm in orderings.items():
      self.assertEqual(tuple(perm.tolist()), key)

  def test_orderings_map_1d_num_points_3(self) -> None:
    orderings = facet_util.get_orderings_mapping(ndim=1, num_points_1d=3)
    self.assertLen(orderings, 2)
    self.assertEqual(tuple(orderings[(0, 1)].tolist()), (0, 1, 2))
    self.assertEqual(tuple(orderings[(1, 0)].tolist()), (2, 1, 0))

  def test_orderings_map_2d_num_points_3(self) -> None:
    orderings = facet_util.get_orderings_mapping(ndim=2, num_points_1d=3)
    self.assertLen(orderings, 8)
    self.assertEqual(tuple(orderings[(0, 1, 2, 3)].tolist()), tuple(range(9)))
    self.assertEqual(
        tuple(orderings[(1, 3, 0, 2)].tolist()), (2, 5, 8, 1, 4, 7, 0, 3, 6)
    )
    self.assertEqual(
        tuple(orderings[(2, 0, 3, 1)].tolist()), (6, 3, 0, 7, 4, 1, 8, 5, 2)
    )

  def test_orderings_map_3d_group_structure_and_validation(self) -> None:
    orderings = facet_util.get_orderings_mapping(ndim=3, num_points_1d=3)
    self.assertLen(orderings, 48)
    expected_set = set(range(27))
    corners = np.array([0, 2, 6, 8, 18, 20, 24, 26], dtype=np.int32)
    corner_to_v = {int(c): i for i, c in enumerate(corners.tolist())}
    for key, perm in orderings.items():
      self.assertEqual(perm.dtype, np.int32)
      self.assertEqual(set(perm.tolist()), expected_set)
      mapped_corners = tuple(corner_to_v[int(perm[c])] for c in corners)
      self.assertEqual(mapped_corners, key)

    # num_points_1d=0 (interior of order-1 facet) returns empty int32 arrays.
    empty_ord = facet_util.get_orderings_mapping(ndim=2, num_points_1d=0)
    self.assertLen(empty_ord, 8)
    for perm in empty_ord.values():
      self.assertEqual(perm.shape, (0,))
      self.assertEqual(perm.dtype, np.int32)

    with self.assertRaisesRegex(ValueError, 'non-negative'):
      facet_util.get_facet_types(ndim=-1)
    with self.assertRaisesRegex(ValueError, 'facet_ndim'):
      facet_util.get_facet_types(ndim=2, facet_ndim=3)
    with self.assertRaisesRegex(ValueError, 'at least 1'):
      facet_util.get_orderings_mapping(ndim=0, num_points_1d=2)
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      facet_util.get_orderings_mapping(ndim=1, num_points_1d=-1)


if __name__ == '__main__':
  absltest.main()
