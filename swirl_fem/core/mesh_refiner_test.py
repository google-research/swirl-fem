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

"""Tests for p-refinement of first-order premeshes."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from swirl_fem.common import facet_util
from swirl_fem.common.facet_util import FacetDimType
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.interpolation import NodeType
from swirl_fem.core.mesh_refiner import refine_premesh
from swirl_fem.core.premesh import Premesh


class RefineMeshTest(parameterized.TestCase):

  @parameterized.parameters(1, 2, 3)
  def test_single_element_preserves_dtype(self, ndim: int) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1], repeat=ndim)), dtype=np.float32
    )
    elements = np.array([list(range(len(node_coords)))], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)

    gridpoints = Nodes1D.create(3, NodeType.NEWTON_COTES)
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.node_coords.dtype, np.float32)
    self.assertEqual(refined.gridpoints_1d, gridpoints)
    self.assertEqual(refined.num_nodes, 3**ndim)
    self.assertEqual(refined.num_elements, 1)
    self.assertEqual(refined.num_nodes_per_element, 3**ndim)

  @parameterized.parameters((2, 2), (2, 3), (3, 3), (2, 5), (4, 5))
  def test_1d_gll(self, num_elements: int, order: int) -> None:
    num_nodes = num_elements + 1
    node_coords = np.arange(num_nodes, dtype=np.float32).reshape([num_nodes, 1])
    elements = np.array(
        [[i, i + 1] for i in range(num_elements)], dtype=np.int32
    )
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(
        num_points=order + 1, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.node_coords.dtype, np.float32)
    self.assertEqual(refined.gridpoints_1d, gridpoints)
    self.assertEqual(refined.num_nodes, num_elements * order + 1)
    self.assertEqual(refined.num_elements, num_elements)

  def test_two_elements_newton_cotes(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    refined = refine_premesh(
        premesh=premesh,
        gridpoints_1d=Nodes1D.create(
            num_points=3, node_type=NodeType.NEWTON_COTES
        ),
    )
    self.assertEqual(refined.num_nodes, 15)
    self.assertEqual(refined.num_elements, 2)
    self.assertEqual(refined.num_nodes_per_element, 9)

  def test_two_elements_newton_cotes_common_facet(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    refined = refine_premesh(
        premesh=premesh,
        gridpoints_1d=Nodes1D.create(
            num_points=3, node_type=NodeType.NEWTON_COTES
        ),
    )

    right_slice = facet_util.slice_from_facet_type(
        (FacetDimType.LAST, FacetDimType.INNER), interior_nodes_only=False
    )
    right_facet = refined.elements[0].reshape((3, 3))[right_slice].ravel()

    left_slice = facet_util.slice_from_facet_type(
        (FacetDimType.INNER, FacetDimType.FIRST), interior_nodes_only=False
    )
    left_facet = refined.elements[1].reshape((3, 3))[left_slice].ravel()

    self.assertLen(right_facet, 3)
    self.assertEqual(set(right_facet.tolist()), set(left_facet.tolist()))
    expected_coords = np.array(
        list(itertools.product([1.0], [0.0, 0.5, 1.0])), dtype=np.float32
    )
    np.testing.assert_array_almost_equal(
        refined.node_coords[right_facet], expected_coords
    )

  def test_two_elements_gll(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(
        num_points=5, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh=premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.gridpoints_1d, gridpoints)
    self.assertEqual(refined.num_nodes, 45)
    self.assertEqual(refined.num_elements, 2)
    self.assertEqual(refined.num_nodes_per_element, 25)

  def test_two_elements_3d_order_2(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1], [0, 1])), dtype=np.float32
    )
    elements = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7], [4, 8, 5, 9, 6, 10, 7, 11]], dtype=np.int32
    )
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    refined = refine_premesh(premesh=premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.gridpoints_1d, gridpoints)
    self.assertEqual(refined.num_nodes, 45)
    self.assertEqual(refined.num_elements, 2)
    self.assertEqual(refined.num_nodes_per_element, 27)

  def test_two_elements_3d_order_2_common_facet(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1], [0, 1])), dtype=np.float32
    )
    elements = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7], [5, 7, 4, 6, 9, 11, 8, 10]], dtype=np.int32
    )
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.NEWTON_COTES)
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)

    right_slice = facet_util.slice_from_facet_type(
        (FacetDimType.LAST, FacetDimType.INNER, FacetDimType.INNER),
        interior_nodes_only=False,
    )
    right_facet = refined.elements[0].reshape((3, 3, 3))[right_slice].ravel()

    left_slice = facet_util.slice_from_facet_type(
        (FacetDimType.FIRST, FacetDimType.INNER, FacetDimType.INNER),
        interior_nodes_only=False,
    )
    left_facet = refined.elements[1].reshape((3, 3, 3))[left_slice].ravel()

    self.assertLen(right_facet, 9)
    self.assertEqual(set(right_facet.tolist()), set(left_facet.tolist()))
    expected_coords = np.array(
        list(itertools.product([1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0])),
        dtype=np.float32,
    )
    np.testing.assert_array_almost_equal(
        refined.node_coords[right_facet], expected_coords
    )

  def test_two_elements_3d_order_4(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1], [0, 1])), dtype=np.float32
    )
    elements = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7], [4, 8, 5, 9, 6, 10, 7, 11]], dtype=np.int32
    )
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(
        num_points=5, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.gridpoints_1d, gridpoints)
    self.assertEqual(refined.num_nodes, 25 * 9)
    self.assertEqual(refined.num_elements, 2)
    self.assertEqual(refined.num_nodes_per_element, 125)

  def test_two_elements_3d_order_3_rotated_face_continuity(self) -> None:
    # Element 0 has shared x=1 face vertices [4, 5, 6, 7]; element 1 rotates
    # that same face by 90 degrees (non-involutive permutation) to [5, 7, 4, 6].
    node_coords = np.array(
        list(itertools.product([0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 1.0])),
        dtype=np.float64,
    )
    elements = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7], [5, 7, 4, 6, 9, 11, 8, 10]],
        dtype=np.int32,
    )
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(
        num_points=4, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)

    # Every node in every refined element must sit at its exact interpolated
    # physical coordinate (catches g^-1 vs g face-rotation bugs at order >= 3).
    interp = BarycentricInterpolator(
        ndim=3, gridpoints_1d=premesh.gridpoints_1d, evalpoints_1d=gridpoints
    )
    interp_mat = interp.interpolation_matrix()
    expected_elem_coords = np.einsum(
        'mn,end->emd', interp_mat, node_coords[elements]
    )
    actual_elem_coords = refined.node_coords[refined.elements]
    np.testing.assert_allclose(
        actual_elem_coords, expected_elem_coords, atol=1e-13
    )

  def test_refine_physical_groups(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    physical_groups = {'boundary': np.array([[0, 1], [4, 5]])}
    premesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        physical_groups=physical_groups,
    )
    gridpoints = Nodes1D.create(
        num_points=3, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertEqual(
        refined.physical_groups.keys(), premesh.physical_groups.keys()
    )
    self.assertEqual(
        refined.physical_groups['boundary'].shape, (2, gridpoints.num_points)
    )

  def test_refine_periodic_links(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    periodic_links = np.array([[[0, 1], [4, 5]]])
    premesh = Premesh.create(
        node_coords=node_coords,
        elements=elements,
        periodic_links=periodic_links,
    )
    gridpoints = Nodes1D.create(
        num_points=3, node_type=NodeType.GAUSS_LOBATTO_LEGENDRE
    )
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertIsNotNone(refined.periodic_links)
    assert refined.periodic_links is not None
    self.assertEqual(
        refined.periodic_links.shape, (1, 2, gridpoints.num_points)
    )

  def test_refine_discontinuous(self) -> None:
    node_coords = np.array(
        list(itertools.product([0, 1, 2], [0, 1])), dtype=np.float32
    )
    elements = np.array([[0, 1, 2, 3], [3, 5, 2, 4]], dtype=np.int32)
    premesh = Premesh.create(node_coords=node_coords, elements=elements)
    gridpoints = Nodes1D.create(num_points=3, node_type=NodeType.GAUSS_LEGENDRE)
    refined = refine_premesh(premesh, gridpoints_1d=gridpoints)
    self.assertEqual(refined.node_coords.dtype, np.float32)
    self.assertEqual(
        refined.num_nodes, len(elements) * gridpoints.num_points**2
    )

  def test_refine_single_point_gl_preserves_partitions_and_guards(self) -> None:
    coords = np.array(
        list(itertools.product([0.0, 1.0, 2.0], [0.0, 1.0])), dtype=np.float32
    )
    elems = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int32)
    parts = np.array([0, 1], dtype=np.int32)
    premesh = Premesh.create(
        node_coords=coords, elements=elems, partitions=parts
    )

    p0_nodes = Nodes1D.create(num_points=1, node_type=NodeType.GAUSS_LEGENDRE)
    refined = refine_premesh(premesh, gridpoints_1d=p0_nodes)
    self.assertEqual(refined.num_nodes, 2)
    self.assertEqual(refined.num_nodes_per_element, 1)
    self.assertEqual(refined.node_coords.dtype, np.float32)
    np.testing.assert_allclose(refined.node_coords, [[0.5, 0.5], [1.5, 0.5]])
    self.assertIsNotNone(refined.partitions)
    assert refined.partitions is not None
    np.testing.assert_array_equal(refined.partitions, parts)

    with self.assertRaisesRegex(ValueError, 'order 1'):
      refine_premesh(refined, gridpoints_1d=p0_nodes)

    bad_group = Premesh.create(
        node_coords=coords,
        elements=elems,
        physical_groups={'empty': np.empty((0, 2), dtype=np.int32)},
    )
    with self.assertRaisesRegex(ValueError, 'empty physical group'):
      refine_premesh(
          bad_group,
          gridpoints_1d=Nodes1D.create(3, NodeType.GAUSS_LOBATTO_LEGENDRE),
      )


if __name__ == '__main__':
  absltest.main()
