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

"""Unit tests for Gmsh mesh reading and periodic facet extraction."""

from absl.testing import absltest
from etils import epath
import meshio
import numpy as np
from swirl_fem.common import mesh_reader


class MeshReaderTest(absltest.TestCase):

  def test_read_1d_mesh(self) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/line1d.msh'
    premesh = mesh_reader.read(filepath, ndim=1)
    self.assertEqual(premesh.node_coords.shape, (17, 1))
    self.assertEqual(premesh.elements.shape, (16, 2))
    self.assertIsNone(premesh.periodic_links)
    np.testing.assert_array_almost_equal(
        np.sort(premesh.node_coords.ravel()), np.linspace(0.0, 1.0, num=17)
    )

  def test_read_single_element_mesh_2d(self) -> None:
    node_coords = [[0, 0], [1, 0], [1, 1], [0, 1]]
    elements = [[0, 1, 2, 3]]
    mesh = meshio.Mesh(points=node_coords, cells=[('quad', elements)])

    filepath = epath.Path(self.create_tempdir().full_path) / 'test.msh'
    meshio.write(filepath, mesh, file_format='gmsh')

    premesh = mesh_reader.read(filepath, ndim=2)
    self.assertEqual(premesh.node_coords.shape, (4, 2))
    np.testing.assert_array_equal(premesh.node_coords, np.array(node_coords))
    self.assertEqual(premesh.elements.shape, (1, 4))
    np.testing.assert_array_equal(premesh.elements, [[0, 3, 1, 2]])
    self.assertIsNone(premesh.periodic_links)

  def test_read_2d_periodic_mesh(self) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/kovasznay.msh'
    premesh = mesh_reader.read(filepath, ndim=2)
    self.assertEqual(premesh.node_coords.shape, (65, 2))
    self.assertEqual(premesh.elements.shape, (48, 4))
    self.assertIsNotNone(premesh.periodic_links)
    assert premesh.periodic_links is not None
    self.assertEqual(premesh.periodic_links.shape, (4, 2, 2))

  def test_read_3d_mesh(self) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/cube.msh'
    premesh = mesh_reader.read(filepath, ndim=3)
    self.assertEqual(premesh.node_coords.shape, (125, 3))
    self.assertEqual(premesh.elements.shape, (64, 8))
    self.assertIsNone(premesh.periodic_links)

  def test_read_3d_mesh_periodic(self) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/periodic_cube.msh'
    premesh = mesh_reader.read(filepath, ndim=3)
    self.assertEqual(premesh.node_coords.shape, (125, 3))
    self.assertEqual(premesh.elements.shape, (64, 8))
    self.assertIsNotNone(premesh.periodic_links)
    assert premesh.periodic_links is not None
    self.assertEqual(premesh.periodic_links.shape, (48, 2, 4))

  def test_invalid_ndim(self) -> None:
    filepath = epath.Path(__file__).parent.parent / 'testdata/line1d.msh'
    with self.assertRaisesRegex(ValueError, 'Invalid ndim'):
      mesh_reader.read(filepath, ndim=4)

  def test_read_2d_physical_groups(self) -> None:
    node_coords = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    mesh = meshio.Mesh(
        points=node_coords,
        cells=[('line', [[0, 1], [2, 3]]), ('quad', [[0, 1, 2, 3]])],
        cell_data={'gmsh:physical': [np.array([10, 20]), np.array([30])]},
        field_data={'bottom': np.array([10, 1]), 'top': np.array([20, 1])},
    )
    filepath = epath.Path(self.create_tempdir().full_path) / 'phys.msh'
    meshio.write(filepath, mesh, file_format='gmsh22')

    premesh = mesh_reader.read(filepath, ndim=2)
    self.assertIn('bottom', premesh.physical_groups)
    self.assertIn('top', premesh.physical_groups)
    np.testing.assert_array_equal(premesh.physical_groups['bottom'], [[0, 1]])
    np.testing.assert_array_equal(premesh.physical_groups['top'], [[2, 3]])

  def test_orphan_facet_filtering_and_error_guards(self) -> None:
    # Include an extra line cell (4, 5) not belonging to quad (0, 1, 2, 3).
    points = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [2.0, 0.0],
        [2.0, 1.0],
    ]
    mesh = meshio.Mesh(
        points=points,
        cells=[('line', [[0, 1], [4, 5]]), ('quad', [[0, 1, 2, 3]])],
        cell_data={'gmsh:physical': [np.array([10, 20]), np.array([30])]},
        field_data={
            'valid_edge': np.array([10, 1]),
            'orphan': np.array([20, 1]),
        },
    )
    filepath = epath.Path(self.create_tempdir().full_path) / 'orphan.msh'
    meshio.write(filepath, mesh, file_format='gmsh22')

    premesh = mesh_reader.read(filepath, ndim=2)
    self.assertIn('valid_edge', premesh.physical_groups)
    self.assertNotIn('orphan', premesh.physical_groups)

    with self.assertRaisesRegex(ValueError, 'hexahedron'):
      mesh_reader.read(filepath, ndim=3)


if __name__ == '__main__':
  absltest.main()
