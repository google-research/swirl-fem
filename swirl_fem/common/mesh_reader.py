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

"""Routines for parsing Gmsh / ``meshio`` meshes into Swirl-FEM ``Premesh``."""

from collections.abc import Mapping
import types

from etils import epath
import meshio
import numpy as np
from swirl_fem.common import facet_util
from swirl_fem.core.premesh import Premesh

# Permutation from Gmsh vertex ordering to Swirl-FEM lexicographic
# (tensor-product) vertex ordering for each spatial dimension.
#
#   2D quadrilateral (Gmsh -> lexicographic):
#     3 -- 2       1 -- 3
#     |    |       |    |
#     0 -- 1       0 -- 2
#
#   3D hexahedron (Gmsh -> lexicographic):
#       7----6         3----7
#      /|   /|        /|   /|
#     4----5 |       1----5 |
#     | |  | |       | |  | |
#     | 3--|-2       | 2--|-6
#     |/   |/        |/   |/
#     0----1         0----4
_NODE_ORDERING_PERMUTATIONS: Mapping[int, tuple[int, ...]] = (
    types.MappingProxyType({
        0: (0,),
        1: (0, 1),
        2: (0, 3, 1, 2),
        3: (0, 4, 3, 7, 1, 5, 2, 6),
    })
)

_CELL_TYPES: Mapping[int, str] = types.MappingProxyType({
    0: 'vertex',
    1: 'line',
    2: 'quad',
    3: 'hexahedron',
})


def _element_facet_key_set(
    elements: np.ndarray, ndim: int
) -> set[tuple[int, ...]]:
  """Returns canonical sorted vertex tuples for all codimension-1 subfacets."""
  if elements.size == 0:
    return set()
  elems_nd = elements.reshape((len(elements),) + (2,) * ndim)
  keys: set[tuple[int, ...]] = set()
  for ftype in facet_util.get_facet_types(ndim, facet_ndim=ndim - 1):
    slc = facet_util.slice_from_facet_type(ftype, interior_nodes_only=False)
    subfacets = elems_nd[(slice(None), *slc)].reshape((len(elements), -1))
    for facet in subfacets.tolist():
      keys.add(tuple(sorted(int(v) for v in facet)))
  return keys


def _get_physical_groups(
    mesh: meshio.Mesh, elements: np.ndarray, ndim: int
) -> dict[str, np.ndarray]:
  """Extracts codimension-1 Gmsh physical facet groups in lexicographic order.

  Maps ``mesh.field_data`` entries with topological dimension ``ndim - 1`` to
  matching cells in ``mesh.cells`` labeled by ``gmsh:physical``, keeping only
  facets belonging to ``elements`` and omitting empty groups so the resulting
  ``Premesh`` refines and finalizes cleanly.

  Args:
    mesh: Parsed ``meshio.Mesh`` instance.
    elements: 2D ``int32`` element connectivity array in lexicographic order.
    ndim: Ambient spatial dimension (``1``, ``2``, or ``3``).

  Returns:
    Dictionary mapping physical-group name to ``int32`` facet array of shape
    ``(num_facets, 2 ** (ndim - 1))``.
  """
  field_data = getattr(mesh, 'field_data', None)
  cell_data = getattr(mesh, 'cell_data', None)
  if not field_data or not cell_data or 'gmsh:physical' not in cell_data:
    return {}

  facet_dim = ndim - 1
  tag_to_name: dict[int, str] = {}
  for name, meta in field_data.items():
    meta_arr = np.asarray(meta).ravel()
    if meta_arr.size >= 2 and int(meta_arr[1]) == facet_dim:
      tag_to_name[int(meta_arr[0])] = str(name)
  if not tag_to_name:
    return {}

  facet_type = _CELL_TYPES[facet_dim]
  facet_perm = list(_NODE_ORDERING_PERMUTATIONS[facet_dim])
  valid_keys = _element_facet_key_set(elements, ndim)
  grouped: dict[str, list[np.ndarray]] = {
      name: [] for name in tag_to_name.values()
  }

  for cell_block, phys_tags in zip(
      mesh.cells, cell_data['gmsh:physical'], strict=True
  ):
    if cell_block.type != facet_type:
      continue
    raw_facets = np.asarray(cell_block.data, dtype=np.int32)
    tags = np.asarray(phys_tags).ravel()
    for raw_facet, raw_tag in zip(raw_facets, tags.tolist(), strict=True):
      group_name = tag_to_name.get(int(raw_tag))
      if group_name is None:
        continue
      ordered = raw_facet[facet_perm]
      key = tuple(sorted(int(v) for v in ordered.tolist()))
      if key in valid_keys:
        grouped[group_name].append(ordered)

  return {
      name: np.stack(facets, axis=0).astype(np.int32, copy=False)
      for name, facets in grouped.items()
      if facets
  }


def _get_periodic_links(
    mesh: meshio.Mesh, elements: np.ndarray, ndim: int
) -> np.ndarray | None:
  """Extracts periodic boundary facet pairs from a Gmsh ``meshio.Mesh``.

  Matches each codimension-1 ``(child_tag, parent_tag, node_pairs)`` entry in
  ``mesh.gmsh_periodic`` per surface entity so shared edge/corner vertices on
  doubly and triply periodic domains map to the exact opposite partner facet
  without cross-axis overwrites, preserving all ``num_facets`` periodic pairs.

  Args:
    mesh: Parsed ``meshio.Mesh`` instance.
    elements: 2D ``int32`` element connectivity array in lexicographic order.
    ndim: Ambient spatial dimension (``1``, ``2``, or ``3``).

  Returns:
    ``int32`` ``np.ndarray`` of shape ``(num_facets, 2, 2 ** (ndim - 1))`` in
    lexicographic facet node ordering, or ``None`` if no matching periodic
    codimension-1 facets are present.
  """
  gmsh_periodic = mesh.gmsh_periodic
  facet_dim = ndim - 1
  if not gmsh_periodic or facet_dim not in _CELL_TYPES:
    return None

  facet_elem_type = _CELL_TYPES[facet_dim]
  facet_cells = mesh.cells_dict.get(facet_elem_type)
  if facet_cells is None:
    return None

  entity_maps: list[dict[int, int]] = []
  for entity_dim, _, _, node_pairs in gmsh_periodic:
    if entity_dim != facet_dim:
      continue
    mapping = {
        int(src): int(tgt)
        for src, tgt in np.asarray(node_pairs, dtype=np.int32).tolist()
    }
    if mapping:
      entity_maps.append(mapping)

  if not entity_maps:
    return None

  valid_keys = _element_facet_key_set(elements, ndim)
  facet_perm = list(_NODE_ORDERING_PERMUTATIONS[facet_dim])
  periodic_links: list[np.ndarray] = []
  for raw_facet in facet_cells:
    ordered_facet = raw_facet[facet_perm]
    facet_nodes = [int(node) for node in ordered_facet]
    src_key = tuple(sorted(facet_nodes))
    if src_key not in valid_keys:
      continue
    for mapping in entity_maps:
      if all(node in mapping for node in facet_nodes):
        target_elem = np.array(
            [mapping[node] for node in facet_nodes], dtype=np.int32
        )
        tgt_key = tuple(sorted(int(v) for v in target_elem.tolist()))
        if tgt_key in valid_keys:
          periodic_links.append(
              np.stack(
                  [ordered_facet.astype(np.int32, copy=False), target_elem],
                  axis=0,
              )
          )
          break

  if not periodic_links:
    return None
  return np.stack(periodic_links, axis=0).astype(np.int32, copy=False)


def read(path: epath.PathLike, ndim: int) -> Premesh:
  """Reads a mesh file from ``path`` and converts it into a ``Premesh``.

  Reorders element and boundary-facet vertices from Gmsh convention into
  Swirl-FEM's tensor-product lexicographic ordering and extracts codimension-1
  ``physical_groups`` and periodic facet identifications when present. While any
  ``meshio``-supported format with ``line``, ``quad``, or ``hexahedron`` cells
  can be loaded, only Gmsh ``.msh`` files are tested and support physical facet
  tags and periodic links.

  Args:
    path: Filesystem path to the mesh file.
    ndim: Spatial dimension of the mesh (``1``, ``2``, or ``3``).

  Returns:
    Parsed first-order ``Premesh`` instance.

  Raises:
    ValueError: If ``ndim`` is not in ``{1, 2, 3}``, if ``mesh.points`` has
      fewer than ``ndim`` coordinate columns, or if the file lacks cells of the
      corresponding ``ndim``-dimensional tensor-product type.
  """
  if ndim not in (1, 2, 3):
    raise ValueError(
        f'Invalid ndim={ndim}; valid spatial dimensions are 1, 2, and 3.'
    )
  elem_type = _CELL_TYPES[ndim]
  mesh = meshio.read(path)
  points = np.asarray(mesh.points)
  if points.ndim != 2 or points.shape[1] < ndim:
    raise ValueError(
        f'Mesh points shape {points.shape!r} has fewer than ndim={ndim}'
        ' coordinate columns.'
    )
  node_coords = np.asarray(points[:, :ndim])

  cells = mesh.cells_dict.get(elem_type)
  if cells is None:
    available = list(mesh.cells_dict.keys())
    raise ValueError(
        f'Reading mesh with ndim={ndim}, but cells of type {elem_type!r} were'
        f' not found in {available!r}.'
    )

  perm = list(_NODE_ORDERING_PERMUTATIONS[ndim])
  elements = np.asarray(cells[:, perm], dtype=np.int32)
  physical_groups = _get_physical_groups(mesh, elements=elements, ndim=ndim)
  periodic_links = (
      _get_periodic_links(mesh, elements=elements, ndim=ndim)
      if mesh.gmsh_periodic
      else None
  )

  return Premesh.create(
      node_coords=node_coords,
      elements=elements,
      physical_groups=physical_groups,
      periodic_links=periodic_links,
  )
