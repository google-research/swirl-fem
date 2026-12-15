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

"""Uniform ``p``-refinement from first-order to high-order tensor meshes.

Provides ``refine_premesh``, which maps a first-order ``Premesh`` of deformed
``n``-dimensional hypercubes to an arbitrary-order tensor-product ``Premesh``
whose 1D reference node distribution is specified by a ``Nodes1D`` instance,
preserving coordinate dtypes, physical boundary groups, periodic facet links,
and element partition assignments.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence

import numpy as np
from swirl_fem.common import facet_util
from swirl_fem.common.facet_util import FacetDimType
from swirl_fem.core.interpolation import BarycentricInterpolator
from swirl_fem.core.interpolation import Nodes1D
from swirl_fem.core.premesh import Premesh


def refine_premesh(premesh: Premesh, gridpoints_1d: Nodes1D) -> Premesh:
  """Performs uniform ``p``-refinement on a first-order ``Premesh``.

  Generates tensor-product intra-element nodes distributed according to
  ``gridpoints_1d`` in each reference coordinate direction, deduplicating shared
  interface facets when ``gridpoints_1d.is_continuous()`` is ``True`` and
  generating discontinuous per-element nodes otherwise.

  Args:
    premesh: First-order ``Premesh`` (``premesh.order == 1``) to refine.
    gridpoints_1d: Target 1D reference node distribution along each element
      axis.

  Returns:
    Refined ``Premesh`` preserving ``premesh.node_coords.dtype`` and partition
    assignments, as well as physical groups and periodic links when
    ``gridpoints_1d.is_continuous()`` is ``True`` (both are omitted for
    discontinuous nodes).

  Raises:
    ValueError: If ``premesh.order != 1`` or if any physical group is empty.
  """
  if premesh.order != 1:
    raise ValueError(f'Expected mesh of order 1; got order {premesh.order}.')

  return _MeshRefiner(premesh=premesh, gridpoints_1d=gridpoints_1d).refine()


class _MeshRefiner:
  """Single-use helper that ``p``-refines a first-order ``Premesh``.

  Attributes:
    premesh: Source first-order ``Premesh``.
    gridpoints_1d: Target 1D nodal distribution on ``[-1, 1]``.
    interpolator: ``BarycentricInterpolator`` mapping first-order element vertex
      coordinates to refined nodal coordinates.
  """

  premesh: Premesh
  gridpoints_1d: Nodes1D
  interpolator: BarycentricInterpolator

  def __init__(
      self,
      premesh: Premesh,
      gridpoints_1d: Nodes1D,
  ) -> None:
    """Initializes the refiner for ``premesh`` and ``gridpoints_1d``."""
    self.premesh = premesh
    self.gridpoints_1d = gridpoints_1d
    self.interpolator = BarycentricInterpolator(
        ndim=premesh.ndim,
        gridpoints_1d=premesh.gridpoints_1d,
        evalpoints_1d=gridpoints_1d,
    )
    self._coord_dtype = premesh.node_coords.dtype
    self._node_coords: list[np.ndarray] = (
        list(premesh.node_coords) if self.gridpoints_1d.is_continuous() else []
    )

    # Maps canonical sorted vertex tuples of interior sub-facets to
    # `(first_seen_vertex_tuple, refined_node_indices)` for deduplication.
    self._inner_facets_mapping: MutableMapping[
        tuple[int, ...], tuple[tuple[int, ...], list[int]]
    ] = {}

    # Maps sub-facet dimension `k` to orientation-to-permutation lookup table.
    self._dim_to_orderings_mapping: dict[
        int, Mapping[tuple[int, ...], np.ndarray]
    ] = {}
    if self.gridpoints_1d.is_continuous():
      for k in range(1, premesh.ndim):
        self._dim_to_orderings_mapping[k] = facet_util.get_orderings_mapping(
            ndim=k, num_points_1d=self.gridpoints_1d.num_points - 2
        )

  def _num_target_points(self) -> int:
    """Returns the number of 1D nodes per refined element axis."""
    return self.gridpoints_1d.num_points

  def _add_nodes(
      self, node_coords: Sequence[np.ndarray] | np.ndarray
  ) -> list[int]:
    """Appends new node coordinates and returns their global node indices."""
    start = len(self._node_coords)
    self._node_coords.extend(node_coords)
    return list(range(start, len(self._node_coords)))

  def _facet_shape(
      self, facet_type: tuple[FacetDimType, ...]
  ) -> tuple[int, ...]:
    """Returns the tensor-product interior node shape for ``facet_type``."""
    return (self._num_target_points() - 2,) * facet_type.count(
        FacetDimType.INNER
    )

  def _add_facets(
      self,
      facet_type: tuple[FacetDimType, ...],
      facets: np.ndarray,
      target_elements_nd: np.ndarray,
  ) -> np.ndarray:
    """Writes refined ``facets`` into ``target_elements_nd``."""
    slice_nd = facet_util.slice_from_facet_type(
        facet_type, interior_nodes_only=True
    )
    facets_nd = facets.reshape(
        (len(target_elements_nd),) + self._facet_shape(facet_type)
    )
    target_elements_nd[(slice(None), *slice_nd)] = facets_nd
    return target_elements_nd

  def _refine_facets(
      self,
      facets: np.ndarray,
      ndim: int,
      target_node_coords: np.ndarray | None = None,
  ) -> np.ndarray:
    """Refines a batch of ``ndim``-dimensional facets with deduplication."""
    num_facets = len(facets)
    facets_nd = facets.reshape((num_facets,) + (2,) * ndim)
    target_facets_nd = np.full(
        shape=(num_facets,) + (self._num_target_points(),) * ndim,
        fill_value=-1,
        dtype=np.int32,
    )

    target_node_coords_nd: np.ndarray | None = None
    if target_node_coords is not None:
      target_node_coords_nd = target_node_coords.reshape(
          (num_facets,) + (self._num_target_points(),) * ndim + (ndim,)
      )

    for facet_type in facet_util.get_facet_types(ndim):
      source_slice_nd = facet_util.slice_from_facet_type(
          facet_type, interior_nodes_only=False
      )
      target_slice_nd = facet_util.slice_from_facet_type(
          facet_type, interior_nodes_only=True
      )
      curr_facets = facets_nd[(slice(None), *source_slice_nd)]

      facet_dim = facet_type.count(FacetDimType.INNER)
      if facet_dim == 0:
        target_facets_nd = self._add_facets(
            facet_type, curr_facets, target_facets_nd
        )
        continue

      facet_node_coords: np.ndarray | None = None
      if target_node_coords_nd is not None:
        facet_node_coords = target_node_coords_nd[
            (slice(None), *target_slice_nd, slice(None))
        ]

      if facet_dim == self.premesh.ndim and facet_node_coords is not None:
        target_nodes = self._add_nodes(facet_node_coords.reshape((-1, ndim)))
        target_facets_nd = self._add_facets(
            facet_type,
            np.array(target_nodes, dtype=np.int32),
            target_facets_nd,
        )
        continue

      target_facets_list: list[list[int]] = []
      facet_perms: list[Sequence[int] | np.ndarray] = []
      for idx, facet in enumerate(curr_facets):
        facet_ids = [int(v) for v in facet.reshape(-1).tolist()]
        node_key = tuple(sorted(facet_ids))

        facet_value = self._inner_facets_mapping.get(node_key)
        if facet_value is None:
          if facet_node_coords is None:
            raise ValueError(
                f'Facet {facet_ids!r} was not found among element sub-facets.'
            )
          target_nodes = self._add_nodes(
              facet_node_coords[idx].reshape((-1, ndim))
          )
          target_facets_list.append(target_nodes)
          facet_perms.append(list(range(len(target_nodes))))
          self._inner_facets_mapping[node_key] = (
              tuple(facet_ids),
              target_nodes,
          )
        else:
          facet_orientation, target_nodes = facet_value
          orientation_key = tuple(facet_orientation.index(k) for k in facet_ids)
          facet_perms.append(
              self._dim_to_orderings_mapping[facet_dim][orientation_key]
          )
          target_facets_list.append(target_nodes)

      oriented_facets = np.take_along_axis(
          np.array(target_facets_list, dtype=np.int32),
          np.array(facet_perms, dtype=np.int32),
          axis=-1,
      )
      target_facets_nd = self._add_facets(
          facet_type, oriented_facets, target_facets_nd
      )

    return target_facets_nd.reshape(
        (num_facets, self._num_target_points() ** ndim)
    )

  def _refine_elements(self) -> np.ndarray:
    """Refines all mesh elements and populates sub-facet deduplication maps."""
    interp_matrix = self.interpolator.interpolation_matrix().astype(
        self._coord_dtype, copy=False
    )
    target_node_coords = np.einsum(
        'mn,end->emd',
        interp_matrix,
        self.premesh.node_coords[self.premesh.elements],
    ).astype(self._coord_dtype, copy=False)

    ndim = self.premesh.ndim
    if not self.gridpoints_1d.is_continuous():
      target_elems = self._add_nodes(target_node_coords.reshape((-1, ndim)))
      return np.array(target_elems, dtype=np.int32).reshape(
          (self.premesh.num_elements, self._num_target_points() ** ndim)
      )

    return self._refine_facets(
        facets=self.premesh.elements,
        ndim=ndim,
        target_node_coords=target_node_coords,
    )

  def refine(self) -> Premesh:
    """Executes element, physical-group, and periodic-link refinement.

    Returns:
      Refined ``Premesh`` with updated coordinates, connectivity, and boundary
      metadata.

    Raises:
      ValueError: If any physical group in ``self.premesh`` is empty.
    """
    elements = self._refine_elements()
    if self._node_coords:
      node_coords = np.stack(self._node_coords, axis=0).astype(
          self._coord_dtype, copy=False
      )
    else:
      node_coords = np.empty((0, self.premesh.ndim), dtype=self._coord_dtype)

    physical_groups: dict[str, np.ndarray] = {}
    if self.premesh.physical_groups and self.gridpoints_1d.is_continuous():
      for physical_name, facets in self.premesh.physical_groups.items():
        if not facets.size:
          raise ValueError(f'Got an empty physical group "{physical_name}".')
        physical_groups[physical_name] = self._refine_facets(
            facets, ndim=self.premesh.ndim - 1
        )

    periodic_links: np.ndarray | None = None
    if (
        self.premesh.periodic_links is not None
        and self.gridpoints_1d.is_continuous()
    ):
      periodic_links = np.stack(
          [
              self._refine_facets(
                  self.premesh.periodic_links[:, 0, :],
                  ndim=self.premesh.ndim - 1,
              ),
              self._refine_facets(
                  self.premesh.periodic_links[:, 1, :],
                  ndim=self.premesh.ndim - 1,
              ),
          ],
          axis=-2,
      )

    partitions = (
        None
        if self.premesh.partitions is None
        else np.asarray(self.premesh.partitions, dtype=np.int32)
    )
    return Premesh.create(
        node_coords=node_coords,
        elements=np.asarray(elements, dtype=np.int32),
        gridpoints_1d=self.gridpoints_1d,
        physical_groups=physical_groups,
        periodic_links=periodic_links,
        partitions=partitions,
    )
