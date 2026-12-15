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

"""Common structured ``Premesh`` constructors (intervals, squares, cubes)."""

import collections
from collections.abc import Sequence
import itertools

from jax.typing import ArrayLike
from jax.typing import DTypeLike
import more_itertools
import numpy as np
from swirl_fem.common import facet_util
from swirl_fem.common.facet_util import FacetDimType
from swirl_fem.core.premesh import Premesh


def _unit_cube_facet_elements(
    num_elements_per_dim: int, facet: tuple[FacetDimType, ...]
) -> list[list[int]]:
  """Returns global vertex-index lists for elements lying on ``facet``."""
  ndim = len(facet)
  elements_1d: list[tuple[int, ...]] = list(
      more_itertools.pairwise(range(num_elements_per_dim + 1))
  )
  dim_to_elem: dict[FacetDimType, list[tuple[int, ...]]] = {
      FacetDimType.FIRST: [(0,)],
      FacetDimType.INNER: elements_1d,
      FacetDimType.LAST: [(num_elements_per_dim,)],
  }
  grid_shape = (num_elements_per_dim + 1,) * ndim

  elements: list[list[int]] = []
  axis_ranges = [dim_to_elem[dim_type] for dim_type in facet]
  for element_tuple in itertools.product(*axis_ranges):
    element_nd = itertools.product(*element_tuple)
    element = [
        int(np.ravel_multi_index(multi_idx, grid_shape))
        for multi_idx in element_nd
    ]
    elements.append(element)
  return elements


def unit_cube_mesh(
    num_elements_per_dim: int,
    ndim: int = 2,
    a: float = 0.0,
    b: float = 1.0,
    periodic_dims: Sequence[int] = (),
    partitions: ArrayLike | None = None,
    *,
    dtype: DTypeLike = np.float64,
) -> Premesh:
  """Constructs a uniform first-order hypercube ``Premesh`` on ``[a, b]^ndim``.

  Non-periodic boundary faces are stored in ``physical_groups['boundary']``,
  while axes listed in ``periodic_dims`` generate matched facet pairs in
  ``periodic_links``.

  Args:
    num_elements_per_dim: Positive number of elements along each axis.
    ndim: Spatial dimension of the hypercube (at least 1). Defaults to ``2``.
    a: Lower coordinate bound along every axis. Defaults to ``0.0``.
    b: Upper coordinate bound along every axis (must exceed ``a``). Defaults to
      ``1.0``.
    periodic_dims: Sequence of axis indices in ``[0, ndim)`` with periodic
      boundary identifications. Defaults to ``()``.
    partitions: Optional ``ndim``-dimensional integer array defining a Cartesian
      block decomposition of elements, with entries in ``[0, num_partitions)``
      (e.g. ``[[0, 1], [2, 3]]`` for a 2x2 decomposition or ``[[0], [1], [2],
      [3]]`` for a 4x1 slab decomposition). Each ``partitions.shape[axis]`` must
      divide ``num_elements_per_dim``. If ``None``, returns an unpartitioned
      ``Premesh``.
    dtype: Floating-point dtype for ``node_coords``. Defaults to ``np.float64``.

  Returns:
    First-order ``Premesh`` covering ``[a, b]^ndim``.

  Raises:
    ValueError: If ``num_elements_per_dim < 1``, ``ndim < 1``, ``b <= a``, any
      entry in ``periodic_dims`` is outside ``[0, ndim)``, or ``partitions`` has
      an incompatible rank or non-dividing shape.
  """
  if num_elements_per_dim < 1:
    raise ValueError(
        f'num_elements_per_dim must be at least 1; got {num_elements_per_dim}.'
    )
  if ndim < 1:
    raise ValueError(f'ndim must be at least 1; got {ndim}.')
  if not (np.isfinite(a) and np.isfinite(b) and a < b):
    raise ValueError(f'Expected finite bounds with a < b; got a={a}, b={b}.')
  for axis in periodic_dims:
    if not 0 <= axis < ndim:
      raise ValueError(
          f'periodic_dims entry {axis} out of range for ndim={ndim}.'
      )

  coord_dtype = np.dtype(dtype)
  if not np.issubdtype(coord_dtype, np.floating):
    raise ValueError(f'Expected floating-point dtype; got {coord_dtype}.')
  num_nodes_1d = num_elements_per_dim + 1
  num_nodes = num_nodes_1d**ndim
  node_coords_1d = np.linspace(a, b, num=num_nodes_1d, dtype=coord_dtype)
  coord_grids = np.meshgrid(*([node_coords_1d] * ndim), indexing='ij')
  node_coords = np.stack(coord_grids, axis=-1).reshape(num_nodes, ndim)

  elem_list = _unit_cube_facet_elements(
      num_elements_per_dim, facet=(FacetDimType.INNER,) * ndim
  )

  axis_to_facets: dict[int, list[list[list[int]]]] = collections.defaultdict(
      list
  )
  for facet in facet_util.get_facet_types(ndim, facet_ndim=ndim - 1):
    facet_elements = _unit_cube_facet_elements(num_elements_per_dim, facet)
    facet_axis = (
        facet.index(FacetDimType.FIRST)
        if FacetDimType.FIRST in facet
        else facet.index(FacetDimType.LAST)
    )
    axis_to_facets[facet_axis].append(facet_elements)

  periodic_set = set(periodic_dims)
  boundary_list: list[list[int]] = []
  periodic_list: list[np.ndarray] = []
  for axis in range(ndim):
    if axis in periodic_set:
      axis_pairs = np.asarray(axis_to_facets[axis], dtype=np.int32).transpose(
          (1, 0, 2)
      )
      periodic_list.append(axis_pairs)
    else:
      for facet_group in axis_to_facets[axis]:
        boundary_list.extend(facet_group)

  elements = np.asarray(elem_list, dtype=np.int32)
  periodic_links = (
      np.concatenate(periodic_list, axis=0) if periodic_list else None
  )
  physical_groups: dict[str, np.ndarray] = {}
  if boundary_list:
    physical_groups['boundary'] = np.asarray(boundary_list, dtype=np.int32)

  part_flat: np.ndarray | None = None
  if partitions is not None:
    part_raw = np.asarray(partitions)
    if not np.issubdtype(part_raw.dtype, np.integer):
      raise ValueError(
          f'partitions must have integer dtype; got {part_raw.dtype}.'
      )
    if part_raw.ndim != ndim:
      raise ValueError(
          f'Expected partitions with ndim={ndim}; got shape'
          f' {part_raw.shape!r}.'
      )
    if part_raw.size > 0:
      p_min = int(part_raw.min())
      p_max = int(part_raw.max())
      int32_max = int(np.iinfo(np.int32).max)
      if p_min < 0:
        raise ValueError(
            f'partitions must be non-negative; got min {p_min}.'
        )
      if p_max > int32_max:
        raise ValueError(
            f'partitions must fit in int32 (<= {int32_max}); got max {p_max}.'
        )
    part_grid = part_raw.astype(np.int32, copy=False)
    for axis in range(ndim):
      axis_parts = part_grid.shape[axis]
      if axis_parts < 1 or num_elements_per_dim % axis_parts != 0:
        raise ValueError(
            f'num_elements_per_dim={num_elements_per_dim} is not divisible by'
            f' partitions.shape[{axis}]={axis_parts}.'
        )
      part_grid = np.repeat(
          part_grid, repeats=num_elements_per_dim // axis_parts, axis=axis
      )
    part_flat = part_grid.reshape(len(elements))

  return Premesh.create(
      node_coords=node_coords,
      elements=elements,
      periodic_links=periodic_links,
      physical_groups=physical_groups,
      partitions=part_flat,
  )
