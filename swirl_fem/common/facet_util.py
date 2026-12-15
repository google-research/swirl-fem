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

r"""Utilities for indexing and orienting facets of ``n``-dimensional hypercubes.

An order-``k`` tensor-product hypercube element has :math:`(k + 1)^n` nodes
partitioned disjointly into the interiors of its :math:`3^n` facets (vertices,
edges, faces, ..., cell interior). Each facet is uniquely identified by an
``n``-tuple of ``FacetDimType`` entries specifying whether axis ``i`` selects
the ``FIRST`` endpoint (``0``), the ``LAST`` endpoint (``-1``), or the ``INNER``
nodes (``1..-2`` for the open facet interior, or ``:`` for the closed facet).
"""

from collections.abc import Mapping, Sequence
import enum
import itertools

import more_itertools
import numpy as np


@enum.unique
class FacetDimType(enum.Enum):
  """Node selection along one axis of a tensor-product hypercube facet."""

  FIRST = 'first'
  LAST = 'last'
  INNER = 'inner'


def slice_from_facet_type(
    facet_type: Sequence[FacetDimType], interior_nodes_only: bool
) -> tuple[int | slice, ...]:
  """Builds an indexing tuple extracting ``facet_type`` from an element array.

  Args:
    facet_type: Sequence of length ``ndim`` specifying the facet category along
      each element axis.
    interior_nodes_only: If ``True``, maps ``FacetDimType.INNER`` to ``slice(1,
      -1)`` (strictly interior facet nodes); otherwise maps it to
      ``slice(None)`` (all nodes along that axis).

  Returns:
    Tuple of ``int`` and ``slice`` indices suitable for indexing an
    ``ndim``-dimensional tensor-product node array of shape
    ``(k + 1,) * ndim``.
  """
  inner_slice = slice(1, -1) if interior_nodes_only else slice(None)
  mapping: dict[FacetDimType, int | slice] = {
      FacetDimType.FIRST: 0,
      FacetDimType.LAST: -1,
      FacetDimType.INNER: inner_slice,
  }
  return tuple(mapping[dim_type] for dim_type in facet_type)


def get_facet_types(
    ndim: int, facet_ndim: int | None = None
) -> Sequence[tuple[FacetDimType, ...]]:
  """Enumerates facet signatures of an ``ndim``-dimensional hypercube.

  Args:
    ndim: Non-negative dimension of the reference hypercube.
    facet_ndim: Optional sub-facet dimension in ``[0, ndim]``. If ``None``,
      returns all ``3 ** ndim`` facets; otherwise returns only facets containing
      exactly ``facet_ndim`` occurrences of ``FacetDimType.INNER``.

  Returns:
    Sequence of ``ndim``-tuples of ``FacetDimType``.

  Raises:
    ValueError: If ``ndim < 0`` or if ``facet_ndim`` is outside ``[0, ndim]``.
  """
  if ndim < 0:
    raise ValueError(f'ndim must be non-negative; got {ndim}.')
  if facet_ndim is not None and not 0 <= facet_ndim <= ndim:
    raise ValueError(
        f'facet_ndim must be in [0, {ndim}] when specified; got {facet_ndim}.'
    )
  facets = list(itertools.product(tuple(FacetDimType), repeat=ndim))
  if facet_ndim is None:
    return facets
  return [f for f in facets if f.count(FacetDimType.INNER) == facet_ndim]


def get_orderings_mapping(
    ndim: int, num_points_1d: int
) -> Mapping[tuple[int, ...], np.ndarray]:
  """Maps first-order hypercube orientations to high-order node permutations.

  An ``ndim``-dimensional hypercube facet admits ``2 ** ndim * ndim!``
  axis-permutation and axis-reversal symmetries. Given any such orientation of
  the first-order vertices ``{0, ..., 2 ** ndim - 1}``, the returned mapping
  provides the corresponding 1D permutation of the ``num_points_1d ** ndim``
  lexicographically ordered high-order nodes.

  Args:
    ndim: Positive dimension of the facet.
    num_points_1d: Non-negative number of nodes per axis of the target facet.

  Returns:
    Mapping from first-order vertex-index tuples of length ``2 ** ndim`` to 1D
    ``int32`` ``np.ndarray`` permutation indices of length
    ``num_points_1d ** ndim``.

  Raises:
    ValueError: If ``ndim < 1`` or ``num_points_1d < 0``.
  """
  if ndim < 1:
    raise ValueError(f'ndim must be at least 1; got {ndim}.')
  if num_points_1d < 0:
    raise ValueError(
        f'num_points_1d must be non-negative; got {num_points_1d}.'
    )
  source_elem = np.arange(2**ndim, dtype=np.int32).reshape((2,) * ndim)
  target_elem = np.arange(num_points_1d**ndim, dtype=np.int32).reshape(
      (num_points_1d,) * ndim
  )
  orderings: dict[tuple[int, ...], np.ndarray] = {}
  for perm in itertools.permutations(range(ndim)):
    for axes in more_itertools.powerset(range(ndim)):
      ordered_source = np.flip(source_elem.transpose(perm), axes)
      ordered_target = np.flip(target_elem.transpose(perm), axes)
      key = tuple(int(v) for v in ordered_source.ravel().tolist())
      orderings[key] = ordered_target.reshape(-1).copy()
  return orderings
