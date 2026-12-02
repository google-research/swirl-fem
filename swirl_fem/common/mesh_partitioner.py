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

"""METIS-based unstructured graph partitioning for distributed ``Premesh``es."""

import networkx as nx
import numpy as np
import pymetis
from swirl_fem.core import gather_scatter
from swirl_fem.core.premesh import Premesh


def partition(
    premesh: Premesh,
    num_partitions: int,
    *,
    include_periodic: bool = False,
) -> Premesh:
  """Assigns each element of ``premesh`` to one of ``num_partitions`` domains.

  Builds the unweighted element dual graph (connecting two elements whenever
  they share at least one node, optionally identifying periodic partner nodes
  when ``include_periodic=True``) and calls ``pymetis.part_graph`` to
  approximately minimize edge cut. Returns a new ``Premesh`` with ``partitions``
  stored as a 1D ``int32`` ``np.ndarray`` ready for ``Premesh.finalize``.

  Args:
    premesh: ``Premesh`` whose elements are to be partitioned.
    num_partitions: Desired positive number of partitions (must not exceed
      ``premesh.num_elements``).
    include_periodic: If ``True`` and ``premesh.periodic_links`` is set,
      collapses periodically linked nodes when forming the dual graph so
      periodic boundary couplings are accounted for in the edge cut. Defaults to
      ``False``.

  Returns:
    Copy of ``premesh`` with ``partitions`` of shape ``(num_elements,)`` and
    dtype ``int32`` taking values in ``[0, num_partitions)``.

  Raises:
    ValueError: If ``num_partitions < 1`` or
      ``num_partitions > premesh.num_elements``.
  """
  if num_partitions < 1:
    raise ValueError(
        f'num_partitions must be at least 1; got {num_partitions}.'
    )
  if num_partitions > premesh.num_elements:
    raise ValueError(
        f'num_partitions ({num_partitions}) cannot exceed num_elements'
        f' ({premesh.num_elements}).'
    )
  if num_partitions == 1:
    return premesh.replace(
        partitions=np.zeros((premesh.num_elements,), dtype=np.int32)
    )

  elems = premesh.elements
  if include_periodic and premesh.periodic_links is not None:
    elems = gather_scatter.get_unique_node_indices(
        elems.ravel(), periodic_links=premesh.periodic_links
    ).reshape(elems.shape)

  bipartite: nx.Graph = nx.Graph()
  num_elements = premesh.num_elements
  bipartite.add_nodes_from(range(num_elements))
  for elem_idx, elem in enumerate(elems.tolist()):
    bipartite.add_edges_from(
        (elem_idx, num_elements + int(node_id)) for node_id in elem
    )

  adjacency: list[list[int]] = []
  for source in range(num_elements):
    paths = nx.single_source_shortest_path_length(bipartite, source, cutoff=2)
    adjacency.append(
        [target for target, distance in paths.items() if distance == 2]
    )

  if not any(adjacency):
    # METIS aborts (SIGABRT) on edgeless dual graphs; assign balanced blocks.
    raw_partitions = (
        np.arange(num_elements, dtype=np.int64) * num_partitions
    ) // num_elements
    return premesh.replace(partitions=raw_partitions.astype(np.int32))

  _, raw_partitions = pymetis.part_graph(num_partitions, adjacency=adjacency)
  return premesh.replace(partitions=np.asarray(raw_partitions, dtype=np.int32))
