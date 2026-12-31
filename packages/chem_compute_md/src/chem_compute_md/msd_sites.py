"""Make bonded molecules whole before sampling their centers of mass."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class MolecularCenters:
    """Compile validated disjoint graphs into batched, parent-first bond updates."""

    def __init__(self, groups: Iterable[tuple[list[int], Array, Any]]) -> None:
        import networkx as nx  # type: ignore[import-untyped]

        self.indices: list[int] = []
        offsets: list[int] = []
        weights: list[float] = []
        levels: dict[int, list[tuple[int, int]]] = defaultdict(list)
        closures: list[tuple[int, int]] = []
        for ids, masses, graph in groups:
            offset = len(self.indices)
            offsets.append(offset)
            self.indices.extend(ids)
            weights.extend((masses / masses.sum()).tolist())
            position = {atom: offset + i for i, atom in enumerate(ids)}
            depth = {ids[0]: 0}
            tree = set()
            for a, b in nx.bfs_edges(graph, ids[0]):
                depth[b] = depth[a] + 1
                levels[depth[a]].append((position[a], position[b]))
                tree.add(tuple(sorted((a, b))))
            for a, b in graph.edges:
                if tuple(sorted((a, b))) not in tree:
                    closures.append((position[a], position[b]))
        self.levels = [np.asarray(edges).T for edges in levels.values()]
        self.closures = np.asarray(closures).T
        self.weights = np.asarray(weights)[None, :, None]
        self.offsets = offsets

    def sample(
        self, selected: Array, cell: Array, vectors: Callable[[Array, Array], Array]
    ) -> Array:
        """Input and output end with any unmodified atomic drift references."""
        sites = selected[:, : len(self.indices)]
        whole = sites.copy()
        for parents, children in self.levels:
            bonds = vectors(sites[:, children] - sites[:, parents], cell)
            whole[:, children] = whole[:, parents] + bonds
        if self.closures.size:
            a, b = self.closures
            if not np.allclose(
                whole[:, b] - whole[:, a], vectors(sites[:, b] - sites[:, a], cell), atol=1e-6
            ):
                raise ValueError("inconsistent periodic bond cycle")
        centers = np.add.reduceat(whole * self.weights, self.offsets, axis=1)
        return np.concatenate((centers, selected[:, len(self.indices) :]), axis=1)
