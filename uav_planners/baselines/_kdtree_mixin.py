"""
_kdtree_mixin.py — Shared incremental KD-tree for all sampling-based baselines.
Avoids the O(n log n) cost of a full KD-tree rebuild on every iteration,
which does not scale to 30 runs x 8 algorithms x 4 environments.

All four sampling-based baselines (RRT*, Informed-RRT*, PF-RRT*, HPO-RRT*)
inherit _KDTreeMixin and call self._kd_add(node) / self._kd_nearest(p) /
self._kd_near(p, r) instead of building a fresh cKDTree every loop iteration.
"""
import numpy as np
from scipy.spatial import cKDTree
from typing import List, TypeVar

N = TypeVar("N")  # any Node-like object with a .position attribute


class _KDTreeMixin:
    """
    Lazy-rebuilding KD-tree that keeps a 'pending' buffer so that newly
    inserted nodes are always visible to neighbour queries, regardless of
    the rebuild cadence.

    Subclass must call self._kd_init(first_node) once in __init__, then
    use self._kd_add / _kd_nearest / _kd_near in place of per-iteration
    cKDTree construction.
    """

    _KD_REBUILD_EVERY: int = 100   # rebuild from scratch every N insertions

    def _kd_init(self, first_node):
        self.__indexed: list  = []
        self.__pending:  list = [first_node]
        self.__tree: "cKDTree | None" = None
        self.__insert_count: int = 0

    def _kd_add(self, node):
        self.__pending.append(node)
        self.__insert_count += 1
        if self.__insert_count % self._KD_REBUILD_EVERY == 0:
            self.__rebuild()

    def __rebuild(self):
        self.__indexed.extend(self.__pending)
        self.__pending = []
        pts = np.array([n.position for n in self.__indexed])
        self.__tree = cKDTree(pts)

    def _kd_nearest(self, p: np.ndarray):
        """Return the nearest node to p (searches both indexed + pending)."""
        best_node, best_d = None, float("inf")
        if self.__tree is not None:
            d, idx = self.__tree.query(p)
            best_node, best_d = self.__indexed[int(idx)], float(d)
        for n in self.__pending:
            d = float(np.linalg.norm(n.position - p))
            if d < best_d:
                best_node, best_d = n, d
        return best_node

    def _kd_near(self, p: np.ndarray, radius: float) -> list:
        """Return all nodes within radius of p."""
        out = []
        if self.__tree is not None:
            for i in self.__tree.query_ball_point(p, radius):
                out.append(self.__indexed[i])
        for n in self.__pending:
            if np.linalg.norm(n.position - p) <= radius:
                out.append(n)
        return out

    def _kd_finalize(self):
        """Force all pending nodes into the indexed tree. Call before returning."""
        if self.__pending:
            self.__rebuild()
