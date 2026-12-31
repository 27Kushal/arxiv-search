"""HNSW (Hierarchical Navigable Small World) index from scratch in pure Python.

Simplified faithful version of Malkov & Yashunin (2018), using cosine distance
on L2-normalized vectors:

    dist(a, b) = 1.0 - dot(a, b)       (0.0 = identical, 2.0 = opposite)
    similarity = 1.0 - dist            (returned by search(), higher is better)

Graph structure:
    - `self.vectors[node_id]` -> unit-length float32 vector
    - `self.layers[level][node_id]` -> list of neighbour node_ids at that level
    - `self.entry_point` -> node living at the highest layer (`self.max_level`)
    - Layer 0 holds ALL nodes (max degree `M0 = 2 * M`); higher layers get
      exponentially fewer nodes (max degree `M`).

Your job:
    - Task 4-B: fill in `_sample_level` and `_search_layer`
    - Task 4-C: fill in `add` and `search`
"""
import heapq
import math
import random

import numpy as np

from search.dense import l2_normalize


class HNSWIndex:
    def __init__(
        self,
        M: int = 16,
        ef_construction: int = 100,
        seed: int = 42,
    ):
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = ef_construction
        self.ml = 1.0 / math.log(M)
        self.rng = random.Random(seed)

        self.vectors: list[np.ndarray] = []
        self.layers: list[dict[int, list[int]]] = []
        self.entry_point: int | None = None
        self.max_level: int = -1

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine distance for unit-length float32 vectors (smaller = closer)."""
        return 1.0 - float(np.dot(a, b))

    def _sample_level(self) -> int:
        """Sample a node's top layer from an exponentially decaying distribution."""
        # TODO (Task 4-B): int(-math.log(max(self.rng.random(), 1e-12)) * self.ml)
        raise NotImplementedError

    def _search_layer(
        self,
        query: np.ndarray,
        entry_id: int,
        ef: int,
        level: int,
    ) -> list[tuple[float, int]]:
        """Beam search on a single graph layer.

        Returns up to `ef` (dist, node_id) pairs sorted ascending (closest first).
        """
        # TODO (Task 4-B)
        raise NotImplementedError

    def add(self, vec: np.ndarray) -> int:
        """Insert a single vector into the graph and return its integer node_id."""
        # TODO (Task 4-C)
        raise NotImplementedError

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        ef_search: int = 50,
    ) -> list[tuple[int, float]]:
        """Return top-k (node_id, cosine_similarity) pairs sorted descending."""
        # TODO (Task 4-C)
        raise NotImplementedError
