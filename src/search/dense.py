"""Exact dense vector retrieval (cosine similarity) using NumPy.

Storage vs compute trade-off:
    - On disk: float16 (~278 MiB for 380k x 384) -> fast Kaggle downloads.
    - In RAM (CPU): float32 (~557 MiB) -> fast BLAS matrix-vector multiply and
      exact re-normalization (removes the ~0.0004 fp16 drift we measured).

Core math:
    For unit-length vectors (||d|| = ||q|| = 1),
        cosine_similarity(d, q) = d . q

    To get top-k over N = 380,128 docs without sorting all N scores:
        1. np.argpartition(scores, -k)[-k:]   -> O(N) unsorted top-k indices
        2. sort just those k indices descending -> O(k log k)

Your job: fill in the TODOs in `l2_normalize` and `DenseIndex.search`.
"""
import json
from pathlib import Path

import numpy as np


def load_sharded_embeddings(emb_dir: Path = Path("data/embeddings")) -> tuple[np.ndarray, list[str]]:
    """Load all float16 doc shards from meta.json into one contiguous float32 array."""
    meta = json.loads((emb_dir / "meta.json").read_text(encoding="utf-8"))
    parts = [np.load(emb_dir / s["file"]) for s in meta["shards"]]
    embeddings = np.vstack(parts).astype(np.float32)
    paper_ids = (emb_dir / "paper_ids.txt").read_text(encoding="utf-8").splitlines()
    if embeddings.shape[0] != len(paper_ids):
        raise ValueError(f"Row mismatch: {embeddings.shape[0]} vectors vs {len(paper_ids)} paper_ids")
    return embeddings, paper_ids


def load_query_embeddings(emb_dir: Path = Path("data/embeddings")) -> tuple[np.ndarray, list[str]]:
    """Load precomputed query embeddings and their qids in exact row order."""
    q_embs = np.load(emb_dir / "query_embeddings.npy").astype(np.float32)
    qids = (emb_dir / "query_ids.txt").read_text(encoding="utf-8").splitlines()
    if q_embs.shape[0] != len(qids):
        raise ValueError(f"Row mismatch: {q_embs.shape[0]} queries vs {len(qids)} qids")
    return q_embs, qids


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


class DenseIndex:
    def __init__(self, embeddings: np.ndarray):
        self.embeddings = l2_normalize(embeddings.astype(np.float32))
        self.n_docs, self.dim = self.embeddings.shape

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        k = min(k, self.n_docs)
        if k <= 0:
            return []
        q = l2_normalize(query_vec)
        scores = self.embeddings @ q
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(int(i), float(scores[i])) for i in top_idx]
