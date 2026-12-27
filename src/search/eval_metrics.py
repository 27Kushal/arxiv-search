"""Information retrieval evaluation metrics from scratch.

Your job: fill in the TODOs in each function below.

Formulas (1-indexed rank i = 1, 2, ..., k):

    DCG@k(rels) = sum_{i=1}^{k} (2**rel_i - 1) / log2(i + 1)

    IDCG@k(ideal_rels) = DCG@k(sorted(ideal_rels, reverse=True))

    nDCG@k = DCG@k(rels) / IDCG@k(ideal_rels)    (0.0 if IDCG@k == 0)

    RR(rels) = 1 / rank_of_first_relevant_doc    (where rel >= 1; 0.0 if none)

    MRR = mean of RR across queries              (0.0 if empty)

    recall@k = (# of relevant docs in retrieved[:k]) / (total # of relevant docs)
               where a doc is relevant if rel_map.get(doc_id, 0) >= 1
               (0.0 if total relevant == 0)
"""
import math


def dcg_at_k(rels: list[int], k: int = 10) -> float:
    """Discounted Cumulative Gain over the first k relevance labels."""
    total = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        gain = (2 ** rel) - 1
        discount = math.log2(i + 1)
        total += gain / discount
    return total


def ndcg_at_k(rels: list[int], ideal_rels: list[int], k: int = 10) -> float:
    """Normalized DCG@k. Pass ALL known qrel grades for the query as ideal_rels."""
    dcg = dcg_at_k(rels, k=k)
    idcg = dcg_at_k(sorted(ideal_rels, reverse=True), k=k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def reciprocal_rank(rels: list[int]) -> float:
    """1 / rank of the first item with rel >= 1 (1-indexed), else 0.0."""
    for i, rel in enumerate(rels, start=1):
        if rel >= 1:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(all_rels: list[list[int]]) -> float:
    """Average reciprocal rank across a list of queries."""
    if not all_rels:
        return 0.0
    return sum(reciprocal_rank(r) for r in all_rels) / len(all_rels)


def recall_at_k(retrieved_ids: list[str], rel_map: dict[str, int], k: int = 10) -> float:
    """Fraction of known relevant docs (rel >= 1) appearing in retrieved_ids[:k]."""
    relevant = {doc_id for doc_id, rel in rel_map.items() if rel >= 1}
    if not relevant:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant)
    return hits / len(relevant)
