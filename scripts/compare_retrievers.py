"""Compare BM25 vs Exact Dense side by side over the unified BM25 U Dense qrels pool.

Run from repo root:
    python scripts/compare_retrievers.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.eval_metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k, reciprocal_rank

QUERIES_PATH = Path("eval/queries.jsonl")
QRELS_PATH = Path("eval/qrels.jsonl")
BM25_POOL = Path("eval/pool_bm25.jsonl")
DENSE_POOL = Path("eval/pool_dense.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in load_jsonl(path):
        qrels[row["qid"]][row["paper_id"]] = row["rel"]
    return qrels


def load_pool_rankings(path: Path) -> dict[str, list[str]]:
    by_qid: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in load_jsonl(path):
        by_qid[row["qid"]].append((row["rank"], row["paper_id"]))
    return {qid: [pid for _, pid in sorted(items)] for qid, items in by_qid.items()}


def score_system(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    qids: list[str],
    k: int = 10,
) -> tuple[dict[str, tuple[float, float, float]], float, float, float]:
    per_q = {}
    ndcgs, recalls, all_rels = [], [], []
    for qid in qids:
        rel_map = qrels[qid]
        retrieved = rankings.get(qid, [])[:k]
        rels = [rel_map.get(pid, 0) for pid in retrieved]
        ideal_rels = list(rel_map.values())
        n = ndcg_at_k(rels, ideal_rels, k=k)
        rr = reciprocal_rank(rels)
        rec = recall_at_k(retrieved, rel_map, k=k)
        per_q[qid] = (n, rr, rec)
        ndcgs.append(n)
        recalls.append(rec)
        all_rels.append(rels)
    return per_q, sum(ndcgs) / len(ndcgs), mean_reciprocal_rank(all_rels), sum(recalls) / len(recalls)


def main() -> None:
    queries = load_jsonl(QUERIES_PATH)
    q_meta = {q["qid"]: q for q in queries}
    qrels = load_qrels(QRELS_PATH)
    bm25_r = load_pool_rankings(BM25_POOL)
    dense_r = load_pool_rankings(DENSE_POOL)

    eval_qids = [q["qid"] for q in queries if q["qid"] in qrels]

    b_per, b_ndcg, b_mrr, b_rec = score_system(bm25_r, qrels, eval_qids, k=10)
    d_per, d_ndcg, d_mrr, d_rec = score_system(dense_r, qrels, eval_qids, k=10)

    print(f"BM25 vs Exact Dense on unified BM25 U Dense pool ({len(eval_qids)} queries, 301 qrels)\n")
    print(f"{'qid':<5} {'category':<17} | {'BM25 nDCG':>9} {'Dense nDCG':>10} {'delta':>7} | {'BM25 rec':>8} {'Dense rec':>9}")
    print("-" * 79)

    by_cat: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for qid in eval_qids:
        bn, _, br = b_per[qid]
        dn, _, dr = d_per[qid]
        cat = q_meta[qid].get("category", "")
        by_cat[cat].append((bn, dn, br, dr))
        print(f"{qid:<5} {cat:<17} | {bn:9.3f} {dn:10.3f} {dn - bn:+7.3f} | {br:8.3f} {dr:9.3f}")

    print("-" * 79)
    print(f"{'MEAN':<23} | {b_ndcg:9.3f} {d_ndcg:10.3f} {d_ndcg - b_ndcg:+7.3f} | {b_rec:8.3f} {d_rec:9.3f}")
    print(f"{'MRR':<23} | {b_mrr:9.3f} {d_mrr:10.3f} {d_mrr - b_mrr:+7.3f}")

    print("\nBy category (mean nDCG@10):")
    for cat, vals in sorted(by_cat.items()):
        bn = sum(v[0] for v in vals) / len(vals)
        dn = sum(v[1] for v in vals) / len(vals)
        print(f"  {cat:<17} (n={len(vals)})  BM25={bn:.3f}  Dense={dn:.3f}  delta={dn - bn:+.3f}")

    print(f"\nPool overlap check: {sum(len(set(bm25_r[q][:10]) & set(dense_r[q][:10])) for q in eval_qids)} / {len(eval_qids)*10} shared docs")


if __name__ == "__main__":
    main()
