"""Evaluate BM25 rankings against eval/qrels.jsonl using src/search/eval_metrics.py.

Run from repo root:
    python scripts/eval_bm25.py                  # scores the saved pool (instant)
    python scripts/eval_bm25.py --rebuild        # rebuilds BM25 from data/papers.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.eval_metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k, reciprocal_rank

QUERIES_PATH = Path("eval/queries.jsonl")
QRELS_PATH = Path("eval/qrels.jsonl")
POOL_PATH = Path("eval/pool_bm25.jsonl")
DATA_PATH = Path("data/papers.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in load_jsonl(path):
        qrels[row["qid"]][row["paper_id"]] = row["rel"]
    return qrels


def get_rankings_from_pool(pool_path: Path) -> dict[str, list[str]]:
    by_qid: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in load_jsonl(pool_path):
        by_qid[row["qid"]].append((row["rank"], row["paper_id"]))
    return {
        qid: [pid for _, pid in sorted(items)]
        for qid, items in by_qid.items()
    }


def get_rankings_rebuilt(queries: list[dict], data_path: Path, k: int) -> dict[str, list[str]]:
    from search.bm25 import BM25

    print(f"Loading papers from {data_path}...", flush=True)
    papers = load_jsonl(data_path)
    texts = [p["title"] + ". " + p["abstract"] for p in papers]
    bm25 = BM25()
    bm25.fit(texts)

    rankings = {}
    for q in queries:
        hits = bm25.search(q["query"], k=k)
        rankings[q["qid"]] = [papers[doc_id]["id"] for doc_id, _ in hits]
    return rankings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild BM25 index instead of reading eval/pool_bm25.jsonl.")
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--qrels", type=Path, default=QRELS_PATH)
    parser.add_argument("--pool", type=Path, default=POOL_PATH)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    queries = load_jsonl(args.queries)
    qrels = load_qrels(args.qrels)
    q_meta = {q["qid"]: q for q in queries}

    if args.rebuild:
        rankings = get_rankings_rebuilt(queries, args.data, args.k)
        source_label = "rebuilt BM25 index"
    else:
        rankings = get_rankings_from_pool(args.pool)
        source_label = str(args.pool)

    # Evaluate only queries that have qrels
    eval_qids = [q["qid"] for q in queries if q["qid"] in qrels]

    print(f"BM25 evaluation (k={args.k}, source={source_label}, queries={len(eval_qids)})\n")
    print(f"{'qid':<5} {'category':<17} {'diff':<7} {'nDCG@10':>8} {'RR':>7} {'rec@10':>7}  labels(2/1/0)")
    print("-" * 70)

    ndcgs, recalls, all_rels = [], [], []
    by_cat: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    for qid in eval_qids:
        rel_map = qrels[qid]
        retrieved = rankings.get(qid, [])[: args.k]
        rels = [rel_map.get(pid, 0) for pid in retrieved]
        ideal_rels = list(rel_map.values())

        n = ndcg_at_k(rels, ideal_rels, k=args.k)
        rr = reciprocal_rank(rels)
        rec = recall_at_k(retrieved, rel_map, k=args.k)

        ndcgs.append(n)
        recalls.append(rec)
        all_rels.append(rels)

        cat = q_meta[qid].get("category", "")
        diff = q_meta[qid].get("difficulty", "")
        by_cat[cat].append((n, rr, rec))

        c2 = sum(1 for r in rel_map.values() if r == 2)
        c1 = sum(1 for r in rel_map.values() if r == 1)
        c0 = sum(1 for r in rel_map.values() if r == 0)
        print(f"{qid:<5} {cat:<17} {diff:<7} {n:8.3f} {rr:7.3f} {rec:7.3f}  {c2}/{c1}/{c0}")

    mrr = mean_reciprocal_rank(all_rels)
    print("-" * 70)
    print(f"{'MEAN':<31} {sum(ndcgs)/len(ndcgs):8.3f} {mrr:7.3f} {sum(recalls)/len(recalls):7.3f}")

    print("\nBy category:")
    for cat, vals in sorted(by_cat.items()):
        avg_n = sum(v[0] for v in vals) / len(vals)
        avg_rr = sum(v[1] for v in vals) / len(vals)
        avg_r = sum(v[2] for v in vals) / len(vals)
        print(f"  {cat:<17} (n={len(vals)})  nDCG@10={avg_n:.3f}  MRR={avg_rr:.3f}  rec@10={avg_r:.3f}")

    print("\nNOTE: Pool contains ONLY BM25 top-10 candidates (silver LLM labels: 152/160).")
    print("      recall@10 == 1.000 is an artifact of BM25-only pooling bias, not true recall.")
    print("      True cross-system comparison begins in Phase 3 when dense hits join the pool.")


if __name__ == "__main__":
    main()
