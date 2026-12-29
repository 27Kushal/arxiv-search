"""Benchmark exact dense cosine search over 380k papers and save eval/pool_dense.jsonl.

Run from repo root:
    python scripts/bench_dense.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.dense import DenseIndex, load_query_embeddings, load_sharded_embeddings

DATA_PATH = Path("data/papers.jsonl")
EMB_DIR = Path("data/embeddings")
QUERIES_PATH = Path("eval/queries.jsonl")
QRELS_PATH = Path("eval/qrels.jsonl")
POOL_OUT = Path("eval/pool_dense.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    print("Loading sharded embeddings...", flush=True)
    t0 = time.perf_counter()
    doc_embs, paper_ids = load_sharded_embeddings(EMB_DIR)
    q_embs, qids = load_query_embeddings(EMB_DIR)
    idx = DenseIndex(doc_embs)
    load_s = time.perf_counter() - t0
    print(f"  Loaded & normalized {idx.n_docs:,} x {idx.dim} float32 in {load_s:.2f} s "
          f"({idx.embeddings.nbytes / (1024**2):.0f} MiB RAM)", flush=True)

    queries = load_jsonl(QUERIES_PATH)
    q_meta = {q["qid"]: q for q in queries}
    q_vec_by_id = dict(zip(qids, q_embs))

    # --- Warmup + latency benchmark (8 representative queries x 25 runs) ---
    bench_qids = ["q001", "q002", "q004", "q005", "q007", "q022", "q023", "q025"]
    idx.search(q_vec_by_id["q001"], k=10)  # warmup BLAS

    print("\nSearching exact cosine (25 runs per query)...", flush=True)
    all_times = []
    for qid in bench_qids:
        times = []
        for _ in range(25):
            t0 = time.perf_counter()
            idx.search(q_vec_by_id[qid], k=10)
            times.append((time.perf_counter() - t0) * 1000)
        p50 = statistics.median(times)
        p95 = statistics.quantiles(times, n=20)[18]
        all_times.extend(times)
        print(f"  {p50:5.1f} ms p50  {p95:5.1f} ms p95   {qid}: {q_meta[qid]['query']}")

    print(f"\nOverall p50: {statistics.median(all_times):.1f} ms   "
          f"p95: {statistics.quantiles(all_times, n=20)[18]:.1f} ms")

    # --- Pool top-10 for all 40 queries ---
    print("\nLoading paper titles/abstracts for pool...", flush=True)
    papers = load_jsonl(DATA_PATH)
    if len(papers) != idx.n_docs or papers[0]["id"] != paper_ids[0] or papers[-1]["id"] != paper_ids[-1]:
        raise ValueError("data/papers.jsonl does not match data/embeddings/paper_ids.txt!")

    existing_qrels = {(r["qid"], r["paper_id"]) for r in load_jsonl(QRELS_PATH)} if QRELS_PATH.exists() else set()
    labeled_qids = {qid for qid, _ in existing_qrels}

    POOL_OUT.parent.mkdir(parents=True, exist_ok=True)
    new_in_labeled = 0
    total = 0
    top5_preview = {}
    with POOL_OUT.open("w", encoding="utf-8") as out:
        for q in queries:
            qid = q["qid"]
            hits = idx.search(q_vec_by_id[qid], k=10)
            if qid in {"q001", "q022", "q023"}:
                top5_preview[qid] = [(score, papers[doc_id]["title"]) for doc_id, score in hits[:5]]
            for rank, (doc_id, score) in enumerate(hits, start=1):
                p = papers[doc_id]
                if qid in labeled_qids and (qid, p["id"]) not in existing_qrels:
                    new_in_labeled += 1
                rec = {
                    "qid": qid,
                    "query": q["query"],
                    "difficulty": q.get("difficulty", ""),
                    "category": q.get("category", ""),
                    "rank": rank,
                    "score": round(score, 4),
                    "paper_id": p["id"],
                    "categories": p.get("categories", ""),
                    "title": p["title"],
                    "abstract": p["abstract"],
                    "source": "dense",
                }
                out.write(json.dumps(rec) + "\n")
                total += 1

    print(f"Wrote {total} candidate pairs to {POOL_OUT}")
    print(f"New unlabeled pairs inside the {len(labeled_qids)} already-labeled queries: {new_in_labeled}")

    print("\n--- Sanity check: dense top-5 results ---")
    for qid in ["q001", "q022", "q023"]:
        print(f"\n{qid}: {q_meta[qid]['query']}")
        for score, title in top5_preview[qid]:
            print(f"  {score:.4f}  {title}")


if __name__ == "__main__":
    main()
