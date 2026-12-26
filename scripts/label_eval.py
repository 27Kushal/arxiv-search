"""Pool BM25 candidates for eval queries and interactively label relevance (0/1/2).

Run from repo root:
    python scripts/label_eval.py pool --k 10
    python scripts/label_eval.py label
    python scripts/label_eval.py label --limit 20
"""
import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from search.bm25 import BM25

DATA_PATH = Path("data/papers.jsonl")
QUERIES_PATH = Path("eval/queries.jsonl")
POOL_PATH = Path("eval/pool_bm25.jsonl")
QRELS_PATH = Path("eval/qrels.jsonl")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_pool(args: argparse.Namespace) -> None:
    queries = load_jsonl(args.queries)
    print(f"Loaded {len(queries)} queries from {args.queries}", flush=True)

    print(f"Loading papers from {args.data}...", flush=True)
    papers = load_jsonl(args.data)
    texts = [p["title"] + ". " + p["abstract"] for p in papers]
    print(f"  {len(papers):,} papers loaded", flush=True)

    print("Building BM25 index...", flush=True)
    t0 = time.perf_counter()
    bm25 = BM25()
    bm25.fit(texts)
    print(f"  Built in {time.perf_counter() - t0:.2f} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    empty_queries = []
    with args.out.open("w", encoding="utf-8") as out:
        for q in queries:
            hits = bm25.search(q["query"], k=args.k)
            if not hits:
                empty_queries.append((q["qid"], q["query"]))
            for rank, (doc_id, score) in enumerate(hits, start=1):
                p = papers[doc_id]
                record = {
                    "qid": q["qid"],
                    "query": q["query"],
                    "difficulty": q.get("difficulty", ""),
                    "category": q.get("category", ""),
                    "rank": rank,
                    "score": round(score, 4),
                    "paper_id": p["id"],
                    "categories": p.get("categories", ""),
                    "title": p["title"],
                    "abstract": p["abstract"],
                    "source": "bm25",
                }
                out.write(json.dumps(record) + "\n")
                total += 1

    print(f"Wrote {total} candidate pairs to {args.out}")
    if empty_queries:
        print(f"WARNING: {len(empty_queries)} queries returned 0 results:")
        for qid, text in empty_queries:
            print(f"  {qid}: {text}")


def load_existing_qrels(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(r["qid"], r["paper_id"]) for r in load_jsonl(path)}


def print_candidate(item: dict, idx: int, total: int, full_abstract: bool) -> None:
    print("\n" + "=" * 78)
    meta = f"[{idx}/{total}] {item['qid']}"
    if item.get("category"):
        meta += f"  ({item['category']}, {item.get('difficulty', '')})"
    print(meta)
    print(f"QUERY : {item['query']}")
    print("-" * 78)
    print(f"TITLE : {item['title']}")
    print(f"ID    : {item['paper_id']}   cats: {item.get('categories', '')}   "
          f"bm25 rank #{item['rank']} (score {item['score']:.2f})")

    abstract = " ".join(item["abstract"].split())
    if not full_abstract and len(abstract) > 650:
        abstract = abstract[:650].rsplit(" ", 1)[0] + " ... [press f for full]"
    print()
    for line in textwrap.wrap(abstract, width=78):
        print(line)


def cmd_label(args: argparse.Namespace) -> None:
    pool = load_jsonl(args.pool)
    done = load_existing_qrels(args.qrels)

    wanted_qids = set(args.qids.split(",")) if args.qids else None
    todo = [
        item for item in pool
        if (item["qid"], item["paper_id"]) not in done
        and (wanted_qids is None or item["qid"] in wanted_qids)
    ]

    if not todo:
        print("Nothing left to label for this pool/filter.")
        return

    if args.limit is not None:
        todo = todo[: args.limit]

    print(f"Already labeled: {len(done)} pairs. Remaining in this session: {len(todo)}.")
    args.qrels.parent.mkdir(parents=True, exist_ok=True)

    labeled_now = 0
    with args.qrels.open("a", encoding="utf-8") as out:
        for i, item in enumerate(todo, start=1):
            full_abstract = False
            while True:
                print_candidate(item, i, len(todo), full_abstract=full_abstract)
                raw = input(
                    "\nLabel [0=irrelevant, 1=partial, 2=highly, f=full, s=skip, q=quit]: "
                ).strip().lower()

                if raw == "f":
                    full_abstract = True
                    continue
                if raw == "s":
                    break
                if raw == "q":
                    print(f"Saved {labeled_now} new labels to {args.qrels}. Exiting.")
                    return
                if raw in {"0", "1", "2"}:
                    rec = {
                        "qid": item["qid"],
                        "paper_id": item["paper_id"],
                        "rel": int(raw),
                        "source": item.get("source", "bm25"),
                    }
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    labeled_now += 1
                    break
                print("Invalid input — enter 0, 1, 2, f, s, or q.")

    print(f"\nDone. Saved {labeled_now} new labels to {args.qrels}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pool = sub.add_parser("pool", help="Run BM25 on eval queries and write candidate pool.")
    p_pool.add_argument("--data", type=Path, default=DATA_PATH)
    p_pool.add_argument("--queries", type=Path, default=QUERIES_PATH)
    p_pool.add_argument("--out", type=Path, default=POOL_PATH)
    p_pool.add_argument("--k", type=int, default=10)
    p_pool.set_defaults(func=cmd_pool)

    p_label = sub.add_parser("label", help="Interactively label pooled candidates (0/1/2).")
    p_label.add_argument("--pool", type=Path, default=POOL_PATH)
    p_label.add_argument("--qrels", type=Path, default=QRELS_PATH)
    p_label.add_argument("--qids", type=str, default=None, help="Comma-separated qid filter.")
    p_label.add_argument("--limit", type=int, default=None, help="Max pairs to label now.")
    p_label.set_defaults(func=cmd_label)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
