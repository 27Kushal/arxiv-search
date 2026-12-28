"""Embed arXiv papers and eval queries into chunked float16 shards (run on Kaggle GPU).

Why chunked shards?
    380,128 x 384 x 2 bytes (float16) ~= 278 MiB total -> 8 files of ~35 MiB each.
    Small shards download reliably from Kaggle and let interrupted runs resume.

Example (Kaggle notebook cell):
    !pip install -q sentence-transformers
    !python embed_kaggle.py \
        --papers /kaggle/input/YOUR-DATASET/papers.jsonl \
        --queries /kaggle/input/YOUR-DATASET/queries.jsonl \
        --out-dir /kaggle/working/embeddings \
        --batch-size 256

Smoke test first (takes a few seconds):
    !python embed_kaggle.py --papers ... --queries ... --out-dir /tmp/emb_test --limit 512
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    """Write via a temp file handle (avoids np.save auto-appending .npy)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, array)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=Path, default=Path("data/papers.jsonl"))
    parser.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--query-prefix", type=str, default=BGE_QUERY_PREFIX,
                        help="Prepended to queries only. Set '' for models without one.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--limit", type=int, default=None,
                        help="Embed only the first N papers (for smoke tests).")
    args = parser.parse_args()

    # Imported here so `--help` works without torch / sentence-transformers installed.
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name})", flush=True)
    if device == "cpu":
        print("WARNING: Running on CPU. Full 380k papers will be very slow — use Kaggle GPU.")

    print(f"Loading model: {args.model}", flush=True)
    model = SentenceTransformer(args.model, device=device)
    if device == "cuda":
        model = model.half()  # fp16 inference cuts VRAM and speeds up T4/P100
    dim = model.get_sentence_embedding_dimension()
    max_seq = model.max_seq_length
    print(f"  dim={dim}, max_seq_length={max_seq}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load papers and write ID manifest in exact row order.
    print(f"Loading papers from {args.papers}...", flush=True)
    papers = load_jsonl(args.papers, limit=args.limit)
    n_docs = len(papers)
    print(f"  {n_docs:,} papers loaded", flush=True)

    ids_path = args.out_dir / "paper_ids.txt"
    with ids_path.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(p["id"] + "\n")

    # 2. Embed documents in resumable float16 shards.
    n_shards = math.ceil(n_docs / args.shard_size)
    shard_info = []
    t_total = time.perf_counter()

    for shard_idx in range(n_shards):
        start = shard_idx * args.shard_size
        end = min(start + args.shard_size, n_docs)
        expected_rows = end - start
        shard_name = f"docs_{shard_idx:03d}.npy"
        shard_path = args.out_dir / shard_name

        # Resume check: skip shard only if it exists with the exact expected shape & dtype.
        if shard_path.exists():
            existing = np.load(shard_path, mmap_mode="r")
            if existing.shape == (expected_rows, dim) and existing.dtype == np.float16:
                print(f"[{shard_idx + 1}/{n_shards}] Skipping {shard_name} (already complete)", flush=True)
                shard_info.append({"file": shard_name, "start": start, "end": end, "rows": expected_rows})
                continue
            print(f"[{shard_idx + 1}/{n_shards}] Overwriting mismatched {shard_name} ({existing.shape})", flush=True)

        texts = [p["title"] + ". " + p["abstract"] for p in papers[start:end]]
        t0 = time.perf_counter()
        embs = model.encode(
            texts,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        embs_fp16 = embs.astype(np.float16)
        save_npy_atomic(shard_path, embs_fp16)

        dt = time.perf_counter() - t0
        rate = expected_rows / max(dt, 1e-6)
        mb = shard_path.stat().st_size / (1024 * 1024)
        print(f"[{shard_idx + 1}/{n_shards}] Saved {shard_name} "
              f"({expected_rows:,} rows, {mb:.1f} MiB, {dt:.1f}s, {rate:.0f} docs/s)", flush=True)
        shard_info.append({"file": shard_name, "start": start, "end": end, "rows": expected_rows})

    build_s = time.perf_counter() - t_total

    # 3. Embed eval queries in the same run (saves installing PyTorch locally for now).
    queries = load_jsonl(args.queries)
    q_texts = [args.query_prefix + q["query"] for q in queries]
    q_embs = model.encode(
        q_texts,
        batch_size=args.batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    save_npy_atomic(args.out_dir / "query_embeddings.npy", q_embs)
    with (args.out_dir / "query_ids.txt").open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(q["qid"] + "\n")
    print(f"Saved query_embeddings.npy ({len(queries)} queries, float32)", flush=True)

    # 4. Write metadata manifest for downstream verification.
    meta = {
        "model": args.model,
        "query_prefix": args.query_prefix,
        "dim": dim,
        "max_seq_length": max_seq,
        "n_docs": n_docs,
        "n_queries": len(queries),
        "doc_dtype": "float16",
        "query_dtype": "float32",
        "normalized": True,
        "text_format": "title + '. ' + abstract",
        "shard_size": args.shard_size,
        "shards": shard_info,
        "device": gpu_name,
        "build_seconds": round(build_s, 2),
    }
    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {build_s:.1f}s. Manifest written to {meta_path}")


if __name__ == "__main__":
    main()
