# arxiv-search

A hybrid search engine over ~380,000 arXiv papers in cs.LG and cs.CL.

Built from scratch as a learning project. Every component is implemented by hand;
third-party libraries are used only for comparison and testing.

## Components (status)

| Component | Status |
|---|---|
| BM25 inverted index | done |
| Evaluation harness (nDCG@10, MRR, recall@k) | done (unified BM25 ∪ Dense pool; 16/40 queries, 301 pairs) |
| Dense vector retrieval (`bge-small-en-v1.5`) | done (exact NumPy cosine; 380k fp16 shards) |
| HNSW approximate nearest-neighbour index | not started |
| Hybrid fusion (RRF + weighted) | not started |
| Cross-encoder reranker | not started |
| FastAPI service | not started |
| Docker + GitHub Actions CI | not started |

## Setup

Requires Python 3.13. Uses a venv.

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Data file (`data/papers.jsonl`, ~512 MB, gitignored) must be obtained separately.
Run `prepare_data.py` against the Kaggle arXiv metadata dump, or download a pre-filtered
copy if one has been shared.

## Running the tests

From the repo root:

```
pytest -q
```

Expected: 20 passed (7 BM25 + 6 dense + 7 evaluation metrics).

## Running evaluation (BM25 baseline)

```
python scripts/label_eval.py pool --k 10   # generate eval/pool_bm25.jsonl (gitignored)
python scripts/eval_bm25.py                # score saved pool against eval/qrels.jsonl
```

On the 16 labeled queries (160 pairs: 8 human, 152 LLM silver; BM25-only pool), BM25 scores
`nDCG@10 = 0.916` and `MRR = 0.950`, dropping to `nDCG@10 = 0.757` on `conceptual` queries
(`q023`: `0.401`). `recall@10 = 1.000` is a pooling-bias artifact because every labeled
document came from BM25's own top-10.

## Running BM25 search

```
python src/search/bm25.py
```

Loads all 380k papers, builds the index (~16s), then prints top-5 results for two
example queries.

## Performance (BM25 baseline, CPU only, 380k papers)

Measured on a MacBook, Python 3.13.7, 2026-10-12.

| Metric | Value |
|---|---|
| Index build time | 16.17 s |
| Unique terms in index | 284,837 |
| Query latency p50 (8-query average) | 113.9 ms |
| Query latency p95 (8-query average) | 199.0 ms |

Latency varies by query. Specific term queries ("kv cache compression") run in ~3 ms.
Queries with common words ("reinforcement learning from human feedback") run at ~200 ms
because high-frequency terms have very large posting lists.

## Known failure cases / limitations (as of Phase 1)

- No semantic understanding. Searching "LoRA" will not find papers that only say
  "low-rank adaptation" and never use the abbreviation.
- No stopword filtering. Common words ("from", "learning") slow down queries
  significantly without improving ranking quality.
- Scores are not comparable across queries. A score of 31 for one query and 27 for
  another does not mean the first result is more relevant.
- Index is in-memory only. Rebuilding on every restart takes ~16s.

## Ablation table

Unified BM25 ∪ Dense pool (`16` queries, `301` qrels: `8` human, `293` LLM silver).
Latency measured on MacBook CPU, Python 3.13.7 (dense latency uses precomputed query embeddings).

| System | nDCG@10 | MRR | recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| BM25 (pure Python) | 0.789 | 0.950 | 0.518 | 113.9 | 199.0 |
| Exact dense (`bge-small-en-v1.5`, NumPy) | 0.820 | 0.969 | 0.560 | 10.5 | 11.8 |
| HNSW (Phase 4) | — | — | — | — | — |
| Hybrid fusion — RRF / weighted (Phase 5) | — | — | — | — | — |
| Hybrid + cross-encoder reranker (Phase 5) | — | — | — | — | — |
