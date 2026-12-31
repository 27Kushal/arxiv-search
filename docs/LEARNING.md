# Learning Notes — arxiv-search

> Written by the student after each phase. Reviewed by the mentor.
> Each section: plain-language concept explanation, key trade-offs, quiz answers.

---

## Phase 0 — Repo hygiene

### Concepts

**Virtual environment:** An isolated copy of Python and its packages that lives inside your
project folder. When you `pip install` inside it, packages go there — not into the system
Python. This means different projects can have different versions of the same library without
clashing.

**`sys.path`:** Python's module search list. When you write `import foo`, Python walks this
list of directories and looks for a folder or file named `foo`. You can prepend directories
to it at runtime to make imports work without a build/install step.

**`.gitkeep`:** A git convention — an empty file placed inside a directory you want git to
track, because git doesn't track empty directories. The name is just human-readable
convention; it has no special meaning to git.

---

### Quiz answers

**Q1. Why two requirements files (`requirements.txt` vs `requirements-dev.txt`) instead
of one? What breaks if you mix them?**

Two audiences for the code:
- A **developer** (or CI server) needs pytest, rank_bm25, and other tools to *work on* the code.
- A **production server** only needs to *run* the application — it has no use for test tools.

If you mix them into one file and install everything in production:
1. **Image bloat** — numpy (~20 MB, pulled in by rank_bm25) ships in the Docker image for no reason.
2. **Security** — every extra package is a potential vulnerability surface.
3. **Clarity** — someone reading requirements.txt six months later can't tell if rank_bm25
   is a runtime dependency or a leftover test tool.

Pattern: `requirements.txt` = "run the app". `requirements-dev.txt` = "work on the app".
Dockerfile installs only `requirements.txt`. CI installs both.

---

**Q2. Why `data/*` + `!data/.gitkeep` instead of just `data/`? What would break?**

Git doesn't track directories — it tracks *files*. A directory only appears in a clone if it
contains at least one tracked file.

- `data/` in .gitignore → git ignores the entire directory including any file inside it. A
  fresh clone has no `data/` folder at all. Any script that writes to `data/papers.jsonl`
  fails immediately with `FileNotFoundError` because the parent directory doesn't exist.

- `data/*` → ignores all *contents* of data/, but not the directory concept itself.
  `!data/.gitkeep` un-ignores that one empty file. Git sees one tracked file → creates the
  directory on clone. Scripts can write into it without needing to call `mkdir` themselves.

`.gitkeep` is just an empty file. Any tracked file inside `data/` would work; the name is
a convention that signals intent.

---

**Q3. How does pytest find `src/search/bm25.py` without `src/__init__.py`? What is that
line 9 doing, and why is it the right approach here?**

Line 9 of `tests/test_bm25.py`:
```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
```

Step by step:
- `__file__` → absolute path of the test file, e.g. `.../arxiv-search/tests/test_bm25.py`
- `.parents[1]` → go up two levels to the repo root (parents[0] = tests/, parents[1] = repo root)
- `/ "src"` → append "src", giving `.../arxiv-search/src`
- `sys.path.insert(0, ...)` → prepend that path to Python's module search list

Now when Python sees `from search.bm25 import BM25`, it looks inside `src/` first, finds
`src/search/` (which has `__init__.py`, making it a proper package), and imports successfully.

`src/` itself doesn't need `__init__.py` because it's not being imported as a package —
it's just a root directory that Python searches for packages inside.

Why this approach and not `pip install -e .`? The repo has no `pyproject.toml` yet, so it
isn't an installable package. The sys.path trick is zero-config for now. Downside: you must
run pytest from the repo root. When we add a build file later, we'll switch to an editable
install and remove this line.

---

### Key trade-offs

| Choice | Trade-off |
|---|---|
| sys.path manipulation | Simple now, but fragile — only works from repo root. Replace with editable install when adding pyproject.toml. |
| Two requirements files | Slightly more to maintain; worth it for build reproducibility and clear intent. |
| `.gitkeep` pattern | Conventional, not standard — some projects use `mkdir -p` in Makefiles instead. Either works. |

---

## Phase 1 — BM25 from scratch

### Concepts

**Inverted index:** A data structure that maps each term to the list of documents that
contain it. Built once during `fit()`; queried at search time. The core idea: instead of
scanning every document per query, you only look at the documents that contain your query
terms. If "hnswlib" appears in 30 documents, a query for "hnswlib" touches exactly 30
document entries — not 380,128.

Structure: `index["hnswlib"] = [(doc_id_1, tf_1), (doc_id_2, tf_2), ...]`
Each tuple is: which document, and how many times the term appears there.

**Term frequency (TF):** How many times a query term appears in a document.
Raw TF has diminishing returns: a term appearing 10× is informative, but not 10× more
informative than appearing once. BM25 applies a saturation function to control this.

**Inverse document frequency (IDF):** A measure of how rare (and therefore informative)
a term is across the whole corpus. Formula:

    idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

Where N = total documents, df(t) = documents containing term t.
- High df (common word like "learning") → small IDF → contributes little to score
- Low df (rare word like "hnswlib") → large IDF → contributes a lot to score

**BM25 score:** For each query term, the score contribution to a document is:

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl/avgdl))

Where dl = document length, avgdl = average document length across corpus.
k1 (default 1.5) controls TF saturation. b (default 0.75) controls length normalisation.

The total document score = sum of contributions across all query terms.

**Stopwords:** Very common words (the, from, in, of) that appear in nearly every document.
Their IDF is near zero so they barely affect scores — but their posting lists are enormous,
so walking them wastes time. Not filtered yet; flagged as a known bottleneck.

---

### Quiz answers

**Q1. Why does `idf("learning")` return a small number while `idf("hnswlib")` returns a
large number? What does that mean for scoring?**

IDF formula: `log(1 + (N - df + 0.5) / (df + 0.5))`

"learning" appears in ~200,000 of 380,128 papers (df = 200k):
  → (380128 - 200000 + 0.5) / (200000 + 0.5) ≈ 0.9 → log(1.9) ≈ 0.64

"hnswlib" appears in ~30 papers (df = 30):
  → (380128 - 30 + 0.5) / (30 + 0.5) ≈ 12463 → log(12464) ≈ 9.43

IDF is a multiplier in the BM25 formula. "hnswlib" appearing once in a document pushes
the score up by ~9.43 × (TF component). "learning" appearing 20 times pushes the score
up by only ~0.64 × (TF component). Rare words that are specific to a topic dominate
the score; common words that appear everywhere contribute almost nothing.

Interview version: "IDF measures how surprising it is to find a word. Surprising = specific
= informative. Unsurprising = universal = tells you nothing about this document."

---

**Q2. What changes if you set `b = 0`? Would a long survey unfairly outrank a short abstract?**

The BM25 TF denominator is:
  tf + k1 * (1 - b + b * dl/avgdl)

With b = 0:
  tf + k1 * (1 - 0 + 0 * dl/avgdl) = tf + k1

The dl/avgdl term disappears. Document length is no longer in the formula.

Two documents both containing "attention" twice:
- Doc A: 50-word abstract. Density: 4% of tokens.
- Doc B: 5,000-word survey. Density: 0.04% of tokens.

With b=0 they score identically — but Doc A is clearly more focused on "attention".

With b=0.75: Doc B's large dl makes its denominator larger, reducing its TF component.
Doc A (shorter, more focused) gets the higher score. This is the correct behaviour.

Why not b=1.0? Full normalisation assumes all documents should be the same length. That's
too aggressive — a long paper may cover the topic deeply, not just be padded. b=0.75 is
a partial penalty: empirically tuned to work well across many corpora.

---

**Q3. How many redundant `idf()` calls did hoisting save for "reinforcement learning from
human feedback"?**

The query has 5 terms. Approximate df values:
- reinforcement: ~80,000 docs
- learning: ~200,000 docs
- from: ~300,000 docs
- human: ~60,000 docs
- feedback: ~40,000 docs

Without hoisting: idf() is called inside the inner loop, once per posting entry.
Total calls = 80k + 200k + 300k + 60k + 40k = 680,000 idf() calls for one query.

With hoisting: idf() called once per term, before the inner loop.
Total calls = 5.

Redundant calls eliminated: ~679,995 — for one query. Each call does a dict lookup
and a math.log(). This is why the placement of one line matters: same logic,
dramatically different performance. The p95 latency of 200ms for this query is still
high; this optimisation was necessary, not sufficient.

---

### Key trade-offs

| Choice | Trade-off |
|---|---|
| Inverted index | O(df) per query term instead of O(N). Fast for rare terms, slow for common ones. |
| No stopword filter (baseline) | Simpler code, easier to measure. Common words dominate latency at p95. |
| b=0.75 (default) | Partial length normalisation. Standard across literature; we haven't tuned it for this corpus yet. |
| k1=1.5 (default) | TF saturation. Same — untested on this corpus. Tuning these is Phase 5 work. |
| idf hoisted out of inner loop | ~680k fewer function calls per query. Correctness unchanged. Always do this. |

---

## Phase 2 — Evaluation harness

### Concepts

**Graded relevance labels (`0 / 1 / 2`):** Instead of only "relevant / not relevant", each
`(query, paper)` pair gets a score: `0` = irrelevant, `1` = partially relevant, `2` = highly
relevant. Graded labels let nDCG reward putting *great* papers above *okay* papers, while
MRR and recall@k simplify them to binary (`rel >= 1` counts as relevant).

**DCG@k (Discounted Cumulative Gain):** Adds up each result's reward in the top `k`, shrinking
rewards further down the list because users pay less attention to lower ranks:

    DCG@k = sum_{i=1}^{k} (2**rel_i - 1) / log2(i + 1)

**nDCG@k (Normalized DCG):** Divides actual `DCG@k` by the best possible `DCG@k` (`IDCG@k`),
putting every query on a fair `0.0` to `1.0` scale regardless of how many relevant papers exist.

**MRR (Mean Reciprocal Rank):** For each query, take `1 / rank` of the *first* relevant hit
(`0.0` if none). Average across queries. Good for "did I find at least one right paper fast?",
blind to everything after the first hit.

**recall@k:** Of all *known* relevant papers (`rel >= 1`) in `qrels`, what fraction showed
up inside the top `k` results?

**Pooling bias:** When you only label candidates returned by one retriever (BM25), any
relevant paper that BM25 missed is never labeled and stays invisible. That inflates BM25's
apparent `nDCG@10` and turns `recall@10` into a meaningless `1.000`.

**Silver vs gold labels:** Labels assigned by an LLM (`"judge": "llm"`) are *silver* labels —
useful and fast for scaling, but noisier than human (*gold*) labels. Recording provenance lets
you be honest about what was measured and spot-check borderline cases.

---

### Quiz answers

**Q1. Why did `recall@10` equal `1.000` on every single query — even `q023`, where 8 out of
10 results were irrelevant? How will Phase 3 fix this?**

Look at `q023` (*"teaching small models by imitating bigger ones"*):
- Out of BM25's top 10, `8` papers were labeled `0`, `1` was labeled `1`, and `1` was labeled `2`.
- So `eval/qrels.jsonl` only knows **2 relevant papers** for `q023` — and *both* of them came
  from BM25's own top-10!
- When we compute `recall@10 = hits / len(relevant)`, we get `2 / 2 = 1.000`.

The exact same thing happens on every query because our pool *only* contains BM25's top-10.
Every paper BM25 missed (for instance, classic knowledge-distillation papers that don't use
the word "teaching" or "imitating") is unlabeled, so `recall@10` cannot see them.

**How Phase 3 fixes this:** When we add dense vector retrieval, we take the **union** of
BM25's top-10 and dense's top-10 for each query and label the newly discovered papers.
Now suppose dense finds 8 distillation papers that BM25 missed (`rel = 2`). Suddenly
`q023` has `10` known relevant papers instead of `2`:
- BM25 `recall@10` drops from `1.000` to `2 / 10 = 0.200`.
- Dense `recall@10` jumps to `8 / 10 = 0.800`.

Interview version: "Offline recall is only meaningful over a multi-system pooled judgment
set. If you pool from a single retriever, you guarantee that retriever scores 100% recall
on its own blind spots."

---

**Q2. In `ndcg_at_k(rels, ideal_rels, k=10)`, what breaks if you accidentally pass `rels`
instead of `ideal_rels` when computing `idcg`?**

Suppose `eval/qrels.jsonl` knows **2** highly relevant papers for a query (`ideal_rels = [2, 2]`),
and your search engine only finds **1** of them, placing it at rank #1 (`rels = [2, 0]`).

- **Wrong (`idcg` from `rels = [2, 0]`):**
  - `DCG = 3.0 / log2(2) = 3.0`
  - `IDCG = DCG([2, 0]) = 3.0`
  - `nDCG = 3.0 / 3.0 = 1.000` — falsely claims a **perfect** ranking even though half the
    relevant papers are missing!

- **Right (`idcg` from `ideal_rels = [2, 2]`):**
  - `DCG = 3.0`
  - `IDCG = 3.0 + 3.0 / log2(3) ≈ 4.893`
  - `nDCG = 3.0 / 4.893 ≈ 0.613` — correctly penalizes the missing relevant document.

In short: sorting only the retrieved list measures *ordering quality of what you happened to
find*, completely ignoring *everything you missed*. That bug is invisible on a BM25-only pool
(where every known doc is in `rels`), and immediately breaks cross-system comparisons in Phase 3.

---

**Q3. Why does DCG use `(2 ** rel) - 1` instead of just `rel`, and why does the denominator
use `log2(i + 1)` instead of `log2(i)`?**

Two separate design reasons:

1. **Exponential gain `(2 ** rel) - 1`:**
   - `rel = 0` → `0` (irrelevant gives no credit)
   - `rel = 1` → `1` (partially relevant)
   - `rel = 2` → `3` (highly relevant — worth **3×** a partial hit, not just 2×)
   - `rel = 3` → `7` (if using a 0–3 scale)
   This strongly rewards ranking *exact* answers above *tangentially related* papers, which
   linear gain (`rel`) under-rewards. (A list of two `rel=1` docs beats one `rel=2` doc under
   some linear weights; exponential gain prevents that.)

2. **Rank discount `log2(i + 1)` instead of `log2(i)`:**
   - At rank `i = 1`, `log2(1) = 0`, which causes a `ZeroDivisionError`.
   - Adding `1` gives `log2(2) = 1.0`, so the rank-1 result gets **100% full credit** (divided
     by 1), rank 2 gets `1 / 1.58 ≈ 63%`, rank 4 gets `1 / 2.32 ≈ 43%`, and rank 10 gets
     `1 / 3.46 ≈ 29%`.
   - Using a *logarithm* (instead of `1 / i` like MRR) reflects real browsing: rank 1 vs rank 2
     matters a lot, while rank 9 vs rank 10 barely differs.

---

### Key trade-offs

| Choice | Trade-off |
|---|---|
| 16/40 queries labeled now | Fast to verify harness and expose BM25's conceptual failure (`q023`: 0.401). Remaining 24 queries saved for Phase 3 multi-system pooling. |
| LLM silver labels (`152/160`) | Saves hours of manual work; less authoritative than human gold labels. Always tag provenance (`"judge": "llm"`). |
| BM25-only pool (for now) | Exposes irrelevant hits inside top-10 (`q022`, `q023`), but cannot measure missed relevant docs (`recall@10 == 1.000`). Fixed in Phase 3. |
| Separate `ideal_rels` param | Slightly clunkier API than `ndcg(rels)`, but avoids silently inflating scores when a ranker misses known relevant papers. |
| Key qrels by `paper_id` | Survives dataset reshuffling (unlike raw integer `doc_id`). |

---

## Phase 3 — Dense vector retrieval

### Concepts

**Dense embeddings:** A neural encoder (here `BAAI/bge-small-en-v1.5`) maps a piece of text
to a fixed-length vector of real numbers (`384` floats). Texts with similar *meaning* land
close together in vector space even when they share zero words (e.g., *"teaching small models
by imitating bigger ones"* ≈ *"knowledge distillation"*).

**Cosine similarity = dot product (when normalized):** If every vector is scaled to length 1
(`l2_normalize`), then `cosine_similarity(d, q) = d · q`, ranging from `-1` (opposite) to `+1`
(identical). Matrix-vector multiply (`embeddings @ q`) computes exact similarity against all
380,128 papers in ~`10.5 ms` on CPU using NumPy BLAS.

**Query instruction prefix:** Retrieval models like BGE are asymmetric — queries get a
prefix (`"Represent this sentence for searching relevant passages: "`) while documents do
not. Mixing this up silently degrades retrieval quality.

**Single-system pool vs unified pool:** A *pool* is the set of candidate papers labeled in
`eval/qrels.jsonl`. A *BM25-only pool* only grades BM25's top-10 (so BM25 looks like `1.000`
recall). A *unified pool (`BM25 ∪ Dense`)* grades both retrievers' top-10s so misses by either
system are exposed in `IDCG` and the `recall@10` denominator.

**`np.argpartition`:** Selects the top-`k` indices in `O(N)` instead of sorting all `N` scores
in `O(N log N)`. Gotcha: the returned `k` indices are unsorted, so you must still sort those
`k` elements descending.

---

### Quiz answers

**Q1. Why did BM25 drop from `0.916` → `0.789` `nDCG@10` and `1.000` → `0.518` `recall@10`
without changing a single line of code?**

The answer key (`eval/qrels.jsonl`) expanded from `160` BM25-only pairs to `301` unified
(`BM25 ∪ Dense`) pairs, adding `141` papers BM25 never returned.
- `recall@10` dropped because `len(relevant)` grew to include relevant papers found only by
  Dense — exposing the ~48% BM25 missed.
- `nDCG@10` dropped because BM25's `DCG` stayed identical while `IDCG` grew once better
  (`rel=2`) papers found by Dense entered `ideal_rels`.
  Example — `q023`: Dense found 5 distillation papers BM25 missed, dropping BM25 from
  `0.401 → 0.153` `nDCG@10` and `1.000 → 0.286` (`2/7`) `recall@10`.

Interview version: "Offline metrics are only as honest as their judgment pool. Multi-system
pooling raises `IDCG` and the recall denominator, surfacing previously invisible misses."

---

**Q2. Why store `float16` on disk (~278 MiB), cast & re-normalize to `float32` in RAM
(~557 MiB), and use `np.argpartition` instead of `np.argsort`?**

1. **`float16` on disk (`380,128 × 384 × 2 bytes ≈ 278 MiB`, 8 shards × ~35 MiB):** halves
   download size vs `float32`, making Kaggle transfers fast and resumable.
2. **Cast + re-normalize to `float32` in RAM:** CPU BLAS matmul (`embeddings @ q`) is fast in
   `float32` (`10.5 ms` p50). Also, `model.half()` on Kaggle left tiny fp16 norm drift
   (measured `[0.9996, 1.0005]` for docs, `[0.99976, 1.00043]` for queries); re-normalizing
   in `float32` ensures `dot product == exact cosine similarity`.
3. **`np.argpartition` over `np.argsort`:** `argsort` sorts all `380,128` scores (`O(N log N)`)
   just to throw away `380,118`. `argpartition` finds the top-`k` in `O(N)`, then we sort only
   those `k=10` winners (`O(k log k)`).

---

**Q3. What failure modes does each retriever show (`q023` vs `q005`/`q024`), and why does
`19/160` overlap make hybrid fusion promising?**

- **BM25 (vocabulary mismatch):** misses relevant papers that use different phrasing.
  On `q023` (*"teaching small models by imitating bigger ones"*), BM25 returned robotics and
  teaching-theory papers (`nDCG 0.153`, `recall 0.286`) while Dense found distillation
  (`nDCG 0.894`, `recall 0.857`).
- **Dense (intent compression & lost exact constraints):** a single 384-dim vector blurs
  multi-part constraints and exact numbers.
  - `q005` (*"RLHF instruction tuning"*): Dense dropped *"instruction tuning"*, retrieving
    general RL robotics papers (`0.437` vs BM25's `0.822`).
  - `q024` (*"reducing model weights from 16 bit to 4 bit"*): BM25 caught exact numbers `16`
    and `4` (`0.836` vs Dense's `0.559`).
  - `q025` (*"handling very long documents past context window"*): Dense drifted toward
    long-context *benchmarks* instead of context-extension methods (`0.616` vs BM25's `0.847`).
- **`19/160` overlap (~12%):** BM25 and Dense surface genuinely *different* relevant papers.
  Fusing two complementary rankers raises the recall ceiling above either alone.

---

### Key trade-offs

| Choice | Trade-off |
|---|---|
| `BAAI/bge-small-en-v1.5` (384d) | Strong retrieval quality & compact (`278 MiB` fp16); slightly weaker ceiling than 768d `bge-base`, requires query prefix. |
| Chunked `float16` shards | Reliable Kaggle downloads & resumable builds; adds tiny `~0.0004` norm drift fixed by re-normalizing on load. |
| Precomputed query embeddings | Lets us evaluate/build HNSW without installing PyTorch locally yet; latency numbers (`10.5 ms`) exclude live query encoding. |
| Exact NumPy scan (`float32`) | `100%` exact recall and `10.5 ms` p50 on 380k vectors, but `O(N)` scaling — Phase 4 HNSW tests sub-linear `O(log N)` search. |
| LLM silver labels (`293/301`) | Consistent judge across BM25 and Dense; less authoritative than human gold labels (`8/301`, slight style gap possible on `q001`). |

