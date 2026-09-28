# Jev vs Cohere Rerank

A small experiment comparing **TypeSafe Jev** and **Cohere Rerank** as rerankers in a RAG pipeline, and testing whether Jev's probabilities work as a **chunk filter** (keep chunks with score ≥ t instead of a fixed top-k).

Written for a Medium article. It's an experiment, not a library.

## Questions

1. **Quality:** which one ranks the relevant chunks higher? (nDCG@10, MRR@10, Recall@k)
2. **Chunk filter:** can a score threshold beat a fixed top-k, sending fewer chunks to the LLM with the same recall?
3. **Calibration:** does a score of 0.7 actually mean "70% likely relevant"?
4. **Ops:** latency per query and cost per 1K queries.

## Setup

```
BEIR SciFact (300 queries)
   └─ BM25 top-20 candidates (identical for every reranker)
        ├─ bm25     : no reranking, the baseline
        ├─ jev      : one Noul per (query, chunk) -> P(yes) = score
        └─ cohere   : rerank-v3.5 (or any Cohere rerank model)
```

- **Jev:** `typesafe-sdk` `system_one(state={"query", "passage"}, questions={"relevant": Noul(...)})`.
  The prompt is *"Does this passage contain information that answers the query?"* Each chunk is its own request, so chunks can't influence each other. A query's requests run in parallel.
- **Cohere:** `ClientV2().v2.rerank(...)`, one request per query.
- Every chunk is truncated to the same length (300 words) for both rerankers.

## Project layout

```
scripts/
  data.py        download BEIR dataset, build BM25 candidates
  rerankers.py   BM25 / Jev / Cohere rerankers
  run.py         rerank all queries, cache API calls, save results/<dataset>/*.jsonl
  metrics.py     nDCG, MRR, recall, threshold filter, calibration
  run_all.sh     the whole pipeline in one command
tests/           unit tests (no API keys needed)
analysis.ipynb   tables and figures for the article
results/         run files, summary CSV, figures (commit these)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add TYPESAFE_API_KEY and COHERE_API_KEY

pytest                          # offline tests
scripts/run_all.sh 5            # smoke test on 5 queries (costs a few cents)
scripts/run_all.sh              # full run
jupyter notebook analysis.ipynb # tables and figures -> results/figures/
```

Every API response is cached in `cache/`, so re-running is free. Failed queries are saved with an `error` field and left out of the metrics, never dropped silently. The notebook shows how many failed.

Other options:

```bash
python scripts/data.py --dataset nfcorpus          # any BEIR dataset
python scripts/run.py --reranker cohere --cohere-model rerank-v4.0-pro --depth 50
DATASET=fiqa DEPTH=50 scripts/run_all.sh
```

Set `DATASET` / `DEPTH` in the first notebook cell to match.

**Pin the Jev model.** `jev-latest` can change under you. To list the models available to your key:

```bash
python -c "from typesafe_sdk import TypeSafeClient; print(TypeSafeClient().models.list())"
```

Set that name as `JEV_MODEL` in `.env`. The model that actually answered is also recorded in each `results/*.meta.json`.

## Results

_Fill in after the full run._

| Reranker | nDCG@10 | MRR@10 | Recall@5 | p50 latency | $ / 1K queries |
|---|---|---|---|---|---|
| BM25 (no rerank) | 0.662 | 0.631 | 0.719 | – | – |
| Jev | | | | | |
| Cohere rerank-v3.5 | | | | | |

Run date: … · Jev model: … · typesafe-sdk 0.7.2 · cohere 7.1.1 · prices checked on: …

## Limitations

- Pointwise Jev only. Jev also has `Score` (graded) and `Choice` (listwise), which aren't tested here.
- BM25 is the only first stage, and only English datasets are used.
- Latency depends on your network and location; it's measured from one machine.
- Recall in the chunk-filter analysis is measured against the relevant chunks that are *in the top-20 candidates*.
