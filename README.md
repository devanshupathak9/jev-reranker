# Jev vs Cohere Rerank

A small experiment comparing **TypeSafe Jev** and **Cohere Rerank** as rerankers in a RAG pipeline, and testing whether Jev's probabilities work as a **chunk filter** (keep chunks with score ≥ t instead of a fixed top-k).

Written for a Medium article. The reranker itself is a small importable library, `jev_rerank`; the benchmark runs through it.

## Library

```bash
pip install -e .
```

```python
from jev_rerank import JevReranker

jev = JevReranker()                  # key from TYPESAFE_API_KEY, model from JEV_MODEL
# or explicitly: JevReranker(model="jev-...", api_key="...")
top = jev.rerank("Does vitamin D reduce fractures?", chunks, top_n=5)
for r in top:
    print(r.index, r.score, r.text)  # r.chunk is your original str / Document
```

- `chunks`: a list of strings or LangChain `Document`s.
- Returns a `RankedChunk` (`index`, `score`, `chunk`) per kept chunk, best first.
- `top_n=None` keeps every chunk. `threshold=0.5` also drops chunks with P(relevant) < 0.5, so you can get fewer than `top_n`.
- `max_words=300` truncates chunks before scoring.
- `prompt=` is the yes/no question Jev answers for each (query, chunk) pair. Default: *"Does this passage contain information that answers the query?"* The score is P(yes).

Try it (needs `TYPESAFE_API_KEY` and `JEV_MODEL` in `.env`):

```bash
python scripts/try_jev.py                                   # built-in example
python scripts/try_jev.py --query "..." --chunks "chunk one" "chunk two" --top-n 1
python scripts/try_jev.py --prompt "Is this passage about the same topic as the query?"
```
- One-off call: `from jev_rerank import rerank; rerank(query, chunks, top_n=5, model="jev-...")`.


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
jev_rerank/      the library: JevReranker
scripts/
  try_jev.py     try the library on your own query / chunks
  data.py        download BEIR dataset, build BM25 candidates
  rerankers.py   BM25 / Jev / Cohere rerankers for the benchmark (Jev uses jev_rerank)
  llm_rerankers.py  Haiku 4.5 / Nova Lite on Bedrock, batches of chunks per request
  laya_reranker.py  Laya, local open-source decision model
  run.py         rerank all queries, cache API calls, save results/<dataset>/*.jsonl
  metrics.py     nDCG, MRR, recall, threshold filter, calibration
tests/           library unit tests (no API keys needed)
analysis.ipynb   tables and figures for the article
results/         run files, summary CSV, figures (commit these)
```

## Reproduce

```bash
source setup.sh                 # creates + activates .venv, installs, runs offline tests, creates .env
                                # then add TYPESAFE_API_KEY, JEV_MODEL and COHERE_API_KEY to .env
python scripts/data.py          # download SciFact, build BM25 candidates
python scripts/run.py --reranker bm25
python scripts/run.py --reranker jev    --limit 5   # smoke test (a few cents); drop --limit for the full run
python scripts/run.py --reranker cohere --limit 5
jupyter notebook analysis.ipynb # tables and figures -> results/figures/
```

Every API response is cached in `cache/`, so re-running is free. Failed queries are saved with an `error` field and left out of the metrics, never dropped silently. The notebook shows how many failed.

Other options:

```bash
python scripts/data.py --dataset nfcorpus          # any BEIR dataset
python scripts/run.py --reranker cohere --cohere-model rerank-v4.0-pro --depth 50
python scripts/run.py --reranker cohere --min-interval 6.5   # Cohere trial key: 10 calls/min
python scripts/run.py --reranker bedrock-cohere            # Cohere via Amazon Bedrock (pip install boto3; AWS credentials)
```

### Small LLMs and Laya

Can a cheap general LLM, which can reason a little, filter chunks better than a decision model?

```bash
pip install boto3                  # Haiku 4.5 + Nova Lite through Bedrock (enable model access in the console)
python scripts/run.py --reranker haiku     --limit 5                 # 10 chunks per request (default)
python scripts/run.py --reranker nova-lite --limit 5 --batch-size 5  # 5 chunks per request
python scripts/run.py --reranker haiku --llm-model eu.anthropic.claude-haiku-4-5-20251001-v1:0   # other region

pip install laya==0.5.4            # local; pulls in torch + transformers, downloads the checkpoint on first run
python scripts/run.py --reranker laya --limit 5 [--laya-device mps] [--laya-revision <commit>]
```

- **Haiku / Nova Lite** (`scripts/llm_rerankers.py`): each request carries the query plus a batch of chunks. The model returns, per chunk, a 0–100 relevance on a fixed rubric, a yes/no `relevant`, and its rank within the batch (via a forced tool call, temperature 0). Score = relevance/100, with the in-batch rank breaking ties. The labels are saved in each row's `extra`. Runs are named `<model>-b<batch size>`, so batch sizes 5 and 10 don't overwrite each other. Add the token prices to `.env` for the cost column.
- **Laya** (`scripts/laya_reranker.py`): the open-source [Laya](https://github.com/NandhaKishorM/laya) decision model, asked the same yes/no question as Jev (`noul`, score = P(yes)), all of a query's chunks in one `predict_batch`. It runs on your machine, so its latency isn't comparable to the APIs and its cost column is 0.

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
