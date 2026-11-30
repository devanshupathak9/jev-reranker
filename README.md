# Jev as a RAG reranker and chunk filter

Benchmarking **TypeSafe Jev** against **Cohere Rerank**, the open-source **Laya** decision model, and cheap general LLMs (**Claude Haiku 5.5**, **Amazon Nova Lite**) as RAG rerankers and threshold-based chunk filters on [BEIR](https://github.com/beir-cellar/beir) datasets. Each one is measured on quality, latency and cost.

A RAG pipeline normally sends a fixed top-k of retrieved chunks to the LLM. A decision model like Jev returns a *probability* that each chunk is relevant. This project tests whether those probabilities are good enough to rank chunks, and to **filter** them: keep every chunk with score ≥ t instead of a fixed k. That way, easy questions send fewer chunks and hard questions send more.

The repo has two parts:

- **`jev_rerank/`**: a small installable library for reranking or filtering chunks with Jev in your own app. Its only dependency is `typesafe-sdk`.
- **`scripts/` + `analysis.ipynb`**: the benchmark harness. Every reranker sees identical candidates and identical text, and the notebook turns the runs into tables and charts.

Written for a Medium article.

## Questions

1. **Quality:** which reranker ranks the relevant chunks highest? (nDCG@10, MRR@10, Recall@k)
2. **Chunk filter:** can a score threshold beat a fixed top-k, sending fewer chunks to the LLM with the same recall?
3. **Calibration:** does a score of 0.7 actually mean "70% likely relevant"?
4. **Decision model vs small LLM:** is a purpose-built yes/no model (Jev, Laya) a better filter than a cheap general LLM (Haiku, Nova Lite)?
5. **Ops:** latency per query and cost per 1K queries.

## Rerankers compared

```
BEIR dataset (default: SciFact, 300 test queries)
   └─ BM25 top-20 candidates (identical for every reranker)
        ├─ bm25            no reranking: the baseline
        ├─ jev             TypeSafe Jev: one yes/no Noul per (query, chunk), score = P(yes)
        ├─ laya            Laya, local open-source decision model: same yes/no question, score = P(yes)
        ├─ cohere          Cohere Rerank (v3.5 by default) via the Cohere API
        ├─ bedrock-cohere  the same Cohere Rerank models via Amazon Bedrock
        ├─ haiku           Claude Haiku 5.5 via Bedrock: batches of chunks scored 0–100
        └─ nova-lite       Amazon Nova Lite via Bedrock: batches of chunks scored 0–100
```

| Reranker | How it scores | Score is a probability? | Runs on |
|---|---|---|---|
| **Jev** | One request per chunk: *"Does this passage contain information that answers the query?"* Chunks can't influence each other; a query's requests run in parallel. | Yes, P(yes) | TypeSafe API |
| **Laya** | The same yes/no question as Jev (`noul`), all of a query's chunks in one `predict_batch`. | Yes, P(yes) | Your machine (CPU / MPS / CUDA) |
| **Cohere Rerank** | One request per query with all its chunks. | Relevance score | Cohere API or Bedrock |
| **Haiku / Nova Lite** | Each request carries the query plus a batch of chunks (default 10). Through a forced tool call (temperature 0 where the model allows it; Claude 5 models reject it), the model returns a 0–100 relevance on a fixed rubric, a yes/no `relevant` and an in-batch rank for each chunk. Score = relevance / 100, with the rank breaking ties. | No, a written-out number | Bedrock |

Every chunk is truncated to 300 words before **any** reranker sees it, so they all judge exactly the same text.

## The library: `jev_rerank`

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

# as a filter: keep only chunks Jev thinks are relevant
kept = jev.rerank(query, chunks, top_n=None, threshold=0.1)
```

- `chunks`: a list of strings or LangChain `Document`s (anything with `page_content`).
- Returns a `RankedChunk` (`index`, `score`, `chunk`, `.text`) per kept chunk, best first.
- `top_n=None` keeps every chunk. `threshold=t` drops chunks with P(relevant) < t, so you can get fewer than `top_n`, or none at all. If you always need context, fall back to the top chunk.
- `max_words=300` truncates chunks before scoring.
- `prompt=` is the yes/no question Jev answers for each (query, chunk) pair. The score is P(yes).
- One-off call: `from jev_rerank import rerank; rerank(query, chunks, top_n=5, model="jev-...")`.

Try it (needs `TYPESAFE_API_KEY` and `JEV_MODEL` in `.env`):

```bash
python scripts/try_jev.py                                   # built-in example
python scripts/try_jev.py --query "..." --chunks "chunk one" "chunk two" --top-n 1
python scripts/try_jev.py --prompt "Is this passage about the same topic as the query?"
```

## Project layout

```
jev-reranker/
├── jev_rerank/                 the installable library
│   ├── __init__.py             public API: JevReranker, rerank, RankedChunk, JevScores, DEFAULT_PROMPT
│   └── reranker.py             one Jev yes/no request per (query, chunk), run in parallel
├── scripts/                    the benchmark harness
│   ├── data.py                 step 1: download a BEIR dataset, build BM25 top-N candidates -> data/
│   ├── rerankers.py            shared interface + BM25 / Jev / Cohere / Bedrock Cohere rerankers
│   ├── llm_rerankers.py        Haiku 5.5 / Nova Lite on Bedrock, batches of chunks per request
│   ├── laya_reranker.py        Laya, run locally
│   ├── run.py                  step 2: rerank every query with one reranker, cache API calls,
│   │                           write results/<dataset>/<name>_d<depth>.jsonl + .meta.json
│   ├── metrics.py              nDCG, MRR, recall, threshold-filter sweep, calibration (no API calls)
│   └── try_jev.py              try the library on your own query / chunks
├── tests/                      offline tests, no API keys needed
│   ├── test_library.py         the jev_rerank library (with a fake Jev client)
│   └── test_rerankers.py       the LLM and Laya rerankers
├── analysis.ipynb              step 3: summary table and figures
├── results/                    committed outputs
│   ├── <dataset>/*.jsonl       per-query scores, latency, model and token usage, one file per run
│   ├── <dataset>/*.meta.json   models seen, SDK versions, failure count, run time
│   ├── <dataset>_summary_d<depth>.csv
│   └── figures/                nDCG, chunk filter, calibration, latency
├── data/  cache/               gitignored, rebuildable: datasets/candidates and cached API answers
├── setup.sh                    create .venv, install, run tests, create .env
├── .env.example                template for keys, pinned model and prices
├── requirements.txt            benchmark dependencies
└── pyproject.toml              package metadata for jev_rerank
```

## Setup

```bash
source setup.sh      # creates + activates .venv, installs everything, runs the offline tests, creates .env
```

Then fill in `.env`:

| Variable | Needed for |
|---|---|
| `TYPESAFE_API_KEY`, `JEV_MODEL` | Jev |
| `COHERE_API_KEY` | Cohere API |
| AWS credentials (`AWS_PROFILE`, access keys or `AWS_BEARER_TOKEN_BEDROCK`) and `AWS_REGION` | Bedrock Cohere, Haiku, Nova Lite (enable model access in the Bedrock console) |
| `*_USD_PER_*` prices | the cost column in the notebook |

**Pin the Jev model.** `jev-latest` can change under you. To list the models available to your key:

```bash
python -c "from typesafe_sdk import TypeSafeClient; print(TypeSafeClient().models.list())"
```

Set that name as `JEV_MODEL`. The model that actually answered is also recorded in each `results/*.meta.json`.

Run the tests at any time (offline, free):

```bash
python -m pytest -q tests
```

## Reproduce

```bash
# 1. data: download SciFact, build BM25 top-20 candidates
python scripts/data.py

# 2. one run per reranker (use --limit 5 for a cheap smoke test first)
python scripts/run.py --reranker bm25
python scripts/run.py --reranker jev
python scripts/run.py --reranker cohere            # or: --reranker bedrock-cohere
python scripts/run.py --reranker haiku
python scripts/run.py --reranker nova-lite
python scripts/run.py --reranker laya --laya-device mps

# 3. tables and figures -> results/
jupyter notebook analysis.ipynb
```

- **Caching:** every API response is cached in `cache/`, keyed on the reranker's full config (model, prompt, batch size …), the query and the exact chunk text. Re-running the same config is free, and changing the config never reuses stale answers.
- **Failures:** failed queries are saved with an `error` field and left out of the metrics, never dropped silently. The notebook shows how many failed.
- **Notebook settings:** set `DATASET` / `DEPTH` in the first notebook cell to match your runs.

### More options

```bash
python scripts/data.py --dataset nfcorpus                     # any BEIR dataset
python scripts/run.py --reranker jev --depth 50               # rerank more candidates
python scripts/run.py --reranker cohere --cohere-model rerank-v4.0-pro
python scripts/run.py --reranker cohere --min-interval 6.5    # Cohere trial key: 10 calls/min
python scripts/run.py --reranker haiku --batch-size 5         # chunks per LLM request (run name: haiku-b5)
python scripts/run.py --reranker haiku --llm-model global.anthropic.claude-haiku-5-5   # global profile (no regional premium)
python scripts/run.py --reranker laya --laya-revision <commit>   # pin a Laya checkpoint
```

- **Haiku / Nova Lite:** runs are named `<model>-b<batch size>`, so different batch sizes don't overwrite each other. Each row's `extra` field keeps the per-chunk labels (relevance, relevant, batch rank).
- **Laya:** install with `pip install laya` (tested with 0.5.8; pulls in torch + transformers, downloads the checkpoint on first run). It runs on your machine, so its latency isn't comparable to the APIs and it has no per-call cost.

## Results

_Coming soon._

## Limitations

- Jev is tested pointwise only. Jev also has `Score` (graded) and `Choice` (listwise), which aren't tested here.
- BM25 is the only first stage, and only English datasets are used.
- Latency depends on your network, location and (for Laya) hardware; it's measured from one machine.
- Recall in the chunk-filter analysis is measured against the relevant chunks that are *in the top-20 candidates*.
- Haiku and Nova Lite scores are written-out numbers, not probabilities. The threshold and calibration analyses still run on them, but read those results with that in mind.
