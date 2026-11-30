# Jev as a RAG reranker and chunk filter

Benchmarking **TypeSafe Jev** against **Cohere Rerank**, the open-source **Laya** decision model, and cheap general LLMs (**Claude Haiku 5.5**, **Amazon Nova Lite**) as RAG rerankers and threshold-based chunk filters on [BEIR](https://github.com/beir-cellar/beir) datasets. Each one is measured on quality, latency and cost.

A RAG pipeline normally sends a fixed top-k of retrieved chunks to the LLM. A decision model like Jev returns a *probability* that each chunk is relevant. This project tests whether those probabilities are good enough to rank chunks, and to **filter** them: keep every chunk with score ≥ t instead of a fixed k. That way, easy questions send fewer chunks and hard questions send more.

The repo has two parts:

- **`jev_rerank/`**: a small installable library for reranking or filtering chunks with Jev in your own app. Its only dependency is `typesafe-sdk`.
- **`scripts/` + `analysis.ipynb`**: the benchmark harness. Every reranker sees identical candidates and identical text, and the notebook turns the runs into tables and charts.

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

## Setup

```bash
source setup.sh      # creates + activates .venv, installs everything, runs the offline tests, creates .env
```

Then fill in `.env` (see `.env.example`):

- **Jev:** `TYPESAFE_API_KEY` and `JEV_MODEL`. Pin an exact model (e.g. `jev-1.13.0`), not `jev-latest`.
- **Bedrock (Cohere, Haiku, Nova Lite):** AWS credentials and `AWS_REGION`, with model access enabled in the Bedrock console.
- **Cohere API:** `COHERE_API_KEY`, only needed for `--reranker cohere`.
- **Prices:** the `*_USD_PER_*` values for the notebook's cost column; already filled in `.env.example`.

Laya runs locally and needs `pip install laya` (pulls in torch).

## Reproduce

```bash
python scripts/data.py                               # 1. download SciFact, build BM25 top-20 candidates
python scripts/run.py --reranker jev --limit 5       # 2. smoke test one reranker; drop --limit for all 300 queries
python scripts/run.py --reranker bm25                #    repeat for: jev, bedrock-cohere, haiku, nova-lite, laya
jupyter notebook analysis.ipynb                      # 3. summary table and figures -> results/
python -m pytest -q tests                            # offline tests, no API keys needed
```

- **Caching:** every API response is cached in `cache/`, so re-running the same config is free.
- **Failures:** failed queries are kept with an `error` field and excluded from the metrics, never dropped silently.
- **Options:** `--dataset` (any BEIR dataset), `--depth` (candidates to rerank), `--batch-size` (Haiku / Nova Lite), `--laya-device mps`. See `python scripts/run.py --help`.

## Use Jev in your own app

```python
from jev_rerank import JevReranker

jev = JevReranker()                                          # reads TYPESAFE_API_KEY and JEV_MODEL
top = jev.rerank(query, chunks, top_n=5)                     # rerank: best 5 chunks
kept = jev.rerank(query, chunks, top_n=None, threshold=0.1)  # filter: every chunk with P(relevant) ≥ 0.1
```

`chunks` can be strings or LangChain `Document`s. A threshold can return no chunks at all, so fall back to the top chunk if you always need context. Try it quickly with `python scripts/try_jev.py`.

## Project layout

```
jev_rerank/          the Jev reranker library
scripts/
  data.py            download dataset, build BM25 candidates
  run.py             run one reranker over all queries -> results/
  rerankers.py       BM25, Jev, Cohere rerankers
  llm_rerankers.py   Haiku 5.5 and Nova Lite
  laya_reranker.py   Laya
  metrics.py         nDCG, MRR, recall, threshold filter, calibration
  try_jev.py         quick manual Jev test
tests/               offline tests
analysis.ipynb       summary table and figures
results/             run outputs, summary CSV, figures
```

## Results

_Coming soon._

## Limitations

- Jev is tested pointwise only; its `Score` (graded) and `Choice` (listwise) modes aren't tested.
- BM25 is the only first stage, and only English datasets are used.
- Latency is measured from one machine, and Laya's depends on your hardware.
- Chunk-filter recall is measured against the relevant chunks that are in the top-20 candidates.
- Haiku and Nova Lite scores are written-out numbers, not probabilities, so read their threshold and calibration results with that in mind.
