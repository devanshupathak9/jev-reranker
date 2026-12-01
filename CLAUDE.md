# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A benchmark comparing TypeSafe Jev and Cohere Rerank as RAG rerankers on BEIR datasets (default SciFact). It also tests whether Jev's probability scores work as a threshold-based chunk filter. The results feed a Medium article. Two parts:

- `jev_rerank/`: a small installable library (`JevReranker`, `rerank`) whose only dependency is `typesafe-sdk`.
- `scripts/` + `analysis.ipynb`: the benchmark harness, which uses the library for its Jev runs.

## Commands

```bash
source setup.sh                      # create/activate .venv, install requirements + `pip install -e .`, run tests, create .env
python -m pytest -q tests            # offline tests, no API keys needed
python -m pytest -q tests/test_library.py::test_max_words_truncates_what_jev_sees   # single test

python scripts/data.py [--dataset nfcorpus]                 # download BEIR data, build BM25 candidates
python scripts/run.py --reranker {bm25,jev,cohere,bedrock-cohere,haiku,nova-lite,laya} [--limit 5] [--depth 20]
python scripts/try_jev.py [--query ... --chunks ... --top-n N --prompt ...]
```

Keys live in `.env` (`TYPESAFE_API_KEY`, `JEV_MODEL`, `COHERE_API_KEY`; Bedrock uses the standard AWS credential chain). Use `--limit` for smoke tests, because full runs cost real money.

## Architecture

**Pipeline:** `data.py` builds one fixed BM25 candidate list per query under `data/`. `run.py` reranks the top `--depth` candidates with one reranker and writes `results/<dataset>/<reranker.name>_d<depth>.jsonl`, plus a `.meta.json` recording the models seen, SDK versions and failure count. `metrics.py` (nDCG/MRR/recall, threshold sweep, calibration) is used by `analysis.ipynb`.

**Reranker interface** (`scripts/rerankers.py`): each reranker has `name`, `config() -> dict`, and `rerank(query, docs) -> RerankResult(scores, latency_ms, model, usage)`, with scores in input order. The benchmark's `JevReranker` wraps the library's `JevReranker` (via `score_detailed`) and does not reimplement it. Haiku/Nova Lite (`llm_rerankers.py`) score *batches* of chunks per Bedrock call via a forced tool call (Claude via InvokeModel, since Claude 5 models are not on Converse; Nova via Converse); their run names carry the batch size (`haiku-b10`) and the notebook prices them by that prefix. Laya (`laya_reranker.py`) runs locally via `laya.Router.predict_batch`. Bedrock Cohere run names start with `cohere-` on purpose, because the notebook uses that prefix to treat a run as Cohere (cost, comparisons).

**Caching and fairness invariants in `run.py`:**
- Every API result is cached in `cache/` under `sha256(reranker.config(), query, [(doc_id, truncated_text)])`. Changing anything in `config()` (model, prompt, etc.) therefore invalidates the cache, and re-runs with the same config are free.
- Every doc is truncated to `--max-words` (300) before any reranker sees it, so all rerankers get identical text.
- Failed queries are kept in the output with an `error` field and excluded from metrics later. They are never dropped.
- `--min-interval` paces uncached API calls for rate-limited keys.

**Jev scoring** is pointwise. Each (query, chunk) pair is a separate `system_one` request with a `Noul` yes/no question, and the score is P(yes). One query's requests run in parallel via a thread pool. Scores are P(yes) in [0, 1], so `threshold=` works, but on SciFact Jev is over-confident above ~0.1, so thresholds should be chosen on labelled data. Tests inject a fake client through `JevReranker(client=...)`.

## Conventions

- Pin `JEV_MODEL` to an exact model rather than `jev-latest` for reproducible results.
- `results/` is committed. `data/` and `cache/` are gitignored and can be rebuilt.
- Prices for the notebook's cost column come from `.env` (`JEV_USD_PER_1M_INPUT_TOKENS`, `COHERE_USD_PER_1K_SEARCHES`).
