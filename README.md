# Jev as a RAG reranker and chunk filter

Benchmarking **TypeSafe Jev** against **Cohere Rerank**, the open-source **Laya** decision model, and cheap general LLMs (**Claude Haiku 5.5**, **Amazon Nova Lite**) as RAG rerankers and threshold-based chunk filters on the [BEIR](https://github.com/beir-cellar/beir) SciFact dataset. Each one is measured on quality, latency and cost. (The harness runs on any BEIR dataset; only SciFact has been run so far.)

A RAG pipeline normally sends a fixed top-k of retrieved chunks to the LLM. A decision model like Jev returns a *probability* that each chunk is relevant. This project tests whether those scores are good enough to rank chunks, and to **filter** them: keep every chunk with score ≥ t instead of a fixed k. That way, easy questions send fewer chunks and hard questions send more.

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

| Reranker | How it scores | Score meant as a probability? | Runs on |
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

- **Jev:** `TYPESAFE_API_KEY` and `JEV_MODEL`. Pin an exact model (e.g. `jev-1.14.0`), not `jev-latest`.
- **Bedrock (Cohere, Haiku, Nova Lite):** AWS credentials and `AWS_REGION`, with model access enabled in the Bedrock console.
- **Cohere API:** `COHERE_API_KEY`, only needed for `--reranker cohere`.
- **Prices:** the `*_USD_PER_*` values for the notebook's cost column; already filled in `.env.example`.

Laya is optional and runs locally: `pip install -r requirements-laya.txt` (pulls in torch; the checkpoint downloads from Hugging Face on first run).

### How Bedrock is used

Cohere, Haiku and Nova Lite all run on Amazon Bedrock through `boto3` (`bedrock-runtime`), with your normal AWS credentials (`.env`, `AWS_PROFILE` or `aws sso login`). Default region `us-east-1`; the `us.` IDs are cross-region inference profiles.

| Reranker | Bedrock model ID | API |
|---|---|---|
| `bedrock-cohere` | `cohere.rerank-v3-5:0` | `InvokeModel`, one request per query |
| `haiku` | `us.anthropic.claude-haiku-5-5` | `InvokeModel` (Messages API body), forced tool call |
| `nova-lite` | `us.amazon.nova-lite-v1:0` | `Converse`, forced tool call |

Enable these models under **Bedrock → Model access** in the AWS console. Override the IDs with `--bedrock-model` (Cohere) or `--llm-model` (Haiku / Nova Lite), e.g. `--llm-model global.anthropic.claude-haiku-5-5`, which skips the 10% regional premium.

## Reproduce

```bash
python scripts/data.py                               # 1. download SciFact, build BM25 top-100 candidates (runs rerank the top 20)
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

SciFact, 300 queries, BM25 top-20 reranked. Quality is measured on the 298 queries that every reranker answered; cost is computed from the token and search counts the runs actually recorded.

| Metric | Jev | Cohere 3.5 | Haiku 5.5 | Nova Lite | Laya | BM25 | Best |
|---|---|---|---|---|---|---|---|
| nDCG@10 | 0.744 | 0.733 | 0.729 | 0.710 | 0.533 | 0.661 | Tie: Jev = Cohere = Haiku |
| MRR@10 | 0.731 | 0.713 | 0.708 | 0.689 | 0.465 | 0.630 | Tie (not significance-tested) |
| Recall@10 | 0.819 | 0.811 | 0.818 | 0.803 | 0.765 | 0.772 | Tie (not significance-tested) |
| Calibration error (ECE, lower is better) | 0.05 | 0.08 | 0.18 | 0.21 | 0.25 | – | Lowest: Jev (see note) |
| Cost per 1K queries | **$0.55** | $2.00 | $1.90 | $0.60 | $0 (local) | $0 | Jev |
| Total cost, 300 queries | **$0.17** | $0.60 | $0.57 | $0.18 | $0 | $0 | Jev |
| Latency per query (median) | **302 ms** | 449 ms | 1.5 s | 2.0 s | 9.4 s | – | Jev |
| Failed queries | 0 | 0 | 0 (7 refused, answered by fallback) | 2 (empty answers) | 0 | 0 | All but Nova Lite |

- **Ranking:** Jev, Cohere and Haiku are statistically tied (paired bootstrap: the 95% CI of the nDCG@10 difference includes 0). Nova Lite is significantly below Jev (−0.034, CI [−0.055, −0.014]). Laya ranks worse than plain BM25.
- **Chunk filter:** on SciFact, a score threshold ties with a fixed top-k; it doesn't beat it. Jev at t = 0.1 keeps 3.2 chunks per query with 90% recall, while a fixed top-3 keeps 3 chunks with 90%. Cohere at t = 0.2 does the same (3.4 chunks, 89%). Jev at t = 0.05 keeps 5.7 chunks with 98% recall, vs 96% for a fixed top-5. A threshold also leaves some queries with no chunk (8% for Jev at t = 0.1), so it needs a top-1 fallback.
- **Calibration:** Jev has the lowest ECE (0.05), but mostly because 85% of its scores are below 0.1, where it is accurate. Above that it is over-confident: chunks it scores 0.4–0.6 are relevant only 18–34% of the time, and 0.8–0.9 about 49%. Cohere is closer to the diagonal in the mid-range (0.8–0.9 → 83%). No reranker's score can be read as a literal probability, so a threshold has to be chosen on labelled data, for Jev as for the others. See the [calibration chart](results/figures/scifact_calibration.png).
- **Jev 1.14 vs 1.13:** practically the same. nDCG@10 0.744 vs 0.741 (+0.003, CI [−0.004, +0.010], not significant), scores correlate 0.99, and the over-confidence pattern is unchanged. 1.14 scores slightly higher on average, so a given threshold keeps a few more chunks. The 1.13.0 run is kept in `results/scifact/archive/`.
- **Reliability:** Haiku 5.5's safety classifier refused 7 biomedical queries (2.3%, category `bio`). Following Anthropic's documented client-side fallback, those batches were re-sent to Haiku 4.5 (`--llm-fallback-model`, priced separately in the cost above). Nova Lite returned an empty answer for 2 queries even after 3 attempts.

**Verdict:** Jev ties Cohere Rerank 3.5 on quality at about 27% of the cost ($0.55 vs $2.00 per 1K queries). Haiku 5.5 also ties on quality but costs about 3.5× Jev, is about 5× slower and needs a fallback for safety refusals. On this dataset, threshold filtering matches a fixed top-k rather than beating it.

Figures: [nDCG](results/figures/scifact_ndcg.png) · [chunk filter](results/figures/scifact_chunk_filter.png) · [calibration](results/figures/scifact_calibration.png) · [latency](results/figures/scifact_latency.png). Full table: [`results/scifact_summary_d20.csv`](results/scifact_summary_d20.csv).

Models: `jev-1.14.0` (1.13.0 in `results/scifact/archive/`), `cohere.rerank-v3-5:0`, `us.anthropic.claude-haiku-5-5` (fallback `us.anthropic.claude-haiku-4-5-20251001-v1:0`), `us.amazon.nova-lite-v1:0` (LLMs in batches of 10), Laya 0.5.8 `english`. Run 30 Nov – 1 Dec 2026; prices as in `.env.example`.

## Limitations

- Jev is tested pointwise only; its `Score` (graded) and `Choice` (listwise) modes aren't tested.
- BM25 is the only first stage, and only English datasets are used.
- Latency is measured from one machine, and Laya's depends on your hardware.
- Chunk-filter recall is measured against the relevant chunks that are in the top-20 candidates.
- Haiku and Nova Lite scores are written-out numbers, not probabilities, so read their threshold and calibration results with that in mind.
- SciFact's labels are sparse (about 1.1 relevant documents per query), so some relevant chunks are counted as irrelevant. That pulls every calibration curve down, so part of Jev's over-confidence may come from missing labels rather than the model.
- Haiku 5.5 was run once at its default sampling (Claude 5 models reject the `temperature` setting), so a re-run can give slightly different numbers.
- Jev returns scores rounded to two decimals, so 235 of the 298 queries have a tie at the rank-10 cutoff; ties keep BM25 order. Breaking them randomly instead moves Jev's nDCG@10 by at most about 0.002 (0.742–0.745 across runs).
- Jev isn't fully deterministic: two runs of `jev-1.14.0` on the same 6,000 chunks gave identical scores for 74% of them (mean change 0.004, max 0.16, correlation 0.999). nDCG@10 moved from 0.7439 to 0.7442.
- Cohere's latency is measured through Amazon Bedrock, not Cohere's own API. Jev's was measured with 20 parallel requests per query (`--concurrency 20`); with 16 it was 544 ms. Latency also depends on network conditions at run time.
