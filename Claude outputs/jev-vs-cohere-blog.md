# We Benchmarked Jev Against Cohere Rerank. It Delivered Comparable Quality at 27% of the Cost.

**December 2026**  
Devanshu Pathak, DocLens.ai

Reranking is an important part of most Retrieval-Augmented Generation (RAG) pipelines. While dedicated reranking models like Cohere Rerank are commonly used to improve retrieval quality, LLMs and decision models offer an alternative approach.

We wanted to find out whether TypeSafe Jev, a decision model that evaluates relevance through probability-based answers, could match dedicated reranking models at lower cost and latency.

We benchmarked Jev against Cohere Rerank 3.5, Claude Haiku 5.5, Amazon Nova Lite and Laya using the BEIR SciFact dataset.

The result: Jev achieved statistically comparable retrieval quality to Cohere at approximately 27% of the cost, with lower median latency.

The full experiment is open source: [github.com/devanshupathak9/jev-reranker](https://github.com/devanshupathak9/jev-reranker)

## 01. The benchmark: Same candidates, five approaches

We used the BEIR SciFact benchmark, which evaluates the retrieval of scientific documents relevant to scientific claims.

The experiment included 300 queries, of which 298 were successfully answered by all evaluated approaches.

Every model received the same initial candidates: the top 20 documents retrieved using BM25, with each document truncated to 300 words.

We evaluated six approaches:

- TypeSafe Jev 1.14.0
- Cohere Rerank 3.5
- Claude Haiku 5.5
- Amazon Nova Lite
- Laya 0.5.8
- BM25 as the baseline, without reranking

For Jev, each query-document pair was evaluated independently using a simple question: does this passage contain information that answers the query? The probability of a positive answer became the document's relevance score.

We measured retrieval quality using nDCG@10, MRR@10 and Recall@10, alongside cost, latency, reliability and Expected Calibration Error (ECE).

## 02. Jev matched Cohere on retrieval quality

Jev scored highest on all three metrics, but by small margins.

| Metric | Jev | Cohere 3.5 | Haiku 5.5 | Nova Lite | Laya | BM25 |
|---|---:|---:|---:|---:|---:|---:|
| nDCG@10 | 0.744 | 0.733 | 0.729 | 0.710 | 0.533 | 0.661 |
| MRR@10 | 0.731 | 0.713 | 0.708 | 0.689 | 0.465 | 0.630 |
| Recall@10 | 0.819 | 0.811 | 0.818 | 0.803 | 0.765 | 0.772 |

But the important question was whether the difference was statistically meaningful.

We performed paired bootstrap testing with a 95% confidence interval. Jev's improvement over Cohere and Haiku was not statistically significant, while its improvement over BM25 and Nova Lite was.

The finding: Jev, Cohere and Haiku achieved statistically comparable retrieval quality, and all three outperformed the BM25 baseline.

**[GRAPH 1 – Reranking quality: `results/figures/scifact_ndcg.png`]**

*nDCG@10 across the evaluated models.*

## 03. The cost difference was significant

This was one of the most interesting findings.

For a single query containing 20 candidate documents, Jev processed approximately 13,000 input tokens.

The measured cost comparison was:

| Model | Cost per 1,000 Queries |
|---|---:|
| Jev | **$0.55** |
| Cohere Rerank 3.5 | $2.00 |
| Claude Haiku 5.5 | $1.90 |
| Amazon Nova Lite | $0.60 |

Jev costs approximately 27% of Cohere's price, making it around 3.6 times cheaper.

The entire 300-query Jev experiment cost approximately $0.17.

For applications where reranking happens on every user query, this difference can become meaningful at scale.

## 04. Parallel execution improved latency

Jev evaluates each document through an individual request. Since each query contains 20 candidate documents, we executed all 20 requests in parallel.

This brought Jev's median latency down to **302 ms**, compared with Cohere's 449 ms.

| Model | Median Latency | P95 Latency |
|---|---:|---:|
| Jev (20 parallel requests) | **302 ms** | **433 ms** |
| Cohere Rerank 3.5 | 449 ms | 736 ms |

With parallel execution, Jev became the fastest API-based reranker in our evaluation.

**[GRAPH 2 – Latency per query: `results/figures/scifact_latency.png`]**

*Median and spread of latency per query for all evaluated models.*

The engineering takeaway is straightforward: when a model evaluates documents individually, concurrency and request orchestration can have a substantial impact on end-to-end latency.

## 05. Thresholds didn't beat a fixed top-K

We also tested keeping every document above a score threshold instead of a fixed top-K.

Jev at a 0.1 threshold kept 3.2 documents per query with 90% recall, the same as a fixed top-3. It also returned no documents for 8% of queries, so it needs a top-1 fallback.

## 06. A low calibration error doesn't tell the whole story

We also evaluated Expected Calibration Error (ECE), which measures how closely a model's confidence scores correspond to actual relevance.

Jev achieved the lowest ECE at 0.05, compared with Cohere's 0.08.

However, the reliability analysis revealed an important detail: approximately 85% of Jev's scores were below 0.1, and most of those documents were genuinely irrelevant.

At higher confidence levels, the results were less impressive. Only 49% of documents scoring between 0.8 and 0.9 were actually relevant.

For Cohere, approximately 83% of documents in the same score range were relevant.

This demonstrates why an aggregate calibration metric can be misleading. A low ECE does not necessarily mean that confidence scores are reliable across every score range.

Relevance thresholds should be tuned against labelled data from the target application rather than assuming that a score represents a well-calibrated probability.

## 07. What about the other models, and what does this mean for RAG?

Claude Haiku 5.5 matched on quality but was about 5× slower than Jev and refused 7 biomedical queries, which needed a Haiku 4.5 fallback. Amazon Nova Lite was cheap but scored significantly lower and failed on 2 queries. Laya, an open-source decision model, ranked below the BM25 baseline.

The experiment demonstrates that a decision model can be a viable alternative to a dedicated reranking model. Jev delivered comparable retrieval quality to Cohere while offering approximately 3.6 times lower cost and lower median latency.

However, the experiment also highlights important considerations:

- **Concurrency matters:** Parallel execution can significantly improve latency when documents are evaluated individually.
- **Confidence needs validation:** Probability scores should not automatically be treated as calibrated relevance probabilities.
- **Context selection remains a trade-off:** Dynamic threshold-based selection requires safeguards against returning empty results.

There are limitations. This evaluation used only BEIR SciFact, BM25 as the initial retrieval method, and one machine for latency measurements. SciFact also has only about 1.1 relevant documents per query, which affects the calibration results. The results should not be interpreted as guaranteed production performance.
