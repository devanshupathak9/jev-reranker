"""The rerankers under test. Each one takes a query plus candidate docs and
returns one score per doc, in input order.

- BM25Reranker:   no reranking, keeps the first-stage order (the floor)
- JevReranker:    TypeSafe Jev, one Noul (yes/no probability) per (query, doc)
- CohereReranker: Cohere Rerank v2 endpoint
- BedrockCohereReranker: the same Cohere Rerank models, called through Amazon Bedrock
- BedrockLLMReranker (llm_rerankers.py): Haiku 5.5 / Nova Lite judging batches of chunks
- LayaReranker (laya_reranker.py): open-source Laya decision model, run locally
"""

import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jev_rerank import DEFAULT_PROMPT as JEV_PROMPT  # noqa: E402
from jev_rerank import JevReranker as LibJevReranker  # noqa: E402


@dataclass
class RerankResult:
    scores: list[float]
    latency_ms: float
    model: str
    usage: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # reranker-specific per-chunk details (e.g. LLM labels)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["extra"]:
            del d["extra"]  # keep Jev/Cohere cache entries and run files exactly as before
        return d


class BM25Reranker:
    name = "bm25"

    def config(self) -> dict:
        return {"name": self.name, "model": "bm25s"}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        return RerankResult(scores=[d["bm25"] for d in docs], latency_ms=0.0, model="bm25s")


class JevReranker:
    """The library's JevReranker (jev_rerank), wrapped to record usage and latency.

    latency_ms is the wall-clock time a RAG pipeline would wait for that query,
    since one query's requests run in parallel.
    """

    name = "jev"

    def __init__(self, client, model: str, prompt: str = JEV_PROMPT, concurrency: int = 16):
        self.model = model
        self.prompt = prompt
        self.jev = LibJevReranker(model, client=client, prompt=prompt, concurrency=concurrency)

    def config(self) -> dict:
        return {"name": self.name, "model": self.model, "prompt": self.prompt}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        result = self.jev.score_detailed(query, [d["text"] for d in docs])
        return RerankResult(
            scores=result.scores,
            latency_ms=result.latency_ms,
            model=result.model,
            usage={"input_tokens": result.input_tokens, "requests": result.requests},
        )


class CohereReranker:
    def __init__(self, client, model: str = "rerank-v3.5", max_tokens_per_doc: int = 512):
        self.client = client
        self.model = model
        self.max_tokens_per_doc = max_tokens_per_doc
        self.name = f"cohere-{model}"

    def config(self) -> dict:
        return {"name": self.name, "model": self.model, "max_tokens_per_doc": self.max_tokens_per_doc}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        start = time.perf_counter()
        response = self.client.v2.rerank(
            model=self.model,
            query=query,
            documents=[d["text"] for d in docs],
            max_tokens_per_doc=self.max_tokens_per_doc,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        scores = [0.0] * len(docs)
        for r in response.results:
            scores[r.index] = r.relevance_score
        billed = response.meta.billed_units if response.meta and response.meta.billed_units else None
        return RerankResult(
            scores=scores,
            latency_ms=latency_ms,
            model=self.model,
            usage={"search_units": billed.search_units if billed else None, "requests": 1},
        )


class BedrockCohereReranker:
    """Cohere Rerank on Amazon Bedrock (invoke_model), one request per query.

    Credentials come from the usual AWS chain (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY,
    AWS_PROFILE, or a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK).
    """

    def __init__(self, client, model: str = "cohere.rerank-v3-5:0"):
        self.client = client
        self.model = model
        # "cohere-" prefix so the notebook treats it as a Cohere run (cost, comparisons)
        self.name = "cohere-bedrock-" + model.removeprefix("cohere.").split(":")[0]

    def config(self) -> dict:
        return {"name": self.name, "model": self.model}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        import json

        start = time.perf_counter()
        response = self.client.invoke_model(
            modelId=self.model,
            body=json.dumps({"api_version": 2, "query": query, "documents": [d["text"] for d in docs], "top_n": len(docs)}),
        )
        body = json.loads(response["body"].read())
        latency_ms = (time.perf_counter() - start) * 1000
        scores = [0.0] * len(docs)
        for r in body["results"]:
            scores[r["index"]] = r["relevance_score"]
        billed = (body.get("meta") or {}).get("billed_units") or {}
        return RerankResult(
            scores=scores,
            latency_ms=latency_ms,
            model=self.model,
            usage={"search_units": billed.get("search_units"), "requests": 1},
        )
