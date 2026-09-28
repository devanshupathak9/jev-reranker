"""The three rerankers under test. Each one takes a query plus candidate docs and
returns one score per doc, in input order.

- BM25Reranker:   no reranking, keeps the first-stage order (the floor)
- JevReranker:    TypeSafe Jev, one Noul (yes/no probability) per (query, doc)
- CohereReranker: Cohere Rerank v2 endpoint
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

JEV_PROMPT = "Does this passage contain information that answers the query?"


@dataclass
class RerankResult:
    scores: list[float]
    latency_ms: float
    model: str
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class BM25Reranker:
    name = "bm25"

    def config(self) -> dict:
        return {"name": self.name, "model": "bm25s"}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        return RerankResult(scores=[d["bm25"] for d in docs], latency_ms=0.0, model="bm25s")


class JevReranker:
    """Pointwise: score = P(yes) for "does this passage answer the query?".

    Every doc gets its own request so passages can't influence each other.
    Requests for one query run in parallel, so latency_ms is the wall-clock
    time a RAG pipeline would wait for that query.
    """

    name = "jev"

    def __init__(self, client, model: str, prompt: str = JEV_PROMPT, concurrency: int = 16):
        self.client = client
        self.model = model
        self.prompt = prompt
        self.concurrency = concurrency

    def config(self) -> dict:
        return {"name": self.name, "model": self.model, "prompt": self.prompt}

    def _score(self, query: str, passage: str):
        from typesafe_sdk import Noul

        response = self.client.system_one(
            state={"query": query, "passage": passage},
            questions={"relevant": Noul(instructions=self.prompt)},
            model=self.model,
        )
        return response.nouls["relevant"].noul, response.usage.input_tokens or 0, response.model

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            answers = list(pool.map(lambda d: self._score(query, d["text"]), docs))
        latency_ms = (time.perf_counter() - start) * 1000
        return RerankResult(
            scores=[p for p, _, _ in answers],
            latency_ms=latency_ms,
            model=answers[0][2] if answers else self.model,
            usage={"input_tokens": sum(t for _, t, _ in answers), "requests": len(docs)},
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
