"""Laya (https://github.com/NandhaKishorM/laya), an open-source decision model run
locally, as a reranker: the same yes/no question as Jev, asked as a Laya `noul`,
so score = P(yes).

Needs `pip install laya` (pulls in torch + transformers). The checkpoint downloads
from Hugging Face on first use. It runs on your own CPU/GPU, so its latency is not
comparable to the network APIs, and it has no per-call price.
"""

from __future__ import annotations

import time
from importlib.metadata import PackageNotFoundError, version

from rerankers import JEV_PROMPT, RerankResult


def laya_version() -> str | None:
    try:
        return version("laya")
    except PackageNotFoundError:
        return None


class LayaReranker:
    """One `noul` per (query, chunk), all of a query's chunks in one `predict_batch` call."""

    name = "laya"

    def __init__(self, router, model: str = "english", revision: str | None = None,
                 prompt: str = JEV_PROMPT, batch_size: int | None = None):
        self.router = router
        self.model = model  # Laya checkpoint: "english", "multilingual" or "typed-decisions"
        self.revision = revision
        self.prompt = prompt
        self.batch_size = batch_size

    def config(self) -> dict:
        return {"name": self.name, "model": self.model, "revision": self.revision,
                "prompt": self.prompt, "laya": laya_version()}

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        questions = {"relevant": {"type": "noul", "instructions": self.prompt}}
        requests = [{"state": {"query": query, "passage": d["text"]}, "questions": questions, "model": self.model}
                    for d in docs]
        start = time.perf_counter()
        results = self.router.predict_batch(requests, batch_size=self.batch_size)
        latency_ms = (time.perf_counter() - start) * 1000
        routed = {(r.get("routing") or {}).get("model", self.model) for r in results}
        return RerankResult(
            scores=[float(r["answers"]["relevant"]["noul"]) for r in results],
            latency_ms=latency_ms,
            model="laya-" + "+".join(sorted(routed)),
            usage={"requests": len(requests)},
        )
