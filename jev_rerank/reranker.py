"""Rerank chunks for a query with TypeSafe Jev.

    JevReranker(model).rerank(query, chunks, top_n=5) -> list[RankedChunk]

`chunks` can be plain strings or LangChain `Document`s (anything with a
`page_content` attribute). Each RankedChunk keeps the original object, its
position in the input list and its relevance score, best first.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

DEFAULT_PROMPT = "Does this passage contain information that answers the query?"


@dataclass
class RankedChunk:
    index: int  # position in the input list
    score: float
    chunk: Any  # the original str or Document

    @property
    def text(self) -> str:
        return chunk_text(self.chunk)


@dataclass
class JevScores:
    scores: list[float]
    model: str
    input_tokens: int = 0
    latency_ms: float = 0.0
    requests: int = 0


def chunk_text(chunk: Any) -> str:
    """Text of a str or a LangChain Document."""
    if isinstance(chunk, str):
        return chunk
    text = getattr(chunk, "page_content", None)
    if text is None:
        raise TypeError(f"chunks must be str or have .page_content, got {type(chunk).__name__}")
    return text


def truncate(text: str, max_words: int | None) -> str:
    if max_words is None:
        return text
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


class JevReranker:
    """Pointwise: score = P(yes) for "does this passage answer the query?".

    Every chunk gets its own request, so chunks can't influence each other;
    requests for one query run in parallel. Scores are probabilities in [0, 1],
    which is what makes `threshold` meaningful.

    API key: pass `api_key=...`, or leave it out and set TYPESAFE_API_KEY in
    the environment (e.g. load your .env with python-dotenv before creating
    the reranker). The SDK raises a clear error if neither is set.

    Model: pass `model=...`, or leave it out to use JEV_MODEL from the
    environment; if that is unset too, the SDK default (jev-latest) is used.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        client=None,
        prompt: str = DEFAULT_PROMPT,
        concurrency: int = 16,
        max_words: int | None = None,
        timeout: float = 60,
        max_retries: int = 5,
    ):
        if client is None:
            from typesafe_sdk import RetryPolicy, TypeSafeClient

            client = TypeSafeClient(api_key=api_key, retry=RetryPolicy(max_retries=max_retries), timeout=timeout)
        self.client = client
        self.model = model or os.environ.get("JEV_MODEL") or None
        self.prompt = prompt
        self.concurrency = concurrency
        self.max_words = max_words

    def _score_one(self, query: str, passage: str) -> tuple[float, int, str]:
        from typesafe_sdk import Noul

        response = self.client.system_one(
            state={"query": query, "passage": passage},
            questions={"relevant": Noul(instructions=self.prompt)},
            model=self.model,
        )
        return response.nouls["relevant"].noul, response.usage.input_tokens or 0, response.model

    def score_detailed(self, query: str, texts: list[str]) -> JevScores:
        """Scores plus the model that answered, token usage and wall-clock latency."""
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            answers = list(pool.map(lambda t: self._score_one(query, t), texts))
        return JevScores(
            scores=[p for p, _, _ in answers],
            model=answers[0][2] if answers else (self.model or ""),
            input_tokens=sum(t for _, t, _ in answers),
            latency_ms=(time.perf_counter() - start) * 1000,
            requests=len(texts),
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        return self.score_detailed(query, texts).scores

    def rerank(
        self,
        query: str,
        chunks: Sequence[Any],
        top_n: int | None = 5,
        threshold: float | None = None,
    ) -> list[RankedChunk]:
        """Top `top_n` chunks, best first. `top_n=None` keeps all of them.

        `threshold` additionally drops chunks scoring below it, so fewer than
        `top_n` (possibly none) can come back.
        """
        if not chunks:
            return []
        texts = [truncate(chunk_text(c), self.max_words) for c in chunks]
        scores = self.score(query, texts)
        # sorted() is stable, so ties keep input order
        ranked = sorted(
            (RankedChunk(index=i, score=s, chunk=c) for i, (c, s) in enumerate(zip(chunks, scores))),
            key=lambda r: -r.score,
        )
        if threshold is not None:
            ranked = [r for r in ranked if r.score >= threshold]
        return ranked if top_n is None else ranked[:top_n]


def rerank(query: str, chunks: Sequence[Any], top_n: int | None = 5, threshold: float | None = None, **kwargs) -> list[RankedChunk]:
    """One-off Jev rerank. Builds a client each call; keep a JevReranker around in a loop."""
    return JevReranker(**kwargs).rerank(query, chunks, top_n=top_n, threshold=threshold)
