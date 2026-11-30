"""A small general-purpose LLM (Claude Haiku 4.5, Amazon Nova Lite) used as a reranker
through Amazon Bedrock's Converse API.

Unlike Jev (one request per chunk), the LLM sees a *batch* of chunks per request
(default 10) and returns, for every chunk:
  - relevance: 0-100 on a fixed rubric (absolute, so batches can be compared)
  - relevant:  yes/no "does it answer the query?"
  - its rank within the batch (the order of the returned list)

The final score is relevance / 100, minus a tiny rank-based tie-break
(< 0.001) so chunks the model put first win ties inside their batch. Scores
stay in [0, 1], so the threshold filter and calibration analyses still apply,
though they are the model's written-out numbers, not probabilities.

One query's batches run in parallel. A response that doesn't cover every chunk
exactly once is retried, then raised, so run.py records the query as failed.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from rerankers import RerankResult

# Bedrock cross-region inference profiles ("us." prefix). Pass --llm-model to use
# another region's profile (e.g. "eu." / "apac." / "global.").
DEFAULT_MODELS = {
    "haiku": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "nova-lite": "us.amazon.nova-lite-v1:0",
}

PROMPT_VERSION = "batch-v1"  # bump when the prompt changes, so cached answers aren't reused

SYSTEM_PROMPT = """You judge passage relevance for a retrieval system.

For the query, judge every passage on its own against this absolute scale:
- 90-100: directly answers the query or contains the specific evidence it asks about
- 60-89: substantially relevant; answers part of it or gives strong supporting evidence
- 30-59: same topic, but does not answer the query
- 0-29: unrelated or only superficially related

Passages arrive in separate batches and scores are compared across batches, so use the
scale as written and do not spread scores out just within this batch.
Set "relevant" to true only if the passage contains information that answers the query.
Return every passage id exactly once, ordered from most to least relevant."""

TOOL_NAME = "record_judgments"
TOOL_SPEC = {
    "toolSpec": {
        "name": TOOL_NAME,
        "description": "Record a relevance judgment for every passage, most relevant first.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "judgments": {
                        "type": "array",
                        "description": "One entry per passage, ordered from most to least relevant.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer", "description": "the passage id"},
                                "relevance": {"type": "integer", "minimum": 0, "maximum": 100},
                                "relevant": {"type": "boolean"},
                            },
                            "required": ["id", "relevance", "relevant"],
                        },
                    }
                },
                "required": ["judgments"],
            }
        },
    }
}


def user_message(query: str, texts: list[str]) -> str:
    passages = "\n\n".join(f'<passage id="{i}">\n{t}\n</passage>' for i, t in enumerate(texts, 1))
    return f"<query>\n{query}\n</query>\n\n{passages}\n\nJudge all {len(texts)} passages with the {TOOL_NAME} tool."


def parse_judgments(content: list[dict], n: int) -> list[dict]:
    """Judgments in returned order (best first), checked to cover ids 1..n exactly once."""
    payload = next((b["toolUse"]["input"] for b in content if "toolUse" in b), None)
    if payload is None:  # model answered in text: accept a bare JSON object
        text = "".join(b.get("text", "") for b in content)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError(f"no tool call or JSON in response: {text[:200]!r}")
        payload = json.loads(text[start : end + 1])
    if isinstance(payload, str):
        payload = json.loads(payload)
    judgments = payload.get("judgments")
    if not isinstance(judgments, list):
        raise ValueError(f"no 'judgments' list in {str(payload)[:200]!r}")
    ids = [int(j["id"]) for j in judgments]
    if sorted(ids) != list(range(1, n + 1)):
        raise ValueError(f"expected ids 1..{n} exactly once, got {ids}")
    return judgments


class BedrockLLMReranker:
    def __init__(
        self,
        client,
        model: str,
        name: str,
        batch_size: int = 10,
        concurrency: int = 4,
        max_attempts: int = 2,
        temperature: float = 0.0,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.client = client
        self.model = model
        self.name = name
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.max_attempts = max_attempts
        self.temperature = temperature

    def config(self) -> dict:
        return {
            "name": self.name,
            "model": self.model,
            "batch_size": self.batch_size,
            "temperature": self.temperature,
            "prompt_version": PROMPT_VERSION,
            "prompt": SYSTEM_PROMPT,
        }

    def _judge_batch(self, query: str, texts: list[str]) -> tuple[list[dict], int, int, int]:
        """(judgments best-first, input tokens, output tokens, requests made)."""
        in_tok = out_tok = 0
        for attempt in range(1, self.max_attempts + 1):
            response = self.client.converse(
                modelId=self.model,
                system=[{"text": SYSTEM_PROMPT}],
                messages=[{"role": "user", "content": [{"text": user_message(query, texts)}]}],
                inferenceConfig={"temperature": self.temperature, "maxTokens": 200 + 40 * len(texts)},
                toolConfig={"tools": [TOOL_SPEC], "toolChoice": {"tool": {"name": TOOL_NAME}}},
            )
            usage = response.get("usage", {})
            in_tok += usage.get("inputTokens", 0)
            out_tok += usage.get("outputTokens", 0)
            try:
                return parse_judgments(response["output"]["message"]["content"], len(texts)), in_tok, out_tok, attempt
            except (ValueError, KeyError, TypeError) as e:
                if attempt == self.max_attempts:
                    raise ValueError(f"bad judgments after {attempt} attempts: {e}") from e

    def rerank(self, query: str, docs: list[dict]) -> RerankResult:
        texts = [d["text"] for d in docs]
        batches = [list(range(i, min(i + self.batch_size, len(texts)))) for i in range(0, len(texts), self.batch_size)]
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            answers = list(pool.map(lambda idx: self._judge_batch(query, [texts[i] for i in idx]), batches))
        latency_ms = (time.perf_counter() - start) * 1000

        scores = [0.0] * len(texts)
        relevance = [0] * len(texts)
        relevant = [False] * len(texts)
        batch_rank = [0] * len(texts)
        for idx, (judgments, _, _, _) in zip(batches, answers):
            for rank, j in enumerate(judgments):
                i = idx[int(j["id"]) - 1]
                rel = max(0, min(100, int(j["relevance"])))
                relevance[i], relevant[i], batch_rank[i] = rel, bool(j["relevant"]), rank
                scores[i] = max(0.0, rel / 100 - rank / (len(judgments) * 1000))
        return RerankResult(
            scores=scores,
            latency_ms=latency_ms,
            model=self.model,
            usage={
                "input_tokens": sum(a[1] for a in answers),
                "output_tokens": sum(a[2] for a in answers),
                "requests": sum(a[3] for a in answers),
            },
            extra={"relevance": relevance, "relevant": relevant, "batch_rank": batch_rank},
        )
