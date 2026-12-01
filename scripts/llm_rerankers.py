"""A small general-purpose LLM (Claude Haiku 5.5, Amazon Nova Lite) used as a reranker
through Amazon Bedrock. Claude models go through InvokeModel (the native Messages API
shape; Claude 5-family models aren't served by Converse), other models through Converse.

Unlike Jev (one request per chunk), the LLM sees a *batch* of chunks per request
(default 10) and returns, for every chunk:
  - relevance: 0-100 on a fixed rubric (absolute, so batches can be compared)
  - relevant:  yes/no "does it answer the query?"
  - its rank within the batch (the order of the returned list)

The final score is relevance / 100, minus a tiny rank-based tie-break
(< 0.001) so chunks the model put first win ties inside their batch. Scores
stay in [0, 1], so the threshold filter and calibration analyses still apply,
though they are the model's written-out numbers, not probabilities.

Claude 5-family models reject `temperature`, so it's left out for them (config shows None).
With a forced tool call they answer without a thinking block.

Refusals: Claude 5 models run safety classifiers that can decline a request
(stop_reason "refusal"; SciFact's biomedical passages sometimes trip the "bio" one).
Re-sending to the same model usually gets another refusal, so a refused batch goes
straight to `fallback_model` (Anthropic's documented client-side fallback). Fallback
tokens are reported separately in `usage` and the row's `model` names both models.

One query's batches run in parallel. A response that doesn't cover every chunk
exactly once is retried, then raised, so run.py records the query as failed.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from rerankers import RerankResult

# Bedrock cross-region inference profiles ("us." prefix). Pass --llm-model to use
# another region's profile (e.g. "eu." / "apac." / "global.").
DEFAULT_MODELS = {
    "haiku": "us.anthropic.claude-haiku-5-5",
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


def is_claude(model: str) -> bool:
    return "anthropic.claude" in model


def accepts_temperature(model: str) -> bool:
    """Claude 5-family models return a 400 error if temperature / top_p / top_k are sent."""
    return not re.search(r"claude-(haiku|sonnet|opus|fable|mythos)-[5-9]", model)


def user_message(query: str, texts: list[str]) -> str:
    passages = "\n\n".join(f'<passage id="{i}">\n{t}\n</passage>' for i, t in enumerate(texts, 1))
    return f"<query>\n{query}\n</query>\n\n{passages}\n\nJudge all {len(texts)} passages with the {TOOL_NAME} tool."


ID_KEYS = ("id", "passage_id", "passageId", "passage", "ID", "Id", "index", "idx", "passage_number")


def passage_id(judgment: dict) -> int:
    """The passage number of one judgment. Nova Lite sometimes names the field differently
    (e.g. passage_id) or writes it as text ("3", "passage 3"), so accept those too."""
    if not isinstance(judgment, dict):
        raise ValueError(f"judgment is not an object: {judgment!r}")
    keys = [k for k in ID_KEYS if k in judgment] or [k for k in judgment if "id" in k.lower()]
    if not keys:
        raise ValueError(f"no passage id in judgment {judgment!r}")
    value = judgment[keys[0]]
    if isinstance(value, bool):
        raise ValueError(f"bad passage id {value!r}")
    if isinstance(value, (int, float)):
        return int(value)
    digits = re.findall(r"\d+", str(value))
    if len(digits) != 1:
        raise ValueError(f"bad passage id {value!r}")
    return int(digits[0])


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
    # Nova Lite sometimes adds an empty {} entry to the list: skip those, then check coverage.
    judgments = [{**j, "id": passage_id(j)} for j in judgments if j != {}]
    ids = [j["id"] for j in judgments]
    if sorted(ids) != list(range(1, n + 1)):
        raise ValueError(f"expected ids 1..{n} exactly once, got {ids}")
    for j in judgments:  # checked here, inside the retry loop, not later while scoring
        if isinstance(j.get("relevance"), bool) or not isinstance(j.get("relevance"), (int, float)):
            raise ValueError(f"no numeric relevance in judgment {j!r}")
        if not isinstance(j.get("relevant"), bool):
            raise ValueError(f"no boolean 'relevant' in judgment {j!r}")
    return judgments


class Refusal(ValueError):
    """The model's safety classifier declined the request. Carries the tokens it billed."""

    def __init__(self, details, in_tok: int = 0, out_tok: int = 0):
        super().__init__(f"model refused: {details}")
        self.in_tok, self.out_tok = in_tok, out_tok


class BedrockLLMReranker:
    def __init__(
        self,
        client,
        model: str,
        name: str,
        batch_size: int = 10,
        concurrency: int = 4,
        max_attempts: int = 3,
        temperature: float = 0.0,
        fallback_model: str | None = None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.client = client
        self.model = model
        self.name = name
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.max_attempts = max_attempts
        self._temperature = temperature
        self.temperature = self._temperature_for(model)
        self.fallback_model = fallback_model

    def _temperature_for(self, model: str) -> float | None:
        return self._temperature if accepts_temperature(model) else None

    def config(self) -> dict:
        # fallback_model is deliberately not part of the cache key: it only changes answers the
        # primary model refused, and refused batches were never cached before fallback existed.
        return {
            "name": self.name,
            "model": self.model,
            "batch_size": self.batch_size,
            "temperature": self.temperature,
            "prompt_version": PROMPT_VERSION,
            "prompt": SYSTEM_PROMPT,
        }

    def _attempts(self, model: str, query: str, texts: list[str]) -> tuple[list[dict], int, int, int]:
        """Ask `model` until the answer parses. (judgments best-first, in tokens, out tokens, requests).
        A refusal is raised at once (with the tokens spent so far), not retried on the same model."""
        in_tok = out_tok = 0
        call = self._invoke_claude if is_claude(model) else self._converse
        for attempt in range(1, self.max_attempts + 1):
            try:
                content, i, o = call(model, query, texts)
            except Refusal as r:
                raise Refusal(str(r).removeprefix("model refused: "), in_tok + r.in_tok, out_tok + r.out_tok) from r
            in_tok += i
            out_tok += o
            try:
                return parse_judgments(content, len(texts)), in_tok, out_tok, attempt
            except (ValueError, KeyError, TypeError) as e:
                if attempt == self.max_attempts:
                    raise ValueError(f"bad judgments after {attempt} attempts: {e}") from e

    def _judge_batch(self, query: str, texts: list[str]) -> dict:
        try:
            judgments, i, o, n = self._attempts(self.model, query, texts)
            return {"judgments": judgments, "in": i, "out": o, "requests": n,
                    "fb_in": 0, "fb_out": 0, "fb_requests": 0, "fallback": False}
        except Refusal as r:
            if not self.fallback_model:
                raise
            judgments, fi, fo, fn = self._attempts(self.fallback_model, query, texts)
            return {"judgments": judgments, "in": r.in_tok, "out": r.out_tok, "requests": 1,
                    "fb_in": fi, "fb_out": fo, "fb_requests": fn, "fallback": True}

    def _converse(self, model: str, query: str, texts: list[str]) -> tuple[list[dict], int, int]:
        """Bedrock Converse (Nova, older Claude). Returns (content blocks, input tokens, output tokens)."""
        inference = {"maxTokens": 200 + 40 * len(texts)}
        if self._temperature_for(model) is not None:
            inference["temperature"] = self._temperature_for(model)
        response = self.client.converse(
            modelId=model,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": user_message(query, texts)}]}],
            inferenceConfig=inference,
            toolConfig={"tools": [TOOL_SPEC], "toolChoice": {"tool": {"name": TOOL_NAME}}},
        )
        usage = response.get("usage", {})
        return response["output"]["message"]["content"], usage.get("inputTokens", 0), usage.get("outputTokens", 0)

    def _invoke_claude(self, model: str, query: str, texts: list[str]) -> tuple[list[dict], int, int]:
        """Bedrock InvokeModel with a Messages API body. Content is returned in Converse's
        block shape ({"toolUse": {"input": ...}} / {"text": ...}) so parse_judgments handles both."""
        spec = TOOL_SPEC["toolSpec"]
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 300 + 60 * len(texts),  # newer tokenizer: ~30% more tokens than Haiku 4.5
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": [{"type": "text", "text": user_message(query, texts)}]}],
            "tools": [{"name": spec["name"], "description": spec["description"],
                       "input_schema": spec["inputSchema"]["json"]}],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},
        }
        if self._temperature_for(model) is not None:
            body["temperature"] = self._temperature_for(model)
        response = self.client.invoke_model(modelId=model, body=json.dumps(body),
                                            contentType="application/json", accept="application/json")
        data = json.loads(response["body"].read())
        usage = data.get("usage", {})
        in_tok, out_tok = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        if data.get("stop_reason") == "refusal":  # refusals in some categories (e.g. bio) are billed
            raise Refusal(data.get("stop_details") or data.get("content"), in_tok, out_tok)
        content = []
        for block in data.get("content", []):
            if block.get("type") == "tool_use":
                content.append({"toolUse": {"input": block["input"]}})
            elif block.get("type") == "text":
                content.append({"text": block["text"]})
        return content, in_tok, out_tok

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
        by_fallback = [False] * len(texts)
        for idx, answer in zip(batches, answers):
            judgments = answer["judgments"]
            for rank, j in enumerate(judgments):
                i = idx[int(j["id"]) - 1]
                rel = max(0, min(100, int(j["relevance"])))
                relevance[i], relevant[i], batch_rank[i] = rel, bool(j["relevant"]), rank
                by_fallback[i] = answer["fallback"]
                scores[i] = max(0.0, rel / 100 - rank / (len(judgments) * 1000))
        usage = {
            "input_tokens": sum(a["in"] for a in answers),
            "output_tokens": sum(a["out"] for a in answers),
            "requests": sum(a["requests"] for a in answers),
        }
        extra = {"relevance": relevance, "relevant": relevant, "batch_rank": batch_rank}
        model = self.model
        if any(by_fallback):
            usage.update(fallback_input_tokens=sum(a["fb_in"] for a in answers),
                         fallback_output_tokens=sum(a["fb_out"] for a in answers),
                         fallback_requests=sum(a["fb_requests"] for a in answers))
            extra["by_fallback"] = by_fallback
            model = f"{self.model}+fallback:{self.fallback_model}"
        return RerankResult(scores=scores, latency_ms=latency_ms, model=model, usage=usage, extra=extra)
