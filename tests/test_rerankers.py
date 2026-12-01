"""Offline tests for the LLM (Bedrock) and Laya rerankers, using fake clients."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from laya_reranker import LayaReranker  # noqa: E402
from llm_rerankers import TOOL_NAME, BedrockLLMReranker, parse_judgments  # noqa: E402


def docs(*texts):
    return [{"id": f"d{i}", "text": t} for i, t in enumerate(texts)]


class FakeBedrock:
    """Scores a passage by how many times 'good' appears; returns judgments best-first."""

    def __init__(self, bad_first=0, text_only=False):
        self.calls = []
        self.bad_first = bad_first
        self.text_only = text_only

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        message = kwargs["messages"][0]["content"][0]["text"]
        passages = re.findall(r'<passage id="(\d+)">\n(.*?)\n</passage>', message, re.S)
        judgments = [{"id": int(i), "relevance": min(100, 30 * t.count("good")), "relevant": "good" in t}
                     for i, t in passages]
        judgments.sort(key=lambda j: -j["relevance"])
        if self.bad_first:
            self.bad_first -= 1
            judgments = judgments[:-1]  # drop one passage: invalid
        if self.text_only:
            import json
            content = [{"text": "Here you go: " + json.dumps({"judgments": judgments})}]
        else:
            content = [{"toolUse": {"toolUseId": "t1", "name": TOOL_NAME, "input": {"judgments": judgments}}}]
        return {"output": {"message": {"content": content}}, "usage": {"inputTokens": 100, "outputTokens": 20}}


def test_llm_batches_chunks_and_scores_in_input_order():
    client = FakeBedrock()
    r = BedrockLLMReranker(client, model="m", name="haiku-b2", batch_size=2)
    texts = ["bad", "good good", "good", "nothing", "good good good"]
    result = r.rerank("q", docs(*texts))
    assert len(client.calls) == 3  # 5 chunks, 2 per request
    assert all(c["toolConfig"]["toolChoice"] == {"tool": {"name": TOOL_NAME}} for c in client.calls)
    assert all(c["inferenceConfig"]["temperature"] == 0.0 for c in client.calls)
    assert result.extra["relevance"] == [0, 60, 30, 0, 90]
    assert result.extra["relevant"] == [False, True, True, False, True]
    assert sorted(range(5), key=lambda i: -result.scores[i])[:3] == [4, 1, 2]
    assert all(0.0 <= s <= 1.0 for s in result.scores)
    assert result.usage == {"input_tokens": 300, "output_tokens": 60, "requests": 3}
    assert "extra" in result.to_dict()


class FakeClaudeInvoke(FakeBedrock):
    """Bedrock InvokeModel with a Messages API body, answering the same way as FakeBedrock."""

    def __init__(self, refuse=False, **kw):
        super().__init__(**kw)
        self.refuse = refuse

    def invoke_model(self, modelId, body, **kwargs):
        import io
        import json
        req = json.loads(body)
        self.calls.append(req)
        if self.refuse:
            out = {"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 50, "output_tokens": 0}}
        else:
            text = req["messages"][0]["content"][0]["text"]
            converse = self.converse(messages=[{"content": [{"text": text}]}])
            self.calls.pop()
            judgments = converse["output"]["message"]["content"][0]["toolUse"]["input"]
            out = {"content": [{"type": "tool_use", "id": "t1", "name": TOOL_NAME, "input": judgments}],
                   "stop_reason": "tool_use", "usage": {"input_tokens": 100, "output_tokens": 20}}
        return {"body": io.BytesIO(json.dumps(out).encode())}


def test_claude_5_uses_invoke_model_without_temperature():
    client = FakeClaudeInvoke()
    r = BedrockLLMReranker(client, model="us.anthropic.claude-haiku-5-5", name="haiku-b2", batch_size=2)
    result = r.rerank("q", docs("bad", "good good", "good"))
    assert len(client.calls) == 2
    assert all("temperature" not in c for c in client.calls)
    assert all(c["tool_choice"] == {"type": "tool", "name": TOOL_NAME} for c in client.calls)
    assert all(c["tools"][0]["input_schema"]["required"] == ["judgments"] for c in client.calls)
    assert result.extra["relevance"] == [0, 60, 30]
    assert result.usage == {"input_tokens": 200, "output_tokens": 40, "requests": 2}
    assert r.config()["temperature"] is None


def test_older_claude_keeps_temperature():
    client = FakeClaudeInvoke()
    r = BedrockLLMReranker(client, model="us.anthropic.claude-haiku-4-5-20251001-v1:0", name="n")
    r.rerank("q", docs("good"))
    assert client.calls[0]["temperature"] == 0.0


def test_claude_refusal_without_fallback_fails_after_one_request():
    client = FakeClaudeInvoke(refuse=True)
    with pytest.raises(ValueError, match="refused"):
        BedrockLLMReranker(client, model="anthropic.claude-haiku-5-5", name="n").rerank("q", docs("good"))
    assert len(client.calls) == 1  # a refusal is not retried on the same model


class RefusesOneModel(FakeClaudeInvoke):
    def __init__(self, refusing_model):
        super().__init__()
        self.refusing_model = refusing_model
        self.models = []

    def invoke_model(self, modelId, body, **kwargs):
        self.models.append(modelId)
        self.refuse = modelId == self.refusing_model
        return super().invoke_model(modelId, body, **kwargs)


def test_claude_refusal_goes_to_the_fallback_model():
    primary, fallback = "us.anthropic.claude-haiku-5-5", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    client = RefusesOneModel(primary)
    r = BedrockLLMReranker(client, model=primary, name="haiku-b10", fallback_model=fallback)
    result = r.rerank("q", docs("bad", "good good"))
    assert client.models == [primary, fallback]
    assert "temperature" not in client.calls[0] and client.calls[1]["temperature"] == 0.0
    assert result.extra["relevance"] == [0, 60]
    assert result.extra["by_fallback"] == [True, True]
    assert result.model == f"{primary}+fallback:{fallback}"
    assert result.usage == {"input_tokens": 50, "output_tokens": 0, "requests": 1,
                            "fallback_input_tokens": 100, "fallback_output_tokens": 20, "fallback_requests": 1}
    assert "fallback" not in str(r.config())  # cached non-refused answers stay valid


def test_no_fallback_fields_when_nothing_was_refused():
    client = FakeClaudeInvoke()
    r = BedrockLLMReranker(client, model="us.anthropic.claude-haiku-5-5", name="n", fallback_model="x")
    result = r.rerank("q", docs("good"))
    assert "fallback_input_tokens" not in result.usage and "by_fallback" not in result.extra
    assert result.model == "us.anthropic.claude-haiku-5-5"


def test_llm_rank_breaks_ties_inside_a_batch_only_slightly():
    r = BedrockLLMReranker(FakeBedrock(), model="m", name="n", batch_size=10)
    result = r.rerank("q", docs("good", "good"))
    assert result.scores[0] != result.scores[1]
    assert abs(result.scores[0] - 0.30) < 0.001 and abs(result.scores[1] - 0.30) < 0.001


def test_llm_retries_an_incomplete_answer_then_succeeds():
    client = FakeBedrock(bad_first=1)
    result = BedrockLLMReranker(client, model="m", name="n", batch_size=10).rerank("q", docs("good", "bad"))
    assert len(client.calls) == 2
    assert result.usage["requests"] == 2 and result.usage["input_tokens"] == 200


def test_llm_raises_when_answers_stay_bad():
    client = FakeBedrock(bad_first=5)
    with pytest.raises(ValueError, match="bad judgments after 3 attempts"):
        BedrockLLMReranker(client, model="m", name="n").rerank("q", docs("good", "bad"))


def test_llm_accepts_json_in_text_when_no_tool_call():
    result = BedrockLLMReranker(FakeBedrock(text_only=True), model="m", name="n").rerank("q", docs("bad", "good"))
    assert result.extra["relevance"] == [0, 30]


def test_parse_judgments_rejects_duplicate_ids():
    content = [{"toolUse": {"input": {"judgments": [{"id": 1, "relevance": 5, "relevant": False}] * 2}}}]
    with pytest.raises(ValueError, match="exactly once"):
        parse_judgments(content, 2)


def test_llm_config_changes_with_batch_size_so_cache_keys_differ():
    a = BedrockLLMReranker(None, model="m", name="n", batch_size=5).config()
    b = BedrockLLMReranker(None, model="m", name="n", batch_size=10).config()
    assert a != b


class FakeRouter:
    def __init__(self):
        self.requests = None

    def predict_batch(self, requests, batch_size=None):
        self.requests = requests
        return [{"answers": {"relevant": {"noul": 0.9 if "good" in r["state"]["passage"] else 0.1}},
                 "routing": {"model": r["model"]}} for r in requests]


def test_laya_one_noul_per_chunk_in_one_batch_call():
    router = FakeRouter()
    result = LayaReranker(router, model="english").rerank("q", docs("bad", "good"))
    assert result.scores == [0.1, 0.9]
    assert result.model == "laya-english"
    assert len(router.requests) == 2
    q = router.requests[0]["questions"]["relevant"]
    assert q["type"] == "noul" and q["instructions"].startswith("Does this passage")
    assert router.requests[0]["model"] == "english"
    assert "extra" not in result.to_dict()


def test_parse_judgments_accepts_other_id_spellings():
    content = [{"toolUse": {"input": {"judgments": [
        {"passage_id": 2, "relevance": 90, "relevant": True},
        {"id": "passage 3", "relevance": 50, "relevant": False},
        {"ID": "1", "relevance": 10, "relevant": False},
    ]}}}]
    assert [j["id"] for j in parse_judgments(content, 3)] == [2, 3, 1]


def test_parse_judgments_rejects_a_judgment_without_any_id():
    content = [{"toolUse": {"input": {"judgments": [{"relevance": 5, "relevant": False}]}}}]
    with pytest.raises(ValueError, match="no passage id"):
        parse_judgments(content, 1)


def test_parse_judgments_skips_empty_entries():
    content = [{"toolUse": {"input": {"judgments": [
        {"id": 2, "relevance": 90, "relevant": True}, {}, {"id": 1, "relevance": 10, "relevant": False}, {},
    ]}}}]
    assert [j["id"] for j in parse_judgments(content, 2)] == [2, 1]


def test_parse_judgments_rejects_missing_relevance_so_it_is_retried():
    content = [{"toolUse": {"input": {"judgments": [{"id": 1, "relevant": True}]}}}]
    with pytest.raises(ValueError, match="no numeric relevance"):
        parse_judgments(content, 1)
