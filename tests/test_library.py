from types import SimpleNamespace

import pytest

from jev_rerank import JevReranker

CHUNKS = ["cats purr", "dogs bark", "dogs wag tails"]


class FakeJev:
    """Mimics TypeSafeClient.system_one: P(yes) is high when the passage mentions dogs."""

    def __init__(self):
        self.calls = []

    def system_one(self, state, questions, model=None):
        self.calls.append((state, questions, model))
        p = 0.9 if "dogs" in state["passage"] else 0.1
        return SimpleNamespace(
            nouls={"relevant": SimpleNamespace(noul=p)},
            usage=SimpleNamespace(input_tokens=10),
            model="jev-test-1",
        )


def Document(page_content, metadata=None):
    """Stand-in for a LangChain Document; the library only reads .page_content."""
    return SimpleNamespace(page_content=page_content, metadata=metadata or {})


def test_rerank_strings_top_n_best_first():
    top = JevReranker(client=FakeJev()).rerank("what barks?", CHUNKS, top_n=2)
    assert [(r.index, r.score, r.text) for r in top] == [(1, 0.9, "dogs bark"), (2, 0.9, "dogs wag tails")]


def test_top_n_none_keeps_all_and_threshold_filters():
    jev = JevReranker(client=FakeJev())
    assert [r.index for r in jev.rerank("q", CHUNKS, top_n=None)] == [1, 2, 0]
    assert [r.index for r in jev.rerank("q", CHUNKS, top_n=5, threshold=0.5)] == [1, 2]
    assert jev.rerank("q", CHUNKS, threshold=0.95) == []
    assert jev.rerank("q", []) == []


def test_documents_are_returned_as_is():
    docs = [Document(t, {"src": i}) for i, t in enumerate(CHUNKS)]
    top = JevReranker(client=FakeJev()).rerank("q", docs, top_n=1)
    assert top[0].chunk is docs[1]


def test_one_jev_request_per_chunk_with_model_and_usage(monkeypatch):
    monkeypatch.delenv("JEV_MODEL", raising=False)
    client = FakeJev()
    result = JevReranker("jev-test", client=client).score_detailed("q", CHUNKS[:2])
    assert result.scores == [0.1, 0.9]
    assert (result.input_tokens, result.requests, result.model) == (20, 2, "jev-test-1")
    state, questions, model = client.calls[0]
    assert set(state) == {"query", "passage"} and model == "jev-test"
    assert questions["relevant"].type == "noul"


def test_max_words_truncates_what_jev_sees():
    client = FakeJev()
    JevReranker(client=client, max_words=1).rerank("q", ["dogs bark loudly"])
    assert client.calls[0][0]["passage"] == "dogs"


def test_bad_chunk_type():
    with pytest.raises(TypeError):
        JevReranker(client=FakeJev()).rerank("q", [42])


def test_model_falls_back_to_jev_model_env(monkeypatch):
    monkeypatch.setenv("JEV_MODEL", "jev-from-env")
    assert JevReranker(client=FakeJev()).model == "jev-from-env"
    assert JevReranker("jev-explicit", client=FakeJev()).model == "jev-explicit"


def test_missing_api_key_is_a_clear_error(monkeypatch):
    from typesafe_sdk import TypeSafeError

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(TypeSafeError, match="TYPESAFE_API_KEY"):
        JevReranker()
