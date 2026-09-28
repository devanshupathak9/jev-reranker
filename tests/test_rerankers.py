from types import SimpleNamespace

from rerankers import BM25Reranker, CohereReranker, JevReranker

DOCS = [{"id": "a", "text": "cats purr", "bm25": 3.0}, {"id": "b", "text": "dogs bark", "bm25": 1.0}]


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


class FakeCohere:
    def __init__(self):
        self.v2 = self

    def rerank(self, model, query, documents, max_tokens_per_doc):
        results = [SimpleNamespace(index=1, relevance_score=0.8), SimpleNamespace(index=0, relevance_score=0.2)]
        meta = SimpleNamespace(billed_units=SimpleNamespace(search_units=1.0))
        return SimpleNamespace(results=results, meta=meta)


def test_bm25_keeps_first_stage_scores():
    assert BM25Reranker().rerank("q", DOCS).scores == [3.0, 1.0]


def test_jev_one_noul_per_doc_in_input_order():
    client = FakeJev()
    result = JevReranker(client, model="jev-test").rerank("what barks?", DOCS)
    assert result.scores == [0.1, 0.9]
    assert result.usage == {"input_tokens": 20, "requests": 2}
    assert result.model == "jev-test-1"
    state, questions, model = client.calls[0]
    assert set(state) == {"query", "passage"} and model == "jev-test"
    assert questions["relevant"].type == "noul"


def test_cohere_scores_mapped_back_to_input_order():
    result = CohereReranker(FakeCohere()).rerank("what barks?", DOCS)
    assert result.scores == [0.2, 0.8]
    assert result.usage["search_units"] == 1.0
