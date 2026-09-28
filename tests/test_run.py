from rerankers import RerankResult
from run import DiskCache, rerank_all, truncate

CANDIDATES = [
    {"qid": "q1", "query": "ok", "docs": [{"id": "a", "text": "one two three", "bm25": 1.0}]},
    {"qid": "q2", "query": "fail", "docs": [{"id": "b", "text": "x", "bm25": 1.0}]},
]


class Flaky:
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def config(self):
        return {"name": self.name}

    def rerank(self, query, docs):
        self.calls += 1
        if query == "fail":
            raise RuntimeError("503")
        return RerankResult(scores=[0.5] * len(docs), latency_ms=12.0, model="m")


def test_truncate():
    assert truncate("a b c d", 2) == "a b"
    assert truncate("a b", 5) == "a b"


def test_failures_recorded_and_successes_cached(tmp_path):
    reranker = Flaky()
    rows = rerank_all(reranker, CANDIDATES, depth=10, max_words=2, cache=DiskCache(tmp_path))
    assert rows[0]["scores"] == [0.5] and "error" not in rows[0]
    assert rows[1]["error"] == "RuntimeError: 503"

    rows = rerank_all(reranker, CANDIDATES, depth=10, max_words=2, cache=DiskCache(tmp_path))
    assert reranker.calls == 3  # q1 served from cache, q2 retried
    assert rows[0]["latency_ms"] == 12.0
