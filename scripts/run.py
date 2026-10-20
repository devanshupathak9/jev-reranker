"""Rerank the cached BM25 candidates with one reranker and save the scores.

Usage:
    python scripts/run.py --reranker bm25   --dataset scifact --depth 20
    python scripts/run.py --reranker jev    --dataset scifact --depth 20 --limit 5
    python scripts/run.py --reranker cohere --dataset scifact --depth 20 --cohere-model rerank-v3.5
    python scripts/run.py --reranker bedrock-cohere --limit 5        # needs boto3 + AWS credentials

Every API response is cached under cache/, so re-running costs $0.
Output: results/<dataset>/<reranker>_d<depth>.jsonl (+ .meta.json)
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_candidates, write_jsonl  # noqa: E402
from rerankers import BedrockCohereReranker, BM25Reranker, CohereReranker, JevReranker  # noqa: E402

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"


def truncate(text: str, max_words: int) -> str:
    """Same cut for every reranker so nobody sees more text than the others."""
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


class DiskCache:
    def __init__(self, root: Path):
        self.root = root

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def set(self, key: str, value: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def rerank_all(
    reranker, candidates: list[dict], depth: int, max_words: int, cache: DiskCache | None, min_interval: float = 0.0
) -> list[dict]:
    """Rerank every query. Failures are recorded with an `error`, never dropped.

    `min_interval` spaces out API calls (seconds), for rate-limited keys. Cached queries don't wait.
    """
    rows = []
    last_call = float("-inf")
    for item in tqdm(candidates, desc=reranker.name):
        docs = [{**d, "text": truncate(d["text"], max_words)} for d in item["docs"][:depth]]
        key = DiskCache.key(reranker.config(), item["query"], [(d["id"], d["text"]) for d in docs])
        row = {"qid": item["qid"], "doc_ids": [d["id"] for d in docs]}
        result = cache.get(key) if cache else None
        if result is None:
            try:
                time.sleep(max(0.0, last_call + min_interval - time.monotonic()))
                last_call = time.monotonic()
                result = reranker.rerank(item["query"], docs).to_dict()
                if cache:
                    cache.set(key, result)
            except Exception as e:  # keep going; the failure is saved in the run file
                row["error"] = f"{type(e).__name__}: {e}"
                tqdm.write(f"[{item['qid']}] {row['error']}")
        if result is not None:
            row.update(result)
        rows.append(row)
    return rows


def make_reranker(args):
    if args.reranker == "bm25":
        return BM25Reranker()
    if args.reranker == "jev":
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        client = TypeSafeClient(retry=RetryPolicy(max_retries=5), timeout=60)
        return JevReranker(client, model=os.environ.get("JEV_MODEL", "jev-latest"), concurrency=args.concurrency)
    if args.reranker == "cohere":
        import cohere

        return CohereReranker(cohere.ClientV2(), model=args.cohere_model)
    if args.reranker == "bedrock-cohere":
        import boto3

        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        client = boto3.client("bedrock-runtime", region_name=region)
        return BedrockCohereReranker(client, model=args.bedrock_model)
    raise ValueError(args.reranker)


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reranker", choices=["bm25", "jev", "cohere", "bedrock-cohere"], required=True)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--depth", type=int, default=20, help="how many BM25 candidates to rerank")
    parser.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    parser.add_argument("--max-words", type=int, default=300, help="truncate every doc to this many words")
    parser.add_argument("--cohere-model", default="rerank-v3.5")
    parser.add_argument("--bedrock-model", default="cohere.rerank-v3-5:0", help="Bedrock model id for bedrock-cohere")
    parser.add_argument("--concurrency", type=int, default=16, help="parallel Jev requests per query")
    parser.add_argument("--min-interval", type=float, default=0.0,
                        help="seconds between API calls; 6.5 for a Cohere trial key (10 calls/min)")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    candidates = load_candidates(args.dataset)[: args.limit]
    reranker = make_reranker(args)
    cache = None if args.reranker == "bm25" else DiskCache(CACHE_DIR)  # BM25 is local, nothing to cache
    rows = rerank_all(reranker, candidates, args.depth, args.max_words, cache, args.min_interval)

    out = RESULTS_DIR / args.dataset / f"{reranker.name}_d{args.depth}.jsonl"
    write_jsonl(out, rows)
    failures = sum("error" in r for r in rows)
    meta = {
        **reranker.config(),
        "models_seen": sorted({r["model"] for r in rows if "model" in r}),
        "dataset": args.dataset,
        "depth": args.depth,
        "max_words": args.max_words,
        "queries": len(rows),
        "failures": failures,
        "typesafe_sdk": version("typesafe-sdk"),
        "cohere_sdk": version("cohere"),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": platform.node(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} queries ({failures} failed) -> {out}")
    return out


if __name__ == "__main__":
    main()
