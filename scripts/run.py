"""Rerank the cached BM25 candidates with one reranker and save the scores.

Usage:
    python scripts/run.py --reranker bm25   --dataset scifact --depth 20
    python scripts/run.py --reranker jev    --dataset scifact --depth 20 --limit 5
    python scripts/run.py --reranker cohere --dataset scifact --depth 20 --cohere-model rerank-v3.5
    python scripts/run.py --reranker bedrock-cohere --limit 5        # needs boto3 + AWS credentials
    python scripts/run.py --reranker haiku     --limit 5 --batch-size 10   # LLM via Bedrock, 10 chunks per call
    python scripts/run.py --reranker nova-lite --limit 5 --batch-size 5
    python scripts/run.py --reranker laya      --limit 5                    # local, needs `pip install laya`

Every API response is cached under cache/, so re-running costs $0.
Output: results/<dataset>/<reranker>_d<depth>.jsonl (+ .meta.json)
LLM runs are named <reranker>-b<batch size>, e.g. haiku-b10_d20.jsonl.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_candidates, write_jsonl  # noqa: E402
from rerankers import BedrockCohereReranker, BM25Reranker, CohereReranker, JevReranker  # noqa: E402

LLM_RERANKERS = ("haiku", "nova-lite")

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


def bedrock_client():
    import boto3
    from botocore.config import Config

    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    config = Config(retries={"max_attempts": 8, "mode": "adaptive"}, read_timeout=120)
    return boto3.client("bedrock-runtime", region_name=region, config=config)


# Where a refused batch goes. Claude Haiku 5.5's safety classifiers can decline biomedical text;
# Anthropic's documented fix is to resend the request to another Claude model.
DEFAULT_LLM_FALLBACK = {"haiku": "us.anthropic.claude-haiku-4-5-20251001-v1:0"}


def llm_fallback(args) -> str | None:
    if args.llm_fallback_model:
        return None if args.llm_fallback_model.lower() == "none" else args.llm_fallback_model
    return DEFAULT_LLM_FALLBACK.get(args.reranker)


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
        return BedrockCohereReranker(bedrock_client(), model=args.bedrock_model)
    if args.reranker in LLM_RERANKERS:
        from llm_rerankers import DEFAULT_MODELS, BedrockLLMReranker

        return BedrockLLMReranker(
            bedrock_client(),
            model=args.llm_model or DEFAULT_MODELS[args.reranker],
            name=f"{args.reranker}-b{args.batch_size}",
            batch_size=args.batch_size,
            concurrency=args.llm_concurrency,
            fallback_model=llm_fallback(args),
        )
    if args.reranker == "laya":
        from laya import Router
        from laya_reranker import LayaReranker

        # vega=False: plain encoder checkpoints only, no LLM-backed lane
        router = Router(device=args.laya_device, revision=args.laya_revision, vega=False, default=args.laya_model)
        return LayaReranker(router, model=args.laya_model, revision=args.laya_revision)
    raise ValueError(args.reranker)


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reranker", choices=["bm25", "jev", "cohere", "bedrock-cohere", *LLM_RERANKERS, "laya"],
                        required=True)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--depth", type=int, default=20, help="how many BM25 candidates to rerank")
    parser.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    parser.add_argument("--max-words", type=int, default=300, help="truncate every doc to this many words")
    parser.add_argument("--cohere-model", default="rerank-v3.5")
    parser.add_argument("--bedrock-model", default="cohere.rerank-v3-5:0", help="Bedrock model id for bedrock-cohere")
    parser.add_argument("--concurrency", type=int, default=16, help="parallel Jev requests per query")
    parser.add_argument("--llm-model", help="Bedrock model / inference profile id for haiku or nova-lite "
                                            "(default: the us. cross-region profile)")
    parser.add_argument("--llm-fallback-model", help="model for batches the LLM refuses (haiku default: "
                                                     "Haiku 4.5); 'none' to keep refusals as failures")
    parser.add_argument("--batch-size", type=int, default=10, help="chunks per LLM request (haiku, nova-lite)")
    parser.add_argument("--llm-concurrency", type=int, default=4, help="parallel LLM batch requests per query")
    parser.add_argument("--laya-model", default="english", choices=["english", "multilingual", "typed-decisions"])
    parser.add_argument("--laya-revision", help="pin a Laya checkpoint revision (Hugging Face commit)")
    parser.add_argument("--laya-device", help="cpu / mps / cuda (default: auto)")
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
        "fallback_model": getattr(reranker, "fallback_model", None),
        "served_by_fallback": sum("fallback_requests" in r.get("usage", {}) for r in rows),
        "dataset": args.dataset,
        "depth": args.depth,
        "max_words": args.max_words,
        "queries": len(rows),
        "failures": failures,
        "typesafe_sdk": version("typesafe-sdk"),
        "cohere_sdk": version("cohere"),
        "laya": installed_version("laya"),
        "boto3": installed_version("boto3"),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": platform.node(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} queries ({failures} failed) -> {out}")
    return out


if __name__ == "__main__":
    main()
