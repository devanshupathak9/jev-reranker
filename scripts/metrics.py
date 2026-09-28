"""Ranking metrics and the chunk-filter analysis. Pure functions, no API calls.

The chunk-filter question: instead of always passing the top-k chunks to the
LLM, can we keep only chunks whose reranker score is above a threshold?
"""

import json
import math
from pathlib import Path

import pandas as pd


def rank(doc_ids: list[str], scores: list[float]) -> list[str]:
    """Doc ids best-first. Ties keep input (BM25) order."""
    order = sorted(range(len(doc_ids)), key=lambda i: -scores[i])
    return [doc_ids[i] for i in order]


def ndcg_at_k(ranking: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr_at_k(ranking: list[str], rels: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranking[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranking: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    return len(relevant & set(ranking[:k])) / len(relevant) if relevant else 0.0


def load_run(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(rows: list[dict], qrels: dict[str, dict[str, int]]) -> pd.DataFrame:
    """One row per successful query with nDCG@10, MRR@10, Recall@5/10, latency."""
    out = []
    for row in rows:
        if "error" in row or row["qid"] not in qrels:
            continue
        ranking = rank(row["doc_ids"], row["scores"])
        rels = qrels[row["qid"]]
        out.append({
            "qid": row["qid"],
            "ndcg@10": ndcg_at_k(ranking, rels, 10),
            "mrr@10": mrr_at_k(ranking, rels, 10),
            "recall@5": recall_at_k(ranking, rels, 5),
            "recall@10": recall_at_k(ranking, rels, 10),
            "latency_ms": row.get("latency_ms", 0.0),
        })
    return pd.DataFrame(out)


def _filter_stats(kept: list[list[str]], rows: list[dict], qrels) -> dict:
    """Precision/recall of the kept chunks, measured against relevant docs *in the candidate pool*."""
    n_kept = n_hit = n_rel = 0
    empty = 0
    for docs, row in zip(kept, rows):
        rels = qrels.get(row["qid"], {})
        relevant = {d for d in row["doc_ids"] if rels.get(d, 0) > 0}
        n_kept += len(docs)
        n_hit += len(relevant & set(docs))
        n_rel += len(relevant)
        empty += not docs
    n = max(1, len(rows))
    return {
        "avg_kept": n_kept / n,
        "precision": n_hit / n_kept if n_kept else 0.0,
        "recall": n_hit / n_rel if n_rel else 0.0,
        "empty_rate": empty / n,
    }


def threshold_sweep(rows: list[dict], qrels, thresholds) -> pd.DataFrame:
    """Keep every chunk with score >= t."""
    rows = [r for r in rows if "error" not in r]
    out = []
    for t in thresholds:
        kept = [[d for d, s in zip(r["doc_ids"], r["scores"]) if s >= t] for r in rows]
        out.append({"threshold": t, **_filter_stats(kept, rows, qrels)})
    return pd.DataFrame(out)


def topk_filter(rows: list[dict], qrels, ks) -> pd.DataFrame:
    """The usual RAG baseline: always keep the top-k chunks."""
    rows = [r for r in rows if "error" not in r]
    out = []
    for k in ks:
        kept = [rank(r["doc_ids"], r["scores"])[:k] for r in rows]
        out.append({"k": k, **_filter_stats(kept, rows, qrels)})
    return pd.DataFrame(out)


def calibration(rows: list[dict], qrels, bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Reliability table + expected calibration error, treating score as P(relevant)."""
    scores, labels = [], []
    for r in rows:
        if "error" in r:
            continue
        rels = qrels.get(r["qid"], {})
        scores += r["scores"]
        labels += [int(rels.get(d, 0) > 0) for d in r["doc_ids"]]
    df = pd.DataFrame({"score": scores, "label": labels})
    df["bin"] = pd.cut(df["score"].clip(0, 1), bins=[i / bins for i in range(bins + 1)], include_lowest=True)
    table = df.groupby("bin", observed=True).agg(mean_score=("score", "mean"), frac_relevant=("label", "mean"), n=("label", "size")).reset_index()
    ece = float((table["n"] * (table["mean_score"] - table["frac_relevant"]).abs()).sum() / max(1, len(df)))
    return table, ece
