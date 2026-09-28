"""Download a BEIR dataset and build the BM25 candidates that every reranker shares.

Usage:
    python scripts/data.py --dataset scifact --depth 100
"""

import argparse
import csv
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download(name: str) -> Path:
    """Fetch a BEIR dataset zip once and unpack it to data/<name>/."""
    target = DATA_DIR / name
    if (target / "corpus.jsonl").exists():
        return target
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / f"{name}.zip"
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(BEIR_URL.format(name=name), zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    zip_path.unlink()
    return target


def load_corpus(path: Path) -> dict[str, str]:
    corpus = {}
    for row in read_jsonl(path / "corpus.jsonl"):
        title = row.get("title", "").strip()
        corpus[str(row["_id"])] = f"{title}. {row['text']}" if title else row["text"]
    return corpus


def load_qrels(path: Path, split: str = "test") -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    return qrels


def load_queries(path: Path, qids: set[str]) -> dict[str, str]:
    return {str(r["_id"]): r["text"] for r in read_jsonl(path / "queries.jsonl") if str(r["_id"]) in qids}


def bm25_candidates(corpus: dict[str, str], queries: dict[str, str], depth: int) -> dict[str, list[tuple[str, float]]]:
    """Top-`depth` (doc_id, bm25_score) per query, best first."""
    import bm25s

    doc_ids = list(corpus)
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([corpus[d] for d in doc_ids], stopwords="en", show_progress=False), show_progress=False)
    qids = list(queries)
    hits, scores = retriever.retrieve(
        bm25s.tokenize([queries[q] for q in qids], stopwords="en", show_progress=False),
        k=min(depth, len(doc_ids)),
        show_progress=False,
    )
    return {
        qid: [(doc_ids[int(i)], float(s)) for i, s in zip(hits[n], scores[n])]
        for n, qid in enumerate(qids)
    }


def candidates_path(dataset: str) -> Path:
    return DATA_DIR / dataset / "candidates.jsonl"


def build_candidates(dataset: str, depth: int = 100) -> Path:
    path = download(dataset)
    corpus = load_corpus(path)
    qrels = load_qrels(path)
    queries = load_queries(path, set(qrels))
    ranked = bm25_candidates(corpus, queries, depth)
    rows = [
        {
            "qid": qid,
            "query": queries[qid],
            "docs": [{"id": d, "text": corpus[d], "bm25": s} for d, s in ranked[qid]],
        }
        for qid in queries
    ]
    out = candidates_path(dataset)
    write_jsonl(out, rows)

    recall = sum(
        len({d for d, _ in ranked[q]} & {d for d, r in qrels[q].items() if r > 0}) / max(1, sum(r > 0 for r in qrels[q].values()))
        for q in queries
    ) / len(queries)
    print(f"{dataset}: {len(rows)} queries, {len(corpus)} docs, BM25 recall@{depth} = {recall:.3f} -> {out}")
    return out


def load_candidates(dataset: str) -> list[dict]:
    return read_jsonl(candidates_path(dataset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="scifact", help="any BEIR dataset name, e.g. scifact, nfcorpus, fiqa")
    parser.add_argument("--depth", type=int, default=100, help="BM25 candidates kept per query")
    args = parser.parse_args()
    build_candidates(args.dataset, args.depth)
