#!/usr/bin/env bash
# Full pipeline. Pass a query limit for a cheap smoke test:
#   scripts/run_all.sh 5      # 5 queries
#   scripts/run_all.sh        # everything
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=${DATASET:-scifact}
DEPTH=${DEPTH:-20}
LIMIT=${1:+--limit $1}

python scripts/data.py --dataset "$DATASET"
python scripts/run.py --reranker bm25   --dataset "$DATASET" --depth "$DEPTH" $LIMIT
python scripts/run.py --reranker jev    --dataset "$DATASET" --depth "$DEPTH" $LIMIT
python scripts/run.py --reranker cohere --dataset "$DATASET" --depth "$DEPTH" $LIMIT --cohere-model rerank-v3.5
