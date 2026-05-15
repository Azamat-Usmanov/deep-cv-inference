#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-image_stats}"
SERVER_URL="${SERVER_URL:-localhost:8000}"
OUT_DIR="${OUT_DIR:-reports/perf_analyzer}"

mkdir -p "${OUT_DIR}"

perf_analyzer \
  -m "${MODEL_NAME}" \
  -u "${SERVER_URL}" \
  -i http \
  --shape IMAGE:224,224,3 \
  --concurrency-range 1:16:1 \
  --measurement-interval 5000 \
  --percentile 95 \
  -f "${OUT_DIR}/image_stats_perf.csv"
