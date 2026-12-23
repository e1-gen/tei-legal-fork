#!/usr/bin/env bash
set -euo pipefail
output=/workspace/e2e/tei-fork-f16-no-warmup-production-100k
[[ ! -e "$output/receipt.json" ]]
/venv/main/bin/python /workspace/tei_stream_production.py \
  --url http://127.0.0.1:8011/embed --input /workspace/mybase-real-100k.jsonl \
  --length-rowmaps /workspace/e2e/bge-persistent-bf16-2worker-100k \
  --output-dir "$output" --limit 100000 --dimension 1024 --max-length 2048 \
  --batch-size 128 --concurrency 4 --warmup 0 --response-format f16
