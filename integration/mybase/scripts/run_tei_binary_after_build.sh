#!/usr/bin/env bash
set -euo pipefail
build_receipt=/workspace/e2e/tei-binary-f16-build.receipt.json
for _ in $(seq 1 3600); do
  [[ -s "$build_receipt" ]] && break
  sleep 2
done
[[ -s "$build_receipt" ]]

supervisorctl start mybase-tei-binary-f16-server >/dev/null || true
for _ in $(seq 1 120); do
  curl -fsS http://127.0.0.1:8011/health >/dev/null && break
  sleep 2
done
curl -fsS http://127.0.0.1:8011/health >/dev/null
curl -fsS http://127.0.0.1:8010/health >/dev/null

/venv/main/bin/python /workspace/benchmark_tei_binary_parity.py \
  --stock-url http://127.0.0.1:8010/embed --fork-url http://127.0.0.1:8011/embed \
  --input /workspace/mybase-real-100k.jsonl --limit 128 --dimension 1024 \
  --output /workspace/e2e/tei-binary-f16-parity-128.json

# The parity gate needs both servers; production ablations must not retain the
# stock server's VRAM allocation.
supervisorctl stop mybase-tei-server-64k >/dev/null

run_stream() {
  local format="$1" output="$2"
  [[ ! -e "$output/receipt.json" ]]
  /venv/main/bin/python /workspace/tei_stream_production.py \
    --url http://127.0.0.1:8011/embed --input /workspace/mybase-real-100k.jsonl \
    --length-rowmaps /workspace/e2e/bge-persistent-bf16-2worker-100k \
    --output-dir "$output" --limit 100000 --dimension 1024 --max-length 2048 \
    --batch-size 128 --concurrency 4 --warmup 2 --response-format "$format"
}

run_stream json /workspace/e2e/tei-fork-json-stream-100k
run_stream f16 /workspace/e2e/tei-fork-f16-stream-repeat1-100k
run_stream f16 /workspace/e2e/tei-fork-f16-stream-repeat2-100k
run_stream f16 /workspace/e2e/tei-fork-f16-stream-repeat3-100k

/venv/main/bin/python /workspace/compare_f16_vector_runs.py \
  --left /workspace/e2e/tei-fork-json-stream-100k/vectors.f16 \
  --right /workspace/e2e/tei-fork-f16-stream-repeat1-100k/vectors.f16 \
  --rows 100000 --dimension 1024 \
  --output /workspace/e2e/tei-fork-json-vs-f16-100k.json
