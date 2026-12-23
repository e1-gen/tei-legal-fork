#!/usr/bin/env bash
set -euo pipefail

while supervisorctl status mybase-gemma-fp8-bounded-v2-100k 2>/dev/null | grep -q RUNNING; do
  sleep 5
done

test -s /workspace/e2e/gemma-fp8-512-bounded-v2-100k.f16
supervisorctl start mybase-tei-server-64k >/dev/null
for _ in $(seq 1 60); do
  curl -fsS http://127.0.0.1:8010/health >/dev/null && break
  sleep 2
done
curl -fsS http://127.0.0.1:8010/health >/dev/null

output=/workspace/tei-bge-fair-100k-repeat2.jsonl
: > "${output}.partial"
for repeat in 1 2 3 4 5; do
  /venv/main/bin/python /workspace/benchmark_embedding_http.py \
    --url http://127.0.0.1:8010/embed --api-format tei \
    --input /workspace/mybase-real-100k.jsonl --model /workspace/models/bge-m3 \
    --limit 100000 --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2 \
    >> "${output}.partial"
done
mv "${output}.partial" "$output"
sha256sum "$output" > "${output}.sha256"
