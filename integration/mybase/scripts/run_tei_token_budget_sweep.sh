#!/usr/bin/env bash
set -euo pipefail

for budget in 32k 64k; do
  output="/workspace/tei-bge-${budget}-sweep.jsonl"
  if [[ -s "$output" && -s "$output.sha256" ]]; then
    sha256sum -c "$output.sha256"
    continue
  fi
  supervisorctl stop mybase-tei-server mybase-tei-server-32k mybase-tei-server-64k >/dev/null || true
  supervisorctl start "mybase-tei-server-${budget}" >/dev/null
  for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8010/health >/dev/null; then break; fi
    sleep 2
  done
  curl -fsS http://127.0.0.1:8010/health >/dev/null
  for pair in 32:8 32:16 64:4 64:8 128:2 128:4; do
    batch=${pair%%:*}
    concurrency=${pair##*:}
    if [[ -s "$output.partial" ]] && grep -q "\"batch_size\": $batch.*\"concurrency\": $concurrency" "$output.partial"; then
      continue
    fi
    /venv/main/bin/python /workspace/benchmark_embedding_http.py \
      --url http://127.0.0.1:8010/embed --api-format tei \
      --input /workspace/mybase_real_10k.jsonl \
      --model /workspace/models/bge-m3 --limit 10000 --max-length 512 \
      --batch-size "$batch" --concurrency "$concurrency" --warmup 2 \
      >> "$output.partial"
  done
  mv "$output.partial" "$output"
  sha256sum "$output" > "$output.sha256"
done
