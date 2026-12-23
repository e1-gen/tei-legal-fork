#!/usr/bin/env bash
set -euo pipefail

quality=/workspace/bge-m3c-real-10k.quality.json
output=/workspace/tei-bge-http-length-bucketed.jsonl
while [[ ! -s "$quality" ]]; do sleep 5; done
if [[ -s "$output" && -s "$output.sha256" ]]; then
  sha256sum -c "$output.sha256"
  exit 0
fi

supervisorctl start mybase-tei-server >/dev/null
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8010/health >/dev/null; then break; fi
  sleep 2
done
curl -fsS http://127.0.0.1:8010/health >/dev/null

for concurrency in 4 8 16 32; do
  if [[ -s "$output.partial" ]] && grep -q "\"concurrency\": $concurrency" "$output.partial"; then
    continue
  fi
  /venv/main/bin/python /workspace/benchmark_embedding_http.py \
    --url http://127.0.0.1:8010/embed --api-format tei \
    --input /workspace/mybase_real_10k.jsonl \
    --model /workspace/models/bge-m3 --limit 10000 --max-length 512 \
    --batch-size 32 --concurrency "$concurrency" --warmup 2 \
    --sort-by-length >> "$output.partial"
done
mv "$output.partial" "$output"
sha256sum "$output" > "$output.sha256"
