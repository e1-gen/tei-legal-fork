#!/usr/bin/env bash
set -euo pipefail

while supervisorctl status mybase-bge-onnx-fp8 2>/dev/null | grep -Eq 'RUNNING|STARTING'; do sleep 5; done

input=/workspace/mybase-real-100k.jsonl
if [[ ! -s "$input.manifest.json" ]]; then
  /venv/main/bin/python /workspace/combine_jsonl_shards.py \
    --input-template '/workspace/bench100k/input_{worker_id}' \
    --shards 8 --output "$input"
fi

supervisorctl stop mybase-tei-server mybase-tei-server-32k mybase-tei-server-64k >/dev/null || true
supervisorctl start mybase-tei-server-64k >/dev/null
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8010/health >/dev/null; then break; fi
  sleep 2
done
curl -fsS http://127.0.0.1:8010/health >/dev/null

output=/workspace/tei-bge-fair-100k.jsonl
for repeat in 1 2 3 4 5; do
  if [[ -s "$output.partial" ]] && [[ "$(wc -l < "$output.partial")" -ge "$repeat" ]]; then
    continue
  fi
  /venv/main/bin/python /workspace/benchmark_embedding_http.py \
    --url http://127.0.0.1:8010/embed --api-format tei \
    --input "$input" --model /workspace/models/bge-m3 \
    --limit 100000 --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2 \
    >> "$output.partial"
done
mv "$output.partial" "$output"
sha256sum "$output" > "$output.sha256"
