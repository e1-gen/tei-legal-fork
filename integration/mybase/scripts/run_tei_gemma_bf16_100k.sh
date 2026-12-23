#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-gemma-bf16-wire-100k
result="$root/result.json"
vectors="$root/vectors.f32.npy"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$result" && ! -e "$vectors" && ! -e "$receipt" ]]

supervisorctl start mybase-tei-binary-gemma-server >/dev/null || true
for _ in $(seq 1 120); do
  curl -fsS http://127.0.0.1:8012/health >/dev/null && break
  sleep 2
done
curl -fsS http://127.0.0.1:8012/health >/dev/null

/venv/main/bin/python /workspace/benchmark_tei_http.py \
  --url http://127.0.0.1:8012/embed --api-format tei --wire-format f16 \
  --input /workspace/mybase-real-100k.jsonl \
  --model /workspace/models/embeddinggemma-300m \
  --limit 100000 --max-length 2048 --batch-size 64 --concurrency 2 \
  --warmup 2 --accounting-prompt 'title: none | text: ' \
  --vectors-output "$vectors" > "$result.partial"
mv "$result.partial" "$result"

/usr/bin/python3 - "$result" "$vectors" "$receipt" <<'PY'
import hashlib, json, os, pathlib, sys
result_path, vectors_path, receipt_path = map(pathlib.Path, sys.argv[1:4])
payload = {
    "schema": "mybase-tei-gemma-bf16-wire-100k-v1",
    "result": json.loads(result_path.read_text()),
    "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    "vectors_bytes": vectors_path.stat().st_size,
    "vectors_sha256": hashlib.sha256(vectors_path.read_bytes()).hexdigest(),
}
partial = receipt_path.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt_path)
print(json.dumps(payload, sort_keys=True))
PY
