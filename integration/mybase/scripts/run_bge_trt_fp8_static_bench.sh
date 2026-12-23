#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/bge-trt-fp8-b128-s512-v2/benchmark-9984
result="$root/result.json"
vectors="$root/vectors.f32.npy"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$result" && ! -e "$vectors" && ! -e "$receipt" ]]

/workspace/trt-venv/bin/python /workspace/benchmark_bge_trt_static.py \
  --engine /workspace/e2e/bge-trt-fp8-b128-s512-v2/engine.plan \
  --input /workspace/mybase-real-100k.jsonl \
  --model /workspace/models/bge-m3 \
  --limit 9984 --batch-size 128 --sequence-length 512 \
  --warmup 5 --repeats 3 --vectors-output "$vectors" > "$result.partial"
mv "$result.partial" "$result"

/usr/bin/python3 - "$result" "$vectors" "$receipt" <<'PY'
import hashlib, json, os, pathlib, sys
result, vectors, receipt = map(pathlib.Path, sys.argv[1:4])
payload = {
    "schema": "mybase-bge-trt-fp8-static-benchmark-receipt-v1",
    "result": json.loads(result.read_text()),
    "result_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
    "vectors_bytes": vectors.stat().st_size,
    "vectors_sha256": hashlib.sha256(vectors.read_bytes()).hexdigest(),
}
partial = receipt.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY
