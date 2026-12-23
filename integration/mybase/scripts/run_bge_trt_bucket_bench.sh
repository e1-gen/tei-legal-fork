#!/usr/bin/env bash
set -euo pipefail

batch_size="${1:?batch size required}"
sequence_length="${2:?sequence length required}"
limit="${3:?row limit required}"
base="/workspace/e2e/bge-trt-fp8-b${batch_size}-s${sequence_length}"
build_receipt="$base/receipt.json"
while [[ ! -s "$build_receipt" ]]; do
  if ! supervisorctl status "mybase-bge-trt-fp8-build-b${batch_size}-s${sequence_length}" | grep -qE 'RUNNING|STARTING'; then
    echo "builder exited without receipt: $build_receipt" >&2
    exit 1
  fi
  sleep 5
done

root="$base/benchmark-${limit}"
result="$root/result.json"
vectors="$root/vectors.f32.npy"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$result" && ! -e "$vectors" && ! -e "$receipt" ]]

/workspace/trt-venv/bin/python /workspace/benchmark_bge_trt_static.py \
  --engine "$base/engine.plan" --input /workspace/mybase-real-100k.jsonl \
  --model /workspace/models/bge-m3 --limit "$limit" \
  --batch-size "$batch_size" --sequence-length "$sequence_length" \
  --warmup 5 --repeats 3 --vectors-output "$vectors" > "$result.partial"
mv "$result.partial" "$result"

/usr/bin/python3 - "$result" "$vectors" "$receipt" <<'PY'
import hashlib, json, os, pathlib, sys
result, vectors, receipt = map(pathlib.Path, sys.argv[1:4])
payload = {
    "schema": "mybase-bge-trt-fp8-bucket-benchmark-receipt-v1",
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
