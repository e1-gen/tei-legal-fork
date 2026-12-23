#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/bge-trt-fp8-multibucket-100k
result="$root/result.json"
raw="$root/benchmark.stdout.log"
vectors="$root/vectors.f16"
quality="$root/retrieval-quality.json"
receipt="$root/receipt.json"

for _ in $(seq 1 7200); do
  status=$(supervisorctl status mybase-bge-trt-fp8-multibucket 2>/dev/null | awk '{print $2}' || true)
  [[ "$status" == EXITED || "$status" == FATAL ]] && break
  sleep 2
done
[[ -s "$vectors" ]]

# Recover the already-paid run produced by the old stdout redirection.  TRT
# warning lines precede the single machine-readable JSON line.
if ! /usr/bin/python3 -m json.tool "$result" >/dev/null 2>&1; then
  /usr/bin/python3 - "$result" "$result.partial" <<'PY'
import json,pathlib,sys
source,target=map(pathlib.Path,sys.argv[1:])
raw=source.read_text()
for line in reversed(raw.splitlines()):
    try: payload=json.loads(line)
    except json.JSONDecodeError: continue
    if payload.get("schema") == "bge-trt-fp8-multibucket-v1":
        target.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
        break
else: raise SystemExit("no benchmark result JSON found")
source.replace(source.with_name("benchmark.stdout.log"))
target.replace(source)
PY
fi

if [[ ! -s "$quality" ]]; then
  /venv/main/bin/python /workspace/benchmark_self_retrieval.py \
    --input /workspace/bench100k-groups2/group_0.jsonl \
    --input /workspace/bench100k-groups2/group_1.jsonl \
    --bf16-dir /workspace/e2e/bge-bf16-production-v2-2worker-100k \
    --fp8-dir /workspace/e2e/bge-fp8-production-v2-2worker-100k \
    --tei-vectors "$vectors" --model /workspace/models/bge-m3 --dimension 1024 \
    --queries 1000 --output "$quality"
fi
if [[ ! -s "$receipt" ]]; then
  /usr/bin/python3 - "$result" "$quality" "$receipt" <<'PY'
import hashlib,json,os,pathlib,sys
result,quality,target=map(pathlib.Path,sys.argv[1:])
payload={"schema":"bge-trt-fp8-multibucket-receipt-v1","result":json.loads(result.read_text()),"quality":json.loads(quality.read_text()),"result_sha256":hashlib.sha256(result.read_bytes()).hexdigest(),"quality_sha256":hashlib.sha256(quality.read_bytes()).hexdigest()}
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target);print(json.dumps(payload,sort_keys=True))
PY
fi
