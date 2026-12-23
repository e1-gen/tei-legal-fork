#!/usr/bin/env bash
set -euo pipefail

binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target/release/text-embeddings-router
root=/workspace/e2e/tei-bge-fp8-native-smoke-v7-vectorized-kernels
mkdir -p "$root"
[[ -x "$binary" ]]
[[ -f /workspace/e2e/tei-fp8-hopper-build-v7-vectorized-kernels/receipt.json ]]
[[ ! -e "$root/summary.json" ]]

for repeat in 1 2; do
  output="$root/repeat-$repeat"; mkdir -p "$output"
  started=$(date +%s%N)
  TEI_CANDLE_FP8=1 TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=1000 \
  TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 \
  TEI_NATIVE_CHECKPOINT_ROWS=1000 \
  "$binary" --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-concurrent-requests 2048 --max-batch-tokens 98304 \
    --max-client-batch-size 128 --json-output
  ended=$(date +%s%N)
  /venv/main/bin/python /workspace/verify_tei_native_writer.py \
    --output-dir "$output" --quality-receipt "$output/quality.json"
  /usr/bin/python3 - "$output" "$started" "$ended" "$repeat" >> "$root/runs.jsonl" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); started=int(sys.argv[2]); ended=int(sys.argv[3]); repeat=int(sys.argv[4])
print(json.dumps({"repeat":repeat,"cold_wall_seconds":(ended-started)/1e9,
 "receipt":json.load(open(root/'receipt.json')),"quality":json.load(open(root/'quality.json'))},sort_keys=True))
PY
done
/usr/bin/python3 - "$root" <<'PY'
import hashlib,json,os,pathlib,sys
root=pathlib.Path(sys.argv[1]); runs=[json.loads(x) for x in (root/'runs.jsonl').read_text().splitlines()]
shas=[r['receipt']['vectors_sha256'] for r in runs]
payload={"schema":"tei-bge-fp8-native-smoke-v7-vectorized-kernels","runs":runs,
         "deterministic_sha":len(set(shas)) == 1,"vector_sha256":shas}
p=root/'summary.json'; q=root/'summary.partial'; q.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(q,p)
raise SystemExit(0 if payload['deterministic_sha'] else 3)
PY
