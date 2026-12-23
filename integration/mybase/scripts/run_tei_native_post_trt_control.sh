#!/usr/bin/env bash
set -euo pipefail
output=/workspace/e2e/tei-bge-native-post-trt-control-100k
mkdir -p "$output"
[[ ! -e "$output/receipt.json" ]]
started=$(date +%s%N)
TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=100000 \
TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
/workspace/bin/text-embeddings-router-bge-native-writer-async \
  --model-id /workspace/models/bge-m3 --dtype float16 \
  --max-concurrent-requests 2048 --max-batch-tokens 98304 \
  --max-client-batch-size 128 --json-output
ended=$(date +%s%N)
/venv/main/bin/python /workspace/verify_tei_native_writer.py \
  --output-dir "$output" --quality-receipt "$output/quality.json"
/usr/bin/python3 - "$output/receipt.json" "$output/quality.json" "$started" "$ended" "$output/control.json" <<'PY'
import hashlib,json,os,pathlib,sys
receipt,quality,started,ended,target=sys.argv[1:]
payload={"schema":"tei-native-post-trt-control-v1","receipt":json.load(open(receipt)),"quality":json.load(open(quality)),"cold_wall_seconds":(int(ended)-int(started))/1e9,"binary_sha256":"bb1dda86fa8ae98d927c6b1fc24b97f33ead31f9aad5f19616e80edccb4891ab"}
target=pathlib.Path(target);partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target);print(json.dumps(payload,sort_keys=True))
PY
