#!/usr/bin/env bash
set -euo pipefail
source_root=/workspace/src/text-embeddings-inference-v1.9.3-bge-device-norm
target_root=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target
output_root=/workspace/e2e/candle-flash-attn2-bge-microbench
raw="$output_root/stdout.log"
result="$output_root/result.json"
mkdir -p "$output_root"
[[ ! -e "$raw" && ! -e "$result" ]]
cd "$source_root"
source /root/.cargo/env
CARGO_HOME=/workspace/cache/cargo CARGO_TARGET_DIR="$target_root" \
cargo +1.92.0 run \
  --release -p text-embeddings-backend-candle --example fa2_bge_bench \
  --features cuda,flash-attn > "$raw.partial"
/usr/bin/python3 - "$raw.partial" "$result.partial" <<'PY'
import json,pathlib,sys
source,target=map(pathlib.Path,sys.argv[1:])
for line in reversed(source.read_text().splitlines()):
    try: payload=json.loads(line)
    except json.JSONDecodeError: continue
    if payload.get("schema") == "mybase-candle-flash-attn2-bge-microbench-v1":
        target.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");break
else: raise SystemExit("FA2 benchmark JSON not found")
PY
mv "$raw.partial" "$raw"
mv "$result.partial" "$result"
