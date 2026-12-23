#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/bge-trt-fp8-b128-s512-v2
engine="$root/engine.plan"
log="$root/build.log"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$engine" && ! -e "$receipt" ]]

started=$(date +%s)
/workspace/trt-venv/bin/polygraphy convert \
  /workspace/bge-m3-onnx-modelopt-fp8-v4/model.onnx \
  --convert-to trt --output "$engine.partial" \
  --trt-min-shapes input_ids:[128,512] attention_mask:[128,512] \
  --trt-opt-shapes input_ids:[128,512] attention_mask:[128,512] \
  --trt-max-shapes input_ids:[128,512] attention_mask:[128,512] \
  --trt-outputs sentence_embedding \
  --strongly-typed \
  --builder-optimization-level 5 \
  --pool-limit workspace:60G \
  --save-timing-cache "$root/timing.cache" 2>&1 | tee "$log"
mv "$engine.partial" "$engine"
ended=$(date +%s)

/usr/bin/python3 - "$engine" "$log" "$receipt" "$started" "$ended" <<'PY'
import hashlib, json, os, pathlib, sys
engine, log, receipt = map(pathlib.Path, sys.argv[1:4])
payload = {
    "schema": "mybase-bge-trt-fp8-static-build-v1",
    "shape": [128, 512],
    "source_manifest": "/workspace/bge-m3-onnx-modelopt-fp8-v4/manifest.json",
    "engine_bytes": engine.stat().st_size,
    "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
    "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
    "build_seconds": int(sys.argv[5]) - int(sys.argv[4]),
}
partial = receipt.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY
