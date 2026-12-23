#!/usr/bin/env bash
set -euo pipefail

source_root=/workspace/src/text-embeddings-inference-v1.9.3-bge-device-norm
target_root=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast
output_root=/workspace/e2e/tei-fp8-hopper-build-fast
receipt="$output_root/receipt.json"
mkdir -p "$output_root"

started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
started_epoch=$(date +%s)
source /root/.cargo/env
cd "$source_root"
export CARGO_HOME=/workspace/cache/cargo
export CARGO_TARGET_DIR="$target_root"
# Reuse the already compiled SM90 FlashAttention archive. Compiling all 32–256
# FP16/BF16 causal/non-causal variants dominates a clean development build.
export CANDLE_FLASH_ATTN_BUILD_DIR=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target/release/build/candle-flash-attn-03013ab1e3ca7327/out
export CUTLASS_ROOT=/workspace/cache/cutlass-v4.7.0
export FLASH_ATTN3_SRC=/workspace/flash-attention-audit
cargo +1.92.0 build --profile release-fast -p text-embeddings-router \
  --no-default-features --features http,candle-cuda-hopper-fa3,dynamic-linking \
  2>&1 | tee "$output_root/build.log.partial"

binary="$target_root/release-fast/text-embeddings-router"
[[ -x "$binary" ]]
ended=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ended_epoch=$(date +%s)
/usr/bin/python3 - "$receipt" "$binary" "$started" "$ended" "$((ended_epoch-started_epoch))" <<'PY'
import hashlib,json,os,pathlib,sys
target,binary,started,ended,elapsed=sys.argv[1:]
binary=pathlib.Path(binary)
payload={
  "schema":"mybase-tei-fp8-hopper-build-fast-v1",
  "profile":"release-fast-thin-lto",
  "evidence_policy":"development-only; rebuild final candidate with release fat-LTO",
  "started_at_utc":started,"ended_at_utc":ended,"elapsed_seconds":int(elapsed),
  "binary":str(binary),"binary_bytes":binary.stat().st_size,
  "binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),
}
partial=pathlib.Path(target).with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
os.replace(partial,target)
PY
mv "$output_root/build.log.partial" "$output_root/build.log"
