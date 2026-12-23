#!/usr/bin/env bash
set -euo pipefail

source_root=/workspace/flash-attention-audit/hopper
output_root=/workspace/e2e/flash-attn3-hdim64-build
receipt="$output_root/receipt.json"
mkdir -p "$output_root"
[[ -f "$source_root/setup.py" ]]
[[ -f /workspace/flash-attention-audit/csrc/cutlass/include/cutlass/cutlass.h ]]
[[ ! -e "$receipt" ]]

started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
started_epoch=$(date +%s)
export MAX_JOBS=8
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export FLASH_ATTENTION_DISABLE_BACKWARD=TRUE
export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
export FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE
export FLASH_ATTENTION_DISABLE_APPENDKV=TRUE
export FLASH_ATTENTION_DISABLE_LOCAL=TRUE
export FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_PACKGQA=TRUE
export FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_SM80=TRUE
export FLASH_ATTENTION_DISABLE_HDIM96=TRUE
export FLASH_ATTENTION_DISABLE_HDIM128=TRUE
export FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export FLASH_ATTENTION_DISABLE_HDIM256=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE

cd "$source_root"
/workspace/trt-venv/bin/python -m pip wheel . \
  --no-build-isolation --no-deps --wheel-dir "$output_root"
wheel=$(find "$output_root" -maxdepth 1 -type f -name 'flash_attn_3-*.whl' -print -quit)
[[ -n "$wheel" ]]
ended=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ended_epoch=$(date +%s)
/usr/bin/python3 - "$receipt" "$wheel" "$started" "$ended" "$((ended_epoch-started_epoch))" <<'PY'
import hashlib,json,os,pathlib,sys
target,wheel,started,ended,elapsed=sys.argv[1:]
wheel=pathlib.Path(wheel)
payload={
    "schema":"mybase-flash-attn3-hdim64-build-v1",
    "upstream_commit":"0251105a2fb19d2957484b7f023cd8c115286ced",
    "started_at_utc":started,"ended_at_utc":ended,"elapsed_seconds":int(elapsed),
    "wheel":str(wheel),"wheel_bytes":wheel.stat().st_size,
    "wheel_sha256":hashlib.sha256(wheel.read_bytes()).hexdigest(),
    "scope":"H100 sm90, inference forward, varlen, head-dim 64, FP16/BF16",
}
partial=pathlib.Path(target).with_suffix(".partial")
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
os.replace(partial,target)
print(json.dumps(payload,sort_keys=True))
PY
