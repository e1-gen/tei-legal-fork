#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-cutlass-qkv-profile-10k-v17
receipt="$root/receipt-profile.json"
mkdir -p "$root"
[[ ! -e "$receipt" && ! -e "$root/profile.nsys-rep" ]]

/usr/local/bin/nsys profile --trace=cuda,nvtx,osrt --sample=none \
  --force-overwrite=true --output="$root/profile" \
  env TEI_CANDLE_FP8=1 TEI_CANDLE_FP8_POLICY=qkv TEI_CANDLE_FP8_CUTLASS=1 \
  TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$root/output" TEI_NATIVE_LIMIT=10000 \
  TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  /workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router \
    --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-concurrent-requests 2048 --max-batch-tokens 98304 \
    --max-client-batch-size 128 --json-output

/usr/local/bin/nsys stats --force-export=true \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,osrt_sum \
  --format csv --output "$root/stats" "$root/profile.nsys-rep" >/dev/null
/usr/bin/python3 - "$root" "$receipt" <<'PY'
import hashlib,json,os,pathlib,sys
root,target=map(pathlib.Path,sys.argv[1:]); artifacts={}
for path in sorted(root.glob('profile.nsys-rep')) + sorted(root.glob('stats_*.csv')):
    artifacts[path.name]={"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
payload={"schema":"tei-bge-cutlass-qkv-profile-10k-v17","artifacts":artifacts}
partial=target.with_suffix('.partial'); partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
