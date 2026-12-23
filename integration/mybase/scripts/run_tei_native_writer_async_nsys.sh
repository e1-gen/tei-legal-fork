#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-native-writer-async-nsys-10k
receipt="$root/receipt-profile.json"
mkdir -p "$root"
[[ ! -e "$receipt" && ! -e "$root/profile.nsys-rep" ]]

/usr/local/bin/nsys profile --trace=cuda,nvtx,osrt --sample=none \
  --force-overwrite=true --output="$root/profile" \
  env TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$root/output" TEI_NATIVE_LIMIT=10000 \
  TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=512 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  HF_HOME=/workspace/.hf_home HUGGINGFACE_HUB_CACHE=/workspace/.hf_home/hub \
  USE_FLASH_ATTENTION=True \
  LD_LIBRARY_PATH=/workspace/tei-hopper-1.9.bundle/rootfs/usr/local/cuda/lib64:/workspace/tei-hopper-1.9.bundle/rootfs/usr/local/cuda/targets/x86_64-linux/lib:/usr/lib/x86_64-linux-gnu \
  /workspace/bin/text-embeddings-router-bge-native-writer-async \
    --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-batch-tokens 65536 --max-client-batch-size 128 --json-output

/usr/local/bin/nsys stats --force-export=true \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,osrt_sum \
  --format csv --output "$root/stats" "$root/profile.nsys-rep" >/dev/null
/usr/bin/python3 - "$root" "$receipt" <<'PY'
import hashlib, json, os, pathlib, sys
root, target = map(pathlib.Path, sys.argv[1:])
artifacts = {}
for path in sorted(root.glob("profile.nsys-rep")) + sorted(root.glob("stats_*.csv")):
    artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
payload = {"schema": "tei-native-writer-async-nsys-v1", "artifacts": artifacts}
partial = target.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, target)
print(json.dumps(payload, sort_keys=True))
PY
