#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-fp8-policy-sweep-10k-v9-register-quant
binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router
input=/workspace/mybase-real-100k.jsonl
model=/workspace/models/bge-m3
mkdir -p "$root"
[[ -x "$binary" ]]

run_one() {
  local name=$1 enabled=$2 policy=$3
  local out="$root/$name"
  [[ ! -e "$out/receipt.json" ]]
  mkdir -p "$out"
  TEI_CANDLE_FP8="$enabled" TEI_CANDLE_FP8_POLICY="$policy" \
    TEI_NATIVE_INPUT="$input" TEI_NATIVE_OUTPUT_DIR="$out" TEI_NATIVE_LIMIT=10000 \
    TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
    "$binary" --model-id "$model" --dtype float16 \
      --max-concurrent-requests 2048 --max-batch-tokens 98304 \
      --max-client-batch-size 128 --json-output
}

run_one fa2-control 0 all
run_one fp8-all 1 all
run_one fp8-expansion 1 expansion
run_one fp8-ffn-expansion 1 ffn-expansion
run_one fp8-qkv 1 qkv
run_one fp8-non-contraction 1 non-contraction

/usr/bin/python3 - "$root" <<'PY'
import hashlib,json,os,pathlib,sys
root=pathlib.Path(sys.argv[1]); runs={}
for receipt in sorted(root.glob('*/receipt.json')):
    data=json.loads(receipt.read_text())
    vectors=receipt.parent/'vectors.f16'
    runs[receipt.parent.name]={
        'wall_seconds':data.get('wall_seconds'),
        'rows_per_second':data.get('rows_per_second'),
        'vectors_sha256':hashlib.sha256(vectors.read_bytes()).hexdigest(),
        'receipt':data,
    }
payload={'schema':'tei-bge-fp8-policy-sweep-10k-v9-register-quant','runs':runs}
target=root/'summary.json'; partial=target.with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
