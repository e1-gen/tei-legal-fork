#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-cutlass-scheduler-sweep-10k-v19
binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router
input=/workspace/mybase-real-100k.jsonl
model=/workspace/models/bge-m3
mkdir -p "$root"
[[ -x "$binary" ]]

run_one() {
  local name=$1 enabled=$2 raster=$3 swizzle=$4 out="$root/$1"
  [[ ! -e "$out/receipt.json" ]]
  mkdir -p "$out"
  TEI_CANDLE_FP8="$enabled" TEI_CANDLE_FP8_POLICY=qkv TEI_CANDLE_FP8_CUTLASS=1 \
    TEI_CANDLE_FP8_CUTLASS_RASTER="$raster" TEI_CANDLE_FP8_CUTLASS_SWIZZLE="$swizzle" \
    TEI_NATIVE_INPUT="$input" TEI_NATIVE_OUTPUT_DIR="$out" TEI_NATIVE_LIMIT=10000 \
    TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
    "$binary" --model-id "$model" --dtype float16 \
      --max-concurrent-requests 2048 --max-batch-tokens 98304 \
      --max-client-batch-size 128 --json-output
}

run_one fa2 0 m 1
for raster in m n; do
  for swizzle in 1 2 4 8; do
    run_one "cutlass-${raster}-s${swizzle}" 1 "$raster" "$swizzle"
  done
done

/usr/bin/python3 - "$root" <<'PY'
import json,os,pathlib,sys
root=pathlib.Path(sys.argv[1]); runs={}
for receipt in sorted(root.glob('*/receipt.json')):
    data=json.loads(receipt.read_text()); runs[receipt.parent.name]=data['elapsed_seconds']
control=runs['fa2']
payload={'schema':'tei-bge-cutlass-scheduler-sweep-10k-v19','fa2_seconds':control,
         'runs':{name:{'seconds':value,'gain_vs_fa2_pct':(control/value-1)*100}
                 for name,value in sorted(runs.items(),key=lambda item:item[1])}}
target=root/'summary.json'; partial=target.with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
