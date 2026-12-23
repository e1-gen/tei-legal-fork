#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-cutlass-ffn-tile128x256-repeat-10k-v23
binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router
input=/workspace/mybase-real-100k.jsonl
model=/workspace/models/bge-m3
mkdir -p "$root"
[[ -x "$binary" ]]

run_one() {
  local name=$1 policy=$2 enabled=$3 cutlass=$4 raster=$5 swizzle=$6 repeat=$7
  local out="$root/$name-$repeat"
  [[ ! -e "$out/receipt.json" ]]
  mkdir -p "$out"
  TEI_CANDLE_FP8="$enabled" TEI_CANDLE_FP8_POLICY="$policy" \
    TEI_CANDLE_FP8_CUTLASS="$cutlass" \
    TEI_CANDLE_FP8_CUTLASS_RASTER="$raster" TEI_CANDLE_FP8_CUTLASS_SWIZZLE="$swizzle" \
    TEI_NATIVE_INPUT="$input" TEI_NATIVE_OUTPUT_DIR="$out" TEI_NATIVE_LIMIT=10000 \
    TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=8192 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
    "$binary" --model-id "$model" --dtype float16 \
      --max-concurrent-requests 8192 --max-batch-tokens 98304 \
      --max-client-batch-size 128 --json-output
}

for repeat in 1 2 3 4 5; do
  run_one fa2 all 0 0 m 1 "$repeat"
  run_one cutlass-ffn ffn-expansion 1 1 m 2 "$repeat"
done

/usr/bin/python3 - "$root" <<'PY'
import json,os,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1]); runs={}
for receipt in sorted(root.glob('*/receipt.json')):
    policy,repeat=receipt.parent.name.rsplit('-',1)
    runs.setdefault(policy,[]).append(json.loads(receipt.read_text())['elapsed_seconds'])
summary={name:{'seconds':values,'median_seconds':statistics.median(values),
               'mean_seconds':statistics.mean(values)} for name,values in runs.items()}
control=summary['fa2']['median_seconds']
for item in summary.values(): item['gain_vs_fa2_median_pct']=(control/item['median_seconds']-1)*100
payload={'schema':'tei-bge-cutlass-ffn-tile128x256-repeat-10k-v23','runs':summary}
target=root/'summary.json'; partial=target.with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
