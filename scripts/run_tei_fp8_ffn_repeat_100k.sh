#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-cutlass-ffn-repeat-100k-v27
binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router
input=/workspace/mybase-real-100k.jsonl
model=/workspace/models/bge-m3
mkdir -p "$root"
[[ -x "$binary" ]]

run_one() {
  local name=$1 enabled=$2 repeat=$3 out="$root/$1-$3"
  [[ ! -e "$out/receipt.json" ]]
  mkdir -p "$out"
  TEI_CANDLE_FA3=0 TEI_CANDLE_FP8="$enabled" \
    TEI_CANDLE_FP8_POLICY=ffn-expansion TEI_CANDLE_FP8_CUTLASS=1 \
    TEI_CANDLE_FP8_CUTLASS_RASTER=m TEI_CANDLE_FP8_CUTLASS_SWIZZLE=2 \
    TEI_NATIVE_INPUT="$input" TEI_NATIVE_OUTPUT_DIR="$out" \
    TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
    "$binary" --model-id "$model" --dtype float16 \
      --max-concurrent-requests 2048 --max-batch-tokens 98304 \
      --max-client-batch-size 128 --json-output
}

for repeat in 1 2 3; do
  run_one fa2 0 "$repeat"
  run_one cutlass-ffn 1 "$repeat"
done

/usr/bin/python3 - "$root" <<'PY'
import hashlib,json,os,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1]); runs={}
for receipt in sorted(root.glob('*/receipt.json')):
    name,repeat=receipt.parent.name.rsplit('-',1)
    item=json.loads(receipt.read_text())
    assert item['rows']==100000 and item['overflow_rows']==0 and item['dimension']==1024
    runs.setdefault(name,[]).append(item['elapsed_seconds'])
summary={name:{'seconds':values,'median_seconds':statistics.median(values),
               'mean_seconds':statistics.mean(values)} for name,values in runs.items()}
control=summary['fa2']['median_seconds']
for item in summary.values():
    item['gain_vs_fa2_median_pct']=(control/item['median_seconds']-1)*100
payload={'schema':'tei-bge-cutlass-ffn-repeat-100k-v27','runs':summary,
         'input_sha256':'094b09c317b45dfa4e19afe0a32291f24816b3aefa9c2013e93eb8d5c2a65eb2'}
target=root/'summary.json'; partial=target.with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
