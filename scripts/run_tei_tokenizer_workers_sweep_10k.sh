#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-tokenizer-workers-sweep-10k-v28
binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fast/release-fast/text-embeddings-router
input=/workspace/mybase-real-100k.jsonl
model=/workspace/models/bge-m3
mkdir -p "$root"

run_one() {
  local workers=$1 repeat=$2 out="$root/w${workers}-r${repeat}"
  [[ ! -e "$out/receipt.json" ]]
  mkdir -p "$out"
  TEI_CANDLE_FA3=0 TEI_CANDLE_FP8=0 \
    TEI_NATIVE_INPUT="$input" TEI_NATIVE_OUTPUT_DIR="$out" TEI_NATIVE_LIMIT=10000 \
    TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 TEI_NATIVE_CHECKPOINT_ROWS=10000 \
    "$binary" --model-id "$model" --dtype float16 --tokenization-workers "$workers" \
      --max-concurrent-requests 2048 --max-batch-tokens 98304 \
      --max-client-batch-size 128 --json-output
}

for repeat in 1 2 3; do
  for workers in 16 32 48 64 96 112; do run_one "$workers" "$repeat"; done
done

/usr/bin/python3 - "$root" <<'PY'
import json,os,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1]); runs={}
for receipt in sorted(root.glob('*/receipt.json')):
    workers=receipt.parent.name.split('-')[0]
    runs.setdefault(workers,[]).append(json.loads(receipt.read_text())['elapsed_seconds'])
summary={name:{'seconds':values,'median_seconds':statistics.median(values),
               'mean_seconds':statistics.mean(values)} for name,values in runs.items()}
control=summary['w64']['median_seconds']
for item in summary.values(): item['gain_vs_w64_median_pct']=(control/item['median_seconds']-1)*100
payload={'schema':'tei-bge-tokenizer-workers-sweep-10k-v28','runs':summary}
target=root/'summary.json'; partial=target.with_suffix('.partial')
partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(partial,target)
PY
