#!/usr/bin/env bash
set -euo pipefail
: "${TEI_BENCH_TAG:?TEI_BENCH_TAG is required}"
budget=${TEI_BENCH_BATCH_TOKENS:-98304}
window=${TEI_BENCH_WINDOW:-512}
root="/workspace/e2e/tei-bge-native-writer-${TEI_BENCH_TAG}-100k"
jsonl="$root/runs.jsonl"
summary="$root/summary.json"
mkdir -p "$root"
rm -f "$jsonl"
for repeat in 1 2 3; do
  output="$root/repeat${repeat}"
  [[ ! -e "$output/receipt.json" ]]
  mkdir -p "$output"
  started=$(date +%s%N)
  TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl TEI_NATIVE_OUTPUT_DIR="$output" \
  TEI_NATIVE_LIMIT=100000 TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW="$window" \
  TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  /workspace/bin/text-embeddings-router-bge-native-writer-async \
    --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-concurrent-requests "$window" --max-batch-tokens "$budget" \
    --max-client-batch-size 128 --json-output
  ended=$(date +%s%N)
  /venv/main/bin/python /workspace/verify_tei_native_writer.py --output-dir "$output" --quality-receipt "$output/quality.json"
  /usr/bin/python3 - "$repeat" "$started" "$ended" "$output/receipt.json" >> "$jsonl" <<'PY'
import json, sys
repeat, started, ended, receipt = sys.argv[1:]
row=json.load(open(receipt)); row.update(repeat=int(repeat), cold_wall_seconds=(int(ended)-int(started))/1e9); print(json.dumps(row, sort_keys=True))
PY
done
/usr/bin/python3 - "$jsonl" "$summary" "$budget" "$window" <<'PY'
import hashlib,json,os,pathlib,statistics,sys
source,target=map(pathlib.Path,sys.argv[1:3]); budget,window=map(int,sys.argv[3:5]); rows=[json.loads(x) for x in source.read_text().splitlines() if x]
payload={"schema":"tei-native-writer-config-100k-v1","max_batch_tokens":budget,"window":window,"runs":rows,"median_writer_seconds":statistics.median(r["elapsed_seconds"] for r in rows),"median_cold_wall_seconds":statistics.median(r["cold_wall_seconds"] for r in rows),"runs_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target);print(json.dumps(payload,sort_keys=True))
PY
