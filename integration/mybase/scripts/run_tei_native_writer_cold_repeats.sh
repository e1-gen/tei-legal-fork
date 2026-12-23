#!/usr/bin/env bash
set -euo pipefail

summary=/workspace/e2e/tei-bge-native-writer-cold-repeats.json
[[ ! -e "$summary" ]]
for repeat in 2 3; do
  output=/workspace/e2e/tei-bge-native-writer-100k-repeat${repeat}
  [[ ! -e "$output/receipt.json" ]]
  started=$(date +%s%N)
  TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$output" \
  TEI_NATIVE_LIMIT=100000 \
  TEI_NATIVE_DIMENSION=1024 \
  TEI_NATIVE_WINDOW=512 \
  TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  /workspace/bin/text-embeddings-router-bge-native-writer \
    --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-batch-tokens 65536 --max-client-batch-size 128 --json-output
  ended=$(date +%s%N)
  /venv/main/bin/python /workspace/verify_tei_native_writer.py \
    --output-dir "$output" --quality-receipt "$output/quality.json"
  /usr/bin/python3 - "$repeat" "$started" "$ended" "$output/receipt.json" \
    >> /workspace/e2e/tei-bge-native-writer-cold-repeats.jsonl <<'PY'
import json, sys
repeat, started, ended, receipt = sys.argv[1:]
row = json.load(open(receipt))
row.update(repeat=int(repeat), cold_wall_seconds=(int(ended)-int(started))/1e9)
print(json.dumps(row, sort_keys=True))
PY
done

/usr/bin/python3 - /workspace/e2e/tei-bge-native-writer-cold-repeats.jsonl "$summary" <<'PY'
import hashlib, json, os, pathlib, statistics, sys
source, target = map(pathlib.Path, sys.argv[1:])
rows = [json.loads(line) for line in source.read_text().splitlines() if line]
payload = {
    "schema": "tei-native-writer-cold-repeats-v1",
    "runs": rows,
    "median_cold_wall_seconds_repeat2_3": statistics.median(r["cold_wall_seconds"] for r in rows),
    "results_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
}
partial = target.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, target)
print(json.dumps(payload, sort_keys=True))
PY
