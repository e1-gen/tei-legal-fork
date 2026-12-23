#!/usr/bin/env bash
set -euo pipefail

output=/workspace/e2e/tei-bge-native-writer-async-resume-test-v3
summary=/workspace/e2e/tei-bge-native-writer-async-resume-test-v3.json
binary=/workspace/bin/text-embeddings-router-bge-native-writer-async
[[ ! -e "$output/receipt.json" ]]
mkdir -p "$output"

run_writer() {
  runner=(env)
  if [[ ${1:-} == child ]]; then
    runner=(exec env)
  fi
  "${runner[@]}" TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$output" \
  TEI_NATIVE_LIMIT=100000 \
  TEI_NATIVE_DIMENSION=1024 \
  TEI_NATIVE_WINDOW=512 \
  TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  "$binary" --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-batch-tokens 65536 --max-client-batch-size 128 --json-output
}

run_writer child &
first_pid=$!
for _ in $(seq 1 120); do
  if [[ -s "$output/progress.json" ]]; then
    rows=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_rows"])' "$output/progress.json")
    if (( rows >= 30000 )); then
      kill -TERM "$first_pid"
      wait "$first_pid" || true
      break
    fi
  fi
  sleep 1
done
[[ -s "$output/progress.json" ]]
interrupted_rows=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["completed_rows"])' "$output/progress.json")
(( interrupted_rows >= 30000 && interrupted_rows < 100000 ))

run_writer
/venv/main/bin/python /workspace/verify_tei_native_writer.py \
  --output-dir "$output" --quality-receipt "$output/quality.json"

before=$(/usr/bin/sha256sum "$output/vectors.f16" "$output/rowmap.jsonl")
started=$(date +%s%N)
run_writer
ended=$(date +%s%N)
after=$(/usr/bin/sha256sum "$output/vectors.f16" "$output/rowmap.jsonl")
[[ "$before" == "$after" ]]

/usr/bin/python3 - "$output/receipt.json" "$output/quality.json" "$summary" "$interrupted_rows" "$started" "$ended" <<'PY'
import json, os, pathlib, sys
receipt_path, quality_path, target, interrupted, started, ended = sys.argv[1:]
receipt = json.load(open(receipt_path))
quality = json.load(open(quality_path))
payload = {
    "schema": "tei-native-writer-async-resume-test-v1",
    "interrupted_after_fsynced_rows": int(interrupted),
    "receipt": receipt,
    "quality": quality,
    "idempotent_rerun_seconds": (int(ended) - int(started)) / 1e9,
    "idempotent_sha_unchanged": True,
}
target = pathlib.Path(target)
partial = target.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, target)
print(json.dumps(payload, sort_keys=True))
PY
