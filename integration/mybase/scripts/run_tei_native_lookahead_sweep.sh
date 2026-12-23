#!/usr/bin/env bash
set -u
root=/workspace/e2e/tei-bge-native-lookahead-sweep-10k
jsonl="$root/runs.jsonl"
summary="$root/summary.json"
mkdir -p "$root"
rm -f "$jsonl"
for window in 512 1024 2048; do
  for repeat in 1 2 3; do
    output="$root/w${window}-r${repeat}"
    mkdir -p "$output"
    started=$(date +%s%N)
    if TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
      TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=10000 \
      TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW="$window" TEI_NATIVE_CHECKPOINT_ROWS=10000 \
      /workspace/bin/text-embeddings-router-bge-native-writer-async \
        --model-id /workspace/models/bge-m3 --dtype float16 \
        --max-concurrent-requests "$window" --max-batch-tokens 98304 \
        --max-client-batch-size 128 --json-output; then
      ended=$(date +%s%N)
      /venv/main/bin/python /workspace/verify_tei_native_writer.py \
        --output-dir "$output" --quality-receipt "$output/quality.json"
      /usr/bin/python3 - "$window" "$repeat" "$started" "$ended" "$output/receipt.json" >> "$jsonl" <<'PY'
import json, sys
window, repeat, started, ended, receipt = sys.argv[1:]
row = json.load(open(receipt))
row.update(status="ok", window=int(window), repeat=int(repeat), cold_wall_seconds=(int(ended)-int(started))/1e9)
print(json.dumps(row, sort_keys=True))
PY
    else
      printf '{"status":"failed","window":%s,"repeat":%s}\n' "$window" "$repeat" >> "$jsonl"
    fi
  done
done
/usr/bin/python3 - "$jsonl" "$summary" <<'PY'
import hashlib, json, os, pathlib, statistics, sys
source, target = map(pathlib.Path, sys.argv[1:])
rows = [json.loads(line) for line in source.read_text().splitlines() if line]
cases = {}
for window in sorted(set(row["window"] for row in rows)):
    values = [row for row in rows if row["window"] == window and row["status"] == "ok"]
    cases[str(window)] = {
        "successful_repeats": len(values),
        "median_writer_seconds": statistics.median(row["elapsed_seconds"] for row in values) if values else None,
        "median_cold_wall_seconds": statistics.median(row["cold_wall_seconds"] for row in values) if values else None,
    }
payload = {"schema": "tei-native-lookahead-sweep-v1", "cases": cases, "runs_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
partial = target.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, target)
print(json.dumps(payload, sort_keys=True))
PY
