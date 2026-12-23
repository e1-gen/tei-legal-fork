#!/usr/bin/env bash
set -u

root=/workspace/e2e/tei-bge-native-scheduler-sweep-10k
jsonl="$root/runs.jsonl"
summary="$root/summary.json"
mkdir -p "$root"
rm -f "$jsonl"
for budget in 32768 65536 98304 131072; do
  for window in 256 512; do
    for repeat in 1 2 3; do
      output="$root/b${budget}-w${window}-r${repeat}"
      mkdir -p "$output"
      started=$(date +%s%N)
      if TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
        TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=10000 \
        TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW="$window" TEI_NATIVE_CHECKPOINT_ROWS=10000 \
        /workspace/bin/text-embeddings-router-bge-native-writer-async \
          --model-id /workspace/models/bge-m3 --dtype float16 \
          --max-batch-tokens "$budget" --max-client-batch-size 128 --json-output; then
        ended=$(date +%s%N)
        /venv/main/bin/python /workspace/verify_tei_native_writer.py \
          --output-dir "$output" --quality-receipt "$output/quality.json"
        /usr/bin/python3 - "$budget" "$window" "$repeat" "$started" "$ended" "$output/receipt.json" >> "$jsonl" <<'PY'
import json, sys
budget, window, repeat, started, ended, receipt = sys.argv[1:]
row = json.load(open(receipt))
row.update(status="ok", max_batch_tokens=int(budget), window=int(window), repeat=int(repeat), cold_wall_seconds=(int(ended)-int(started))/1e9)
print(json.dumps(row, sort_keys=True))
PY
      else
        ended=$(date +%s%N)
        printf '{"status":"failed","max_batch_tokens":%s,"window":%s,"repeat":%s,"cold_wall_seconds":%.9f}\n' \
          "$budget" "$window" "$repeat" "$(awk -v a="$started" -v b="$ended" 'BEGIN {print (b-a)/1000000000}')" >> "$jsonl"
      fi
    done
  done
done
/usr/bin/python3 - "$jsonl" "$summary" <<'PY'
import hashlib, json, os, pathlib, statistics, sys
source, target = map(pathlib.Path, sys.argv[1:])
rows = [json.loads(line) for line in source.read_text().splitlines() if line]
groups = {}
for row in rows:
    key = f"b{row['max_batch_tokens']}-w{row['window']}"
    groups.setdefault(key, []).append(row)
cases = {}
for key, values in groups.items():
    good = [v for v in values if v["status"] == "ok"]
    cases[key] = {
        "successful_repeats": len(good),
        "failed_repeats": len(values) - len(good),
        "median_writer_seconds": statistics.median(v["elapsed_seconds"] for v in good) if good else None,
        "median_cold_wall_seconds": statistics.median(v["cold_wall_seconds"] for v in good) if good else None,
    }
payload = {"schema": "tei-native-scheduler-sweep-v1", "cases": cases, "runs_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
partial = target.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, target)
print(json.dumps(payload, sort_keys=True))
PY
