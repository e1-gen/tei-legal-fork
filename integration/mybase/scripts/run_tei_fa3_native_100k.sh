#!/usr/bin/env bash
set -euo pipefail

binary=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target-fa3/release/text-embeddings-router
bench_tag=${TEI_FA3_BENCH_TAG:-initial-v1}
build_tag=${TEI_FA3_BUILD_TAG:-initial-v1}
root="/workspace/e2e/tei-bge-fa3-native-100k-${bench_tag}"
jsonl="$root/runs.jsonl"
summary="$root/summary.json"
mkdir -p "$root"
[[ -x "$binary" ]]
[[ -f "/workspace/e2e/tei-fa3-hopper-build-${build_tag}/receipt.json" ]]
[[ ! -e "$jsonl" && ! -e "$summary" ]]

for repeat in 1 2 3; do
  output="$root/repeat-$repeat"
  mkdir -p "$output"
  started=$(date +%s%N)
  TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
  TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=100000 \
  TEI_NATIVE_DIMENSION=1024 TEI_NATIVE_WINDOW=2048 \
  TEI_NATIVE_CHECKPOINT_ROWS=10000 \
  "$binary" --model-id /workspace/models/bge-m3 --dtype float16 \
    --max-concurrent-requests 2048 --max-batch-tokens 98304 \
    --max-client-batch-size 128 --json-output
  ended=$(date +%s%N)
  /venv/main/bin/python /workspace/verify_tei_native_writer.py \
    --output-dir "$output" --quality-receipt "$output/quality.json"
  /usr/bin/python3 - "$output/receipt.json" "$output/quality.json" "$started" "$ended" "$repeat" >> "$jsonl" <<'PY'
import json,sys
receipt,quality,started,ended,repeat=sys.argv[1:]
print(json.dumps({"repeat":int(repeat),"cold_wall_seconds":(int(ended)-int(started))/1e9,
 "receipt":json.load(open(receipt)),"quality":json.load(open(quality))},sort_keys=True))
PY
  # A rejected candidate needs one complete quality-checked 100k run, not three
  # expensive repeats. Three repeats are reserved for a competitive finalist.
  if [[ "$repeat" -eq 1 ]] && /usr/bin/python3 - "$started" "$ended" <<'PY'
import sys
raise SystemExit(0 if (int(sys.argv[2])-int(sys.argv[1]))/1e9 > 45.0 else 1)
PY
  then
    printf 'rejected: first cold 100k run exceeded 45 seconds\n' > "$root/reject-gate.txt"
    break
  fi
done

/usr/bin/python3 - "$jsonl" "$summary" "$binary" <<'PY'
import hashlib,json,os,pathlib,statistics,sys
source,target,binary=map(pathlib.Path,sys.argv[1:])
runs=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
payload={"schema":"mybase-tei-fa3-native-100k-v1","runs":runs,
 "median_cold_wall_seconds":statistics.median(x["cold_wall_seconds"] for x in runs),
 "median_writer_seconds":statistics.median(x["receipt"]["elapsed_seconds"] for x in runs),
 "binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),
 "runs_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target)
PY
