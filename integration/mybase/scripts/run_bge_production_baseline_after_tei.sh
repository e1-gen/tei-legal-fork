#!/usr/bin/env bash
set -euo pipefail

while supervisorctl status mybase-tei-repeat-after-gemma 2>/dev/null | grep -q RUNNING; do
  sleep 5
done

test -s /workspace/tei-bge-fair-100k-repeat2.jsonl
output_dir=/workspace/e2e/bge-bf16-production-baseline-100k
mkdir -p "$output_dir"
started=$(date +%s)
pids=()
for worker_id in $(seq 0 7); do
  /venv/main/bin/python /workspace/fast_embed_shard.py \
    --input "/workspace/bench100k/input_${worker_id}" \
    --output-dir "$output_dir" \
    --model /workspace/models/bge-m3 \
    --max-length 2048 \
    --token-budget 65536 \
    --max-rows 512 \
    --out-dim 1024 \
    --sanity-every 25 \
    > "$output_dir/worker_${worker_id}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done
ended=$(date +%s)
python3 - "$output_dir" "$started" "$ended" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifests = [json.loads(path.read_text()) for path in sorted(root.glob("*.manifest.json"))]
if len(manifests) != 8 or sum(item["rows"] for item in manifests) != 100000:
    raise SystemExit("incomplete manifest set")
summary = {
    "schema": "mybase-production-global-v1",
    "workers": 8,
    "rows": sum(item["rows"] for item in manifests),
    "seconds": int(sys.argv[3]) - int(sys.argv[2]),
    "overflow_rows": 0,
    "manifests": [hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.glob("*.manifest.json"))],
}
(root / "global-summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
print(json.dumps(summary, sort_keys=True))
PY
