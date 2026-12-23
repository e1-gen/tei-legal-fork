#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-normalize-ablation-10k
results="$root/results.jsonl"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$results" && ! -e "$receipt" ]]

supervisorctl start mybase-tei-binary-f16-server >/dev/null || true
for _ in $(seq 1 120); do
  curl -fsS http://127.0.0.1:8011/health >/dev/null && break
  sleep 2
done
curl -fsS http://127.0.0.1:8011/health >/dev/null

for repeat in 1 2 3; do
  for mode in normalized raw; do
    extra=()
    [[ "$mode" == raw ]] && extra=(--no-normalize)
    /venv/main/bin/python /workspace/benchmark_tei_http.py \
      --url http://127.0.0.1:8011/embed --api-format tei --wire-format f16 \
      --input /workspace/mybase-real-100k.jsonl --model /workspace/models/bge-m3 \
      --limit 10000 --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2 \
      "${extra[@]}" >> "$results"
  done
done

/usr/bin/python3 - "$results" "$receipt" <<'PY'
import hashlib, json, os, pathlib, statistics, sys
source, receipt = map(pathlib.Path, sys.argv[1:3])
rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
summary = {}
for normalize in (True, False):
    group = [row for row in rows if row["normalize"] is normalize]
    summary[str(normalize).lower()] = {
        "repeats": len(group),
        "median_seconds": statistics.median(row["seconds"] for row in group),
        "median_useful_tokens_per_second": statistics.median(
            row["useful_tokens_per_second"] for row in group
        ),
        "norm_mean": statistics.median(row["norm_mean"] for row in group),
    }
payload = {
    "schema": "mybase-tei-bge-normalize-ablation-v1",
    "summary": summary,
    "results_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
}
partial = receipt.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY
