#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-fused-norm-validation
results="$root/results.jsonl"
receipt="$root/receipt.json"
parity="$root/parity.json"
mkdir -p "$root"
[[ ! -e "$results" && ! -e "$receipt" && ! -e "$parity" ]]

supervisorctl start mybase-tei-bge-direct-f16-server >/dev/null || true
supervisorctl start mybase-tei-bge-fused-norm-server >/dev/null || true
for port in 8017 8019; do
  for _ in $(seq 1 120); do
    curl -fsS "http://127.0.0.1:${port}/health" >/dev/null && break
    sleep 2
  done
  curl -fsS "http://127.0.0.1:${port}/health" >/dev/null
done

/venv/main/bin/python /workspace/benchmark_tei_binary_parity.py \
  --stock-url http://127.0.0.1:8017/embed \
  --fork-url http://127.0.0.1:8019/embed \
  --input /workspace/mybase-real-100k.jsonl --limit 128 --dimension 1024 \
  --output "$parity"

for limit in 10000 100000; do
  for repeat in 1 2 3; do
    for variant in direct_f16 fused_norm; do
      port=8017
      [[ "$variant" == fused_norm ]] && port=8019
      result=$(/venv/main/bin/python /workspace/benchmark_tei_http.py \
        --url "http://127.0.0.1:${port}/embed" --api-format tei --wire-format f16 \
        --input /workspace/mybase-real-100k.jsonl --model /workspace/models/bge-m3 \
        --limit "$limit" --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2)
      /usr/bin/python3 - "$variant" "$limit" "$repeat" "$result" >> "$results" <<'PY'
import json, sys
variant, limit, repeat, raw = sys.argv[1:]
row = json.loads(raw)
row.update(variant=variant, limit=int(limit), repeat=int(repeat))
print(json.dumps(row, sort_keys=True))
PY
    done
  done
done

/usr/bin/python3 - "$results" "$parity" "$receipt" <<'PY'
import hashlib, json, os, pathlib, statistics, sys
results_path, parity_path, receipt_path = map(pathlib.Path, sys.argv[1:])
rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
summary = {}
for limit in (10000, 100000):
    item = {}
    for name in ("direct_f16", "fused_norm"):
        group = [r for r in rows if r["limit"] == limit and r["variant"] == name]
        item[name] = {
            "repeats": len(group),
            "median_seconds": statistics.median(r["seconds"] for r in group),
            "median_useful_tokens_per_second": statistics.median(
                r["useful_tokens_per_second"] for r in group),
            "median_norm_mean": statistics.median(r["norm_mean"] for r in group),
            "min_norm": min(r["norm_min"] for r in group),
        }
    base = item["direct_f16"]["median_useful_tokens_per_second"]
    candidate = item["fused_norm"]["median_useful_tokens_per_second"]
    item["gain_percent"] = (candidate / base - 1.0) * 100.0
    summary[str(limit)] = item
payload = {
    "schema": "mybase-tei-bge-fused-norm-validation-v1",
    "summary": summary,
    "parity": json.loads(parity_path.read_text()),
    "results_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
    "parity_sha256": hashlib.sha256(parity_path.read_bytes()).hexdigest(),
}
partial = receipt_path.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt_path)
print(json.dumps(payload, sort_keys=True))
PY
