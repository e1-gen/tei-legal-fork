#!/usr/bin/env bash
set -euo pipefail

root=/workspace/e2e/tei-bge-direct-f16-nsys
result="$root/benchmark.json"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$result" && ! -e "$receipt" && ! -e "$root/profile.nsys-rep" ]]

supervisorctl stop mybase-tei-bge-direct-f16-server mybase-tei-bge-device-norm-server >/dev/null || true
supervisorctl start mybase-tei-bge-direct-f16-nsys-server >/dev/null
for _ in $(seq 1 120); do
  curl -fsS http://127.0.0.1:8018/health >/dev/null && break
  sleep 2
done
curl -fsS http://127.0.0.1:8018/health >/dev/null

/venv/main/bin/python /workspace/benchmark_tei_http.py \
  --url http://127.0.0.1:8018/embed --api-format tei --wire-format f16 \
  --input /workspace/mybase-real-100k.jsonl --model /workspace/models/bge-m3 \
  --limit 10000 --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2 \
  > "$result.partial"
mv "$result.partial" "$result"
supervisorctl stop mybase-tei-bge-direct-f16-nsys-server >/dev/null
for _ in $(seq 1 60); do
  [[ -s "$root/profile.nsys-rep" ]] && break
  sleep 2
done
[[ -s "$root/profile.nsys-rep" ]]

/usr/local/bin/nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum \
  --format csv --output "$root/stats" "$root/profile.nsys-rep" >/dev/null
/usr/bin/python3 - "$result" "$root/profile.nsys-rep" "$root/stats_cuda_gpu_kern_sum.csv" "$root/stats_cuda_api_sum.csv" "$receipt" <<'PY'
import hashlib, json, os, pathlib, sys
result, report, kernels, api, receipt = map(pathlib.Path, sys.argv[1:6])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
payload = {
    "schema": "mybase-tei-bge-direct-f16-nsys-v1",
    "benchmark": json.loads(result.read_text()),
    "profile_bytes": report.stat().st_size,
    "profile_sha256": digest(report),
    "kernel_stats_sha256": digest(kernels),
    "api_stats_sha256": digest(api),
}
partial = receipt.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY
supervisorctl start mybase-tei-bge-direct-f16-server >/dev/null
