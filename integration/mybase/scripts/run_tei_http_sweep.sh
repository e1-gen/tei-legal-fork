#!/usr/bin/env bash
set -euo pipefail

source /venv/main/bin/activate
script=/workspace/benchmark_tei_http.py
input=/workspace/mybase_real_10k.jsonl
model=/workspace/models/bge-m3
output=/workspace/tei-bge-http-sweep.jsonl

touch "${output}.partial"
for batch_size in 8 16 32; do
  for concurrency in 1 4 8 16 32; do
    if python - "${output}.partial" "${batch_size}" "${concurrency}" <<'PY'
import json, sys
path, batch_size, concurrency = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for line in open(path, encoding="utf-8"):
    row = json.loads(line)
    if row["batch_size"] == batch_size and row["concurrency"] == concurrency:
        raise SystemExit(0)
raise SystemExit(1)
PY
    then
      continue
    fi
    python "${script}" \
      --input "${input}" \
      --model "${model}" \
      --batch-size "${batch_size}" \
      --concurrency "${concurrency}" \
      --warmup 2 >> "${output}.partial"
  done
done
mv "${output}.partial" "${output}"
sha256sum "${output}" > "${output}.sha256"
