#!/usr/bin/env bash
set -euo pipefail
out=/workspace/e2e/tei-bge-production-100k; mkdir -p "$out"; started=$(date +%s)
supervisorctl start mybase-tei-server-64k >/dev/null
for _ in $(seq 1 60); do curl -fsS http://127.0.0.1:8010/health >/dev/null && break; sleep 2; done
curl -fsS http://127.0.0.1:8010/health >/dev/null
/venv/main/bin/python /workspace/benchmark_tei_http.py --url http://127.0.0.1:8010/embed --api-format tei \
  --input /workspace/mybase-real-100k.jsonl --model /workspace/models/bge-m3 --limit 100000 \
  --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2 --vectors-output "$out/vectors-f32.npy" \
  > "$out/benchmark.json"
/venv/main/bin/python /workspace/finalize_tei_vectors.py --input /workspace/mybase-real-100k.jsonl \
  --npy "$out/vectors-f32.npy" --benchmark "$out/benchmark.json" --output-dir "$out"
ended=$(date +%s)
/usr/bin/python3 - "$out" "$started" "$ended" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]); m=json.loads((r/"manifest.json").read_text()); m["transaction_seconds"]=int(sys.argv[3])-int(sys.argv[2]);
(r/"receipt.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n"); print(json.dumps(m,sort_keys=True))
PY
