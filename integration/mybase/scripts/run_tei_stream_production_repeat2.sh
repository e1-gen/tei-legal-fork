#!/usr/bin/env bash
set -euo pipefail
out=/workspace/e2e/tei-bge-stream-production-repeat2-100k; mkdir -p "$out"; started=$(date +%s)
supervisorctl start mybase-tei-server-64k >/dev/null || true
for _ in $(seq 1 60);do curl -fsS http://127.0.0.1:8010/health >/dev/null&&break;sleep 2;done
curl -fsS http://127.0.0.1:8010/health >/dev/null
/venv/main/bin/python /workspace/tei_stream_production.py --input /workspace/mybase-real-100k.jsonl \
 --length-rowmaps /workspace/e2e/bge-persistent-bf16-2worker-100k --output-dir "$out" --limit 100000 \
 --dimension 1024 --max-length 2048 --batch-size 128 --concurrency 4 --warmup 2
ended=$(date +%s)
/usr/bin/python3 - "$out/receipt.json" "$started" "$ended" <<'PY'
import json,pathlib,sys,os
p=pathlib.Path(sys.argv[1]);x=json.loads(p.read_text());x["warm_transaction_seconds"]=int(sys.argv[3])-int(sys.argv[2]);t=p.with_suffix(".next");t.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n");os.replace(t,p)
PY
