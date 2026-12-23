#!/usr/bin/env bash
set -euo pipefail
output=/workspace/e2e/tei-fork-f16-cold-production-100k
[[ ! -e "$output/receipt.json" ]]
supervisorctl stop mybase-tei-binary-f16-server >/dev/null
started=$(date +%s)
supervisorctl start mybase-tei-binary-f16-server >/dev/null
for _ in $(seq 1 120); do curl -fsS http://127.0.0.1:8011/health >/dev/null && break; sleep 2; done
curl -fsS http://127.0.0.1:8011/health >/dev/null
/venv/main/bin/python /workspace/tei_stream_production.py \
  --url http://127.0.0.1:8011/embed --input /workspace/mybase-real-100k.jsonl \
  --length-rowmaps /workspace/e2e/bge-persistent-bf16-2worker-100k \
  --output-dir "$output" --limit 100000 --dimension 1024 --max-length 2048 \
  --batch-size 128 --concurrency 4 --warmup 2 --response-format f16
ended=$(date +%s)
/usr/bin/python3 - "$output/receipt.json" "$started" "$ended" <<'PY'
import json,os,pathlib,sys
path=pathlib.Path(sys.argv[1]);data=json.loads(path.read_text());data["cold_transaction_seconds"]=int(sys.argv[3])-int(sys.argv[2])
partial=path.with_suffix(".partial");partial.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n");os.replace(partial,path)
PY
