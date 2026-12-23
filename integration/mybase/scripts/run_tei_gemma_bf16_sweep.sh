#!/usr/bin/env bash
set -euo pipefail
root=/workspace/e2e/tei-gemma-bf16-wire-sweep-1k
results="$root/results.jsonl"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$results" && ! -e "$receipt" ]]

supervisorctl stop mybase-tei-binary-f16-server >/dev/null || true
supervisorctl start mybase-tei-binary-gemma-server >/dev/null || true
for _ in $(seq 1 120); do curl -fsS http://127.0.0.1:8012/health >/dev/null && break; sleep 2; done
curl -fsS http://127.0.0.1:8012/health >/dev/null

for batch_size in 16 32 64 128; do
  for concurrency in 2 4 8; do
    /venv/main/bin/python /workspace/benchmark_tei_http.py \
      --url http://127.0.0.1:8012/embed --api-format tei --wire-format f16 \
      --input /workspace/mybase-real-100k.jsonl --model /workspace/models/embeddinggemma-300m \
      --limit 1000 --max-length 2048 --batch-size "$batch_size" --concurrency "$concurrency" \
      --warmup 1 --accounting-prompt 'title: none | text: ' >> "$results"
  done
done

/usr/bin/python3 - "$results" "$receipt" <<'PY'
import hashlib,json,os,pathlib,sys
source,target=map(pathlib.Path,sys.argv[1:3]);rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
best=max(rows,key=lambda x:x["useful_tokens_per_second"])
payload={"schema":"mybase-tei-gemma-bf16-wire-sweep-v1","cases":len(rows),"best":best,"results_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target)
print(json.dumps(payload,sort_keys=True))
PY
