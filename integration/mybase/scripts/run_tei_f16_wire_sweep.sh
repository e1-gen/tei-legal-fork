#!/usr/bin/env bash
set -euo pipefail
root=/workspace/e2e/tei-f16-wire-sweep-10k
results="$root/results.jsonl"
receipt="$root/receipt.json"
mkdir -p "$root"
[[ ! -e "$results" && ! -e "$receipt" ]]

for repeat in 1 2; do
  for batch_size in 64 128; do
    for concurrency in 2 4 8; do
      output="$root/b${batch_size}-c${concurrency}-r${repeat}"
      /venv/main/bin/python /workspace/tei_stream_production.py \
        --url http://127.0.0.1:8011/embed --input /workspace/mybase-real-100k.jsonl \
        --length-rowmaps /workspace/e2e/bge-persistent-bf16-2worker-100k \
        --output-dir "$output" --limit 10000 --dimension 1024 --max-length 2048 \
        --batch-size "$batch_size" --concurrency "$concurrency" --warmup 2 \
        --response-format f16 >> "$results"
  done
done
done

/usr/bin/python3 - "$results" "$receipt" <<'PY'
import hashlib,json,os,pathlib,statistics,sys
source,target=map(pathlib.Path,sys.argv[1:3])
rows=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
groups={}
for row in rows:
    key=(row["batch_size"],row["concurrency"])
    groups.setdefault(key,[]).append(row)
summary=[]
for (batch,concurrency),items in groups.items():
    summary.append({
        "batch_size":batch,"concurrency":concurrency,"repeats":len(items),
        "median_compute_seconds":statistics.median(x["compute_seconds"] for x in items),
        "median_transaction_seconds":statistics.median(x["transaction_seconds"] for x in items),
        "median_useful_tokens_per_second":statistics.median(x["compute_useful_tokens_per_second"] for x in items),
    })
best=min(summary,key=lambda x:x["median_compute_seconds"])
payload={"schema":"mybase-tei-f16-wire-sweep-v1","cases":len(summary),"repeats_per_case":2,"best":best,"summary":summary,"results_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target)
print(json.dumps(payload,sort_keys=True))
PY
