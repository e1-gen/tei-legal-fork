#!/usr/bin/env bash
set -u
root=/workspace/e2e/tei-bge-native-char-bucket-sweep-10k
jsonl="$root/runs.jsonl"
summary="$root/summary.json"
mkdir -p "$root"
rm -f "$jsonl"
for window in 2048 8192; do
  for repeat in 1 2 3; do
    output="$root/w${window}-r${repeat}"
    mkdir -p "$output"
    started=$(date +%s%N)
    if TEI_NATIVE_BUCKET_BY_CHARS=1 TEI_NATIVE_INPUT=/workspace/mybase-real-100k.jsonl \
      TEI_NATIVE_OUTPUT_DIR="$output" TEI_NATIVE_LIMIT=10000 TEI_NATIVE_DIMENSION=1024 \
      TEI_NATIVE_WINDOW="$window" TEI_NATIVE_CHECKPOINT_ROWS=10000 \
      /workspace/bin/text-embeddings-router-bge-native-writer-async \
        --model-id /workspace/models/bge-m3 --dtype float16 \
        --max-concurrent-requests "$window" --max-batch-tokens 98304 \
        --max-client-batch-size 128 --json-output; then
      ended=$(date +%s%N)
      /venv/main/bin/python /workspace/verify_tei_native_writer.py --output-dir "$output" --quality-receipt "$output/quality.json"
      /usr/bin/python3 - "$window" "$repeat" "$started" "$ended" "$output/receipt.json" >> "$jsonl" <<'PY'
import json,sys
window,repeat,started,ended,receipt=sys.argv[1:];row=json.load(open(receipt));row.update(status="ok",window=int(window),repeat=int(repeat),cold_wall_seconds=(int(ended)-int(started))/1e9);print(json.dumps(row,sort_keys=True))
PY
    else
      printf '{"status":"failed","window":%s,"repeat":%s}\n' "$window" "$repeat" >> "$jsonl"
    fi
  done
done
/usr/bin/python3 - "$jsonl" "$summary" <<'PY'
import hashlib,json,os,pathlib,statistics,sys
source,target=map(pathlib.Path,sys.argv[1:]);rows=[json.loads(x) for x in source.read_text().splitlines() if x];cases={}
for w in sorted(set(r["window"] for r in rows)):
 g=[r for r in rows if r["window"]==w and r["status"]=="ok"];cases[str(w)]={"successful_repeats":len(g),"median_writer_seconds":statistics.median(r["elapsed_seconds"] for r in g) if g else None,"median_cold_wall_seconds":statistics.median(r["cold_wall_seconds"] for r in g) if g else None}
p={"schema":"tei-native-char-bucket-sweep-v1","cases":cases,"runs_sha256":hashlib.sha256(source.read_bytes()).hexdigest()};q=target.with_suffix(".partial");q.write_text(json.dumps(p,indent=2,sort_keys=True)+"\n");os.replace(q,target);print(json.dumps(p,sort_keys=True))
PY
