#!/usr/bin/env bash
set -euo pipefail
root=/workspace/e2e/bge-trt-fp8-shape-sweep
summary="$root/summary.json"
mkdir -p "$root"
[[ ! -e "$summary" ]]
for spec in 1024:96:9216 512:192:9728 256:384:9984 128:768:9984 64:1536:9984; do
  IFS=: read -r batch sequence limit <<< "$spec"
  /bin/bash /workspace/build_bge_trt_fp8_bucket.sh "$batch" "$sequence"
  /bin/bash /workspace/run_bge_trt_bucket_bench.sh "$batch" "$sequence" "$limit"
done
/usr/bin/python3 - "$summary" <<'PY'
import hashlib,json,os,pathlib,sys
target=pathlib.Path(sys.argv[1]); rows=[]
for batch,sequence,limit in [(1024,96,9216),(512,192,9728),(256,384,9984),(128,768,9984),(64,1536,9984)]:
 p=pathlib.Path(f"/workspace/e2e/bge-trt-fp8-b{batch}-s{sequence}/benchmark-{limit}/receipt.json")
 rows.append(json.loads(p.read_text()))
payload={"schema":"bge-trt-fp8-shape-sweep-v1","runs":rows}
encoded=(json.dumps(payload,indent=2,sort_keys=True)+"\n").encode();payload["payload_sha256"]=hashlib.sha256(encoded).hexdigest()
partial=target.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(partial,target);print(json.dumps(payload,sort_keys=True))
PY
