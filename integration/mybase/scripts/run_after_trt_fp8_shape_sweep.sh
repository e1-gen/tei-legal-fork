#!/usr/bin/env bash
set -euo pipefail
for _ in $(seq 1 7200); do
  if [[ -s /workspace/e2e/bge-trt-fp8-shape-sweep/summary.json ]]; then
    /bin/bash /workspace/build_bge_trt_fp8_bucket.sh 48 2048
    /bin/bash /workspace/run_bge_trt_bucket_bench.sh 48 2048 9984
    exit 0
  fi
  status=$(supervisorctl status mybase-bge-trt-fp8-shape-sweep 2>/dev/null | awk '{print $2}' || true)
  [[ "$status" == EXITED || "$status" == FATAL ]] && exit 1
  sleep 2
done
exit 1
