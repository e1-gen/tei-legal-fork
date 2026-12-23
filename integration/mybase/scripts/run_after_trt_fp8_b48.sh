#!/usr/bin/env bash
set -euo pipefail
receipt=/workspace/e2e/bge-trt-fp8-b48-s2048/benchmark-9984/receipt.json
for _ in $(seq 1 7200); do
  if [[ -s "$receipt" ]]; then supervisorctl start mybase-bge-trt-fp8-multibucket; exit 0; fi
  status=$(supervisorctl status mybase-bge-trt-fp8-shape-handoff 2>/dev/null | awk '{print $2}' || true)
  [[ "$status" == EXITED || "$status" == FATAL ]] && exit 1
  sleep 2
done
exit 1
