#!/usr/bin/env bash
set -euo pipefail

receipt=/workspace/e2e/tei-bge-direct-f16-validation/receipt.json
for _ in $(seq 1 1800); do
  if [[ -s "$receipt" ]]; then
    supervisorctl start mybase-tei-bge-direct-f16-nsys
    exit 0
  fi
  status=$(supervisorctl status mybase-tei-bge-direct-f16-validation 2>/dev/null | awk '{print $2}')
  if [[ "$status" == "EXITED" || "$status" == "FATAL" || "$status" == "STOPPED" ]]; then
    echo "direct-F16 validation ended without receipt: $status" >&2
    exit 1
  fi
  sleep 2
done
echo "timed out waiting for direct-F16 validation receipt" >&2
exit 1
