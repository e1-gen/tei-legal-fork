#!/usr/bin/env bash
set -euo pipefail

receipt=/workspace/e2e/tei-bge-native-writer-build.receipt.json
for _ in $(seq 1 1800); do
  if [[ -s "$receipt" ]]; then
    supervisorctl stop mybase-tei-bge-fused-norm-server mybase-tei-bge-direct-f16-server >/dev/null || true
    supervisorctl start mybase-tei-bge-native-writer-10k
    supervisorctl start mybase-tei-bge-native-writer-10k-handoff
    exit 0
  fi
  status=$(supervisorctl status mybase-tei-bge-native-writer-build 2>/dev/null | awk '{print $2}' || true)
  if [[ "$status" == "EXITED" || "$status" == "FATAL" ]]; then
    echo "native writer build ended without receipt: $status" >&2
    exit 1
  fi
  sleep 2
done
echo "timed out waiting for native writer build" >&2
exit 1
