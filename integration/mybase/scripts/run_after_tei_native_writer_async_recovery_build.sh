#!/usr/bin/env bash
set -euo pipefail

receipt=/workspace/e2e/tei-bge-native-writer-async-build.receipt.json
for _ in $(seq 1 1800); do
  if [[ -s "$receipt" ]]; then
    supervisorctl start mybase-tei-bge-native-writer-async-resume-test
    exit 0
  fi
  status=$(supervisorctl status mybase-tei-bge-native-writer-async-build 2>/dev/null | awk '{print $2}' || true)
  if [[ "$status" == "EXITED" || "$status" == "FATAL" ]]; then
    echo "recovery build ended without receipt: $status" >&2
    exit 1
  fi
  sleep 2
done
exit 1
