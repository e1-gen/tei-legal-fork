#!/usr/bin/env bash
set -euo pipefail
receipt=/workspace/e2e/tei-bge-native-writer-async-build.receipt.json
for _ in $(seq 1 1800); do
  if [[ -s "$receipt" ]]; then
    supervisorctl start mybase-tei-bge-native-writer-primitive-ablation
    exit 0
  fi
  status=$(supervisorctl status mybase-tei-bge-native-writer-async-build 2>/dev/null | awk '{print $2}' || true)
  [[ "$status" == EXITED || "$status" == FATAL ]] && exit 1
  sleep 2
done
exit 1
