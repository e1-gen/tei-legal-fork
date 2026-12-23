#!/usr/bin/env bash
set -euo pipefail

first=/workspace/e2e/tei-bge-fa3-native-100k/runs.jsonl
while [[ ! -s "$first" ]]; do sleep 1; done
supervisorctl stop mybase-tei-fa3-native-100k >/dev/null || true
supervisorctl start mybase-tei-fa3-streamfix-build

receipt=/workspace/e2e/tei-fa3-hopper-build-streamfix-v2/receipt.json
while [[ ! -f "$receipt" ]]; do
  if supervisorctl status mybase-tei-fa3-streamfix-build | grep -Eq 'EXITED|FATAL|BACKOFF'; then
    echo "stream-fix build ended without receipt" >&2
    exit 1
  fi
  sleep 2
done
supervisorctl start mybase-tei-fa3-streamfix-100k

