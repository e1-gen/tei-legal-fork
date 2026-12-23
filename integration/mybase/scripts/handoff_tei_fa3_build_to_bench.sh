#!/usr/bin/env bash
set -euo pipefail

receipt=/workspace/e2e/tei-fa3-hopper-build/receipt.json
while [[ ! -f "$receipt" ]]; do
  if supervisorctl status mybase-tei-fa3-hopper-build | grep -Eq 'EXITED|FATAL|BACKOFF'; then
    echo "FA3 build ended without a receipt; benchmark handoff aborted" >&2
    exit 1
  fi
  sleep 5
done
supervisorctl start mybase-tei-fa3-native-100k

