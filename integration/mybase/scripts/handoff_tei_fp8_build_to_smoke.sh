#!/usr/bin/env bash
set -euo pipefail
receipt=/workspace/e2e/tei-fp8-hopper-build-v7-vectorized-kernels/receipt.json
while [[ ! -f "$receipt" ]]; do
  if supervisorctl status mybase-tei-fp8-build | grep -Eq 'EXITED|FATAL|BACKOFF'; then
    echo "FP8 build ended without receipt" >&2
    exit 1
  fi
  sleep 2
done
supervisorctl start mybase-tei-fp8-smoke
