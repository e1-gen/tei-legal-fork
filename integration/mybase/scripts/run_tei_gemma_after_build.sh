#!/usr/bin/env bash
set -euo pipefail
started=$(date +%s)
while true; do
  status=$(supervisorctl status mybase-tei-binary-f16-build | awk '{print $2}')
  [[ "$status" != "RUNNING" && "$status" != "STARTING" ]] && break
  sleep 2
done
for _ in $(seq 1 60); do
  [[ -s /workspace/e2e/tei-binary-f16-build.receipt.json ]] && \
    [[ $(stat -c %Y /workspace/e2e/tei-binary-f16-build.receipt.json) -ge $started ]] && break
  sleep 1
done
[[ $(stat -c %Y /workspace/e2e/tei-binary-f16-build.receipt.json) -ge $started ]]
supervisorctl start mybase-tei-gemma-fp16-sweep >/dev/null
for _ in $(seq 1 3600); do
  [[ -s /workspace/e2e/tei-gemma-fp16-wire-sweep-1k/receipt.json ]] && exit 0
  sleep 2
done
exit 1
