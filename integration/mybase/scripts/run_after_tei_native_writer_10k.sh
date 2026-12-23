#!/usr/bin/env bash
set -euo pipefail

receipt=/workspace/e2e/tei-bge-native-writer-10k/receipt.json
quality=/workspace/e2e/tei-bge-native-writer-10k/quality.json
for _ in $(seq 1 1800); do
  if [[ -s "$receipt" ]]; then
    /venv/main/bin/python /workspace/verify_tei_native_writer.py \
      --output-dir /workspace/e2e/tei-bge-native-writer-10k \
      --quality-receipt "$quality"
    supervisorctl start mybase-tei-bge-native-writer-100k
    exit 0
  fi
  status=$(supervisorctl status mybase-tei-bge-native-writer-10k 2>/dev/null | awk '{print $2}' || true)
  if [[ "$status" == "EXITED" || "$status" == "FATAL" ]]; then
    echo "native writer smoke ended without receipt: $status" >&2
    exit 1
  fi
  sleep 2
done
echo "timed out waiting for native writer smoke" >&2
exit 1
