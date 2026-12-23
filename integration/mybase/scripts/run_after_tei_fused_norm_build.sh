#!/usr/bin/env bash
set -euo pipefail

build_receipt=/workspace/e2e/tei-bge-fused-norm-build.receipt.json
profile_receipt=/workspace/e2e/tei-bge-direct-f16-nsys/receipt.json
for _ in $(seq 1 1800); do
  if [[ -s "$build_receipt" && -s "$profile_receipt" ]]; then
    supervisorctl start mybase-tei-bge-fused-norm-validation
    exit 0
  fi
  build_status=$(supervisorctl status mybase-tei-bge-fused-norm-build 2>/dev/null | awk '{print $2}' || true)
  profile_status=$(supervisorctl status mybase-tei-bge-direct-f16-nsys 2>/dev/null | awk '{print $2}' || true)
  if [[ ! -s "$build_receipt" && ( "$build_status" == "EXITED" || "$build_status" == "FATAL" ) ]]; then
    echo "fused normalization build ended without receipt: $build_status" >&2
    exit 1
  fi
  if [[ ! -s "$profile_receipt" && ( "$profile_status" == "EXITED" || "$profile_status" == "FATAL" ) ]]; then
    echo "direct-F16 profile ended without receipt: $profile_status" >&2
    exit 1
  fi
  sleep 2
done
echo "timed out waiting for fused build and direct-F16 profile" >&2
exit 1
