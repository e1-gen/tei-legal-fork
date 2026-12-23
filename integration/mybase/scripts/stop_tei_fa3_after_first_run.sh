#!/usr/bin/env bash
set -euo pipefail
runs=/workspace/e2e/tei-bge-fa3-native-100k/runs.jsonl
while [[ ! -s "$runs" ]]; do sleep 1; done
supervisorctl stop mybase-tei-fa3-native-100k

