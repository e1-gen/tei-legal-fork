#!/usr/bin/env bash
set -euo pipefail

source_dir=/workspace/src/text-embeddings-inference-v1.9.3-bge-device-norm
target_dir=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target
binary=/workspace/bin/text-embeddings-router-bge-direct-f16
receipt=/workspace/e2e/tei-bge-direct-f16-build.receipt.json
started=$(date +%s)
source /root/.cargo/env
export CARGO_HOME=/workspace/cache/cargo
export CUDA_HOME=/usr/local/cuda
export CUDA_COMPUTE_CAP=90
export CARGO_BUILD_JOBS=8

cd "$source_dir"
CARGO_TARGET_DIR="$target_dir" cargo +1.92.0 build --release \
  -p text-embeddings-router --no-default-features \
  --features http,candle-cuda,dynamic-linking
install -m 0755 "$target_dir/release/text-embeddings-router" "$binary"

/usr/bin/python3 - "$binary" "$receipt" "$started" <<'PY'
import hashlib, json, os, pathlib, subprocess, sys, time
binary, receipt = map(pathlib.Path, sys.argv[1:3])
started = int(sys.argv[3])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()
payload = {
    "schema": "mybase-tei-bge-direct-f16-build-v1",
    "upstream_commit": "06670157fb6c1523482219bdb2d1660277d38088",
    "binary_bytes": binary.stat().st_size,
    "binary_sha256": sha(binary),
    "build_seconds": int(time.time()) - started,
    "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
}
partial = receipt.with_suffix(".partial")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY

supervisorctl start mybase-tei-bge-direct-f16-validation
