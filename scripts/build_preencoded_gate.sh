#!/usr/bin/env bash
set -euo pipefail
source /root/.cargo/env
export CUDA_HOME=/usr/local/cuda CUDA_COMPUTE_CAP=90 CARGO_BUILD_JOBS=16
export RUSTFLAGS='-C target-cpu=x86-64-v3'
export CARGO_TARGET_DIR=/workspace/tei-build-target
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib
cd /workspace/TEI_fork
exec 9>/tmp/astra-preencoded-build.lock
flock -n 9
cargo +1.92.0 build --offline --release -p text-embeddings-router \
  --no-default-features --features http,candle-cuda,dynamic-linking
test ! -e /workspace/bin/text-embeddings-router-preencoded-v3
cp /workspace/tei-build-target/release/text-embeddings-router /workspace/bin/text-embeddings-router-preencoded-v3
/workspace/bin/text-embeddings-router-preencoded-v3 --help >/dev/null
sha256sum /workspace/bin/text-embeddings-router-preencoded-v3
cargo +1.92.0 test --locked --release -p text-embeddings-router -p text-embeddings-core \
  --no-default-features --features text-embeddings-router/http,text-embeddings-router/candle-cuda,text-embeddings-router/dynamic-linking \
  --lib preencoded
