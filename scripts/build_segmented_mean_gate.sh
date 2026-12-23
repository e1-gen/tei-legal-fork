#!/usr/bin/env bash
set -euo pipefail
source /root/.cargo/env
export CUDA_HOME=/usr/local/cuda CUDA_COMPUTE_CAP=90 CARGO_BUILD_JOBS=16
export RUSTFLAGS='-C target-cpu=x86-64-v3'
export CARGO_TARGET_DIR=/workspace/tei-build-target
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib
cd /workspace/TEI_fork
exec 9>/tmp/astra-preencoded-experiment.lock
flock -n 9
cargo +1.92.0 test --offline --release -p text-embeddings-backend-candle --features flash-attn \
  --lib segmented_mean -- --nocapture --test-threads=1
cargo +1.92.0 build --offline --release -p text-embeddings-router \
  --no-default-features --features http,candle-cuda,dynamic-linking
test ! -e /workspace/bin/text-embeddings-router-segmented-mean-v1
cp /workspace/tei-build-target/release/text-embeddings-router /workspace/bin/text-embeddings-router-segmented-mean-v1
sha256sum /workspace/bin/text-embeddings-router-segmented-mean-v1
