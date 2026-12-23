#!/usr/bin/env bash
set -euo pipefail

export PATH="/workspace/.cargo/bin:/usr/local/cuda/bin:${PATH}"
export CARGO_HOME=/workspace/.cargo
export RUSTUP_HOME=/workspace/.rustup
export CUDA_COMPUTE_CAP=90
tei_dir=/workspace/text-embeddings-inference-v1.9.3

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git curl build-essential pkg-config libssl-dev protobuf-compiler cmake clang

if [[ ! -x "${CARGO_HOME}/bin/cargo" ]]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --no-modify-path
fi

if [[ ! -d "${tei_dir}/.git" ]]; then
  git clone --depth 1 --branch v1.9.3 \
    https://github.com/huggingface/text-embeddings-inference.git "${tei_dir}"
fi

cd "${tei_dir}"
git submodule update --init --depth 1
git rev-parse HEAD > /workspace/tei-v1.9.3.commit
cargo install --path router -F candle-cuda --locked --root /workspace/tei-install-v1.9.3
/workspace/tei-install-v1.9.3/bin/text-embeddings-router --version \
  > /workspace/tei-v1.9.3.version
touch /workspace/tei-v1.9.3.build-complete
