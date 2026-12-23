#!/usr/bin/env bash
set -euo pipefail

source_dir=/workspace/src/text-embeddings-inference-v1.9.3-bge-device-norm
binary=/workspace/bin/text-embeddings-router-bge-device-norm
receipt=/workspace/e2e/tei-bge-device-norm-build.receipt.json
patches=(/workspace/tei_binary_f16_response.patch /workspace/tei_candle_device_normalization.patch)
mkdir -p /workspace/src /workspace/bin /workspace/e2e /workspace/cache/cargo
source /root/.cargo/env
rustup toolchain install 1.92.0 --profile minimal

if [[ ! -d "$source_dir/.git" ]]; then
  git clone --depth 1 --branch v1.9.3 \
    https://github.com/huggingface/text-embeddings-inference.git "$source_dir.next"
  mv "$source_dir.next" "$source_dir"
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "06670157fb6c1523482219bdb2d1660277d38088"
for patch in "${patches[@]}"; do
  if git -C "$source_dir" apply --reverse --check --recount "$patch" 2>/dev/null; then
    continue
  fi
  git -C "$source_dir" apply --check --recount "$patch"
  git -C "$source_dir" apply --recount "$patch"
done

started=$(date +%s)
export CARGO_HOME=/workspace/cache/cargo
export CARGO_TARGET_DIR=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16/target
export CUDA_HOME=/usr/local/cuda
export CUDA_COMPUTE_CAP=90
export CARGO_BUILD_JOBS=8
cargo +1.92.0 fetch --manifest-path "$source_dir/Cargo.toml"
cuda_major=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | tail -1)
if [[ "${cuda_major:-0}" -ge 13 ]]; then
  while IFS= read -r adapter; do
    sed -i \
      -e 's/#if (__CUDACC_VER_MAJOR__ >= 12 && __CUDACC_VER_MINOR__ >= 5)/#if (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 \&\& __CUDACC_VER_MINOR__ >= 5))/g' \
      -e 's/#endif \/\/ (__CUDACC_VER_MAJOR__ >= 12 && __CUDACC_VER_MINOR__ >= 5)/#endif \/\/ CUDA 12.5+ or CUDA 13+/g' \
      "$adapter"
  done < <(find "$CARGO_HOME/git/checkouts" -path '*/candle-flash-attn/cutlass/include/cutlass/cuda_host_adapter.hpp' -type f)
fi
cargo +1.92.0 build --manifest-path "$source_dir/Cargo.toml" --release \
  -p text-embeddings-router --no-default-features --features http,candle-cuda,dynamic-linking
install -m 0755 "$CARGO_TARGET_DIR/release/text-embeddings-router" "$binary.next"
mv "$binary.next" "$binary"
ended=$(date +%s)

/usr/bin/python3 - "$binary" "$receipt" "$started" "$ended" "${patches[@]}" <<'PY'
import hashlib, json, os, pathlib, subprocess, sys
binary, receipt = map(pathlib.Path, sys.argv[1:3])
patches = [pathlib.Path(path) for path in sys.argv[5:]]
payload = {
    "schema": "mybase-tei-bge-device-norm-build-v1",
    "upstream_commit": "06670157fb6c1523482219bdb2d1660277d38088",
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "binary_bytes": binary.stat().st_size,
    "build_seconds": int(sys.argv[4]) - int(sys.argv[3]),
    "patch_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in patches},
    "rustc": subprocess.check_output(
        ["/root/.rustup/toolchains/1.92.0-x86_64-unknown-linux-gnu/bin/rustc", "--version"],
        text=True,
    ).strip(),
    "nvcc": subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
}
partial = receipt.with_suffix(".next")
partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(partial, receipt)
print(json.dumps(payload, sort_keys=True))
PY
