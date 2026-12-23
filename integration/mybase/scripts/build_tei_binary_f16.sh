#!/usr/bin/env bash
set -euo pipefail
source_dir=/workspace/src/text-embeddings-inference-v1.9.3-binary-f16
binary=/workspace/bin/text-embeddings-router-f16
receipt=/workspace/e2e/tei-binary-f16-build.receipt.json
gemma_patch=/workspace/tei_gemma3_cuda_mixed_precision.patch
bf16_patch=/workspace/tei_candle_bfloat16_dtype.patch
mkdir -p /workspace/src /workspace/bin /workspace/e2e /workspace/cache/cargo

if [[ ! -x /root/.cargo/bin/cargo ]]; then
  rustup=/workspace/cache/rustup-init
  if [[ ! -x "$rustup" ]]; then
    curl --fail --location --retry 5 --output "$rustup.next" https://sh.rustup.rs
    chmod +x "$rustup.next"; mv "$rustup.next" "$rustup"
  fi
  "$rustup" -y --profile minimal --default-toolchain stable
fi
source /root/.cargo/env
rustup toolchain install 1.92.0 --profile minimal

if [[ ! -d "$source_dir/.git" ]]; then
  git clone --depth 1 --branch v1.9.3 https://github.com/huggingface/text-embeddings-inference.git "$source_dir.next"
  mv "$source_dir.next" "$source_dir"
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "06670157fb6c1523482219bdb2d1660277d38088"
if git -C "$source_dir" apply --reverse --check --recount /workspace/tei_binary_f16_response.patch 2>/dev/null; then
  : # Patch is already present; unrelated generated Cargo.lock changes are allowed.
elif git -C "$source_dir" apply --check --recount /workspace/tei_binary_f16_response.patch; then
  git -C "$source_dir" apply --check --recount /workspace/tei_binary_f16_response.patch
  git -C "$source_dir" apply --recount /workspace/tei_binary_f16_response.patch
else
  echo "TEI binary-F16 patch is neither cleanly applied nor applicable" >&2
  exit 1
fi
if git -C "$source_dir" apply --reverse --check --recount "$gemma_patch" 2>/dev/null; then
  :
elif git -C "$source_dir" apply --check --recount "$gemma_patch"; then
  git -C "$source_dir" apply --recount "$gemma_patch"
else
  echo "TEI Gemma3 mixed-precision patch is neither applied nor applicable" >&2
  exit 1
fi
if git -C "$source_dir" apply --reverse --check --recount "$bf16_patch" 2>/dev/null; then
  :
elif git -C "$source_dir" apply --check --recount "$bf16_patch"; then
  git -C "$source_dir" apply --recount "$bf16_patch"
else
  echo "TEI Candle BF16 patch is neither applied nor applicable" >&2
  exit 1
fi

started=$(date +%s)
export CARGO_HOME=/workspace/cache/cargo
export CUDA_HOME=/usr/local/cuda
export CUDA_COMPUTE_CAP=90
export CARGO_BUILD_JOBS=8
# TEI v1.9.3 pins a CUTLASS revision whose host adapter uses CUDA 12's
# unversioned tensor-map typedefs. CUDA 13 only exposes the ABI-versioned
# names. Cargo fetches this source before compiling, so fetch first and make
# the two source-compatible substitutions when building on CUDA >= 13.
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
cargo +1.92.0 build --manifest-path "$source_dir/Cargo.toml" --release -p text-embeddings-router \
  --no-default-features --features http,candle-cuda,dynamic-linking
install -m 0755 "$source_dir/target/release/text-embeddings-router" "$binary.next"
mv "$binary.next" "$binary"
ended=$(date +%s)
/usr/bin/python3 - "$binary" "$receipt" "$started" "$ended" <<'PY'
import hashlib,json,os,pathlib,subprocess,sys
b,r=map(pathlib.Path,sys.argv[1:3])
patches=[pathlib.Path("/workspace/tei_binary_f16_response.patch"),pathlib.Path("/workspace/tei_gemma3_cuda_mixed_precision.patch"),pathlib.Path("/workspace/tei_candle_bfloat16_dtype.patch")]
payload={"schema":"mybase-tei-binary-f16-build-v1","upstream_commit":"06670157fb6c1523482219bdb2d1660277d38088","binary_sha256":hashlib.sha256(b.read_bytes()).hexdigest(),"binary_bytes":b.stat().st_size,"build_seconds":int(sys.argv[4])-int(sys.argv[3]),"patch_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in patches},"rustc":subprocess.check_output(["/root/.rustup/toolchains/1.92.0-x86_64-unknown-linux-gnu/bin/rustc","--version"],text=True).strip(),"nvcc":subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1]}
p=r.with_suffix(".next");p.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(p,r)
PY
