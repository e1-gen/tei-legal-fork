#!/usr/bin/env bash
set -euo pipefail

repository=ghcr.io/huggingface/text-embeddings-inference
tag=hopper-1.9
digest=sha256:e3009cd99f63dbabd29346412e2d65224e4ab179e7559b0065f26e38fb7334c4
oci=/workspace/tei-hopper-1.9.oci
bundle=/workspace/tei-hopper-1.9.bundle

if [[ ! -f "${oci}/index.json" ]]; then
  skopeo copy "docker://${repository}@${digest}" "oci:${oci}:${tag}"
fi
if [[ ! -d "${bundle}/rootfs" ]]; then
  umoci unpack --image "${oci}:${tag}" "${bundle}"
fi

printf '%s:%s@%s\n' "${repository}" "${tag}" "${digest}" > /workspace/tei-hopper-image.lock
find "${bundle}/rootfs" -type f -name text-embeddings-router -perm /111 \
  -print > /workspace/tei-hopper-router-paths.txt
test -s /workspace/tei-hopper-router-paths.txt
touch /workspace/tei-hopper-image.ready
