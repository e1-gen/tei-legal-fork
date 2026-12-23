# TEI/Candle FP8 compute-path audit

Date: 2026-08-26 UTC

## Scope

This audit answers a narrow production question: can the current TEI/Candle
stack execute BGE-M3 linear layers with native H100 FP8 tensor-core GEMMs by
changing a dtype or upgrading Candle?

## Current TEI fork

- TEI base commit: `06670157fb6c1523482219bdb2d1660277d38088`
- Candle git revision: `6381023982251959a2c9bab7378b3013304e192b`
- `text-embeddings-backend-candle` already routes CUDA `Linear::forward`
  through `candle-cublaslt`.
- Bias and supported activation are already passed to fused cuBLASLt matmul.

Therefore, enabling cuBLASLt is not an untested optimization: it is already the
production baseline.

## `candle-cublaslt` limitation

The pinned `candle-cublaslt 0.0.1` implementation exposes separate forward
paths only for:

- FP16;
- BF16;
- FP32.

It has no `F8E4M3` input path, scale tensors, amax handling, FP8 output
selection, or FP8-specific cuBLASLt descriptors. The current TEI wrapper cannot
perform W8A8 FP8 GEMM by changing model weights to FP8.

## Latest Candle audit

Latest Candle audited at commit `81f247a` (version 0.11.0) defines
`DType::F8E4M3` and implements allocation, copies, casts and several elementwise
CUDA kernels. This is storage/operator support, not a complete FP8 transformer
backend.

The ordinary CUDA `matmul()` dispatch in
`candle-core/src/cuda_backend/mod.rs` accepts BF16, F16, F32 and F64 pairs only.
An F8E4M3 pair falls through to `dtype mismatch in matmul op`. The current
reduction/normalization path is likewise not a complete FP8 BERT forward path.

Conclusion: upgrading Candle alone does not provide native FP8 BGE-M3
inference.

## Profile evidence and priority

The accepted native-writer build spends about 80% of measured GPU time in
model kernels. The largest groups are approximately:

- FlashAttention: 21.3%;
- GEMM + GeLU: 17.5%;
- GEMM + bias: 13.9%;
- LayerNorm: 11.3%.

D2H is about 1.15 ms in the profiled 10k run and is not the primary remaining
bottleneck. Further writer/HTTP work cannot deliver the desired large gain.

## Viable next implementations

1. Finish the TensorRT FP8 static multi-bucket 100k experiment. Accept only on
   full end-to-end throughput and retrieval quality; padded-token microbench
   throughput is insufficient.
2. If TensorRT loses, add an FP8-capable linear operator to the TEI fork rather
   than pretending Candle dtype support is compute support. The operator needs
   explicit activation/weight scales, FP8 cuBLASLt descriptors, BF16/FP16
   accumulation/output as required, bias/GeLU fusion, and reusable workspace.
3. Keep LayerNorm, softmax and numerically sensitive reductions in BF16/FP16;
   quantify every boundary conversion. A mixed-precision graph is preferable
   to an incomplete all-FP8 graph.
4. Evaluate CUDA Graphs only with stable input/output buffers per static shape.
   The pinned Candle/cudarc stack has no ready TEI-level graph executor, so this
   requires a maintained wrapper or dependency update and must be benchmarked
   against its integration/copy overhead.

## Acceptance gates

Every candidate must use the same 100k semantic chunks with zero truncation,
preserve row order and stable IDs, run at least three clean repeats, and pass
cosine/error plus Recall@K, MRR@10 and nDCG@10 gates. Compute-only gains are not
accepted as production gains.
