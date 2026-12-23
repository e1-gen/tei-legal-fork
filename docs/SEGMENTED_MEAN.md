# Experimental segmented FP16 mean pooling

Enable with `TEI_CANDLE_SEGMENTED_MEAN=1` before process start. Default is off.
Only FlashBert uses this new operation; unsupported layouts/dtypes/lengths retain
the original pooling. Tested workload: multilingual-E5-small,384d,H100 NVL.

One CUDA block owns a requested segment and32adjacent features. It uses packed
sequence offsets, FP16 power-of-two reduction with intermediate rounding and a
host-rounded FP16 reciprocal, matching the pinned Candle sum+affine path. No
cross-block atomics, padded sequence tensors, new model weights or token changes.
Normalization and output writing remain separate. Supported selected lengths1–512,
contiguous FP16 input, positive complete offsets,dimensions1–4096. Malformed
boundaries/indices are rejected; CPU/F32/long selected sequences fall back.

Build script `scripts/build_segmented_mean_gate.sh` runs four CUDA tests and a
synchronized isolated microbenchmark, then produces a separate release binary.
PTX is compiled by nvcc at build time for CUDA_COMPUTE_CAP. The switch is cached
on first use: do not change it inside a live process.

Validation2026-09-05: variable-length/subset/reordered/duplicate requests,
partial feature tile,one-token,512-token,cancellation/extreme and fallback tests
passed. Pooling microbenchmark128segments/33085tokens was~45x faster; this is
NOT a whole-model speedup. Native scale86359rows,3matched pairs:12.319265→
11.379653s (1.08257x); process13.795896→12.843527s (1.07415x). All vector bytes
match the frozen reference. Small2062row pilot did not show native improvement.
Persistent source/model/runner/binary contract must additionally record the
segmented-mean flag; updated Frankenstein durable runner exposes explicit
`--segmented-mean 0|1` and overrides inherited environment accordingly.

Release binary SHA ec41a61dc8ce1bca8c32c312a9b7133b77eea739199ab03c0a3ad4ba76327939.
Private raw-pipeline result and receipts: Frankenstein research_memory/tei/
SEGMENTED_MEAN_20260905.md and segmented_mean_20260905/. No production promotion.

Full raw/index confirmation (4runs):33.277806→33.092224s,1.005608x only.
All streams identical;changedflag resume rejected. Tiny gain,not production proof.
