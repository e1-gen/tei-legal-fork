# Candidate contribution to Hugging Face TEI: packed FP16 mean pooling

Status2026-09-05: investigated and documented; **not submitted or accepted**.
H10049878815 was retired by the owner. No new GPU run or paid instance launch
was performed for this proposal.

## Proposed first PR

Suggested title: `perf(candle): fuse FP16 mean pooling for packed BERT batches`.
Extract the pooling-only change from commit
`af654fd9acc003abb666d3d0208f2556401d779c`. Keep model weights, dimensions,
tokenization, prefixes and normalization unchanged. The current implementation
is opt-in via `TEI_CANDLE_SEGMENTED_MEAN=1`; unsupported inputs use the original
path. Maintainers may prefer a different integration/switch; discuss that.

Scope: CUDA kernel, Candle operation, FlashBert mean-pooling call site,
conditional build integration, correctness tests and reproducible benchmark.
No native writer, sequence compression, model replacement, corpus catalog,
Turbo4 integration or production orchestration in this first PR.

## What it changes

The existing FlashBert mean path processes selected sequences separately with
narrow → sum_keepdim → division, then concatenates. The candidate handles packed
segments with fewer CUDA launches and preserves the pinned FP16 reduction tree.
One CUDA block owns a segment and32 adjacent features; no inter-block atomics.
Current supported inputs: contiguous CUDA F16, positive complete offsets,
selected lengths1–512 and dimensions1–4096. CPU/F32/unsupported lengths retain
the original path; invalid indices/offsets are rejected. Precision preservation
must be rechecked against the target Candle revision, not assumed universally.

## Evidence we already have

All these measurements are from our pinned fork on H100 NVL, ordinary
multilingual-E5-small384d. They are **not yet a benchmark of a clean PR applied
to current upstream**.

| Scope | Control | Pooling change | Meaning |
|---|---:|---:|---|
| Native86,359-fragment pass,3 matched pairs |12.319265s|11.379653s|1.08257× throughput (~8.26%); ~7.63% less time |
| Process wall for the same comparison |13.795896s|12.843527s|1.07415× |
| Whole local raw→index/catalog,2 matched pairs |33.277806s|33.092224s|1.005608×; preparation limits total benefit |

All compared final vector bytes matched. The small2,062-row pilot did not show
native improvement. The isolated pooling microbenchmark was ~45× faster; never
present it as whole-model throughput. No claim of universal8% across models,
lengths, batch sizes or hardware.

Existing tests cover variable lengths, selected/reordered/duplicate rows,
partial feature tiles, length1/512, cancellation/extreme values and fallback/
invalid-input handling. Test code is in
`backends/candle/src/layers/segmented_mean.rs`.
Raw scale/pilot/durable receipts remain in the private Frankenstein repo:
`research_memory/tei/segmented_mean_20260905/`; local integration explanation
`docs/SEGMENTED_MEAN.md`.

## Upstream inspection

Fetched official `huggingface/text-embeddings-inference` main on2026-09-05:
`0d124dc9773be6ac5a9a57d8439aba9bbbf33273`.
At this revision `backends/candle/src/models/flash_bert.rs` still implements the
per-request sum/divide/concatenate mean path. No `segmented_mean` symbol was
found under its backends. This confirms the inspected code path, **not absence
of every equivalent optimization or an ongoing PR elsewhere**.

Official contribution guidance:
https://github.com/huggingface/text-embeddings-inference/blob/main/CONTRIBUTING.md
Requests motivation, implementation detail and usage examples; invites technical
collaboration. It does not promise employment, payment or acceptance.

## Before submission / acceptance claim

1. Isolate the patch on a clean branch based on the target upstream revision;
   retain our current working fork and artifacts unchanged.
2. Adapt to current Candle/cudarc and project build conventions. Check CPU builds,
   CUDA architectures, runtime loading and fallback; avoid imposing GPU build
   requirements on CPU-only users.
3. Re-run correctness against that exact dependency revision. Broaden dimensions,
   lengths, batch sizes and mixed raw/pooled requests; compare actual HTTP outputs.
4. Benchmark stock upstream versus the clean patch with identical model, inputs,
   hardware, warmup and configuration. Include small/large batches, latency and
   throughput; report neutral/slower cases. Add another GPU/model if available.
5. Supply a small reproducible benchmark that does not depend on our private
   corpus/native writer. Historical native-pass receipts are supporting evidence.
6. Explain reduced end-to-end gains when CPU preparation dominates. Do not claim
   the patch reproduces the overall3.44× system gain.

No GPU is currently reserved for these follow-up checks. Restoring/renting one
is a later owner-controlled action. The recovery kit is documented in
usalegaldatarag/scripts/recovery/RESTORE.md.

## How to present the work

Defensible: “I implemented an FP16 packed mean-pooling optimization in a TEI fork.
On our H100 E5 workload it improved native-pass throughput by8.26%, preserving
vector bytes. I would like to validate and contribute an isolated upstream patch.”

Separate portfolio result:3.44× improvement of a measured local raw→index pipeline
**includes BGE→smaller E5 replacement and surrounding pipeline changes**. It is
not a same-model3× acceleration of HF TEI. Replacing BGE with E5 changes embedding
space; the pooling-only proposal keeps the chosen model and tested output intact.

A substantive accepted PR would be external evidence of a reviewed contribution.
It is a reasonable portfolio goal; neither acceptance nor a job offer is assured.
Secondary future proposals (preencoded input, native bulk output/resume) have
larger API/maintenance scope and should be discussed independently.
