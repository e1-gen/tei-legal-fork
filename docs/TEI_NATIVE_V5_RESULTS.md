# TEI native writer v5 — measured results

Date: 2026-08-26. Model: BAAI/bge-m3, FP16, 1024 dimensions. GPU: NVIDIA H100 80GB HBM3. Input snapshot: 100,000 real semantic chunks, 18,179,728 useful tokens, SHA-256 `094b09c317b45dfa4e19afe0a32291f24816b3aefa9c2013e93eb8d5c2a65eb2`.

## Accepted results

| Variant | 100k cold wall median | Native writer median | Verdict |
|---|---:|---:|---|
| Stock TEI durable cold reference | 53.000 s | — | baseline |
| Initial native writer | 33.942 s | 29.716 s (repeat 2) | accepted foundation |
| Bounded async writer, fused L2 | 33.391 s | 28.893 s | accepted overlap |
| Bounded async writer, primitive L2 | 33.462 s | 29.286 s | no significant L2 winner |
| Async writer, 98,304 token budget / window 512 | **32.988 s** | **28.695 s** | current production candidate |
| Async writer, 98,304 token budget / window 2,048 | **32.668 s** | **28.233 s** | current production candidate |

The current candidate improves cold end-to-end wall time by 38.36% versus the recorded stock cold transaction and by 3.75% versus the first native writer. At the recorded listing price of $2.175/hour, approximate GPU-only cost changes from $0.3202 to about $0.1974 per million rows. Storage and network are excluded.

## Quality and durability

- Retrieval is unchanged from the TEI reference: Recall@1 `0.632`, Recall@10 `0.855`, MRR@10 `0.71134206349`, nDCG@10 `0.74643779628`.
- Every accepted run contains exactly 100,000 ordered stable IDs, 204,800,000 vector bytes, dimension 1024, no overflow and finite normalized vectors.
- Crash test killed the TEI process after the atomic fsync checkpoint at 30,208 rows. Recovery discarded any uncommitted vector/rowmap tail, resumed from exactly 30,208, completed with the canonical rowmap/vector SHA, then passed an idempotent SHA-only rerun.
- The first crash harness was rejected because a shell function left an orphan child; the corrected harness uses `exec env` for the killed child and a separate foreground recovery invocation.

## Profile

Nsight Systems on the native 10k pipeline measured 2.864 seconds writer time. GPU kernels account for roughly 2.28 seconds (~80%). CUDA API reports 1.79 seconds in `cuMemcpyDtoHAsync_v2`, but the actual D2H transfer is only 1.15 ms: the API duration is chiefly waiting for preceding forward work. Kernel share is led by FlashAttention (21.3%), GEMM+GeLU (17.5%), GEMM+bias (13.9%) and LayerNorm (11.3%). Transport and disk serialization are no longer the dominant bottleneck; the next material work is model runtime, static execution and FP8.

## Scheduler sweep

Twenty-four 10k runs tested token budgets 32,768/65,536/98,304/131,072 with windows 256/512. All passed. The best writer median was 2.808 seconds at 98,304/512 versus 2.872 seconds at 65,536/512. A full three-repeat 100k confirmation selected 98,304/512. Increasing the budget to 131,072 regressed performance.

Wider bounded look-ahead then tested windows 1,024/2,048/4,096/8,192. On 10k, 8,192 reached 2.526 seconds versus 2.956 seconds at 512. Full 100k confirmation found the practical plateau: window 2,048 reached 32.668/28.233 seconds, while 8,192 was slightly slower at 32.733/28.269 seconds. Production therefore uses 2,048 rather than paying the extra host-memory/concurrency cost.

Machine-readable evidence is in `benchmarks/tei-native-v5/`. The reproducible combined patch against upstream commit `06670157fb6c1523482219bdb2d1660277d38088` is `patches/tei_bge_native_writer_async_v5.patch` and passes `git apply --check`.

This is an intermediate milestone, not completion of the full H100 goal. Static-shape/CUDA Graph, pinned asynchronous copies, FP8/backend, rolling sync and Turbo4/Qdrant work remain.
