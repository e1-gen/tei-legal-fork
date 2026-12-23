# Negative Results & Discarded Hypotheses Catalog

## Philosophy: Why Document What Failed?

In applied machine learning and systems engineering, teams frequently waste hundreds of GPU-hours re-investigating intuitive optimizations that fail in production. 

This catalog documents our **negative results**, **killed prototypes**, and **architectural dead ends**. Every discarded hypothesis was evaluated against strict pre-declared criteria, executed on identical matched hardware, and validated with bit-exact parity or paired bootstrap confidence intervals.

---

## Discarded Hypotheses Summary

| Task | Hypothesis Name | Intuitive Rationale | Empirical Outcome | Rejection Reason |
|---|---|---|---|---|
| **TEI-15** | H3: Standalone Pre-encoded Binary Input | Bypassing server-side tokenization should eliminate CPU bottlenecks on the inference host. | Measured **1.0398×** on 86,359 rows. | Client preparation cost and memory bandwidth saturation erased GPU latency gains. |
| **TEI-16** | H1: 12-layer Student Model Distillation | Halving transformer depth should yield ~2× speed with minimal accuracy drop. | Measured 1.58× speedup, but **Recall@10 dropped by 6.4 pp** (0.8175 → 0.7535). | Exceeded 2.0 pp degradation budget. Legal retrieval requires high recall on precedents. |
| **TEI-18** | H5: Length-Bucketed Micro-Batching | Grouping sequences by length to remove padding zeros saves theoretical FLOPs. | Actual padding waste was only **5.94%**; measured **1.0031× throughput**. | FLOP reductions do not translate to wall-clock speedups on memory-bandwidth-bound kernels. |
| **TEI-23** | H3c: Length-Based Dynamic Routing | Route short texts to binary format and long texts to native text API. | Overall pipeline slowed down to **0.906×** (9.4% slower). | Queue splitting, duplicate tokenization checks, and branch divergence caused net drag. |
| **TEI-26** | H3c2: Routed Overlap Execution | Combine dynamic routing with shard overlap. | Wall time degraded to **0.814×** (29.75 s vs 24.21 s). | Two-stream synchronization penalties and queue backpressure lockups. |
| **TEI-14/21** | H2/H2b: Universal Legal BPE-32k | Custom subword dictionary for legal terms should compress sequence lengths by >50%. | Compressed citations by 72%, but heldout natural language hit an empirical ceiling at **47.15%–48.82%**. | Scaling training corpus 12.5× did not break the 48% asymptote; out-of-vocabulary risk on rare legal prose. |
| **TEI-22** | H4c: Small-Batch Latency Super-Linearity | Removing 24 kernel launches per request should yield higher relative speedups at batch size 1. | Latency speedup was **p50 1.105× / p95 1.126×** (lower than the 1.58× throughput speedup). | At batch 1, launch overhead is dwarfed by driver latency and memory transfer overhead. |
| **Historical** | FlashAttention-3 (FA3) on Hopper H100 | FA3 promises up to 1.5×–2× speedups over FA2 in synthetic benchmarks. | 5 matched 10k runs measured FA3 2.97 s vs FA2 2.59 s (**−12.71% slower**). | Frequent small-sequence dynamic allocations and uncoalesced strides on non-square shapes degraded FA3 performance. |
| **Historical** | All-FP8 Quantization on BGE-M3 | FP8 Tensor Cores double theoretical peak throughput on Hopper. | Full-scale speedup was only +0.205%, while **MRR dropped significantly** (delta −0.0056, paired bootstrap CI [−0.0113, −0.0003]). | BGE-M3 attention weights are sensitive to uniform FP8 scaling without extensive per-channel outlier clipping. |
| **Historical** | TensorRT FP8 Multi-Bucket Engine | TensorRT compiler should optimize graph execution beyond Candle. | Required 40.95 s compute at 31.76% padding versus 27.90 s for native TEI (**46% slower**). | Fixed-bucket shapes caused excessive padding overhead compared to TEI's packed FlashBert representation. |

---

## Detailed Post-Mortem Analyses

### 1. The Fallacy of FLOP-Based Optimization (H5 Padding Census)
- **Common assumption**: "Our sequences vary from 16 to 512 tokens. Bucketing into 64-token buckets will save 30% of computation!"
- **Empirical finding**: In an active streaming inference server with dynamic batching, tokens from consecutive requests are naturally packed into a contiguous 1D array (`FlashBert` packed representation). The actual unpadded token utilization in our 100k corpus was **94.06%** (only 5.94% padding).
- **Takeaway**: Profiling real token utilization is mandatory before implementing complex length-bucketing queues that fragment batching.

### 2. The Trap of Distillation for Domain Search (H1 12-layer Student)
- **Common assumption**: "Knowledge distillation preserves 95%+ of teacher accuracy while doubling speed."
- **Empirical finding**: While general semantic similarity benchmarks (e.g. STS-B) might show minor drops, precision-critical retrieval tasks like legal case-law citation matching degrade severely. A 6.4 pp loss in Recall@10 dropped overall retrieval accuracy below commercial utility thresholds.
- **Takeaway**: In domain-specific retrieval, model architecture changes (e.g. switching to E5-small with matched retrieval quality) are vastly superior to aggressive layer pruning of large models.

### 3. The Complexity Tax in Multi-Path Routing (H3c / H3c2)
- **Common assumption**: "Short texts benefit from binary encoding, while long texts benefit from native text. Let's dynamically route requests based on length."
- **Empirical finding**: Dividing the batch stream into two independent sub-queues destroyed the batch coalescing efficiency of the inference engine. The overhead of length inspection, duplicate queue management, and synchronization resulted in a **18.6% net performance degradation**.
- **Takeaway**: A single, uniform, highly-optimized execution path almost always beats a complex branched routing architecture.
