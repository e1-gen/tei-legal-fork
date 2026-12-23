# Legal & Embedding Acceleration Research: Hypotheses H1–H6

## Executive Summary

This document presents the complete findings from an empirical, gate-driven research cycle investigating acceleration hypotheses for text embedding inference in legal and large-scale document pipelines.

Rather than relying on unverified theoretical speedups (e.g. FLOP count reduction), every optimization was tested under a strict scientific protocol:
1. **Pre-declared gates**: Minimum speedup ($\ge 1.05\times$ or $\ge 1.10\times$) and maximum quality degradation ($\Delta \text{Recall@10} \le 2.0\text{ pp}$, cosine parity $\ge 0.9999$).
2. **Fair matched comparison**: Identical corpus slices, fixed seeds, identical hardware (A100-SXM4-40GB), and rotating round order to eliminate thermal bias.
3. **Producer-to-consumer end-to-end accounting**: Measuring preparation, serialization, transfer, inference, and persistence (`prep + native + index`) rather than isolated GPU kernels.

---

## Hypothesis Matrix & Status Overview

| Hypothesis | Description | Tested Target | Gate Criterion | Measured Result | Verdict |
|---|---|---|---|---|---|
| **H1** | 12-layer Distilled Student Model | `BAAI/bge-m3` student | Speed $\ge 1.3\times$, $\Delta\text{R@10} \le 2.0\text{ pp}$ | Speed 1.58×, **$\Delta\text{R@10} = -6.4\text{ pp}$** | **KILL** |
| **H2 / H2b** | Domain Legal BPE-32k Tokenizer | US Court & ECLI citations | Token reduction $\ge 50\%$, Lossless | 71–73% citation reduction, **47.15%–48.82% overall** | **CEILING** |
| **H3** | Pre-encoded Binary Input Format | 86,359-row US slice | `prep+native` $\ge 1.05\times$, Bit parity | Native 1.27× (10k), **`prep+native` 1.0398× (86k)** | **KILL** |
| **H3a** | Streaming Shard Overlap (`TEI_NATIVE_PLAN`) | 86,359 rows (8 shards) | `prep+native` $\ge 1.10\times$, Bit parity | **1.623× wall time reduction** (85% of theoretical max) | **PASS** |
| **H3c** | Dynamic Routing (Short→Binary, Long→Text) | Mixed length distribution | `prep+native` $\ge 1.10\times$, Bit parity | **0.906× slowdown** (branching/re-tokenization overhead) | **KILL** |
| **H3c2** | Routed Shard Overlap | 86,359-row slice | `prep+native` $\ge 1.05\times$, Bit parity | **0.814× slowdown** (synchronization penalties) | **KILL** |
| **H4 / H4d** | Fused GeGLU Kernel | `Alibaba-NLP/gte-multilingual-base` | Native $\ge 1.20\times$, $\Delta\text{R@10} \le 1.0\text{ pp}$ | **1.57–1.58× native speedup**, **$\Delta\text{R@10} = 0.00\text{ pp}$** | **PASS** |
| **H4c** | Fused GeGLU Batch-1 / Small-Batch Latency | mGTE (batch 1–8) | Latency p50 $\ge 1.20\times$, Cos $\ge 0.9999$ | **p50 1.105× / p95 1.126×**, min cos 0.999992 | **INCONCLUSIVE** |
| **H5** | Length-Bucketed Micro-Batching (Padding) | 100,000 real chunks | Throughput $\ge 1.10\times$, Cos $\ge 0.9999$ | Padding waste was only 5.94%, **1.0031× throughput** | **KILL** |
| **H6.1** | Boundary Chunk-Map Caching | 86,361 chunks (E5) | End-to-end $\ge 1.05\times$, Bit parity | **1.618× cold-to-warm acceleration** (86.07 s → 53.20 s) | **PASS** |

---

## Detailed Findings per Hypothesis

### H1: 12-layer Student Model Distillation (TEI-16)
- **Concept**: Distill 24-layer BGE-M3 (1024d) into a 12-layer student to cut forward inference time by ~50%.
- **Measured Result**:
  - Inference speedup: **1.584×**.
  - Information retrieval quality: Teacher Recall@10 was **0.8175**; student Recall@10 collapsed to **0.7535** (**$-6.4\text{ pp}$** degradation).
- **Verdict**: **KILL**. Degradation far exceeded the pre-declared $2.0\text{ pp}$ maximum budget. In legal retrieval, losing 6.4% of relevant precedents is unacceptable regardless of compute savings.

### H2 & H2b: Domain-Specific Legal Tokenizer (TEI-14, TEI-21)
- **Concept**: Standard multi-lingual tokenizers split legal citations (e.g. `ECLI:NL:HR:2023:123`, `410 U.S. 113`) into numerous subword pieces. Train a custom BPE-32k tokenizer on court corpora.
- **Measured Result**:
  - Legal citations: 100% lossless, 0 UNK, **71%–73% token reduction**.
  - Natural language heldout documents: In-sample reduction reached 56.06%, but disjoint heldout text compressed by only **47.15%–48.82%** (falling short of the $\ge 50\%$ pass gate).
  - Vocabulary scale: Increasing training corpus by 12.5× (from 200 to 2,500 docs, TEI-21) only shifted heldout compression from 48.82% to 47.15%, revealing an asymptotic ceiling.
- **Verdict**: **CEILING / INCONCLUSIVE**. Retained as a specialized citation preprocessor, but not promoted as a universal embedding tokenizer.

### H3: Pre-encoded Binary Input Format (TEI-15)
- **Concept**: Shift tokenization completely out of the TEI server process. Feed pre-tokenized token IDs in an aligned binary format directly to the GPU forward pass.
- **Measured Result**:
  - On a small 10k-row synthetic gate: 1.27× native speedup.
  - On the full 86,359-row US legal slice: Native GPU throughput was 1.034×, but when accounting for client preparation (`prep + native`), the net speedup was only **1.0398×** (below the $1.05\times$ threshold).
- **Verdict**: **KILL**. Client-side serialization overhead and memory bandwidth saturation offset tokenization savings when sequence lengths are realistic (median length 485 tokens).

### H3a: Streaming Shard Overlap Pipeline (TEI-19)
- **Concept**: Use durable multi-shard execution (`TEI_NATIVE_PLAN`) with bounded queues (backpressure bound = 2). The CPU host prepares and tokenizes shard $k+1$ concurrently while the GPU runs forward embedding on shard $k$.
- **Measured Result**:
  - Sequential baseline (`prep` then `native`): 42.58 s.
  - Overlapped execution: **26.23 s** (**1.623× end-to-end wall-time reduction**).
  - Reached **85% of the theoretical upper bound** ($1.90\times$) without dropping a single token or corrupting row order.
- **Verdict**: **PASS**. Proven architectural design pattern for all high-throughput embedding pipelines.

### H4: Fused GeGLU Kernel Microbenchmark (TEI-17)
- **Concept**: Modern architectures (GTE, ModernBERT) use Gated Linear Units (GeGLU / SwiGLU) in the feed-forward network. Upstream implementations execute three sequential passes over memory: `narrow -> GELU -> elementwise mul`. We implemented a single-pass fused CUDA kernel (`fused_glu.cu`).
- **Gate Criteria**: Kernel execution speedup $\ge 1.20\times$, numerical parity min cosine $\ge 0.99995$.
- **Measured Result**:
  - Isolated forward pass kernel speedup: **1.57×–1.58× native kernel throughput**.
  - Numerical parity: Minimum cosine similarity **0.99999148**.
- **Verdict**: **PASS**.

### H4d: Fused GeGLU End-to-End Quality Gate & Retrieval Parity (TEI-20)
- **Concept**: Validate the fused GeGLU kernel in a full end-to-end TEI native writer run on disjoint heldout CLERC200 data, ensuring that hardware kernel optimizations introduce zero retrieval degradation.
- **Gate Criteria**: Native speedup $\ge 1.15\times$, Recall@10 loss $\le 0.5\text{ pp}$ ($\Delta\text{R@10} \ge -0.5\text{ pp}$).
- **Measured Result**:
  - End-to-end native writer elapsed time: 12.998 s (stock) vs 7.322 s (fused) = **1.775× native writer speedup**.
  - Retrieval quality parity: Recall@10 **0.8150 vs 0.8150** ($\mathbf{\Delta = 0.00\text{ pp}}$ across 200 disjoint queries, 200/200 tied).
- **Verdict**: **PASS**. Fully validated kernel ready for upstream inclusion in GTE, ModernBERT, and SwiGLU architectures.

### H5: Length-Bucketed Micro-Batching Census (TEI-18)
- **Concept**: Grouping texts by sequence length to eliminate padding zeros is widely assumed to yield 20%–40% speedups based on FLOP counts.
- **Measured Result**:
  - Real-world census across 100,000 legal chunks: Actual padding waste in a dynamic batching queue was only **5.94%**.
  - Execution time: 25.916 s (unbucketed) vs 25.837 s (bucketed) = **1.0031× throughput gain**.
- **Verdict**: **KILL**. On modern GPUs running memory-bandwidth-bound transformer inference, padding tokens incur negligible wall-clock penalty compared to the sorting and fragmentation overhead of strict bucketing. Proves that FLOP models do not predict wall-clock time.

### H6.1: Boundary Chunk-Map Caching (TEI-28)
- **Concept**: In multi-stage retrieval, document chunking repeatedly splits long texts using heavy tokenizer calls to establish chunk boundaries. Precompute an immutable chunk-map (token boundaries and char offsets) once.
- **Measured Result**:
  - Cold run (chunking + BGE offsets + E5 embedding): 86.07 s.
  - Cached run (chunk-map lookup + E5 embedding): **53.20 s** (**1.618× acceleration**).
  - Completely eliminated the 40% CPU bottleneck in document preparation.
- **Verdict**: **PASS**. Deployed in production data pipelines.

---

## The Paradigm Shift: The "Producer-Bound" Bottleneck (TEI-27)

A crucial insight emerged from profiling the end-to-end pipeline:

```
[ Traditional View ]
  Input Docs ──> [ GPU Embedding (90% of Time) ] ──> Output Vectors

[ Measured Reality after Model Optimization ]
  Input Docs ──> [ CPU Prep & Tokenization (73% of Time) ] ──> [ Fast GPU (27%) ]
                   ├── Document Boundary Chunking: 40%
                   ├── Fragment Validation & Tokenizing: 42%
                   ├── Coverage & Checksums: 10%
                   └── Serialization: 8%
```

Once lightweight models (E5-small) or fused kernels (H4) are employed, **the system ceases to be GPU-bound and becomes producer-bound**. Further GPU micro-optimizations yield diminishing returns; the highest ROI optimizations lie in overlapping CPU-GPU execution (H3a: 1.62×) and caching preprocessing structures (H6.1: 1.62×).
