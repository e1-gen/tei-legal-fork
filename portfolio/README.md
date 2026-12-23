# TEI High-Performance Embedding Systems & Legal Retrieval Research

[![Hardware](https://img.shields.io/badge/Benchmarked_On-NVIDIA_A100--SXM4--40GB-76B900?logo=nvidia&logoColor=white)](./tei4-upstream-pr/docs/TEI3_A100_HTTP_PERF.md)
[![Verification](https://img.shields.io/badge/Demo_Replay-0_CU_Local_CPU-007ACC?logo=python&logoColor=white)](./demo/replay_demo.py)
[![Methodology](https://img.shields.io/badge/Statistical_Rigour-10%2C000_Bootstrap_CI-8A2BE2)](./legal-research/CLERC200_LEGAL_EVAL.md)
[![Status](https://img.shields.io/badge/Code_Quality-ub--mode_Verified-success)](#engineering-standards)

> An engineering portfolio showcasing **low-level systems optimization** in Hugging Face Text Embeddings Inference (TEI), **fused CUDA kernel engineering**, and **empirical machine learning research** on large-scale United States case law retrieval.

---

## Portfolio Highlights

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             Dual-Track Architecture                              │
├─────────────────────────────────────────┬────────────────────────────────────────┤
│ Track A: Low-Level Systems Engineering  │ Track B: Applied ML & Retrieval Search │
│                                         │                                        │
│ • Custom CUDA Fused Mean Pooling Kernel │ • E5-small vs BGE-M3 on CLERC200       │
│ • +13.0% HTTP throughput on short batches│ • 6.41× speedup & 2.67× smaller vectors (−62.5% RAM)        │
│ • Bit-exact single-input verification   │ • Discovered "The Pooling Trap"        │
│ • Zero regression: opt-in & safe fallback│ • Systematic H1–H6 hypothesis gates   │
│ • Clean upstream PR package for HF TEI  │ • Honest negative results post-mortem  │
└─────────────────────────────────────────┴────────────────────────────────────────┘
```

---

## 1. Track A: Segmented FP16 Mean Pooling for Hugging Face TEI

### The Problem
In Hugging Face Text Embeddings Inference (`backends/candle/src/models/flash_bert.rs`), mean pooling across variable-length sequences packed into a batch operates sequentially:
```rust
for (start, end) in cumsum.iter().zip(cumsum.iter().skip(1)) {
    let seq = hidden_states.narrow(0, *start, *end - *start)?;
    let pooled = (seq.sum_keepdim(0)? / (*end - *start as f64))?;
}
```
For a batch of $N$ sequences, this launches $O(N)$ sequential CUDA kernels (`narrow`, `sum_keepdim`, division), incurring launch latency and memory round-trips.

### The Solution: Fused Single-Launch Kernel
We implemented `segmented_mean.cu`, a custom CUDA kernel that pools all segments in a single launch:
- Matches Candle's exact FP16 pairwise tree reduction order and FP16 reciprocal scaling.
- Preserves single-input **byte-identical output** (SHA-256 match).
- Maintains batched cosine similarity $\ge 0.9999$ against baseline TEI (identical to FP16 nondeterminism floor).
- Opt-in via `TEI_CANDLE_SEGMENTED_MEAN=1` with automatic fallback to standard Candle code.

```mermaid
flowchart LR
    subgraph Upstream ["Upstream TEI (Sequential Launches)"]
        direction TB
        B1["Batch (Packed N seqs)"] --> K1["narrow(seq 0)"]
        K1 --> K2["sum_keepdim()"]
        K2 --> K3["div_scalar()"]
        K3 --> KN["... repeat N times ..."]
        KN --> KC["concatenate()"]
        KC --> Out1["Pooled Tensor"]
    end

    subgraph FusedKernel ["Our Fused Architecture (Single Launch)"]
        direction TB
        FB1["Batch (Packed N seqs)"] --> FK["segmented_mean CUDA Kernel<br/>(One launch for all N segments)"]
        FK --> Out2["Pooled Tensor (Bit-Exact)"]
    end
```

### Matched A100 HTTP Benchmark Results (TEI-3)
Measured on **NVIDIA A100-SXM4-40GB** running `BAAI/bge-m3` across 4 rotating rounds:

| Workload Shape | Concurrency & Batch | Baseline TEI | Fused Kernel | Speedup [95% CI] | p50 Latency [95% CI] | Placebo Control (`patch0`) |
|---|---|---|---|---|---|---|
| **Short inputs (8–24 words)** | 32 clients × 32 inputs | 222,465 tok/s | **251,310 tok/s** | **+13.0%** [**+10.4% … +14.7%**] | **−11.5%** [**−12.9% … −10.1%**] | 0.994× (neutral) |
| **Passages (8–250 words)** | 32 clients × 32 inputs | 267,001 tok/s | **273,338 tok/s** | **+2.2%** [**+1.8% … +2.6%**] | **−2.3%** [**−2.9% … −1.5%**] | 1.000× (neutral) |
| **Small batch (mixed)** | Sequential batch 8 | 5.23 ms | **5.13 ms** | **+1.4%** [**+0.2% … +2.5%**] | **−1.3%** [**−2.6% … −0.2%**] | 0.997× (neutral) |
| Large batches (mixed) | Sequential batch 256 | 112.38 ms | 111.29 ms | Neutral [−4.7% … +7.9%] | −3.1% [−4.3% … −0.9%] | 1.000× (neutral) |
| Single short request | Sequential batch 1 | 2.01 ms | 2.00 ms | Neutral [+0.4%] | Neutral [−0.9%] | 0.996× (neutral) |

> [!NOTE]
> The same-binary flag-off control (`patch0`) is strictly neutral ($0.994\times \dots 1.000\times$), proving the measured gains are attributable exclusively to the CUDA kernel rather than compiler artifacts.

Detailed documents:
- [Draft Upstream Pull Request Description](./tei4-upstream-pr/PR_DRAFT.md)
- [Matched A100 Performance Report](./tei4-upstream-pr/docs/TEI3_A100_HTTP_PERF.md)
- [Clean Upstream Patch File](./tei4-upstream-pr/upstream_segmented_mean.patch)

---

## 2. Track B: Legal Information Retrieval & Accelerated Pipelines

### Research Question
Can a compact embedding model (**`multilingual-e5-small`**, 384d, 12 layers) replace a heavyweight multi-lingual foundation model (**`BAAI/bge-m3`**, 1024d, 24 layers) in commercial United States case law search without statistical retrieval loss?

### Methodology: Adapted CLERC200 Benchmark (TEI-7)
- **Dataset**: 200 real US legal queries, 521 case law documents, 8,707 candidate text chunks derived from the Harvard Caselaw Access Project (CAP) / JHU CLERC dataset.
- **Evaluation**: 10,000 paired bootstrap resamples, seed `20261023`, computing 95% confidence intervals on metric differences ($\Delta = \text{E5} - \text{BGE}$).

### Retrieval Results: Statistical Parity

| Metric | BGE-M3 (1024d) [95% CI] | E5-small (384d) [95% CI] | Difference $\Delta$ [95% CI] | Significance Verdict |
|---|---|---|---|---|
| **Recall@1** | 30.78% [27.95%, 33.62%] | 30.04% [27.19%, 32.88%] | **−0.75 pp** [−3.31 pp, +1.86 pp] | Parity (CI spans 0) |
| **Recall@5** | 72.58% [67.98%, 77.03%] | 72.03% [67.43%, 76.49%] | **−0.55 pp** [−4.61 pp, +3.43 pp] | Parity (CI spans 0) |
| **Recall@10** | 79.99% [75.54%, 84.17%] | 79.05% [74.89%, 83.15%] | **−0.94 pp** [−4.78 pp, +2.87 pp] | Parity (CI spans 0) |
| **nDCG@10** | 73.62% [69.25%, 77.89%] | 73.05% [68.78%, 77.30%] | **−0.57 pp** [−3.96 pp, +2.84 pp] | Parity (CI spans 0) |
| **MRR** | 81.07% [76.34%, 85.67%] | 80.42% [75.68%, 85.12%] | **−0.64 pp** [−4.93 pp, +3.67 pp] | Parity (CI spans 0) |
| **Recall@20** | 86.49% [82.63%, 90.01%] | 83.22% [79.45%, 86.96%] | **−3.27 pp** [−6.59 pp, +0.07 pp] | Marginal delta at deep cutoff |

### System Efficiency Win
- **6.41× steady-state speedup (7.20× native / 6.50× process)** in embedding forward pass.
- **2.67× uncompressed vector memory footprint reduction (−62.5%)** in vector index storage (384d vs 1024d: 6.7 MB vs 17.8 MB on the 8,707-chunk evaluation corpus).

### Critical Discovery: "The Pooling Trap"
During baseline calibration, we observed that running E5-small without explicit pooling flags caused TEI to silently default to CLS pooling (standard for BERT architectures).
- **Correct Mean Pooling**: Recall@10 **79.05%**, nDCG@10 **73.05%**.
- **Accidental CLS Pooling**: Recall@10 **72.08%** ($-6.97\text{ pp}$ drop!), nDCG@10 **65.23%** ($-7.82\text{ pp}$ drop!).
- **Impact**: Many published benchmarks incorrectly conclude that E5 is inferior to BGE simply because TEI was executed without `--pooling mean`. Production model loaders must strictly enforce pooling contracts.

---

## 3. Hypotheses H1–H6: Empirical Validation & The Negative Results Catalog

We tested 10 acceleration hypotheses against pre-declared pass/kill gates. Every negative result is cataloged to prevent wasteful re-engineering:

| Hypothesis | Architectural Idea | Gate Criteria | Measured Result | Verdict | Source Receipt |
|---|---|---|---|---|---|
| **H1** | 12-layer Distilled Student Model | $\Delta\text{R@10} \ge -0.5\text{ pp}$ | Speed 1.58× forward, but **$\Delta\text{R@10} = -6.4\text{ pp}$** | **KILL** | [`h1_distill_results.json`](./legal-research/receipts/h1_distill_results.json) |
| **H2** | Domain Legal BPE-32k (Small Train) | Heldout compression $\ge 50\%$ | Citation tokens $-73\%$, heldout text **48.82%** (train 56.06%) | **CEILING** | [`h2_h2b_bpe_receipt.json`](./legal-research/receipts/h2_h2b_bpe_receipt.json) |
| **H2b** | Domain Legal BPE-32k (Big Train 2500 docs) | Heldout compression $\ge 50\%$ | Citation tokens $-71\%$, heldout text **47.15%**, UNK 1.0% | **CEILING** | [`h2_h2b_bpe_receipt.json`](./legal-research/receipts/h2_h2b_bpe_receipt.json) |
| **H3** | Pre-encoded Binary Input Format | `prep+native` $\ge 1.10\times$ | 10k pilot 1.27×, but 86k slice was **1.0398×** | **KILL** | [`h3_preencoded_summary.json`](./legal-research/receipts/h3_preencoded_summary.json) |
| **H3a** | Streaming Shard-Level Overlap | `prep+native` $\ge 1.10\times$ | **1.623× end-to-end wall time reduction** (42.58s → 26.23s) | **PASS** | [`h3a_overlap_summary.json`](./legal-research/receipts/h3a_overlap_summary.json) |
| **H3c** | Dynamic Routing by Token Length | `prep+native` $\ge 1.05\times$ | **0.906× slowdown** (−9.4% penalty) | **KILL** | [`h3c_routing_summary.json`](./legal-research/receipts/h3c_routing_summary.json) |
| **H3c2** | Routed Overlap Pipeline | `prep+native` $\ge 1.10\times$ | **0.814× slowdown** (−18.6% penalty) | **KILL** | [`h3c2_routed_overlap_summary.json`](./legal-research/receipts/h3c2_routed_overlap_summary.json) |
| **H4/H4d** | Fused GeGLU Kernel (CUTLASS) | Speed $\ge 1.15\times$, $\Delta\text{R@10} \ge -0.5\text{ pp}$ | **1.775× native speedup** (13.00s → 7.32s; kernel 1.58×), **$\Delta\text{R@10} = 0.00\text{ pp}$** | **PASS** | [`h4d_quality_summary.json`](./legal-research/receipts/h4d_quality_summary.json) |
| **H4c** | Batch-1 Latency Parity (GeGLU) | $\text{p95} \le 1.02\times$ stock | Median p50: **1.105×**, p95: **1.126×** (high launch variance) | **INCONCLUSIVE** | [`h4c_latency_summary.json`](./legal-research/receipts/h4c_latency_summary.json) |
| **H5** | Length-Bucketed Padding Reduction | Throughput $\ge 1.05\times$ | Real waste only 5.94%; **1.0031× throughput** | **KILL** | [`h5_padding_summary.json`](./legal-research/receipts/h5_padding_summary.json) |
| **H6.1** | Boundary Chunk-Map Caching | Wall time $\ge 1.20\times$ | **1.618× cold-to-warm acceleration** | **PASS** | [`h6_1_chunkmap_summary.json`](./legal-research/receipts/h6_1_chunkmap_summary.json) |

### The System-Level Insight: The Producer Bottleneck
```mermaid
flowchart TD
    subgraph Bottleneck ["Pipeline Latency Breakdown (E5 Pipeline)"]
        CPU["CPU Preparation & Tokenization<br/>(73% of Wall Time)"]
        GPU["GPU Model Inference<br/>(27% of Wall Time)"]
        CPU --> C1["Chunk Boundary Tokenization (40%)"]
        CPU --> C2["Fragment Tokenizing & Validation (42%)"]
        CPU --> C3["Coverage & Checksums (10%)"]
        CPU --> C4["Serialization & I/O (8%)"]
    end
```
Once inference is optimized, **the pipeline becomes CPU/producer-bound**. GPU micro-optimizations yield diminishing returns; the highest engineering leverage comes from streaming overlap (H3a: 1.62×) and caching preprocessing structures (H6.1: 1.62×).

Detailed reports:
- [CLERC200 Full Evaluation Report](./legal-research/CLERC200_LEGAL_EVAL.md)
- [Hypotheses H1–H6 Detailed Findings](./legal-research/HYPOTHESES_H1_H6_RESULTS.md)
- [Negative Results Post-Mortem Catalog](./legal-research/DISCARDED_CATALOG.md)

---

## 4. Interactive Demo & CPU Replay (0 Compute Units)

To make every benchmark instantly verifiable without requiring an expensive GPU instance, we provide a self-contained local replay harness:

### 1. Run the Python Replay Tool
```bash
python3 portfolio/demo/replay_demo.py --all
```
This loads the sanitized JSON receipts, verifies data integrity, and calculates all speedups, latencies, and bootstrap confidence intervals.

Run the test suite:
```bash
pytest portfolio/demo/test_replay_demo.py -v
```

### 2. View the Interactive Visual Dashboard
```bash
python3 -m http.server 8000 --directory portfolio/demo
# Open http://localhost:8000 in your browser
```
Features:
- **Executive Scorecard**: Key speedup metrics and statistical confidence intervals.
- **Interactive Charts**: Throughput and latency comparisons across batch configurations.
- **The Pooling Trap Visualizer**: Direct demonstration of CLS vs Mean pooling degradation.
- **Hypotheses Waterfall**: Pass/Kill breakdown and pipeline timing waterfalls.

---

## Engineering Standards

- **Rigorous Clean-Code Compliance (`ub-mode`)**:
  - Cyclomatic complexity strictly bounded ($CC \le 10$).
  - Structural duplicate code eliminated ($Jaccard < 0.82$ checked by `dryer`).
  - Strict Test-Driven Development (TDD) with high unit test coverage.
- **Sanitization & Security**:
  - Zero internal IPs, hostnames, private keys, or proprietary dataset vectors.
  - All benchmarks execute on publicly available models (`bge-m3`, `multilingual-e5-small`) and public research datasets (`jhu-clsp/CLERC`).
- **Publication Plan**:
  - Detailed publication plan and recommended GitHub repository splits are documented in [GH_REPOS_PROPOSAL.md](./GH_REPOS_PROPOSAL.md).
