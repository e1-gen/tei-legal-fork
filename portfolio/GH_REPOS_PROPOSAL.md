# Proposed GitHub Repositories for Public Portfolio Showcase

> [!IMPORTANT]
> **Strict Publication Guardrail**: As per project rules, NO public repositories have been created, and NO upstream pull requests have been submitted.
> The commands and directory layouts below are prepared in advance so the repository owner can create empty GitHub repositories, review the contents, and publish with a single command sequence when approved.

---

## 1. Recommended Repository Structure

We recommend separating the portfolio into two focused, high-impact public repositories rather than publishing the full monolithic internal development fork:

```
┌─────────────────────────────────────────────────────────────┐
│                      Portfolio Repos                        │
├──────────────────────────────┬──────────────────────────────┤
│ Repository A:                │ Repository B:                │
│ tei-segmented-mean-pooling   │ legal-embedding-acceleration │
│                              │                              │
│ • Focus: Upstream PR & C++ / │ • Focus: ML Systems Research │
│   CUDA Kernel Engineering    │   & Legal Retrieval Pipeline │
│ • Target: Hugging Face TEI / │ • Target: AI Search, RAG &   │
│   Candle Open Source         │   Vector DB Engineers        │
└──────────────────────────────┴──────────────────────────────┘
```

---

## Repository A: `tei-segmented-mean-pooling`
**Upstream Hugging Face TEI Pull Request Showcase & Fused CUDA Kernel**

### Purpose
Showcase low-level systems engineering: a fused CUDA kernel for variable-length packed FlashBert mean pooling in Hugging Face Text Embeddings Inference (TEI). Demonstrates clean PR preparation, bit-exact verification, and matched A100 HTTP benchmarking (+13.0% speedup).

### Target Upstream
- Base repository: `huggingface/text-embeddings-inference`
- Branch: `feat/candle-segmented-mean-pooling`

### Recommended Repository Files
```
tei-segmented-mean-pooling/
├── README.md                          # Public presentation with architecture & benchmark tables
├── PR_DRAFT.md                        # Prepared upstream pull request description
├── patches/
│   └── 0001-perf-candle-fuse-fp16-mean-pooling.patch
├── backends/candle/
│   ├── kernels/segmented_mean.cu      # Fused CUDA kernel implementation
│   ├── src/layers/segmented_mean.rs   # Candle Rust layer wrapper with fallback
│   ├── src/models/flash_bert.rs       # Integrated FlashBert forward pass
│   ├── Cargo.toml
│   └── build.rs
├── benchmarks/
│   ├── analyze_results.py             # Matched benchmark analysis script
│   ├── receipts/
│   │   ├── build_receipt.json         # Toolchain & binary hashes
│   │   ├── correctness.json           # Cosine parity matrix
│   │   ├── env.json                   # GPU & model revision
│   │   └── summary.json               # Full 4-round matched dataset with 95% CIs
│   └── docs/
│       └── TEI3_A100_HTTP_PERF.md     # Detailed performance report
└── tests/
    └── test_segmented_mean.rs         # Bit-exact parity unit tests
```

### Publication Commands (Run after owner creates empty repo `e1-gen/tei-segmented-mean-pooling`)
```bash
# 1. Clone a fresh upstream fork
git clone https://github.com/huggingface/text-embeddings-inference.git tei-upstream
cd tei-upstream
git checkout -b feat/candle-segmented-mean-pooling

# 2. Apply the verified patch
git apply /path/to/portfolio/tei4-upstream-pr/upstream_segmented_mean.patch
git commit -sm "perf(candle): fuse FP16 mean pooling for packed FlashBert batches"

# 3. Add benchmark docs and PR description
mkdir -p docs/benchmarks
cp /path/to/portfolio/tei4-upstream-pr/PR_DRAFT.md ./
cp /path/to/portfolio/tei4-upstream-pr/docs/TEI3_A100_HTTP_PERF.md docs/benchmarks/
cp -r /path/to/portfolio/tei4-upstream-pr/receipts docs/benchmarks/

# 4. Push to owner's public fork
git remote add fork https://github.com/e1-gen/tei-segmented-mean-pooling.git
git push -u fork feat/candle-segmented-mean-pooling
```

---

## Repository B: `legal-embedding-acceleration-research`
**Applied AI Systems Research: Legal Information Retrieval, Model Optimization & Pipeline Acceleration**

### Purpose
Showcase scientific methodology in applied ML: evaluating E5-small vs BGE-M3 on US case law (CLERC200), discovering "The Pooling Trap", systematically evaluating hypotheses H1–H6, cataloging honest negative results, and building a 0 CU interactive evaluation dashboard.

### Recommended Repository Files
```
legal-embedding-acceleration-research/
├── README.md                          # Main visual showcase (problem, methodology, findings)
├── docs/
│   ├── CLERC200_LEGAL_EVAL.md         # Adapted CLERC200 evaluation report with 95% CIs
│   ├── HYPOTHESES_H1_H6_RESULTS.md    # Acceleration hypotheses H1-H6 findings
│   └── DISCARDED_CATALOG.md           # Engineering post-mortem of negative results
├── demo/
│   ├── index.html                     # Self-contained interactive dashboard
│   ├── replay_demo.py                 # Reproducible CPU Python replay script (0 CU)
│   └── test_replay_demo.py            # Pytest test suite
├── harness/
│   ├── legal_gate.py                  # Evaluation script with 10k paired bootstrap CI
│   ├── build_chunk_map.py             # Precomputed boundary chunk-map builder (H6.1)
│   └── gate_h6_1.py                   # Chunk-map pipeline validator
└── receipts/
    ├── clerc200_summary.json          # CLERC200 benchmark numbers
    ├── clerc200_runs.json
    ├── h1_distill_results.json        # Distillation results (KILL)
    ├── h3_preencoded_summary.json     # Pre-encoded binary format (KILL)
    ├── h3a_overlap_manifest.json      # Streaming shard overlap (PASS)
    ├── h4d_quality_runs.json          # Fused GeGLU kernel quality (PASS)
    ├── h5_padding_census.json         # Padding waste analysis (KILL)
    └── h6_1_chunkmap_summary.json     # Chunk-map caching (PASS)
```

### Publication Commands (Run after owner creates empty repo `e1-gen/legal-embedding-acceleration-research`)
```bash
# 1. Create directory and copy portfolio assets
mkdir -p /tmp/legal-research-pub && cd /tmp/legal-research-pub
git init
git branch -M main

# 2. Populate structure from portfolio/
cp /path/to/portfolio/README.md ./
cp -r /path/to/portfolio/legal-research/* ./
cp -r /path/to/portfolio/demo ./

# 3. Commit and push to owner's empty repo
git add .
git commit -m "feat: initial release of legal embedding acceleration research & interactive demo"
git remote add origin https://github.com/e1-gen/legal-embedding-acceleration-research.git
git push -u origin main
```
