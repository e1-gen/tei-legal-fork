# TEI-3: matched A100 HTTP benchmark — upstream `5696458` vs segmented FP16 mean pooling

Status: completed 2026-10-23. One Colab A100 session, honest stock-vs-patch binaries.
No PR was opened, no private corpus or vectors were published.

## Verdict

The segmented-mean patch is a **workload-dependent speedup**, not a universal one:

- **Short inputs, high concurrency: clear speedup.** 32 concurrent clients × 32 short inputs
  (8–24 words): **+13.0% throughput** (median of 4 matched pairs; 95% CI **+10.4% … +14.7%**),
  p50 latency **−11.5%** (CI −12.9% … −10.1%). Same-binary flag-off control (`patch0`) is
  neutral (0.994×), so the effect is attributable to the kernel.
- **Passage-length inputs, same concurrency:** **+2.2% throughput** (CI +1.8% … +2.6%),
  p50 latency −2.3%. Small but consistent.
- **Sequential / large batches: neutral within noise.** Single short and single ~256-token
  requests are unchanged; batch-8 is ~1.4% lower inference time (CI −2.5% … −0.2%);
  batch-256 inference time is inconclusive (CI −7.3% … +5.0%) while its end-to-end p50
  latency is ~3% lower (CI −4.3% … −0.9%).
- **Aggregate GPU inference time per input over the whole mixed arm: neutral**
  (median 0.992×, CI 0.920 … 1.044).

The gain is largest exactly where pooling is a large share of the work: many short
segments packed into one batch. It is far from the isolated pooling microbenchmark number
and must not be quoted as a whole-model multiple.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB, driver 580.82.07, 40960 MiB, max SM clock 1410 MHz |
| Session | Colab `tei3a100-10230000`, standard A100, created/stopped 2026-10-23 00:00/00:10 UTC |
| Model | `BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181`, FP16 |
| Backend | Candle CUDA, FlashBert, flash attention (`USE_FLASH_ATTENTION=True`), `--pooling mean` |
| Router args | `--max-batch-tokens 98304 --max-client-batch-size 256 --max-concurrent-requests 4096 --json-output --prometheus-port 9190` |
| Inputs | Seeded synthetic English-like texts; short 8–24 words, mixed 8–250 words (≤512 bge-m3 tokens) |

`--pooling mean` is forced on every arm because the segmented kernel only replaces the mean
path. Production bge-m3 uses CLS pooling, so these vectors are not production bge-m3
embeddings; the comparison is about the mean-pooling implementation, not model quality.

## Builds

Both routers were built from the same tree and toolchain on one CPU Colab VM
(`tei3build-10222311`, CUDA 12.8, `CUDA_COMPUTE_CAP=80`, features
`http,candle-cuda,dynamic-linking`, upstream release profile unchanged):

| Arm | Source | SHA-256 | Bytes | Build |
|---|---|---|---:|---:|
| `tei-stock` | upstream main `56964585069318d01ddeeec9454a952a66f1d3a2` | `80121eb87a21eac0e90c4ac90f169cb937ef3ae98c1ab60cbf73347d164099a6` | 278,779,784 | 2551 s |
| `tei-patch` | stock + `patches/upstream_segmented_mean_20261010.patch` (`b028316`) | `40cf113d6324653f72ae674852d6a135819fa4c33c5933eb48d26b9f7c31f6f2` | 278,790,856 | 225 s |

The patch touches 7 files (+324/−1): the CUDA kernel, Candle op, FlashBert call site and
build integration. Full receipt, including the patch stat and `ldd`, is in
`benchmarks/tei3-a100-http/build_receipt.json`.

Build note: the repository's `.cargo/config.toml` sets `target-cpu=native`. The first build
therefore produced a binary that was killed by **SIGILL** on the A100 host, whose CPU does
not support every instruction of the build host. The definitive build uses
`RUSTFLAGS="-C target-cpu=x86-64-v3"`, which overrides the config; this is recorded in the
receipt. The same SIGILL-independent failure mode is why two early A100 attempts produced no
measurements (the other was TEI's default Prometheus port 9000, already held by Colab);
both sessions were stopped.

## Method

Three arms, all with identical model directory, router flags, warmup and inputs:

| Arm | Binary | `TEI_CANDLE_SEGMENTED_MEAN` |
|---|---|---|
| `stock` | `tei-stock` | unset |
| `patch1` | `tei-patch` | `1` |
| `patch0` | `tei-patch` | unset — same-binary control, isolates the flag from the rebuild |

Four rounds; arm order rotates (`stock,patch1,patch0` → `patch1,patch0,stock` →
`patch0,stock,patch1` → `stock,patch1,patch0`). Each arm is a fresh router process, one
identical warmup pass, then six workloads:

| Workload | Shape |
|---|---|
| `seq_single_short` | 200 sequential requests, 1 short input (8–24 words) |
| `seq_single_256tok` | 200 sequential requests, 1 input of 135–155 words |
| `seq_batch8_mixed` | 150 sequential requests, 8 mixed inputs (8–250 words) |
| `seq_batch256_mixed` | 24 sequential requests, 256 mixed inputs |
| `conc32_batch32_mixed` | 32 clients × 32 inputs/request, 512 requests, mixed lengths |
| `conc32_batch32_short` | 32 clients × 32 inputs/request, 512 requests, short inputs |

Reported metrics are the server-side `x-inference-time` header and end-to-end request
latency; throughput uses the `x-compute-tokens` total. TEI Prometheus counters are captured
before/after each arm for an aggregate check. Matched pairs are patch/stock within the same
round; intervals are two-sided 95% t-intervals over four paired ratios (df = 3).

Correctness uses a separate fixed set of 512 mixed inputs: 16 sequential batches of 32 plus
32 single-input requests. Response bodies are hashed, vectors are compared for cosine and
max-abs against the same round's stock. Because the stock binary itself is not bit-reproducible
under dynamic batching, `stock` round 2–4 vs `stock` round 1 is the noise floor.

## Results

Server-side inference time per request (sequential) or token throughput (concurrent),
median of four rounds. Ratios are patch/stock per matched round.

| Workload | stock median | patch1 median | patch0 median | patch1/stock per round | median [min … max] | 95% CI |
|---|---:|---:|---:|---|---|---|
| `seq_single_short` (ms) | 2.007 | 2.000 | 2.000 | 0.9926, 0.9950, 0.9975, 1.0000 | 0.9963 [0.9926 … 1.0000] | 0.992 … 1.001 |
| `seq_single_256tok` (ms) | 3.000 | 3.000 | 3.000 | 1.0000, 1.0000, 1.0000, 1.0033 | 1.0000 [1.0000 … 1.0033] | 0.999 … 1.003 |
| `seq_batch8_mixed` (ms) | 5.230 | 5.130 | 5.217 | 0.9796, 0.9796, 0.9923, 0.9949 | 0.9860 [0.9796 … 0.9949] | 0.975 … 0.998 |
| `seq_batch256_mixed` (ms) | 112.375 | 111.292 | 112.438 | 0.9506, 0.9530, 1.0080, 1.0413 | 0.9805 [0.9506 … 1.0413] | 0.927 … 1.050 |
| `conc32_batch32_mixed` (tok/s) | 267,001 | 273,338 | 266,873 | 1.0186, 1.0203, 1.0240, 1.0254 | 1.0222 [1.0186 … 1.0254] | 1.018 … 1.027 |
| `conc32_batch32_short` (tok/s) | 222,465 | 251,310 | 221,120 | 1.1029, 1.1270, 1.1333, 1.1374 | 1.1302 [1.1029 … 1.1374] | 1.104 … 1.147 |

Same-binary control `patch0/stock` medians: 0.996, 1.000, 0.998, 1.000, 0.9995, 0.994 —
i.e. the rebuilt binary without the flag is neutral on every workload. The flag-only effect
(`patch1/patch0`) is 1.137× on short concurrency, 1.023× on mixed concurrency and ~0.98–1.00
elsewhere.

End-to-end p50 latency tells the same story: `conc32_batch32_short` 0.885×
(CI 0.871 … 0.899), `conc32_batch32_mixed` 0.977× (CI 0.971 … 0.985), `seq_batch256_mixed`
0.969× (CI 0.957 … 0.991), `seq_batch8_mixed` 0.987× (CI 0.974 … 0.998); single-request
workloads are within ±1–3%. Aggregate Prometheus `te_embed_inference_duration_sum /
te_embed_count` over the full mixed arm: patch1/stock median 0.992× (CI 0.920 … 1.044) —
neutral, because most of the arm's tokens are in long batches.

## Correctness

- Single-input responses are **byte-identical across every arm and round**
  (SHA-256 `87057dd04ee77ef3317d4274d513839cd55cede0a12c37ef92c3af096e3585b3`).
- Batched responses are not byte-identical even between stock runs. Matched comparison
  against the same round's stock: min cosine **0.999907–0.999990**, max abs difference
  **0.000554–0.001442**, mean abs ~2×10⁻⁵.
- The stock noise floor (round 2–4 vs round 1) is min cosine **0.999954**, max abs
  **0.001062**, so the patch's deviation is at the same order as run-to-run FP16/batching
  nondeterminism and is not distinguishable from it. In round 1 the flag-off `patch0`
  binary has exactly the same deviation from stock as `patch1`, confirming the difference
  is not caused by the kernel.
- No NaN/Inf or shape changes were observed (512 rows × 1024 features in every check).

## Limitations

- One A100-SXM4-40GB, one Colab host, four rounds; the confidence intervals are t-intervals
  over four paired ratios, not a large-sample estimate. Treat the short-concurrency result
  as robust (+10% or better) and the batch-256 inference-time result as inconclusive.
- Inputs are seeded synthetic texts, not the private corpus. Absolute tok/s numbers are
  specific to bge-m3 FP16 + flash attention + these lengths.
- `--pooling mean` is not bge-m3's production pooling mode; the benchmark exercises the
  mean path deliberately.
- The segmented path has no log line of its own, so activation is demonstrated by the
  `patch1` vs `patch0` A/B and by the flags, not by a per-request counter. All benchmark
  inputs are within the patch's documented 1–512-token limit.
- The binary was built with `target-cpu=x86-64-v3`; a `native` build is not portable to the
  A100 host (SIGILL). Absolute latency includes that compiler baseline.
- No CPU, BF16, non-BERT or longer-than-512 path was measured. No production promotion is
  implied.

## Cost and lifecycle

The successful measurement session ran 10 minutes. Including the two failed attempts and a
short debug session, total A100 time used for TEI-3 is about 20 minutes (budget ≤1.5 h).
Every TEI-3 session was stopped (`colab stop`); no TEI-3 Colab session remained active at
the end. The build ran on a cheap CPU high-RAM session, not on remote object storage.

## Reproduce

```bash
cd benchmarks/tei3-a100-http
./run_build_on_colab.sh          # CPU session; uploads binaries+receipt to remote-storage:bin/tei3-20261023-v3
./run_bench_on_colab.sh          # one A100 session, 85-min hard wall, results in results-a100/
python3 analyze_results.py results-a100/out
```

`bench_a100.py` downloads the binaries and bge-m3 from `user@remote-storage`
(read-only storage), records binary hashes and GPU identity in `env.json`, rotates arm
order, and writes one JSON per arm/round plus `correctness.json` and `summary.json`.

## Artifacts

- `benchmarks/tei3-a100-http/build_receipt.json` — source hashes, flags, compiler, binary SHA-256.
- `benchmarks/tei3-a100-http/results-a100/bench.log` — console log of the successful run.
- `benchmarks/tei3-a100-http/results-a100/out/r{1..4}-{stock,patch0,patch1}.json` — raw arm results.
- `benchmarks/tei3-a100-http/results-a100/out/env.json` — GPU, model revision, router args.
- `benchmarks/tei3-a100-http/results-a100/out/correctness.json` — hash/cosine summary.
- `benchmarks/tei3-a100-http/results-a100/out/summary.json` — all matched pairs and intervals.

Vector `.npy` files and per-arm router logs are excluded (size); they remain in the
transient run directory.
