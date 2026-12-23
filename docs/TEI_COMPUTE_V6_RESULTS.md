# TEI compute v6: Hopper attention integration

Date: 2026-08-26 UTC

## Fixed references

- TEI upstream: `06670157fb6c1523482219bdb2d1660277d38088`
- FlashAttention upstream: `0251105a2fb19d2957484b7f023cd8c115286ced`
- Model: BGE-M3, FP16, 1024 dimensions
- Corpus: the fixed real 100,000-row semantic-chunk snapshot (18,179,728 useful tokens)
- Accepted native-writer control after the TensorRT experiment: 32.191442 s cold wall / 27.900590 s writer

## Attention evidence

The official FlashAttention-3 Hopper implementation was built only for inference,
SM90, FP16/BF16 varlen and head dimension 64. Against PyTorch SDPA it produced:

- finite output;
- max absolute error `0.00048828125`;
- mean absolute error `7.77e-06`;
- mean cosine `0.99999994`;
- minimum cosine `0.99999976`.

An attention-only pass over all real 100k sequence lengths took a median
`2.926522 s` for 24 layers (186 batches at a 98,304-token budget). This is an
upper-bound measurement of the attention portion, not an end-to-end speed claim.
It proves attention alone cannot explain the remaining ~28 s writer critical
path, so GEMM/fused activation and LayerNorm remain the larger targets.

The direct Candle FA2 control and official FA3 microbench show a distribution
dependent result:

| profile | FA2 ms/layer | FA3 ms/layer | verdict |
|---|---:|---:|---|
| short | 0.409421 | 0.578250 | FA2 faster |
| medium | 0.502351 | 0.317751 | FA3 faster |
| long | 0.557033 | 0.479264 | FA3 faster |
| very long | 0.861873 | 0.645020 | FA3 faster |

The production decision therefore requires the TEI-integrated 100k test; a
microbenchmark is insufficient.

## Implementation

The TEI fork now contains a narrow `candle-flash-attn3` Rust/CUDA backend:

- raw Candle CUDA storage pointers, no Python or libtorch in the runtime;
- official Hopper scheduler and head-dim-64 FP16 instantiation;
- variable-length cumulative sequence arrays;
- a dedicated `candle-cuda-hopper` feature;
- existing FA2 kept as a separate control binary rather than compiled into the
  H100-only candidate;
- automatic selection only for SM90, non-causal, no-window, no-ALiBi,
  head-dim-64 requests.

Acceptance remains pending until the binary build, three 100k cold repeats and
the complete writer quality gate finish. A negative result will be retained and
the optimization rejected rather than hidden.

## Final backend and scheduler results

The earlier FA3 integration was not a valid production candidate: its build
script omitted the `candle-cuda-hopper-fa3` feature, its wrapper allocated LSE
and scheduler scratch on every encoder layer, and it rejected BGE-M3's packed
strided QKV views. After fixing all three issues, five interleaved 10k runs
measured a 2.972636 s FA3 median versus 2.594927 s for FA2, a 12.71% regression.
FA2 therefore remains the accepted attention backend.

Selective CUTLASS FP8 FFN passed numerical/retrieval checks but did not produce
a material full-corpus speedup: three interleaved 100k runs measured 28.105941 s
versus 28.163477 s for FA2, only +0.205%. All-FP8 is rejected due to both a
runtime regression and a statistically significant MRR loss.

A bulk-only 25 microsecond queue coalescing delay was the only new production
gain that survived full scale. Three interleaved 100k passes measured a
27.946920 s median versus 28.329079 s at zero delay (+1.367%). Interactive HTTP
retains zero delay by default. The fair steady-state comparison remains against
the 30.38–31.56 s warm upstream range; the 53 s cold reference must not be used
as the sole denominator for a steady-state speed claim.

## Receipts

- `benchmarks/tei-compute-v6/fa2-microbench.json`
- `benchmarks/tei-compute-v6/fa3-microbench.json`
- `benchmarks/tei-compute-v6/fa3-quality.json`
- `benchmarks/tei-compute-v6/fa3-full-corpus.json`
