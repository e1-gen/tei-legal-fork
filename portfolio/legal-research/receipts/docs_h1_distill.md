# TEI-16: 12-layer BGE-M3 student pilot — KILL (2026-10-25)

Task: TEI-16. Executor: opencode (Muse Spark 1.3). Time: Europe/Amsterdam.
Status: pilot complete, verdict KILL (recall loss 6.4pp > 2pp kill line).
No production change, no PR, H100 unused, 0 paid APIs, all Colab sessions
stopped, total spend ~1.31 CU (probe target 1.5, H1 limit 2).

## What was done

Circle-2 H1 pilot exactly per task: distill a 12-layer student from BGE-M3 on
20k legal chunks (500 optimizer steps), eval same-doc recall@10 on 2k queries
(disjoint document_ids, self-match excluded), encoder throughput forecast.

- Corpus: deterministic rebuild of `teacher.jsonl` with TEI-15's
  `reconstruct_candidate.py` (first 10k CAP docs, pinned rev `3c2cb508...`,
  480-token BGE chunking). Byte-identity gate PASSED: `631f1fc9...` +
  `fc73af8b...`, 86,345 rows — same bytes as 2026-09-04.
- Tokenizer erratum: TEI-15's doc records BGE tokenizer SHA `...eda54`, but
  the pinned rev `5617a9f...` serves `...db75c` (verified directly on
  2026-10-25, same bytes Colab fetched). Chunking is unaffected — the
  byte-identical rebuild proves functional equivalence for this corpus.
  H1 receipts pin the live value (`manifest.json`).
- Student: uniform-lower 24→12 map `[0,2,...,22]`, embeddings frozen,
  loss `(1−cos) + 0.25·relational-gram`, AdamW 2e-5, cosine warmup 8%,
  batch 16, 500 steps (8000 examples, 3.6M tokens, 49 s train).
- Eval: 5k held-out corpus, 2k queries from multi-chunk docs.
- Speed: median PyTorch encode on the 5k corpus, 3 interleaved repeats —
  an encoder forecast, NOT a TEI writer run.

## Numbers (receipts: `benchmarks/distill-h1-20261025/results-a100/`)

| | teacher (24L) | student (12L) | delta |
|---|---|---|---|
| recall@10 | 0.8175 | 0.7535 | **−6.40pp → KILL** |
| MRR | 0.7347 | 0.6479 | −8.69pp |
| encode 5k, median of 3 | 15.5 s | 9.8 s | forecast **1.584×** (passes speed) |

Training curve (point loss): 0.608 → 0.302 (50) → 0.220 (100) → 0.207 (200)
→ 0.198 (500). Relational: 0.201 → 0.028. Plateau from ~step 200: 300 more
steps buy 0.009. Total wall 255 s.

## Conclusions

1. **KILL per the task rule** (loss 6.4pp > 2pp). Speed passes (1.58×) but
   quality misses by an order of magnitude (target ≤0.5pp).
2. **Depth distillation on BGE-M3 keeps failing the same way.** Prior:
   8-layer loss 4.76pp, 10-layer loss 2.40pp after 2160 steps with plateau
   (+0.35pp per 720 steps). Now 12-layer loss 6.40pp after 500 steps with
   plateau from step 200. Pure embedding-matching (point + Gram) converges to
   a 2–6pp gap that more steps of the same mechanism do not close.
3. **The speed prize is marginal anyway.** 1.58× encoder forecast barely
   clears 1.5×, and TEI writer overhead (scheduler, padding, tokenization —
   prep was ~48% of prep+native in H3) would eat the margin end-to-end, while
   migration costs a full corpus re-embed + index rebuild + cutover. Even a
   quality-passing 12-layer student would be a weak trade.
4. Proxy honesty: chunk→same-doc retrieval (teacher 0.8175) is harder and
   noisier than the old title→doc proxy (teacher 0.9957); absolute losses are
   not comparable across proxies, but the in-pilot teacher−student delta is.

## New hypotheses (queue, not commitments)

- H1a (the documented "later" mechanism): last-layer attention/value-relation
  transfer à la MiniLM on a short stratified subset — the one KD ingredient
  never tried on BGE-M3 (deferred in 2026-09-04 because teacher attention
  needs fresh forwards). Falsifier: 200-step probe, kill if loss stays >2pp.
- H1b (contrastive, not matching): task-specific query–doc contrastive
  fine-tune of the 12-layer init instead of pure embedding matching
  (EmbedDistill's asymmetric result suggests matching alone is weak).
- H1c (stop the family): if H1a/H1b probes fail, close depth-distillation for
  BGE-M3 entirely — three depths (8/10/12) × same plateau is enough evidence.
- Not hypotheses: more steps of the same loss (plateau measured twice),
  silent truncation, JSON-style shortcuts — already rejected.

## Budget and sessions

- 4 A100 sessions, all stopped via trap (`colab stop` on every exit path):
  2 setup bugs (0 CU: bad tokenizer pre-assert, missing E5 dir / EXPECT typo),
  1 polling connection loss mid-run (0.64 CU), 1 full gate (0.60 CU).
- Balance 87.65 → 86.34 = **~1.31 CU** (probe ≤1.5, H1 ≤2). H100 untouched.
- Receipts also pushed to remote object storage
  `remote-storage/jobs/tei16-distill-h1-20261025/receipts.tgz`.
- Student checkpoint stays on the ephemeral worker (pilot-only, not a release);
  all training/eval evidence is in `results.json` + `train.jsonl` + logs.

## Artifacts

- Pilot scripts: `benchmarks/distill-h1-20261025/` (`distill_h1.py`,
  `a100_distill.sh`, `run_distill_on_colab.sh`, fixed
  `reconstruct_candidate.py`, `sources.json`, `README.md`).
- Receipts (in git): `benchmarks/distill-h1-20261025/results-a100/`
  (`manifest.json`, `results.json`, `selection.json`, `train.jsonl`,
  `distill.log`, `reconstruct.log`, `reconstruct.json`).
