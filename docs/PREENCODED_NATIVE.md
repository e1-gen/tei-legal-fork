# Experimental exact preencoded native input

Set `TEI_NATIVE_INPUT_FORMAT=preencoded-v1` with the existing native writer input
and output environment variables. The default remains text. This mode is internal
to the offline writer; public HTTP/gRPC input types keep their existing behavior.

Each JSONL row contains:

```json
{"schema":"tei-preencoded-v1","tokenizer_sha256":"<SHA256 of active tokenizer.json>","chunk_id":"case:fragment","input_ids":[0,123,2],"token_type_ids":[0,0,0]}
```

The producer must encode the **complete final fragment** with its intended prefix
and special tokens using the frozen tokenizer artifact. The writer compares each
row's tokenizer SHA against the actual model directory's tokenizer file. It does
not decode, add prompts, retokenize, pool tokens, prune layers or change weights.

The native input becomes `EncodingInput::Preencoded`; `Tokenization::encode`
validates it directly without sending work to the tokenizer workers. Validation
requires nonempty in-vocabulary IDs, length within the configured model limit,
matching zero-valued type IDs, and no truncation/default/named prompt. Positions
are generated using the same runtime offset as ordinary input (BERT: zero;
RoBERTa: configured pad ID plus one). Attention uses the existing packed sequence
length. Caller-supplied masks/positions and mixed text fields are rejected.

Current scope is single-sequence BERT/XLM-RoBERTa encoders; GPU validation in this
research is E5-small/BERT. A row hash confirms the tokenizer artifact, not semantic
correctness of arbitrary IDs: the producer still owns prefix/fragment fidelity.
The GPU gate compares all output rows with the unchanged text-input binary.

Experimental mode requires fresh output files and explicitly rejects resume.
Ordinary text-mode checkpoint/resume behavior remains intact. Model weights and
production indexes are unchanged. Keep the original binary for matched controls.

Reproducible finite H100 build: `scripts/build_preencoded_gate.sh`, under a
supervisor timeout. It reuses `/workspace/tei-build-target`, uses Rust 1.92.0,
CUDA capability 90 and x86-64-v3 host code, and installs a separate experimental
binary. The build uses offline cached production dependencies; filtered tests may
fetch missing locked development dependencies directly on the worker.

The paired experiment lives in Frankenstein:
`tools/tei_preparation/preencoded_gate.py`. It measures old text, new text and new
preencoded JSON/binary input in three rotated-order repetitions, including encoding/validation
and representation serialization. Source fragments are fixed; common full-case
chunking, indexing, corpus transfer and build amortization are outside this gate.
Do not treat native-only improvements as total ingestion improvements.

## Compact binary prototype and current checkpoint

`TEI_NATIVE_INPUT_FORMAT=preencoded-binary-v1` selects a single-file binary input.
The first 72 bytes are the 8-byte magic `TEIIDV1\n` followed by 64 ASCII hexadecimal
characters containing the SHA256 of the active `tokenizer.json`. Each row is:

1. Little-endian u32 UTF-8 identifier byte count, then u32 token count.
2. The identifier bytes (1–65536 bytes).
3. That many little-endian u32 token IDs (1–8192 before model-specific validation).

Token type IDs are implicitly zero. Model-specific maximum length, vocabulary and
prompt checks are unchanged. The entire byte stream contributes to the input SHA.
Truncated headers/rows, mismatched tokenizer hashes and invalid lengths fail closed.
Directory input and resume are unsupported for this experimental format.

As of the owner-reported GPU disconnection on 2026-09-05, the JSON mode has passed
five Rust tests and a three-arm GPU gate with all nine vector files byte-identical
on 7554 rows. JSON IDs were slower including preparation: 2.878436s versus old-text
2.681376s. They are not accepted as a performance improvement.

The compact binary implementation and sixth parser test are **not yet validated**:
build-v3 was running when SSH became unavailable; the binary GPU gate never ran.
Continue from Frankenstein's `research_memory/tei/PREENCODED_HANDOFF_20260905.md`
after the owner restores access. Check build status before rerunning the versioned
build script, which refuses to overwrite its experimental binary.

## Completed follow-up — 2026-09-05

Owner restored the same worker. Build-v3 succeeded and all six filtered Rust tests
passed. Small four-arm gate: 12 byte-identical output files on 7554 rows. Scale:
8 identical files on 86359 rows, binary 1.03405x native, 1.01713x prep+native,
1.01641x prep+process. Keep experimental: this marginal gain does not justify
production promotion. Directory/resume remain unsupported. Canonical measured
report is private Frankenstein research_memory/tei/BINARY_GATE_20260905.md.
Earlier disconnection checkpoint above is preserved history, now superseded.

## Planned shard recovery — 2026-09-05

The new opt-in planned-shard path and required companion runner support verified
recovery at completed shard boundaries. See [DURABLE_NATIVE.md](DURABLE_NATIVE.md).
Direct single-file preencoded resume remains unsupported. Full local raw-case to
isolated HNSW benchmark: 1.2213x, with process-crash recovery and corruption rejection;
this supersedes the earlier FIFO-only prototype as the next engineering path.
