# Experimental durable shard plan

**Latest combined result and artifact backup:** [E5_RELEASE_HANDOFF.md](E5_RELEASE_HANDOFF.md).
The 1.2213× number below is a historical isolated pipeline comparison, not the
latest cumulative BGE→E5 result. The selected final run now has verified remote
backup; that does not imply every earlier experimental artifact was archived.

The validated worker pipeline loads E5 once and overlaps raw-case preparation with
native embedding. Its local 10,000-case / 86,361-fragment gate measured 1.2213x
through raw JSONL, validation and persisted F32 HNSW+SQLite. This is a separate
research index, not a production Turbo4/Qdrant migration or a network benchmark.

Use the accompanying Frankenstein `tools/tei_preparation/durable_pipeline.py`
runner. It is required to check actual source, model weights/config/tokenizers,
executable, runner and preparation parameter hashes. Calling the internal native
plan interface directly does not replace these model/source checks.

Example on the authorized H100, under the finite Supervisor wrapper:

```bash
/venv/main/bin/python /workspace/astra-narrow-tools/durable_pipeline_20260905_v1.py \
  --root /workspace/my-durable-e5-run \
  --source /workspace/astra-us10k-20260904/cases.jsonl \
  --limit 10000 --shard-docs 1000 --mode overlap
```

Resume with the identical command and the same frozen runner/binary. A changed
contract is rejected. Keep the previous versioned executable and all attempt
files. Completed input shards, output commits and index commits are verified;
unfinished output/index attempts are preserved and recomputed in a new directory.
Do not point this research runner at a production index or alias.

## Internal protocol

- `TEI_NATIVE_PLAN`: immutable JSON plan, schema `tei-native-shard-plan-v1`,
  `contract_sha256`, actual `tokenizer_sha256`, `shards` and `input_dir`.
- `TEI_NATIVE_INPUT_FORMAT=preencoded-binary-v1`; output is selected with
  `TEI_NATIVE_OUTPUT_ROOT`. Normal text/single-file routes retain their behavior.
- Each `shard-NNNNNN.bin` becomes visible to the consumer only after publishing
  `shard-NNNNNN.ready.json` with schema `tei-native-ready-v1`, contract/tokenizer
  hashes, input SHA and expected row count. The runner also verifies metadata SHA.
- The reader waits at most 300 seconds for a ready file. The producer permits at
  most two not-yet-consumed shards ahead, while retaining completed files on disk.
- A fresh native attempt must pass row/overflow/input/output-hash verification
  before `shard-NNNNNN/commit.json` is written. Existing committed outputs are
  checked and skipped. Partially written attempts are never appended or deleted.
- `plan-receipt.json` reports all shards and how many were reused. The runner
  additionally validates every ID/order/norm before building the index.
- Index attempts contain HNSW plus a SQLite stable-ID/document/range catalog;
  `index-commit.json` binds their hashes to the vector stream and run contract.

Direct single-file preencoded resume remains unsupported. This protocol recovers
at completed shard boundaries. Current index assembly holds vectors/metadata in
RAM proportional to corpus size; the measured workload is 10,000 documents.

## Verification

Build recipe: `scripts/build_durable_gate.sh`; Rust 1.92.0, existing offline CUDA
build cache, separate `text-embeddings-router-durable-v1` output. Six prior filtered
Rust tests pass. New protocol paths were exercised by real integration gates:

- Actual SIGKILL of consumer and runner during the second shard, after first commit.
- First commit SHA/mtime unchanged on recovery; partial second attempt retained;
  final vectors byte-identical to clean execution.
- Second resume reuses every shard and the saved index.
- Changed preparation contract, corrupted input SHA and corrupted output SHA are
  rejected without updating index commits; corruption tests use isolated copies.
- Six alternating full runs produce identical vector bytes; each saved/reopened
  HNSW passes exact-neighbor fidelity checks. This is not semantic relevance QC.

Process interruption was tested; machine power loss, disk loss and distributed
writers were not. Code and small receipts are preserved on rag; full worker data
and binaries are not guaranteed to survive instance destruction.

Canonical private receipts/report: Frankenstein
`research_memory/tei/DURABLE_PIPELINE_20260905.md` and `durable_20260905/`.
