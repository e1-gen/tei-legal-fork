use anyhow::{bail, Context, Result};
use futures::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;
use std::time::Instant;
use text_embeddings_core::infer::Infer;
use text_embeddings_core::tokenization::{EncodingInput, PreencodedInput};
use tokenizers::TruncationDirection;

#[derive(Debug, Serialize, Deserialize)]
struct Progress {
    schema: String,
    completed_rows: usize,
    dimension: usize,
    vector_bytes: u64,
}

#[derive(Debug, Serialize)]
struct Receipt {
    schema: &'static str,
    input: String,
    input_sha256: String,
    vectors: String,
    vectors_sha256: String,
    rowmap: String,
    rowmap_sha256: String,
    rows: usize,
    dimension: usize,
    vector_bytes: u64,
    elapsed_seconds: f64,
    resumed_from_rows: usize,
    overflow_rows: usize,
    input_format: &'static str,
    tokenizer_sha256: Option<String>,
}

struct NativeRow {
    row: usize,
    id: String,
    values: Vec<u16>,
}

fn env_path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("{name} is required"))
}

fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn atomic_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let partial = path.with_extension(format!(
        "{}.partial",
        path.extension().and_then(|v| v.to_str()).unwrap_or("json")
    ));
    {
        let mut file = File::create(&partial)?;
        serde_json::to_writer_pretty(&mut file, value)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    fs::rename(partial, path)?;
    if let Some(parent) = path.parent() { File::open(parent)?.sync_all()?; }
    Ok(())
}

fn text_and_id(row: &Value, index: usize) -> Result<(String, String)> {
    let text = ["text", "abstract", "content"]
        .iter()
        .find_map(|key| row.get(*key).and_then(Value::as_str))
        .with_context(|| format!("row {index}: missing text/abstract/content"))?;
    let id = [
        "chunk_id",
        "document_id",
        "paper_id",
        "id",
        "oai_identifier",
    ]
    .iter()
    .find_map(|key| row.get(*key).and_then(Value::as_str))
    .with_context(|| format!("row {index}: missing stable ID"))?;
    Ok((text.to_string(), id.to_string()))
}

fn input_and_id(row: &Value, index: usize, tokenizer_sha256: Option<&str>) -> Result<(EncodingInput, String)> {
    let Some(expected) = tokenizer_sha256 else {
        if row.get("input_ids").is_some() {
            bail!("row {index}: input_ids requires explicit preencoded-v1 mode");
        }
        let (text, id) = text_and_id(row, index)?;
        return Ok((EncodingInput::Single(text), id));
    };
    if row.get("schema").and_then(Value::as_str) != Some("tei-preencoded-v1")
        || row.get("tokenizer_sha256").and_then(Value::as_str) != Some(expected) {
        bail!("row {index}: preencoded schema/tokenizer contract mismatch");
    }
    if ["text", "abstract", "content", "position_ids", "attention_mask"].iter().any(|key| row.get(*key).is_some()) {
        bail!("row {index}: preencoded v1 forbids ambiguous text/positions/masks");
    }
    let id = row.get("chunk_id").and_then(Value::as_str)
        .filter(|id| !id.is_empty()).with_context(|| format!("row {index}: missing chunk_id"))?;
    let array = |name: &str| -> Result<Vec<u32>> {
        row.get(name).and_then(Value::as_array)
            .with_context(|| format!("row {index}: missing {name}"))?
            .iter().map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok())
                .with_context(|| format!("row {index}: invalid u32 in {name}"))).collect()
    };
    Ok((EncodingInput::Preencoded(PreencodedInput {
        input_ids: array("input_ids")?, token_type_ids: array("token_type_ids")?,
    }), id.to_owned()))
}

const BINARY_MAGIC: &[u8; 8] = b"TEIIDV1\n";

fn read_hashed(reader: &mut impl Read, digest: &mut Sha256, bytes: &mut [u8]) -> Result<()> {
    reader.read_exact(bytes).context("truncated preencoded binary input")?;
    digest.update(bytes);
    Ok(())
}

fn binary_header(reader: &mut impl Read, digest: &mut Sha256, expected: &str) -> Result<()> {
    let mut header = [0u8; 72];
    read_hashed(reader, digest, &mut header)?;
    if &header[..8] != BINARY_MAGIC || &header[8..] != expected.as_bytes() {
        bail!("preencoded binary schema/tokenizer contract mismatch");
    }
    Ok(())
}

fn binary_row(reader: &mut impl BufRead, digest: &mut Sha256) -> Result<Option<(EncodingInput, String)>> {
    if reader.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut lengths = [0u8; 8];
    read_hashed(reader, digest, &mut lengths)?;
    let id_len = u32::from_le_bytes(lengths[..4].try_into().unwrap()) as usize;
    let tokens = u32::from_le_bytes(lengths[4..].try_into().unwrap()) as usize;
    if id_len == 0 || id_len > 65536 || tokens == 0 || tokens > 8192 {
        bail!("invalid preencoded binary row lengths");
    }
    let mut id = vec![0u8; id_len];
    read_hashed(reader, digest, &mut id)?;
    let id = String::from_utf8(id).context("preencoded binary ID must be UTF-8")?;
    let mut packed = vec![0u8; tokens * 4];
    read_hashed(reader, digest, &mut packed)?;
    let input_ids = packed.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    Ok(Some((EncodingInput::Preencoded(PreencodedInput {
        input_ids, token_type_ids: vec![0; tokens],
    }), id)))
}

fn existing_ids(path: &Path, limit: Option<usize>) -> Result<(Vec<String>, u64)> {
    if !path.exists() {
        return Ok((vec![], 0));
    }
    let mut reader = BufReader::new(File::open(path)?);
    let mut ids = Vec::new();
    let mut bytes = 0u64;
    let mut line = String::new();
    loop {
        if limit.is_some_and(|value| ids.len() >= value) {
            break;
        }
        line.clear();
        let count = reader.read_line(&mut line)?;
        if count == 0 {
            break;
        }
        let value: Value = serde_json::from_str(line.trim_end())?;
        let id = value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .with_context(|| format!("rowmap line {}: missing id", ids.len()))?;
        ids.push(id);
        bytes += count as u64;
    }
    Ok((ids, bytes))
}

fn reconcile_resume(
    vectors_path: &Path,
    rowmap_path: &Path,
    progress_path: &Path,
    dimension: usize,
) -> Result<Vec<String>> {
    let vectors_bytes = vectors_path.metadata().map(|m| m.len()).unwrap_or(0);
    let rowmap_bytes = rowmap_path.metadata().map(|m| m.len()).unwrap_or(0);
    if vectors_bytes == 0 && rowmap_bytes == 0 {
        return Ok(vec![]);
    }
    let progress: Progress =
        serde_json::from_reader(File::open(progress_path).with_context(|| {
            format!(
                "partial native shard has no authoritative checkpoint {}",
                progress_path.display()
            )
        })?)?;
    if progress.dimension != dimension {
        bail!(
            "checkpoint dimension {} != requested {dimension}",
            progress.dimension
        )
    }
    let committed_bytes = progress.completed_rows as u64 * dimension as u64 * 2;
    if progress.vector_bytes != committed_bytes {
        bail!("checkpoint vector byte count is inconsistent")
    }
    if vectors_bytes < committed_bytes {
        bail!("vectors file is shorter than the committed checkpoint")
    }
    let (ids, committed_rowmap_bytes) = existing_ids(rowmap_path, Some(progress.completed_rows))?;
    if ids.len() != progress.completed_rows {
        bail!("rowmap is shorter than the committed checkpoint")
    }
    if vectors_bytes != committed_bytes {
        OpenOptions::new()
            .write(true)
            .open(vectors_path)?
            .set_len(committed_bytes)?;
        tracing::warn!(
            from_bytes = vectors_bytes,
            to_bytes = committed_bytes,
            "discarded uncommitted vector tail"
        );
    }
    if rowmap_bytes != committed_rowmap_bytes {
        OpenOptions::new()
            .write(true)
            .open(rowmap_path)?
            .set_len(committed_rowmap_bytes)?;
        tracing::warn!(
            from_bytes = rowmap_bytes,
            to_bytes = committed_rowmap_bytes,
            "discarded uncommitted rowmap tail"
        );
    }
    Ok(ids)
}


fn required_sha(value: &Value, key: &str) -> Result<String> {
    let text = value[key].as_str().with_context(|| format!("missing {key}"))?;
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA256 {key}");
    }
    Ok(text.to_owned())
}

fn verify_planned_receipt(receipt: &Value, ready: &Value) -> Result<()> {
    if receipt["rows"] != ready["rows"] || receipt["input_sha256"] != ready["input_sha256"]
        || receipt["overflow_rows"].as_u64() != Some(0)
        || receipt["input_format"].as_str() != Some("preencoded-binary-v1")
        || receipt["tokenizer_sha256"] != ready["tokenizer_sha256"] {
        bail!("planned shard receipt differs from frozen input contract");
    }
    for (path_key, hash_key) in [("vectors", "vectors_sha256"), ("rowmap", "rowmap_sha256")] {
        let path = Path::new(receipt[path_key].as_str().context("receipt path missing")?);
        if sha256(path)? != required_sha(receipt, hash_key)? { bail!("planned output SHA mismatch"); }
    }
    Ok(())
}

async fn run_plan(infer: Infer, concurrency: usize, tokenizer_sha: &str) -> Result<()> {
    let plan_path = env_path("TEI_NATIVE_PLAN")?;
    let plan: Value = serde_json::from_reader(File::open(&plan_path)?)?;
    if plan["schema"].as_str() != Some("tei-native-shard-plan-v1")
        || plan["tokenizer_sha256"].as_str() != Some(tokenizer_sha) {
        bail!("invalid shard plan/tokenizer contract");
    }
    let contract = required_sha(&plan, "contract_sha256")?;
    let count = plan["shards"].as_u64().filter(|n| *n > 0 && *n <= 1000000).context("invalid shard count")?;
    let input_dir = Path::new(plan["input_dir"].as_str().context("missing input_dir")?);
    let output_root = env_path("TEI_NATIVE_OUTPUT_ROOT")?;
    fs::create_dir_all(&output_root)?;
    let mut reused = 0;
    for index in 0..count {
        let name = format!("shard-{index:06}");
        let ready_path = input_dir.join(format!("{name}.ready.json"));
        let started = Instant::now();
        while !ready_path.exists() {
            if started.elapsed().as_secs() >= 300 { bail!("timed out waiting for durable input shard"); }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let ready: Value = serde_json::from_reader(File::open(&ready_path)?)?;
        if ready["schema"].as_str() != Some("tei-native-ready-v1")
            || ready["contract_sha256"].as_str() != Some(&contract)
            || ready["tokenizer_sha256"].as_str() != Some(tokenizer_sha)
            || ready["rows"].as_u64().filter(|n| *n > 0).is_none() {
            bail!("invalid ready shard contract");
        }
        let input = input_dir.join(format!("{name}.bin"));
        if sha256(&input)? != required_sha(&ready, "input_sha256")? { bail!("ready input SHA mismatch"); }
        let shard_root = output_root.join(&name);
        fs::create_dir_all(&shard_root)?;
        let committed = shard_root.join("commit.json");
        if committed.exists() {
            let saved: Value = serde_json::from_reader(File::open(&committed)?)?;
            if saved["contract_sha256"].as_str() != Some(&contract) { bail!("committed model/source contract mismatch"); }
            verify_planned_receipt(&saved["receipt"], &ready)?;
            reused += 1;
            tracing::info!(shard = index, "verified and reused committed shard");
            continue;
        }
        // Interrupted attempts remain immutable evidence; never truncate/reuse them.
        let mut attempt = 0;
        let output = loop {
            let path = shard_root.join(format!("attempt-{attempt:06}"));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => { attempt += 1; }
                Err(e) => return Err(e.into()),
            }
            if attempt > 100000 { bail!("too many interrupted attempts"); }
        };
        run_input(infer.clone(), concurrency, input, output.clone(), None, Some(tokenizer_sha), true).await?;
        let receipt: Value = serde_json::from_reader(File::open(output.join("receipt.json"))?)?;
        verify_planned_receipt(&receipt, &ready)?;
        atomic_json(&committed, &serde_json::json!({"schema":"tei-native-commit-v1",
            "contract_sha256":contract,"shard":index,"receipt":receipt}))?;
        tracing::info!(shard = index, "durable planned shard committed");
    }
    atomic_json(&output_root.join("plan-receipt.json"), &serde_json::json!({
        "schema":"tei-native-plan-receipt-v1", "contract_sha256":contract,
        "shards":count, "reused_shards":reused}))?;
    Ok(())
}

pub async fn run(infer: Infer, max_concurrent_requests: usize, tokenizer_path: &Path) -> Result<()> {
    let binary_input = std::env::var("TEI_NATIVE_INPUT_FORMAT").ok().as_deref() == Some("preencoded-binary-v1");
    let tokenizer_sha256 = match std::env::var("TEI_NATIVE_INPUT_FORMAT").as_deref() {
        Err(_) | Ok("text") => None,
        Ok("preencoded-v1") | Ok("preencoded-binary-v1") => Some(sha256(tokenizer_path)?),
        Ok(value) => bail!("unsupported TEI_NATIVE_INPUT_FORMAT: {value}"),
    };
    if std::env::var_os("TEI_NATIVE_PLAN").is_some() {
        if !binary_input { bail!("durable plan requires preencoded-binary-v1"); }
        return run_plan(infer, max_concurrent_requests, tokenizer_sha256.as_deref().context("missing tokenizer SHA")?).await;
    }
    if let Some(input_dir) = std::env::var_os("TEI_NATIVE_INPUT_DIR") {
        if binary_input { bail!("binary preencoded v1 requires single-file input"); }
        let input_dir = PathBuf::from(input_dir);
        let output_root = env_path("TEI_NATIVE_OUTPUT_ROOT")?;
        let mut inputs = fs::read_dir(&input_dir)
            .with_context(|| format!("read {}", input_dir.display()))?
            .filter_map(|entry| entry.ok().map(|value| value.path()))
            .filter(|path| {
                path.is_file()
                    && path.extension().and_then(|value| value.to_str()) == Some("jsonl")
                    && path
                        .file_name()
                        .and_then(|value| value.to_str())
                        .is_some_and(|name| name.starts_with("shard-"))
            })
            .collect::<Vec<_>>();
        inputs.sort();
        if inputs.is_empty() {
            bail!("no shard-*.jsonl inputs in {}", input_dir.display())
        }
        for input in inputs {
            let shard = input
                .file_stem()
                .and_then(|value| value.to_str())
                .context("input shard has no UTF-8 stem")?;
            let output_dir = output_root.join(shard);
            run_input(
                infer.clone(),
                max_concurrent_requests,
                input,
                output_dir,
                None,
                tokenizer_sha256.as_deref(),
                false,
            )
            .await?;
        }
        return Ok(());
    }
    let input = env_path("TEI_NATIVE_INPUT")?;
    let output_dir = env_path("TEI_NATIVE_OUTPUT_DIR")?;
    let limit = std::env::var("TEI_NATIVE_LIMIT")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()
        .context("invalid TEI_NATIVE_LIMIT")?;
    run_input(infer, max_concurrent_requests, input, output_dir, limit, tokenizer_sha256.as_deref(), binary_input).await
}

async fn run_input(
    infer: Infer,
    max_concurrent_requests: usize,
    input: PathBuf,
    output_dir: PathBuf,
    limit: Option<usize>,
    tokenizer_sha256: Option<&str>,
    binary_input: bool,
) -> Result<()> {
    let started = Instant::now();
    let dimension: usize = std::env::var("TEI_NATIVE_DIMENSION")
        .unwrap_or_else(|_| "1024".to_string())
        .parse()
        .context("invalid TEI_NATIVE_DIMENSION")?;
    let request_window: usize = std::env::var("TEI_NATIVE_WINDOW")
        .unwrap_or_else(|_| "512".to_string())
        .parse::<usize>()
        .context("invalid TEI_NATIVE_WINDOW")?
        .clamp(1, max_concurrent_requests);
    let checkpoint_rows: usize = std::env::var("TEI_NATIVE_CHECKPOINT_ROWS")
        .unwrap_or_else(|_| "10000".to_string())
        .parse()
        .context("invalid TEI_NATIVE_CHECKPOINT_ROWS")?;
    fs::create_dir_all(&output_dir)?;
    let vectors_path = output_dir.join("vectors.f16");
    let rowmap_path = output_dir.join("rowmap.jsonl");
    let progress_path = output_dir.join("progress.json");
    let receipt_path = output_dir.join("receipt.json");
    // Do not trust an old rowmap as proof of an unchanged encoding contract.
    // Text-mode resume stays unchanged; experimental preencoded runs require fresh outputs.
    if tokenizer_sha256.is_some() && (vectors_path.exists() || rowmap_path.exists() || progress_path.exists() || receipt_path.exists()) {
        bail!("preencoded v1 requires fresh output files; resume is not supported");
    }
    if receipt_path.exists() {
        let receipt: Value = serde_json::from_reader(File::open(&receipt_path)?)?;
        let expected_vectors = receipt["vectors_sha256"]
            .as_str()
            .context("receipt missing vectors_sha256")?;
        let expected_rowmap = receipt["rowmap_sha256"]
            .as_str()
            .context("receipt missing rowmap_sha256")?;
        if sha256(&vectors_path)? != expected_vectors || sha256(&rowmap_path)? != expected_rowmap {
            bail!("completed native shard failed SHA verification")
        }
        tracing::info!(path = %receipt_path.display(), "native shard already complete and verified");
        return Ok(());
    }

    let resume_ids = reconcile_resume(&vectors_path, &rowmap_path, &progress_path, dimension)?;
    let resumed_from_rows = resume_ids.len();
    let mut seen_ids: HashSet<String> = resume_ids.iter().cloned().collect();
    if seen_ids.len() != resumed_from_rows {
        bail!("resume rowmap contains duplicate stable IDs")
    }
    let expected_vector_bytes = resumed_from_rows as u64 * dimension as u64 * 2;
    let existing_vector_bytes = vectors_path.metadata().map(|m| m.len()).unwrap_or(0);
    if existing_vector_bytes != expected_vector_bytes {
        bail!(
            "resume mismatch: vectors={} bytes, rowmap={} rows, expected={} bytes",
            existing_vector_bytes,
            resumed_from_rows,
            expected_vector_bytes
        )
    }

    let (writer, writer_thread) = start_writer(
        vectors_path.clone(),
        rowmap_path.clone(),
        progress_path.clone(),
        resumed_from_rows,
        dimension,
        checkpoint_rows,
    )?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, File::open(&input)?);
    let mut input_digest = Sha256::new();
    if binary_input {
        binary_header(&mut reader, &mut input_digest, tokenizer_sha256.context("missing binary tokenizer contract")?)?;
    }
    let mut raw = String::new();
    let mut rows = 0usize;
    let mut pending: Vec<(usize, String, EncodingInput)> = Vec::with_capacity(request_window);

    loop {
        if limit.is_some_and(|value| rows >= value) {
            break;
        }
        let (text, id) = if binary_input {
            match binary_row(&mut reader, &mut input_digest)? {
                Some(row) => row,
                None => break,
            }
        } else {
            raw.clear();
            if reader.read_line(&mut raw)? == 0 { break; }
            input_digest.update(raw.as_bytes());
            let value: Value = serde_json::from_str(raw.trim_end())
                .with_context(|| format!("input row {rows}: invalid JSON"))?;
            input_and_id(&value, rows, tokenizer_sha256)?
        };
        if rows < resumed_from_rows {
            if resume_ids[rows] != id {
                bail!("resume stable-ID mismatch at row {rows}")
            }
            rows += 1;
            continue;
        }
        if !seen_ids.insert(id.clone()) {
            bail!("duplicate stable ID at row {rows}: {id}")
        }
        pending.push((rows, id, text));
        rows += 1;

        if pending.len() < request_window {
            continue;
        }
        let completed = embed_window(&infer, &pending, dimension).await?;
        writer
            .send(completed)
            .context("native writer thread stopped")?;
        pending.clear();
    }
    if !pending.is_empty() {
        let completed = embed_window(&infer, &pending, dimension).await?;
        writer
            .send(completed)
            .context("native writer thread stopped")?;
    }
    drop(writer);
    let written_rows = writer_thread
        .join()
        .map_err(|_| anyhow::anyhow!("native writer thread panicked"))??;
    if written_rows != rows {
        bail!("writer closed {written_rows} rows, expected {rows}")
    }

    let vector_bytes = vectors_path.metadata()?.len();
    if vector_bytes != rows as u64 * dimension as u64 * 2 {
        bail!("final vector byte count mismatch")
    }
    let receipt = Receipt {
        schema: "tei-native-writer-receipt-v1",
        input: input.display().to_string(),
        input_sha256: format!("{:x}", input_digest.finalize()),
        vectors: vectors_path.display().to_string(),
        vectors_sha256: sha256(&vectors_path)?,
        rowmap: rowmap_path.display().to_string(),
        rowmap_sha256: sha256(&rowmap_path)?,
        rows,
        dimension,
        vector_bytes,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        resumed_from_rows,
        overflow_rows: 0,
        input_format: if binary_input { "preencoded-binary-v1" } else if tokenizer_sha256.is_some() { "preencoded-v1" } else { "text" },
        tokenizer_sha256: tokenizer_sha256.map(str::to_owned),
    };
    atomic_json(&receipt_path, &receipt)?;
    tracing::info!(rows, receipt = %receipt_path.display(), "native shard complete");
    Ok(())
}

async fn embed_window(
    infer: &Infer,
    pending: &[(usize, String, EncodingInput)],
    dimension: usize,
) -> Result<Vec<NativeRow>> {
    let mut futures = Vec::with_capacity(pending.len());
    for (_, _, text) in pending {
        let local_infer = infer.clone();
        let text = text.clone();
        let permit = local_infer
            .try_acquire_permit()
            .context("native writer exceeded bounded inference permits")?;
        futures.push(async move {
            local_infer
                .embed_pooled(
                    text,
                    false,
                    TruncationDirection::Right,
                    None,
                    true,
                    true,
                    None,
                    permit,
                )
                .await
        });
    }
    let responses = join_all(futures).await;
    let mut completed = Vec::with_capacity(pending.len());
    for ((row, id, _), response) in pending.iter().zip(responses) {
        let response = response.with_context(|| format!("embedding row {row}"))?;
        let values = response
            .f16_results
            .with_context(|| format!("row {row}: backend did not return native F16"))?;
        if values.len() != dimension {
            bail!("row {row}: dimension {} != {dimension}", values.len())
        }
        completed.push(NativeRow {
            row: *row,
            id: id.clone(),
            values,
        });
    }
    Ok(completed)
}

fn start_writer(
    vectors_path: PathBuf,
    rowmap_path: PathBuf,
    progress_path: PathBuf,
    resumed_from_rows: usize,
    dimension: usize,
    checkpoint_rows: usize,
) -> Result<(SyncSender<Vec<NativeRow>>, JoinHandle<Result<usize>>)> {
    // Capacity two permits D2H/next-batch preparation to overlap bounded disk
    // serialization without allowing unbounded host RAM growth.
    let (sender, receiver) = sync_channel::<Vec<NativeRow>>(2);
    let thread = std::thread::spawn(move || -> Result<usize> {
        let mut vectors = BufWriter::with_capacity(
            8 * 1024 * 1024,
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&vectors_path)?,
        );
        let mut rowmap = BufWriter::with_capacity(
            1024 * 1024,
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&rowmap_path)?,
        );
        let mut written_rows = resumed_from_rows;
        let mut next_checkpoint = ((resumed_from_rows / checkpoint_rows) + 1) * checkpoint_rows;
        while let Ok(window) = receiver.recv() {
            for row in window {
                if row.row != written_rows {
                    bail!(
                        "writer order mismatch: received row {}, expected {}",
                        row.row,
                        written_rows
                    )
                }
                for bits in row.values {
                    vectors.write_all(&bits.to_le_bytes())?;
                }
                serde_json::to_writer(
                    &mut rowmap,
                    &serde_json::json!({"row": row.row, "id": row.id}),
                )?;
                rowmap.write_all(b"\n")?;
                written_rows += 1;
            }
            if written_rows >= next_checkpoint {
                vectors.flush()?;
                rowmap.flush()?;
                vectors.get_ref().sync_all()?;
                rowmap.get_ref().sync_all()?;
                atomic_json(
                    &progress_path,
                    &Progress {
                        schema: "tei-native-writer-progress-v1".to_string(),
                        completed_rows: written_rows,
                        dimension,
                        vector_bytes: written_rows as u64 * dimension as u64 * 2,
                    },
                )?;
                tracing::info!(rows = written_rows, "native writer checkpoint");
                while next_checkpoint <= written_rows {
                    next_checkpoint += checkpoint_rows;
                }
            }
        }
        vectors.flush()?;
        rowmap.flush()?;
        vectors.get_ref().sync_all()?;
        rowmap.get_ref().sync_all()?;
        Ok(written_rows)
    });
    Ok((sender, thread))
}

#[cfg(test)]
mod preencoded_tests {
    use super::*;

    fn fixture() -> Value {
        serde_json::json!({"schema":"tei-preencoded-v1", "tokenizer_sha256":"abc",
            "chunk_id":"case:1", "input_ids":[0,5,2], "token_type_ids":[0,0,0]})
    }

    #[test]
    fn preencoded_parser_preserves_exact_ids() {
        let (input, id) = input_and_id(&fixture(), 0, Some("abc")).unwrap();
        assert_eq!(id, "case:1");
        let EncodingInput::Preencoded(input) = input else { panic!("wrong input variant") };
        assert_eq!(input.input_ids, vec![0, 5, 2]);
        assert_eq!(input.token_type_ids, vec![0, 0, 0]);
    }

    #[test]
    fn preencoded_parser_rejects_wrong_contract_and_mixed_modes() {
        assert!(input_and_id(&fixture(), 0, Some("wrong")).is_err());
        assert!(input_and_id(&fixture(), 0, None).is_err());
        let mut value = fixture();
        value["text"] = Value::String("ambiguous".into());
        assert!(input_and_id(&value, 0, Some("abc")).is_err());
        value = fixture();
        value["input_ids"] = serde_json::json!([-1]);
        assert!(input_and_id(&value, 0, Some("abc")).is_err());
    }

    #[test]
    fn preencoded_binary_roundtrip_and_truncation() {
        let hash = "a".repeat(64);
        let mut bytes = BINARY_MAGIC.to_vec();
        bytes.extend_from_slice(hash.as_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(b"one");
        for id in [0u32, 123, 2] { bytes.extend_from_slice(&id.to_le_bytes()); }
        let mut reader = std::io::Cursor::new(&bytes);
        let mut digest = Sha256::new();
        binary_header(&mut reader, &mut digest, &hash).unwrap();
        let (input, id) = binary_row(&mut reader, &mut digest).unwrap().unwrap();
        assert_eq!(id, "one");
        let EncodingInput::Preencoded(input) = input else { panic!("wrong variant") };
        assert_eq!(input.input_ids, vec![0, 123, 2]);
        assert_eq!(input.token_type_ids, vec![0; 3]);
        assert!(binary_row(&mut reader, &mut digest).unwrap().is_none());
        assert_eq!(digest.finalize(), Sha256::digest(&bytes));
        let mut truncated = std::io::Cursor::new(&bytes[72..bytes.len()-1]);
        assert!(binary_row(&mut truncated, &mut Sha256::new()).is_err());
        let mut wrong = std::io::Cursor::new(&bytes);
        assert!(binary_header(&mut wrong, &mut Sha256::new(), &"b".repeat(64)).is_err());
    }
}
