#!/usr/bin/env python3
"""No-truncation multi-bucket TensorRT benchmark for BGE-M3."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from transformers import AutoTokenizer


SHAPES = [(1024, 96), (512, 192), (256, 384), (128, 768), (64, 1536), (48, 2048)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def trt_torch_dtype(dtype: trt.DataType) -> torch.dtype:
    return {trt.float16: torch.float16, trt.float32: torch.float32}[dtype]


@dataclass
class BucketEngine:
    batch_size: int
    sequence_length: int
    engine_path: Path
    runtime: trt.Runtime
    engine: trt.ICudaEngine
    context: trt.IExecutionContext
    output: torch.Tensor

    @classmethod
    def load(cls, batch_size: int, sequence_length: int, root: Path):
        path = root / f"bge-trt-fp8-b{batch_size}-s{sequence_length}" / "engine.plan"
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            raise RuntimeError(f"failed to load {path}")
        context = engine.create_execution_context()
        context.set_input_shape("input_ids", (batch_size, sequence_length))
        context.set_input_shape("attention_mask", (batch_size, sequence_length))
        output_shape = tuple(context.get_tensor_shape("sentence_embedding"))
        output = torch.empty(
            output_shape,
            dtype=trt_torch_dtype(engine.get_tensor_dtype("sentence_embedding")),
            device="cuda",
        )
        return cls(batch_size, sequence_length, path, runtime, engine, context, output)

    def run(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, stream) -> torch.Tensor:
        self.context.set_tensor_address("input_ids", input_ids.data_ptr())
        self.context.set_tensor_address("attention_mask", attention_mask.data_ptr())
        self.context.set_tensor_address("sentence_embedding", self.output.data_ptr())
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return self.output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine-root", type=Path, default=Path("/workspace/e2e"))
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--vectors-output", type=Path, required=True)
    args = parser.parse_args()

    total_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts, ids = [], []
    input_digest = hashlib.sha256()
    with args.input.open(encoding="utf-8") as stream:
        for row_index, line in enumerate(stream):
            if len(texts) == args.limit:
                break
            input_digest.update(line.encode())
            row = json.loads(line)
            text = row.get("text") or row.get("abstract") or row.get("content")
            stable_id = next((row.get(k) for k in ("chunk_id", "document_id", "paper_id", "id", "oai_identifier") if row.get(k)), None)
            if text is None or stable_id is None:
                raise RuntimeError(f"row {row_index}: missing text or stable ID")
            texts.append(str(text)); ids.append(str(stable_id))
    if len(texts) != args.limit or len(set(ids)) != len(ids):
        raise RuntimeError("row count or stable-ID uniqueness gate failed")

    token_started = time.perf_counter()
    encodings = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
    tokenization_seconds = time.perf_counter() - token_started
    lengths = np.fromiter((len(row) for row in encodings), dtype=np.int32, count=len(encodings))
    if int(lengths.max()) > 2048:
        raise RuntimeError(f"overflow_rows={int((lengths > 2048).sum())}; no truncation allowed")

    bucket_rows: dict[int, list[int]] = {sequence: [] for _, sequence in SHAPES}
    for index, length in enumerate(lengths):
        sequence = next(sequence for _, sequence in SHAPES if length <= sequence)
        bucket_rows[sequence].append(index)

    prep_started = time.perf_counter()
    prepared = {}
    useful_tokens = int(lengths.sum())
    padded_tokens = 0
    for batch_size, sequence in SHAPES:
        indices = bucket_rows[sequence]
        padded_count = ((len(indices) + batch_size - 1) // batch_size) * batch_size
        if not indices:
            prepared[sequence] = (indices, None, None, 0)
            continue
        padded_indices = indices + [indices[-1]] * (padded_count - len(indices))
        batch_encodings = [encodings[index] for index in padded_indices]
        input_ids = np.zeros((padded_count, sequence), dtype=np.int64)
        attention_mask = np.zeros((padded_count, sequence), dtype=np.int64)
        for row, tokens in enumerate(batch_encodings):
            input_ids[row, : len(tokens)] = tokens
            attention_mask[row, : len(tokens)] = 1
        prepared[sequence] = (
            indices,
            torch.from_numpy(input_ids).pin_memory(),
            torch.from_numpy(attention_mask).pin_memory(),
            padded_count,
        )
        padded_tokens += padded_count * sequence
    preparation_seconds = time.perf_counter() - prep_started

    load_started = time.perf_counter()
    engines = {sequence: BucketEngine.load(batch, sequence, args.engine_root) for batch, sequence in SHAPES if bucket_rows[sequence]}
    engine_load_seconds = time.perf_counter() - load_started
    stream = torch.cuda.Stream()

    def execute(collect: bool):
        output = np.empty((len(texts), 1024), dtype=np.float16) if collect else None
        with torch.cuda.stream(stream), torch.inference_mode():
            for batch_size, sequence in SHAPES:
                indices, cpu_ids, cpu_mask, padded_count = prepared[sequence]
                if not indices:
                    continue
                engine = engines[sequence]
                offset_out = 0
                for offset in range(0, padded_count, batch_size):
                    gpu_ids = cpu_ids[offset : offset + batch_size].to("cuda", non_blocking=True)
                    gpu_mask = cpu_mask[offset : offset + batch_size].to("cuda", non_blocking=True)
                    values = engine.run(gpu_ids, gpu_mask, stream)
                    take = min(batch_size, len(indices) - offset_out)
                    if collect and take:
                        rows = np.asarray(indices[offset_out : offset_out + take])
                        output[rows] = values[:take].to(torch.float16).cpu().numpy()
                    offset_out += take
        stream.synchronize()
        return output

    for _ in range(args.warmup):
        execute(False)
    # Keep the repeated compute measurement homogeneous.  A previous version
    # collected vectors only in the final repeat, which mixed a D2H/write-side
    # synchronization into one sample and made the median hard to interpret.
    timings = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        execute(False)
        timings.append(time.perf_counter() - started)
    production_started = time.perf_counter()
    vectors = execute(True)
    production_pass_seconds = time.perf_counter() - production_started
    assert vectors is not None
    norms = np.linalg.norm(vectors.astype(np.float32), axis=1)
    if not np.isfinite(vectors).all() or float(norms.min()) < 0.5:
        raise RuntimeError("non-finite or collapsed vectors")
    args.vectors_output.parent.mkdir(parents=True, exist_ok=True)
    vectors.tofile(args.vectors_output)
    result = {
        "schema": "bge-trt-fp8-multibucket-v1",
        "input": str(args.input), "input_sha256": input_digest.hexdigest(), "rows": len(texts),
        "dimension": 1024, "overflow_rows": 0, "unique_stable_ids": len(set(ids)),
        "useful_tokens": useful_tokens, "padded_tokens": padded_tokens,
        "padding_ratio": 1.0 - useful_tokens / padded_tokens,
        "bucket_rows": {str(k): len(v) for k, v in bucket_rows.items()},
        "tokenization_seconds": tokenization_seconds, "preparation_seconds": preparation_seconds,
        "engine_load_seconds": engine_load_seconds, "compute_seconds": timings,
        "median_compute_seconds": float(np.median(timings)),
        "useful_tokens_per_second": useful_tokens / float(np.median(timings)),
        "padded_tokens_per_second": padded_tokens / float(np.median(timings)),
        "production_pass_seconds": production_pass_seconds,
        "production_rows_per_second": len(texts) / production_pass_seconds,
        "production_useful_tokens_per_second": useful_tokens / production_pass_seconds,
        "total_wall_seconds": time.perf_counter() - total_started,
        "norm_min": float(norms.min()), "norm_mean": float(norms.mean()),
        "vectors": str(args.vectors_output), "vectors_sha256": sha256(args.vectors_output),
        "engines": {str(k): {"path": str(v.engine_path), "sha256": sha256(v.engine_path)} for k, v in engines.items()},
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
