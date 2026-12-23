#!/usr/bin/env python3
"""Benchmark a static-shape BGE-M3 TensorRT engine without silent truncation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from transformers import AutoTokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_eligible(path: Path, tokenizer, limit: int, sequence_length: int):
    rows = []
    scanned = 0
    rejected_overflow = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row.get("text") or row.get("abstract") or row.get("content")
            if not text:
                continue
            scanned += 1
            ids = tokenizer(str(text), add_special_tokens=True, truncation=False)["input_ids"]
            if len(ids) > sequence_length:
                rejected_overflow += 1
                continue
            rows.append((str(text), len(ids)))
            if len(rows) == limit:
                break
    if not rows:
        raise RuntimeError("no no-truncation rows fit the static engine shape")
    return rows, scanned, rejected_overflow


def torch_dtype(dtype: trt.DataType) -> torch.dtype:
    mapping = {
        trt.int64: torch.int64,
        trt.int32: torch.int32,
        trt.float16: torch.float16,
        trt.float32: torch.float32,
    }
    if dtype not in mapping:
        raise RuntimeError(f"unsupported TensorRT tensor dtype: {dtype}")
    return mapping[dtype]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=9_984)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--vectors-output", type=Path)
    args = parser.parse_args()

    if args.limit % args.batch_size:
        raise ValueError("limit must be divisible by static batch size")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows, scanned, rejected_overflow = read_eligible(
        args.input, tokenizer, args.limit, args.sequence_length
    )
    texts = [row[0] for row in rows]
    useful_tokens = sum(row[1] for row in rows)
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=False,
        max_length=args.sequence_length,
        return_tensors="pt",
    )
    if encoded["input_ids"].shape != (args.limit, args.sequence_length):
        raise RuntimeError(f"unexpected tokenizer shape {encoded['input_ids'].shape}")

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(args.engine.read_bytes())
    if engine is None:
        raise RuntimeError("failed to deserialize TensorRT engine")
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()

    outputs_by_name = {}
    input_names = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        shape = tuple(engine.get_tensor_shape(name))
        if mode == trt.TensorIOMode.INPUT:
            input_names.append(name)
            context.set_input_shape(name, (args.batch_size, args.sequence_length))
        else:
            if any(dim < 0 for dim in shape):
                shape = tuple(context.get_tensor_shape(name))
            outputs_by_name[name] = torch.empty(
                shape, dtype=torch_dtype(engine.get_tensor_dtype(name)), device="cuda"
            )
    if "sentence_embedding" not in outputs_by_name:
        raise RuntimeError(f"missing sentence_embedding output: {list(outputs_by_name)}")

    def run_batch(offset: int) -> torch.Tensor:
        tensors = {
            "input_ids": encoded["input_ids"][offset : offset + args.batch_size]
            .to(device="cuda", dtype=torch.int64, non_blocking=True),
            "attention_mask": encoded["attention_mask"][offset : offset + args.batch_size]
            .to(device="cuda", dtype=torch.int64, non_blocking=True),
        }
        for name in input_names:
            context.set_tensor_address(name, tensors[name].data_ptr())
        for name, tensor in outputs_by_name.items():
            context.set_tensor_address(name, tensor.data_ptr())
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return outputs_by_name["sentence_embedding"]

    with torch.inference_mode():
        for _ in range(args.warmup):
            with torch.cuda.stream(stream):
                run_batch(0)
        stream.synchronize()

        timings = []
        final_vectors = None
        for repeat in range(args.repeats):
            chunks = [] if repeat == args.repeats - 1 else None
            started = time.perf_counter()
            with torch.cuda.stream(stream):
                for offset in range(0, args.limit, args.batch_size):
                    output = run_batch(offset)
                    if chunks is not None:
                        chunks.append(output.clone())
            stream.synchronize()
            timings.append(time.perf_counter() - started)
            if chunks is not None:
                final_vectors = torch.cat(chunks).float().cpu().numpy()

    assert final_vectors is not None
    norms = np.linalg.norm(final_vectors, axis=1)
    if not np.isfinite(final_vectors).all() or float(norms.min()) <= 0.5:
        raise RuntimeError("non-finite or collapsed TensorRT vectors")
    if args.vectors_output:
        args.vectors_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.vectors_output, final_vectors.astype(np.float32))

    median = float(np.median(timings))
    result = {
        "schema": "mybase-bge-trt-static-benchmark-v1",
        "engine": str(args.engine),
        "engine_sha256": sha256(args.engine),
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "rows": args.limit,
        "scanned_rows": scanned,
        "rejected_overflow_rows": rejected_overflow,
        "was_truncated": False,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "useful_tokens": useful_tokens,
        "padded_tokens": args.limit * args.sequence_length,
        "padding_ratio": 1.0 - useful_tokens / (args.limit * args.sequence_length),
        "seconds": timings,
        "median_seconds": median,
        "rows_per_second": args.limit / median,
        "useful_tokens_per_second": useful_tokens / median,
        "padded_tokens_per_second": args.limit * args.sequence_length / median,
        "dimension": int(final_vectors.shape[1]),
        "norm_mean": float(norms.mean()),
        "norm_min": float(norms.min()),
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
