#!/usr/bin/env python3
"""Benchmark TEI or OpenAI-compatible embedding HTTP APIs on one sample."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import httpx
import numpy as np
from transformers import AutoTokenizer


def read_texts(path: Path, limit: int) -> list[str]:
    texts: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row.get("text") or row.get("abstract") or row.get("content")
            if text:
                texts.append(str(text))
            if len(texts) == limit:
                break
    if not texts:
        raise ValueError("input contains no text/abstract/content rows")
    return texts


async def embed_all(
    url: str,
    texts: list[str],
    batch_size: int,
    concurrency: int,
    warmup: int,
    api_format: str,
    served_model: str,
    wire_format: str,
    normalize: bool,
) -> tuple[float, np.ndarray]:
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(600.0)
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for batch in batches[:warmup]:
            payload = (
                {"inputs": batch, "truncate": False, "normalize": normalize}
                if api_format == "tei"
                else {"input": batch, "model": served_model}
            )
            headers = {"accept": "application/x-f16"} if wire_format == "f16" else None
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()

        async def run(batch: list[str]) -> np.ndarray:
            async with semaphore:
                for attempt in range(8):
                    payload = (
                        {"inputs": batch, "truncate": False, "normalize": normalize}
                        if api_format == "tei"
                        else {"input": batch, "model": served_model}
                    )
                    headers = {"accept": "application/x-f16"} if wire_format == "f16" else None
                    response = await client.post(url, json=payload, headers=headers)
                    if response.status_code != 429:
                        response.raise_for_status()
                        if wire_format == "f16":
                            rows = int(response.headers["x-embedding-rows"])
                            dimension = int(response.headers["x-embedding-dimension"])
                            if rows != len(batch) or len(response.content) != rows * dimension * 2:
                                raise RuntimeError("invalid binary response shape")
                            return np.frombuffer(response.content, dtype="<f2").reshape(rows, dimension)
                        body = response.json()
                        if api_format == "tei":
                            return np.asarray(body, dtype=np.float32)
                        return np.asarray([
                            row["embedding"]
                            for row in sorted(body["data"], key=lambda row: row["index"])
                        ], dtype=np.float32)
                    await asyncio.sleep(min(0.05 * (2**attempt), 2.0))
                raise RuntimeError("TEI remained backpressured after 8 retries")

        started = time.perf_counter()
        outputs = await asyncio.gather(*(run(batch) for batch in batches))
        seconds = time.perf_counter() - started
    return seconds, np.concatenate(outputs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8010/embed")
    parser.add_argument("--api-format", choices=("tei", "openai"), default="tei")
    parser.add_argument("--served-model", default="bge-m3")
    parser.add_argument("--wire-format", choices=("json", "f16"), default="json")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--sort-by-length", action="store_true")
    parser.add_argument("--accounting-prompt", default="")
    parser.add_argument("--request-prefix", default="")
    parser.add_argument("--vectors-output", type=Path)
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    texts = read_texts(args.input, args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = [args.request_prefix + text for text in texts]
    accounting_texts = [args.accounting_prompt + text for text in texts]
    lengths_raw = [
        len(ids)
        for ids in tokenizer(
            accounting_texts, add_special_tokens=True, truncation=False, padding=False
        )["input_ids"]
    ]
    if args.sort_by_length:
        ordered = sorted(zip(lengths_raw, texts), key=lambda item: item[0])
        lengths_raw = [item[0] for item in ordered]
        texts = [item[1] for item in ordered]
    lengths = [min(length, args.max_length) for length in lengths_raw]
    seconds, vectors = asyncio.run(
        embed_all(
            args.url,
            texts,
            args.batch_size,
            args.concurrency,
            args.warmup,
            args.api_format,
            args.served_model,
            args.wire_format,
            not args.no_normalize,
        )
    )
    if args.vectors_output:
        args.vectors_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.vectors_output, vectors.astype(np.float32))

    if len(vectors) != len(texts):
        raise RuntimeError(f"row mismatch: {len(vectors)} != {len(texts)}")
    if vectors.ndim != 2:
        raise RuntimeError(f"invalid vector shape: {vectors.shape}")
    dimension = vectors.shape[1]
    norms = np.linalg.norm(vectors.astype(np.float32), axis=1)
    if not np.isfinite(norms).all() or float(norms.min()) <= 0.5:
        raise RuntimeError("non-finite or zero/collapsed vector")

    useful_tokens = sum(lengths)
    result = {
        "schema": "mybase-tei-benchmark-v1",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "model": args.model,
        "url": args.url,
        "api_format": args.api_format,
        "wire_format": args.wire_format,
        "served_model": args.served_model,
        "rows": len(texts),
        "dimension": dimension,
        "seconds": seconds,
        "rows_per_second": len(texts) / seconds,
        "useful_tokens": useful_tokens,
        "useful_tokens_per_second": useful_tokens / seconds,
        "overflow_rows": sum(length > args.max_length for length in lengths_raw),
        "batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "sort_by_length": args.sort_by_length,
        "accounting_prompt": args.accounting_prompt,
        "request_prefix": args.request_prefix,
        "normalize": not args.no_normalize,
        "norm_mean": float(norms.mean()),
        "norm_min": float(norms.min()),
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
