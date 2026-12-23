#!/usr/bin/env python3
"""Verify fork JSON parity and its binary F16 wire contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_texts(path: Path, limit: int) -> list[str]:
    texts = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            text = row.get("text") or row.get("abstract") or row.get("content")
            if not isinstance(text, str):
                raise ValueError("missing text")
            texts.append(text)
            if len(texts) == limit:
                break
    return texts


def post_json(client: httpx.Client, url: str, texts: list[str]) -> np.ndarray:
    response = client.post(url, json={"inputs": texts, "truncate": False, "normalize": True})
    response.raise_for_status()
    return np.asarray(response.json(), dtype=np.float32)


def post_f16(client: httpx.Client, url: str, texts: list[str], dimension: int) -> tuple[np.ndarray, dict[str, str]]:
    response = client.post(
        url,
        json={"inputs": texts, "truncate": False, "normalize": True},
        headers={"accept": "application/x-f16"},
    )
    response.raise_for_status()
    rows = int(response.headers["x-embedding-rows"])
    returned_dimension = int(response.headers["x-embedding-dimension"])
    if rows != len(texts) or returned_dimension != dimension:
        raise RuntimeError("invalid binary shape headers")
    expected = rows * dimension * 2
    if response.headers.get("content-type", "").split(";", 1)[0] != "application/x-f16":
        raise RuntimeError("invalid binary content-type")
    if len(response.content) != expected:
        raise RuntimeError(f"invalid binary payload bytes={len(response.content)} expected={expected}")
    values = np.frombuffer(response.content, dtype="<f2").reshape(rows, dimension).copy()
    return values, {key: value for key, value in response.headers.items() if key.startswith("x-")}


def cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left.astype(np.float32); right = right.astype(np.float32)
    return np.sum(left * right, axis=1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-url", default="http://127.0.0.1:8010/embed")
    parser.add_argument("--fork-url", default="http://127.0.0.1:8011/embed")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--dimension", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    texts = read_texts(args.input, args.limit)
    with httpx.Client(timeout=600.0) as client:
        stock = post_json(client, args.stock_url, texts)
        fork_json = post_json(client, args.fork_url, texts)
        fork_f16, headers = post_f16(client, args.fork_url, texts, args.dimension)
    if stock.shape != fork_json.shape or stock.shape != fork_f16.shape:
        raise RuntimeError("response shape mismatch")
    json_cosine = cosine(stock, fork_json)
    wire_cosine = cosine(fork_json, fork_f16)
    wire_exact = np.array_equal(fork_json.astype(np.float16), fork_f16)
    result = {
        "schema": "mybase-tei-binary-parity-v1",
        "rows": len(texts),
        "dimension": args.dimension,
        "input_sha256": sha256(args.input),
        "fork_json_vs_stock_cosine_mean": float(json_cosine.mean()),
        "fork_json_vs_stock_cosine_min": float(json_cosine.min()),
        "fork_json_vs_stock_max_abs": float(np.max(np.abs(stock - fork_json))),
        "fork_f16_vs_json_cosine_mean": float(wire_cosine.mean()),
        "fork_f16_vs_json_cosine_min": float(wire_cosine.min()),
        "fork_f16_vs_json_max_abs": float(
            np.max(np.abs(fork_json - fork_f16.astype(np.float32)))
        ),
        "fork_f16_exact_json_cast": bool(wire_exact),
        "binary_bytes": int(fork_f16.nbytes),
        "binary_headers": headers,
    }
    # The JSON and F16 responses are separate GPU requests; TEI kernels are not
    # bit-deterministic between requests. Gate numerical equivalence rather than
    # requiring the second request to equal a cast of the first request.
    if json_cosine.min() < 0.99999 or wire_cosine.min() < 0.99999:
        raise RuntimeError(json.dumps(result, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(partial, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
