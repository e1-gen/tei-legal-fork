#!/usr/bin/env python3
"""Targeted H100 FlashAttention-3 varlen microbench for BGE-M3 shapes."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from flash_attn_interface import flash_attn_varlen_func


PROFILES = [
    ("short", 1024, 32, 96),
    ("medium", 512, 97, 192),
    ("long", 256, 193, 384),
    ("very_long", 128, 385, 768),
]
HEADS = 16
HEAD_DIM = 64
LAYERS = 24


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


@torch.inference_mode()
def run_profile(name: str, batch: int, low: int, high: int) -> dict:
    generator = torch.Generator().manual_seed(20260826 + batch)
    lengths = torch.randint(low, high + 1, (batch,), generator=generator, dtype=torch.int32)
    cu = torch.cat(
        (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32))
    ).cuda()
    total = int(lengths.sum())
    q = torch.randn((total, HEADS, HEAD_DIM), device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    def forward():
        return flash_attn_varlen_func(
            q, k, v, cu, cu, high, high,
            softmax_scale=scale, causal=False, num_splits=1,
        )

    for _ in range(10):
        out = forward()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    layer_repeats = 100
    for start, end in zip(starts, ends):
        start.record()
        for _ in range(layer_repeats):
            out = forward()
        end.record()
    torch.cuda.synchronize()
    milliseconds = [start.elapsed_time(end) / layer_repeats for start, end in zip(starts, ends)]
    if not torch.isfinite(out).all():
        raise RuntimeError(f"{name}: non-finite output")
    median_ms = float(np.median(milliseconds))
    return {
        "name": name, "batch": batch, "min_length": low, "max_length": high,
        "total_tokens": total, "heads": HEADS, "head_dim": HEAD_DIM,
        "milliseconds_per_layer": milliseconds,
        "median_milliseconds_per_layer": median_ms,
        "estimated_24_layer_seconds": median_ms * LAYERS / 1000.0,
        "attention_tokens_per_second": total / (median_ms / 1000.0),
        "output_norm_mean": float(out.float().norm(dim=-1).mean()),
    }


def main() -> None:
    output = Path("/workspace/e2e/flash-attn3-bge-microbench/result.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    started = time.perf_counter()
    rows = [run_profile(*profile) for profile in PROFILES]
    payload = {
        "schema": "mybase-flash-attn3-bge-microbench-v1",
        "upstream_commit": "0251105a2fb19d2957484b7f023cd8c115286ced",
        "wheel_sha256": "da94b9ba49b18788686443d6b70ffedb2041d5e83f63d88ac8bd8785e33ab6af",
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda": torch.version.cuda, "dtype": "float16", "profiles": rows,
        "wall_seconds": time.perf_counter() - started,
        "limitation": "attention-only targeted bottleneck test; acceptance requires TEI-integrated 100k end-to-end and retrieval gates",
    }
    partial = output.with_suffix(".partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    partial.replace(output)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
