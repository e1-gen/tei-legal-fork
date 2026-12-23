#!/usr/bin/env python3
"""Numerical gate for FA3 varlen FP16 against PyTorch SDPA."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from flash_attn_interface import flash_attn_varlen_func


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(20260826)
    lengths = torch.tensor(
        [1, 2, 7, 16, 31, 64, 95, 127, 191, 255, 383] * 4,
        dtype=torch.int32,
    )
    cu_cpu = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    cu = cu_cpu.cuda()
    total = int(cu_cpu[-1])
    q = torch.randn((total, 16, 64), device="cuda", dtype=torch.float16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    found = flash_attn_varlen_func(q, k, v, cu, cu, 383, 383, softmax_scale=1 / math.sqrt(64), num_splits=1)
    refs = []
    for start, end in zip(cu_cpu[:-1].tolist(), cu_cpu[1:].tolist()):
        # SDPA layout: batch, heads, sequence, head_dim.
        out = F.scaled_dot_product_attention(
            q[start:end].transpose(0, 1).unsqueeze(0),
            k[start:end].transpose(0, 1).unsqueeze(0),
            v[start:end].transpose(0, 1).unsqueeze(0),
            dropout_p=0.0, is_causal=False,
        )
        refs.append(out.squeeze(0).transpose(0, 1))
    reference = torch.cat(refs)
    diff = (found.float() - reference.float()).abs()
    cosines = F.cosine_similarity(found.float().reshape(total, -1), reference.float().reshape(total, -1), dim=1)
    payload = {
        "schema": "mybase-flash-attn3-bge-quality-v1", "rows": len(lengths),
        "tokens": total, "dtype": "float16", "head_dim": 64, "heads": 16,
        "max_absolute_error": float(diff.max()), "mean_absolute_error": float(diff.mean()),
        "cosine_mean": float(cosines.mean()), "cosine_min": float(cosines.min()),
        "finite": bool(torch.isfinite(found).all()),
    }
    if not payload["finite"] or payload["cosine_min"] < 0.9999 or payload["max_absolute_error"] > 0.02:
        raise RuntimeError(json.dumps(payload, sort_keys=True))
    target = Path("/workspace/e2e/flash-attn3-bge-microbench/quality.json")
    partial = target.with_suffix(".partial"); partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n"); partial.replace(target)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__": main()
