#!/usr/bin/env python3
"""Compare a TEI candidate shard to the fixed F16 reference on title→abstract retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path, rows: int, dimension: int) -> torch.Tensor:
    expected = rows * dimension * np.dtype(np.float16).itemsize
    if path.stat().st_size < expected:
        raise RuntimeError(f"{path}: too small for {rows}x{dimension}")
    vectors = np.memmap(path, mode="r", dtype=np.float16, shape=(path.stat().st_size // 2 // dimension, dimension))
    return torch.from_numpy(np.asarray(vectors[:rows]).copy()).cuda().float()


def ranks(queries: torch.Tensor, corpus: torch.Tensor, gold: list[int]) -> np.ndarray:
    ranks = []
    for start in range(0, len(gold), 64):
        top = torch.topk(queries[start:start + 64] @ corpus.T, k=min(10, corpus.shape[0]), dim=1).indices.cpu().tolist()
        for expected, candidates in zip(gold[start:start + 64], top):
            ranks.append(candidates.index(expected) + 1 if expected in candidates else 0)
    return np.asarray(ranks, dtype=np.int16)


def contributions(result_ranks: np.ndarray) -> dict[str, np.ndarray]:
    reciprocal = np.zeros(result_ranks.shape, dtype=np.float64)
    discounted = np.zeros(result_ranks.shape, dtype=np.float64)
    found = result_ranks > 0
    reciprocal[found] = 1.0 / result_ranks[found]
    discounted[found] = 1.0 / np.log2(result_ranks[found] + 1)
    return {
        "recall_at_1": result_ranks == 1,
        "recall_at_5": (result_ranks > 0) & (result_ranks <= 5),
        "recall_at_10": result_ranks > 0,
        "mrr_at_10": reciprocal,
        "ndcg_at_10": discounted,
    }


def summarize(parts: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: float(values.mean()) for name, values in parts.items()}


def paired_bootstrap(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    samples: int,
    seed: int,
    margin: float,
) -> dict[str, dict[str, float | bool]]:
    rng = np.random.default_rng(seed)
    rows = len(next(iter(reference.values())))
    # Sampling in chunks bounds RAM even when the requested confidence run is large.
    draws: dict[str, list[np.ndarray]] = {name: [] for name in reference}
    remaining = samples
    while remaining:
        count = min(remaining, 1000)
        indices = rng.integers(0, rows, size=(count, rows))
        for name in reference:
            delta = candidate[name].astype(np.float64) - reference[name].astype(np.float64)
            draws[name].append(delta[indices].mean(axis=1))
        remaining -= count
    result = {}
    for name in reference:
        distribution = np.concatenate(draws[name])
        observed = float(candidate[name].mean() - reference[name].mean())
        low, high = np.quantile(distribution, [0.025, 0.975])
        result[name] = {
            "candidate_minus_reference": observed,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "probability_of_loss": float(np.mean(distribution < 0.0)),
            "noninferiority_margin": margin,
            "noninferior": bool(low >= -margin),
            "significant_loss": bool(high < 0.0),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--dimension", type=int, default=1024)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--noninferiority-margin", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    titles = []
    with args.input.open(encoding="utf-8") as stream:
        for _, line in zip(range(args.rows), stream):
            titles.append(json.loads(line)["title"].strip())
    if len(titles) != args.rows:
        raise RuntimeError(f"input has only {len(titles)} rows")
    gold = sorted(random.Random(20260826).sample(range(args.rows), min(args.queries, args.rows)))
    model = SentenceTransformer(args.model, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 2048
    model.eval()
    query_parts = []
    with torch.inference_mode():
        for start in range(0, len(gold), 128):
            features = {k: v.cuda() if torch.is_tensor(v) else v for k, v in model.tokenize([titles[i] for i in gold[start:start + 128]]).items()}
            query_parts.append(F.normalize(model(features)["sentence_embedding"].float(), p=2, dim=1))
    queries = torch.cat(query_parts)
    reference = load(args.reference, args.rows, args.dimension)
    candidate = load(args.candidate, args.rows, args.dimension)
    cosine = F.cosine_similarity(reference, candidate).cpu().numpy()
    reference_ranks = ranks(queries, reference, gold)
    candidate_ranks = ranks(queries, candidate, gold)
    reference_parts = contributions(reference_ranks)
    candidate_parts = contributions(candidate_ranks)
    inference = paired_bootstrap(
        reference_parts,
        candidate_parts,
        args.bootstrap_samples,
        seed=20260826,
        margin=args.noninferiority_margin,
    )
    result = {
        "schema": "tei-candidate-retrieval-quality-v2",
        "rows": args.rows,
        "queries": len(gold),
        "reference": summarize(reference_parts),
        "candidate": summarize(candidate_parts),
        "paired_bootstrap": inference,
        "quality_gate_passed": all(item["noninferior"] for item in inference.values()),
        "candidate_vs_reference_cosine_mean": float(cosine.mean()),
        "candidate_vs_reference_cosine_p01": float(np.quantile(cosine, 0.01)),
        "candidate_vs_reference_cosine_min": float(cosine.min()),
        "input_sha256": sha256(args.input),
        "reference_sha256": sha256(args.reference),
        "candidate_sha256": sha256(args.candidate),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    partial.replace(args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
