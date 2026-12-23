#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(row: dict) -> str:
    for key in ("chunk_id", "document_id", "paper_id", "id", "oai_identifier"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    raise ValueError("missing stable ID")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quality-receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt_path = args.output_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    vectors_path = Path(receipt["vectors"])
    rowmap_path = Path(receipt["rowmap"])
    input_path = Path(receipt["input"])
    rows = int(receipt["rows"])
    dimension = int(receipt["dimension"])

    assert sha256(vectors_path) == receipt["vectors_sha256"]
    assert sha256(rowmap_path) == receipt["rowmap_sha256"]
    assert vectors_path.stat().st_size == rows * dimension * 2
    vectors = np.memmap(vectors_path, dtype="<f2", mode="r", shape=(rows, dimension))
    sample_step = max(1, rows // 10000)
    sample = np.asarray(vectors[::sample_step], dtype=np.float32)
    assert np.isfinite(sample).all()
    norms = np.linalg.norm(sample, axis=1)
    assert float(norms.min()) > 0.998
    assert float(norms.max()) < 1.002

    mappings = [json.loads(line) for line in rowmap_path.read_text().splitlines() if line]
    assert len(mappings) == rows
    ids = [row["id"] for row in mappings]
    assert len(set(ids)) == rows
    assert [row["row"] for row in mappings] == list(range(rows))
    with input_path.open() as stream:
        for index, line in enumerate(stream):
            if index == rows:
                break
            assert stable_id(json.loads(line)) == ids[index]

    result = {
        "schema": "tei-native-writer-quality-v1",
        "rows": rows,
        "dimension": dimension,
        "sample_rows": len(sample),
        "norm_mean": float(norms.mean()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "finite": True,
        "unique_stable_ids": rows,
        "vectors_sha256": receipt["vectors_sha256"],
        "rowmap_sha256": receipt["rowmap_sha256"],
        "receipt_sha256": sha256(receipt_path),
    }
    args.quality_receipt.parent.mkdir(parents=True, exist_ok=True)
    partial = args.quality_receipt.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(partial, args.quality_receipt)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
