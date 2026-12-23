#!/usr/bin/env python3
"""Finalize TEI float output into production F16 vectors, rowmap and SHA manifest."""

from __future__ import annotations

import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()


def stable_id(row: dict, line: int) -> str:
    for key in ("chunk_id","version_id","paper_id","document_id","oai_identifier","id"):
        if row.get(key) is not None: return str(row[key])
    raise ValueError(f"no stable ID at line {line}")


def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--input",type=Path,required=True); p.add_argument("--npy",type=Path,required=True)
    p.add_argument("--benchmark",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); a=p.parse_args()
    bench=json.loads(a.benchmark.read_text()); arr=np.load(a.npy,mmap_mode="r")
    if arr.ndim!=2 or arr.shape[0]!=bench["rows"]: raise RuntimeError(f"shape mismatch {arr.shape}")
    norms=np.linalg.norm(arr.astype(np.float32),axis=1)
    if not np.isfinite(arr).all() or float(norms.min())<0.9: raise RuntimeError("invalid TEI vectors")
    a.output_dir.mkdir(parents=True,exist_ok=True); vp=a.output_dir/"vectors.f16"; partial=vp.with_suffix(".f16.partial")
    sink=np.memmap(partial,mode="w+",dtype=np.float16,shape=arr.shape); sink[:]=arr.astype(np.float16); sink.flush(); os.replace(partial,vp)
    rp=a.output_dir/"rows.jsonl"; rpartial=rp.with_suffix(".jsonl.partial"); rows=0
    with a.input.open(encoding="utf-8") as src,rpartial.open("w",encoding="utf-8") as out:
        for line_no,line in enumerate(src,1):
            row=json.loads(line); text=row.get("text") or row.get("abstract") or row.get("content")
            if not isinstance(text,str): raise ValueError(f"missing text at {line_no}")
            out.write(json.dumps({"position":rows,"id":stable_id(row,line_no),"content_sha256":hashlib.sha256(text.encode()).hexdigest(),"was_truncated":False},separators=(",",":"))+"\n"); rows+=1
            if rows==arr.shape[0]: break
    if rows!=arr.shape[0]: raise RuntimeError("rowmap mismatch")
    os.replace(rpartial,rp)
    result={"schema":"mybase-tei-production-v1","rows":rows,"dimension":arr.shape[1],"overflow_rows":bench["overflow_rows"],
            "compute_seconds":bench["seconds"],"compute_useful_tokens_per_second":bench["useful_tokens_per_second"],
            "vectors_file":vp.name,"vectors_sha256":sha256(vp),"rowmap_file":rp.name,"rowmap_sha256":sha256(rp),
            "input_sha256":sha256(a.input),"benchmark_sha256":sha256(a.benchmark),"created_at":time.strftime("%FT%TZ",time.gmtime())}
    mp=a.output_dir/"manifest.json"; tmp=mp.with_suffix(".json.partial"); tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n"); os.replace(tmp,mp); print(json.dumps(result,sort_keys=True))


if __name__=="__main__": main()
