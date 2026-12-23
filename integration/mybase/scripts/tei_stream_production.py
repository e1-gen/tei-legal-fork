#!/usr/bin/env python3
"""Stream TEI responses directly into a production F16 memmap."""

from __future__ import annotations

import argparse, asyncio, hashlib, json, math, os, time
from pathlib import Path
import httpx, numpy as np


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()


def stable_id(row: dict, line: int) -> str:
    for key in ("chunk_id","version_id","paper_id","document_id","oai_identifier","id"):
        if row.get(key) is not None:return str(row[key])
    raise ValueError(f"no stable ID at {line}")


def read_input(path: Path, limit: int) -> tuple[list[dict],list[str]]:
    rows=[]; texts=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line); text=row.get("text") or row.get("abstract") or row.get("content")
            if not isinstance(text,str):raise ValueError("missing text")
            rows.append(row);texts.append(text)
            if len(rows)==limit:break
    return rows,texts


def read_lengths(directory: Path, limit: int) -> list[int]:
    result=[]
    for path in sorted(directory.glob("input_*.rows.jsonl"),key=lambda p:int(p.name.split("_")[1].split(".")[0])):
        with path.open() as f:
            for line in f:
                result.append(int(json.loads(line)["token_count"]))
                if len(result)==limit:return result
    return result


def decode_response(response:httpx.Response,expected_rows:int,dimension:int,response_format:str)->np.ndarray:
    if response_format=="f16":
        if response.headers.get("content-type","").split(";",1)[0]!="application/x-f16":raise RuntimeError("binary content-type missing")
        rows=int(response.headers.get("x-embedding-rows","-1"));dim=int(response.headers.get("x-embedding-dimension","-1"))
        if rows!=expected_rows or dim!=dimension:raise RuntimeError(f"binary shape header mismatch {(rows,dim)} != {(expected_rows,dimension)}")
        expected=rows*dim*np.dtype("<f2").itemsize
        if len(response.content)!=expected:raise RuntimeError(f"binary byte length {len(response.content)} != {expected}")
        return np.frombuffer(response.content,dtype="<f2").reshape(rows,dim)
    return np.asarray(response.json(),dtype=np.float32)


async def stream(url: str,texts:list[str],sink:np.memmap,batch_size:int,concurrency:int,warmup:int,response_format:str)->float:
    batches=[(i,texts[i:i+batch_size]) for i in range(0,len(texts),batch_size)]
    limits=httpx.Limits(max_connections=concurrency,max_keepalive_connections=concurrency); sem=asyncio.Semaphore(concurrency)
    headers={"accept":"application/x-f16"} if response_format=="f16" else None
    async with httpx.AsyncClient(limits=limits,timeout=httpx.Timeout(600.0)) as client:
        for _,batch in batches[:warmup]:
            r=await client.post(url,json={"inputs":batch,"truncate":False,"normalize":True},headers=headers);r.raise_for_status()
            decode_response(r,len(batch),sink.shape[1],response_format)
        async def one(start:int,batch:list[str]):
            async with sem:
                for attempt in range(8):
                    r=await client.post(url,json={"inputs":batch,"truncate":False,"normalize":True},headers=headers)
                    if r.status_code!=429:
                        r.raise_for_status();return start,decode_response(r,len(batch),sink.shape[1],response_format)
                    await asyncio.sleep(min(.05*(2**attempt),2.0))
                raise RuntimeError("TEI backpressure retry exhausted")
        started=time.perf_counter()
        for future in asyncio.as_completed([one(start,batch) for start,batch in batches]):
            start,array=await future
            if array.ndim!=2 or array.shape[1]!=sink.shape[1] or not np.isfinite(array).all():raise RuntimeError("invalid response")
            norms=np.linalg.norm(array,axis=1)
            if float(norms.min())<.9:raise RuntimeError("collapsed response")
            sink[start:start+len(array)]=array.astype(np.float16,copy=False)
        return time.perf_counter()-started


def main()->None:
    p=argparse.ArgumentParser();p.add_argument("--url",default="http://127.0.0.1:8010/embed");p.add_argument("--input",type=Path,required=True)
    p.add_argument("--length-rowmaps",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--limit",type=int,default=100000)
    p.add_argument("--dimension",type=int,default=1024);p.add_argument("--max-length",type=int,default=2048);p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--concurrency",type=int,default=4);p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--response-format",choices=("json","f16"),default="json");a=p.parse_args();started=time.perf_counter()
    rows,texts=read_input(a.input,a.limit);lengths=read_lengths(a.length_rowmaps,len(rows))
    if len(lengths)!=len(rows):raise RuntimeError(f"token metadata mismatch {len(lengths)} != {len(rows)}")
    overflow=sum(x>a.max_length for x in lengths)
    if overflow:raise RuntimeError(f"refusing truncation: {overflow} rows")
    a.output_dir.mkdir(parents=True,exist_ok=True);partial=a.output_dir/"vectors.f16.partial";sink=np.memmap(partial,mode="w+",dtype=np.float16,shape=(len(rows),a.dimension))
    compute=asyncio.run(stream(a.url,texts,sink,a.batch_size,a.concurrency,a.warmup,a.response_format));sink.flush();vp=a.output_dir/"vectors.f16";os.replace(partial,vp)
    rp=a.output_dir/"rows.jsonl";rpartial=rp.with_suffix(".jsonl.partial")
    with rpartial.open("w") as f:
        for i,(row,text,tokens) in enumerate(zip(rows,texts,lengths)):
            f.write(json.dumps({"position":i,"id":stable_id(row,i+1),"content_sha256":hashlib.sha256(text.encode()).hexdigest(),"token_count":tokens,"was_truncated":False},separators=(",",":"))+"\n")
    os.replace(rpartial,rp)
    result={"schema":"mybase-tei-stream-production-v1","rows":len(rows),"dimension":a.dimension,"overflow_rows":0,"useful_tokens":sum(lengths),
            "compute_seconds":compute,"compute_useful_tokens_per_second":sum(lengths)/compute,"transaction_seconds":time.perf_counter()-started,"response_format":a.response_format,
            "batch_size":a.batch_size,"concurrency":a.concurrency,
            "vectors_sha256":sha256(vp),"rowmap_sha256":sha256(rp),"input_sha256":sha256(a.input)}
    receipt=a.output_dir/"receipt.json";tmp=receipt.with_suffix(".json.partial");tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");os.replace(tmp,receipt);print(json.dumps(result,sort_keys=True))


if __name__=="__main__":main()
