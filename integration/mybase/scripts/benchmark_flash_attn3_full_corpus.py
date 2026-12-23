#!/usr/bin/env python3
"""FA3 attention-only pass over actual 100k BGE token-length distribution."""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from flash_attn_interface import flash_attn_varlen_func

INPUT=Path("/workspace/mybase-real-100k.jsonl")
OUTPUT=Path("/workspace/e2e/flash-attn3-bge-microbench/full-corpus.json")
MODEL="/workspace/models/bge-m3"; TOKEN_BUDGET=98304; ROW_LIMIT=2048

def main():
    started=time.perf_counter(); texts=[]
    with INPUT.open() as f:
        for line in f:
            row=json.loads(line); texts.append(str(row.get("text") or row.get("abstract") or row.get("content")))
            if len(texts)==100000: break
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    token_started=time.perf_counter(); encoded=tok(texts,add_special_tokens=True,truncation=False)["input_ids"]
    token_seconds=time.perf_counter()-token_started; lengths=[len(x) for x in encoded]
    if max(lengths)>2048: raise RuntimeError("overflow")
    batches=[]; current=[]; total=0
    for length in lengths:
        if current and (len(current)==ROW_LIMIT or total+length>TOKEN_BUDGET):
            batches.append(current); current=[]; total=0
        current.append(length); total+=length
    if current: batches.append(current)
    max_tokens=max(map(sum,batches)); q=torch.randn((max_tokens,16,64),device="cuda",dtype=torch.float16); k=torch.randn_like(q); v=torch.randn_like(q)
    scale=1/math.sqrt(64)
    cuda_batches=[]
    for batch in batches:
        cu=np.concatenate(([0],np.cumsum(batch,dtype=np.int32))).astype(np.int32)
        cuda_batches.append((torch.from_numpy(cu).cuda(),int(cu[-1]),max(batch)))
    def pass24():
        for cu,total,max_len in cuda_batches:
            qq=q[:total];kk=k[:total];vv=v[:total]
            for _ in range(24): flash_attn_varlen_func(qq,kk,vv,cu,cu,max_len,max_len,softmax_scale=scale,num_splits=1)
    pass24();torch.cuda.synchronize();samples=[]
    for _ in range(3):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();pass24();b.record();torch.cuda.synchronize();samples.append(a.elapsed_time(b)/1000)
    payload={"schema":"mybase-flash-attn3-full-corpus-attention-v1","rows":len(lengths),"useful_tokens":sum(lengths),"batches":len(batches),"max_batch_tokens":max_tokens,"token_budget":TOKEN_BUDGET,"row_limit":ROW_LIMIT,"tokenization_seconds":token_seconds,"attention_24layer_seconds":samples,"median_attention_24layer_seconds":float(np.median(samples)),"wall_seconds":time.perf_counter()-started,"limitation":"attention-only estimate using contiguous token-budget packing; final acceptance requires TEI integration"}
    partial=OUTPUT.with_suffix(".partial");partial.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");partial.replace(OUTPUT);print(json.dumps(payload,sort_keys=True))
if __name__=="__main__": main()
