"""Greedy-compatible bounded beam decoding with branch pruning for Whistle."""
import time
from pathlib import Path
import json
import hashlib
import numpy as np
import soundfile as sf
import wt
from run import features, coreml, read_tables, RefTokenizer
from evaluate import words, distance

def search(path, lang, fb, tables, tokenizer, encoder, decoder, width=2, gap=3.0):
    x,rate=sf.read(path,dtype="float32",always_2d=True)
    if rate!=16000 or not 320<=len(x)<=128000 or not np.isfinite(x).all():
        raise ValueError(path)
    audio, extra = features(x.mean(axis=1),fb,encoder)
    start=time.perf_counter()
    mem=encoder(audio)
    if not all(np.isfinite(x).all() for x in mem.values()): raise ValueError(path)
    prev=np.zeros((8,2,608),np.float32)
    k=np.zeros((8,2,96,48),mem["cross_k"].dtype)
    v=np.zeros((8,2,96,64),mem["cross_v"].dtype)
    beams=[(0.,[2],prev,k,v)]
    calls=0
    for i in range(96):
        mask=np.full(97,-10000,np.float32)
        mask[:i]=0
        mask[-1]=0
        candidates=[]
        for score,tokens,prev,k,v in beams:
            if tokens[-1]==1:
                candidates.append((score,tokens,prev,k,v))
                continue
            calls+=1
            out=decoder(dict(token=np.array([tokens[-1]],np.int32),pos=np.array([i],np.int32),
                efeat=wt.engram_feat(tables,tokens,i),prev=prev,past_k=k,past_v=v,
                cross_k=mem["cross_k"],cross_v=mem["cross_v"],mask=mask,**extra))
            prev=out["prev_out"]
            k=k.copy(); v=v.copy()
            k[:,:,i:i+1]=out["new_k"]
            v[:,:,i:i+1]=out["new_v"]
            logits=out["logits"].reshape(-1)
            if not np.isfinite(logits).all() or np.ptp(logits)==0: raise ValueError(path)
            if i==0:
                detected=wt.LANGS[int(logits[8192:].argmax())]
                if lang=="auto":lang=detected
                candidates.append((0.,[2,8192+wt.LANGS.index(lang)],prev,k,v))
                continue
            lp=logits[:8192].astype(np.float64)
            lp-=lp.max()
            lp-=np.log(np.exp(lp).sum())
            for idx in np.argsort(-lp,kind='stable')[:width]:
                candidates.append((float(score+lp[idx]),tokens+[int(idx)],prev,k,v))
        candidates.sort(key=lambda c:-c[0])
        beams=[c for c in candidates[:width] if c[0]>=candidates[0][0]-gap]
        if beams[0][1][-1]==1: break
    tokens=beams[0][1]
    truncated=tokens[-1]!=1
    ids=tokens[2:] if truncated else tokens[2:-1]
    return dict(text=tokenizer.decode(ids),token_sha256=hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).hexdigest(),
        limit=truncated,calls=calls,detected=detected,seconds=time.perf_counter()-start)

if __name__=='__main__':
    import argparse
    import csv
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--width",type=int,choices=[1,2,3],default=3)
    args=parser.parse_args()
    models=args.models
    fb=np.fromfile(models/"mel.f32",dtype="<f4").reshape(257,80)
    tokenizer=RefTokenizer(json.loads((models/"tokenizer.json").read_text()))
    tables=read_tables(models/"engrams.cq2")
    nets=coreml(models,"CPU_ONLY")
    with args.out.open("w",newline="") as report:
        writer=csv.writer(report)
        writer.writerow(["locale","file","words","edits","limit","token_sha256"])
        for sample in json.loads((args.data/"selection.json").read_text()):
            loc,name=sample["locale"],sample["file"]
            path=args.data/"selected"/(loc+"-"+name)
            out=search(path,loc[:2],fb,tables,tokenizer,*nets,args.width)
            a=words(sample["reference"])
            edits=distance(a,words(out["text"]))
            writer.writerow([loc,name,len(a),edits,int(out["limit"]),out["token_sha256"]])
            report.flush()
