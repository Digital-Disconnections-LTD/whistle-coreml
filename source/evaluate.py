"""Reproduce the short-utterance FLEURS comparison on macOS. No audio in results."""
import argparse, csv, hashlib, io, re, json, tarfile, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
from run import run, read_tables, RefTokenizer, coreml

LOCALES=("en_us","es_419","de_de","fr_fr","it_it","nl_nl","pl_pl")

def words(t):
    return re.findall(r"[^\W_]+",unicodedata.normalize("NFC",t).lower())

def distance(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        nd=[i+1]
        for j,y in enumerate(b):
            nd.append(min(d[j]+(x!=y),d[j+1]+1,nd[j]+1))
        d=nd
    return d[-1]

def prepare(data, count):
    output=data/"selected"
    output.mkdir(exist_ok=True)
    clips=[]
    for locale in LOCALES:
        with (data/(locale+".tsv")).open(encoding="utf-8") as f:
            rows=csv.reader(f,delimiter="\t",quoting=csv.QUOTE_NONE)
            candidates={r[1]:r[2] for r in rows if 320<=int(r[5])<=128000}
        # Stable selection independent of tar order and filesystem.
        selected=sorted(candidates,key=lambda s:hashlib.sha256(s.encode()).hexdigest())[:count]
        if len(selected)!=count: raise ValueError(f"Insufficient clips for {locale}")
        wanted=set(selected)
        with tarfile.open(data/(locale+"-full.tar.gz"),"r|gz") as tar:
            for item in tar:
                name=Path(item.name).name
                if name not in wanted or not item.isfile(): continue
                audio=tar.extractfile(item).read()
                info=sf.info(io.BytesIO(audio))
                if not (info.samplerate==16000 and 320<=info.frames<=128000): raise ValueError(name)
                (output/(locale+"-"+name)).write_bytes(audio)
                wanted.remove(name)
                if not wanted: break
        if wanted: raise ValueError(wanted)
        clips.extend([dict(locale=locale,file=name,reference=candidates[name]) for name in selected])
        print(locale,len(selected),flush=True)
    (data/"selection.json").write_text(json.dumps(clips,ensure_ascii=False))

def evaluate(data,models,destination):
    fb=np.fromfile(models/"mel.f32",dtype="<f4").reshape(257,80)
    tokenizer=RefTokenizer(json.loads((models/"tokenizer.json").read_text()))
    tables=read_tables(models/"engrams.cq2")
    nets=coreml(models,"CPU_ONLY")
    with destination.open("w",newline="") as report:
        writer=csv.writer(report)
        writer.writerow(["locale","file","words","edits","limit","token_sha256"])
        for sample in json.loads((data/"selection.json").read_text()):
            loc,name=sample["locale"],sample["file"]
            path=data/"selected"/(loc+"-"+name)
            out=run(path,loc[:2],fb,tables,tokenizer,*nets)
            a=words(sample["reference"])
            edits=distance(a,words(out["text"]))
            digest=hashlib.sha256(np.array(out["ids"],dtype="<i4").tobytes()).hexdigest()
            writer.writerow([loc,name,len(a),edits,int(out["truncated"]),digest])
            report.flush()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--models",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.prepare: prepare(a.data,a.count)
    if a.models and a.out: evaluate(a.data,a.models,a.out)
    elif not a.prepare: p.error("Use --prepare or provide --models and --out.")
