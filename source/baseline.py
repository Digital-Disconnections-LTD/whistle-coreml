"""Optional comparison of local Cactus 4.2.2 using the same selected human clips."""
import argparse, csv, hashlib, json, struct, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from evaluate import words,distance
from export import CACT

def compare(data,cmd,cact,dest,pad):
    if hashlib.sha256(cact.read_bytes()).hexdigest()!=CACT: raise ValueError("Unexpected checkpoint")
    process=subprocess.Popen([*cmd,str(cact)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        with dest.open("w",newline="") as report:
            writer=csv.writer(report)
            writer.writerow(["locale","file","words","edits"])
            for sample in json.loads((data/"selection.json").read_text()):
                loc,name=sample["locale"],sample["file"]
                path=data/"selected"/(loc+"-"+name)
                x,rate=sf.read(path,dtype="float32")
                if x.ndim!=1 or rate!=16000 or len(x)>128000: raise ValueError(name)
                if pad: x=np.pad(x,(0,128000-len(x)))
                process.stdin.write(loc[:2].encode()+struct.pack("<I",len(x))+x.astype("<f4").tobytes())
                process.stdin.flush()
                out=json.loads(process.stdout.readline())
                a=words(sample["reference"])
                writer.writerow([loc,name,len(a),distance(a,words(out["text"]))])
            process.stdin.close()
            if process.wait(): raise RuntimeError("Baseline executable failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("executable",type=Path)
    p.add_argument("cact",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pad",action="store_true")
    p.add_argument("--sandbox",action="store_true")
    args=p.parse_args()
    command=[str(args.executable.resolve())]
    if args.sandbox:
        command=["sandbox-exec","-p","(version 1)(allow default)(deny network*)(deny file-write*)",*command]
    compare(args.data,command,args.cact,args.out,args.pad)
