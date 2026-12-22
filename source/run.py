"""Local greedy transcription and PyTorch reference for Whistle Core ML."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import wt
from cact import hadamard
from tok import RefTokenizer

def read_tables(path):
    data = path.read_bytes()
    if len(data) != 5013520: raise ValueError("Invalid engram file length")
    cb = np.frombuffer(data, "<f4", count=4)
    tables = []
    for offset in [16, 16+2506752]:
        packed = np.frombuffer(data, np.uint8, count=73728*32, offset=offset)
        norms = np.frombuffer(data, "<f2", count=73728, offset=offset+packed.size).astype(np.float32)
        ix = (packed[:,None] >> np.arange(0,8,2,dtype=np.uint8)) & 3
        values = (cb[ix.reshape(-1,128)] * norms[:,None]) @ hadamard(128)
        tables.append(values.reshape(4,18432,128))
    return tables

def coreml(root, units):
    import coremltools as ct
    def load(name):
        model=ct.models.MLModel(str(root/(name+".mlpackage")),compute_units=ct.ComputeUnit[units])
        return model.predict
    return load("Encoder"), load("Decoder")

def features(samples, fb, encoder):
    """Mirror the Swift runner. Detect the v0.2 input by name."""
    model = getattr(encoder, "__self__", None)
    masked = (any(t.name == "valid" for t in model.get_spec().description.input)
              if model is not None else getattr(encoder, "masked", False))
    if not masked:
        x = np.pad(samples, (0, 128000 - len(samples)))
        return {"mel": wt.mel_features(x, fb)}, {}
    n = len(samples) // 160
    mel = np.pad(wt.mel_features(samples, fb), ((0, 800 - n), (0, 0)))
    valid = (np.arange(800) < n).astype(np.float32)
    return {"mel": mel, "valid": valid}, {"audio_mask": (valid[::8] - 1) * 10000}


def reference(cact, checkpoint, masked=False):
    import torch
    import export
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    S, extra = export.load(cact,checkpoint)
    def net(kind, names):
        module=kind(S, extra, wt.cq_transposed_names(export.HERE/"cactmap.json")).eval()
        def predict(inputs):
            tensors=[torch.from_numpy(v) for v in inputs.values()]
            return {name:v.numpy() for name,v in zip(names,module(*tensors))}
        predict.masked = masked
        return predict
    return net(wt.Encoder,["cross_k","cross_v"]),net(wt.DecoderStep,["logits","prev_out","new_k","new_v"])

def run(path, lang, fb, tables, tokenizer, encoder, decoder):
    x,rate=sf.read(path,dtype="float32",always_2d=True)
    if rate!=16000 or len(x)<320 or len(x)>128000 or not np.isfinite(x).all():
        raise ValueError("Supply a 16 kHz audio clip between 20 ms and 8 s.")
    audio, extra = features(x.mean(axis=1),fb,encoder)
    start=time.perf_counter()
    mem=encoder(audio)
    for a in mem.values():
        if not np.isfinite(a).all(): raise ValueError("Nonfinite encoder output")
    prev=np.zeros((8,2,608),np.float32)
    k=np.zeros((8,2,96,48),mem["cross_k"].dtype)
    v=np.zeros((8,2,96,64),mem["cross_v"].dtype)
    tokens=[2]
    truncated=True
    for i in range(96):
        mask=np.full(97,-10000,np.float32)
        mask[:i]=0
        mask[-1]=0
        out=decoder(dict(token=np.array([tokens[-1]],np.int32),pos=np.array([i],np.int32),
            efeat=wt.engram_feat(tables,tokens,i),prev=prev,past_k=k,past_v=v,
            cross_k=mem["cross_k"],cross_v=mem["cross_v"],mask=mask,**extra))
        prev=out["prev_out"]
        k[:,:,i:i+1]=out["new_k"]
        v[:,:,i:i+1]=out["new_v"]
        logits=out["logits"].reshape(-1)
        if not np.isfinite(logits).all(): raise ValueError(f"Nonfinite logits at step {i}")
        if np.ptp(logits)==0: raise ValueError(f"Uniform logits at step {i}")
        if i==0:
            if lang=="auto": lang=wt.LANGS[int(logits[8192:].argmax())]
            tokens.append(8192+wt.LANGS.index(lang))
        else:
            idx=int(logits[:8192].argmax())
            if idx==1:
                truncated=False
                break
            tokens.append(idx)
    return dict(file=path.name,lang=lang,text=tokenizer.decode(tokens[2:]),ids=tokens[2:],
                truncated=truncated,seconds=round(time.perf_counter()-start,3))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models",type=Path)
    ap.add_argument("wav",type=Path,nargs="+")
    ap.add_argument("--lang",choices=["auto","from-file"]+wt.LANGS,default="auto")
    ap.add_argument("--units",default="CPU_ONLY",choices=["CPU_ONLY","ALL","CPU_AND_NE"])
    ap.add_argument("--reference",nargs=2,type=Path,metavar=("CACT","CHECKPOINT"))
    ap.add_argument("--masked",action="store_true",help="Enable padding masks for the PyTorch reference")
    a=ap.parse_args()
    tokenizer=RefTokenizer(json.loads((a.models/"tokenizer.json").read_text()))
    tables=read_tables(a.models/"engrams.cq2")
    fb=np.fromfile(a.models/"mel.f32",dtype="<f4").reshape(257,80)
    models=reference(*a.reference,masked=a.masked) if a.reference else coreml(a.models,a.units)
    for path in a.wav:
        lang=path.stem if a.lang=="from-file" else a.lang
        print(json.dumps(run(path,lang,fb,tables,tokenizer,*models),ensure_ascii=False),flush=True)
