"""Experimental low-bit Core ML weight palettes with histogram-based Lloyd optimization."""
import argparse
from pathlib import Path
import shutil
import coremltools as ct
import numpy as np
from coremltools.optimize.coreml import OpPalettizerConfig, OptimizationConfig, palettize_weights

def palette(weight,bits):
    n=2**bits
    v=weight.astype(np.float32).ravel()
    limit=float(np.max(np.abs(v))) or 1.
    # Fit 1-D centroids from a bounded histogram to avoid sorting every weight.
    hist,edges=np.histogram(v,bins=4096,range=(-limit,limit))
    x=(edges[:-1]+edges[1:])*0.5
    s=min(float(v.std())*{2:1.5,3:2.2,4:2.8,6:3.7}[bits],limit)
    centers=np.linspace(-s,s,n)
    for _ in range(32):
        ix=np.searchsorted((centers[1:]+centers[:-1])*0.5,x)
        total=np.bincount(ix,weights=hist,minlength=n)
        sums=np.bincount(ix,weights=x*hist,minlength=n)
        centers=np.sort(np.divide(sums,total,out=centers,where=total!=0))
    indices=np.searchsorted((centers[1:]+centers[:-1])*0.5,v)
    return centers.astype(weight.dtype),indices.astype(np.uint8)

def compress(src,dst,bits):
    if src.resolve()==dst.resolve(): raise ValueError("Provide a distinct destination")
    dst.mkdir(exist_ok=True,parents=True)
    for asset in ["tokenizer.json","engrams.cq2","mel.f32"]:
        shutil.copyfile(src/asset,dst/asset)
    for name in ["Decoder.mlpackage","Encoder.mlpackage"]:
        m=ct.models.MLModel(str(src/name),compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=True)
        cfg=OptimizationConfig(global_config=OpPalettizerConfig(
            mode="custom",lut_function=lambda w:palette(w,bits),
            enable_per_channel_scale=True,weight_threshold=4096))
        result=palettize_weights(m,config=cfg)
        result.save(str(dst/name))
        print("saved",name)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src",type=Path)
    ap.add_argument("dst",type=Path)
    ap.add_argument("--bits",type=int,choices=[2,3,4,6],default=6)
    a=ap.parse_args()
    compress(a.src,a.dst,a.bits)
