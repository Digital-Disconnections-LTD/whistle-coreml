"""Apply optional post-training integer weight compression to the Core ML programs."""
from pathlib import Path
import argparse
import shutil
import coremltools as ct
from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights

def compress(src, dst, bits):
    if src.resolve()==dst.resolve(): raise ValueError("Provide a distinct destination")
    dst.mkdir(exist_ok=True,parents=True)
    for asset in ["tokenizer.json","engrams.cq2","mel.f32"]:
        shutil.copyfile(src/asset,dst/asset)
    for name in ["Decoder.mlpackage","Encoder.mlpackage"]:
        m=ct.models.MLModel(str(src/name),compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=True)
        cfg=OptimizationConfig(global_config=OpLinearQuantizerConfig(
            dtype=f"int{bits}",granularity="per_block",block_size=32,weight_threshold=4096))
        result=linear_quantize_weights(m,config=cfg)
        result.save(str(dst/name))
        print("saved",name)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src",type=Path)
    ap.add_argument("dst",type=Path)
    ap.add_argument("--bits",type=int,choices=[4,8],default=8)
    a=ap.parse_args()
    compress(a.src,a.dst,a.bits)
