"""Export the pinned seven-language Whistle model as two Core ML programs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import coremltools as ct
import wt
import weights
from tok import parse_tokenizer_blob

HERE = Path(__file__).resolve().parent
CACT = "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb"
CHECKPOINT = "5fd58c246f522ecee2b568b306598a3befdc274c225e3a7376abce277ab3d107"

def load(cact, checkpoint):
    for path, digest in [(cact, CACT), (checkpoint, CHECKPOINT)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected version of {path.name}")
    return weights.build(cact, checkpoint, HERE/"fp16map.json", HERE/"cactmap.json")[:2]

def assets(cact, extra, root):
    extra["melfb"].astype("<f4").tofile(root/"mel.f32")
    # The hash lookup uses only 32 rows per token. Keep these two tables
    # in the original CQ2 representation and unpack individual rows in Swift.
    import struct
    data = cact.read_bytes()
    engrams = bytearray(data[196:212])
    for idx in [228,232]:
        offset, size, group, bits = struct.unpack_from("<QQII",data,308 + 44*idx + 20)
        if (size,group,bits) != (2506752,128,2): raise ValueError("Unexpected engram metadata")
        engrams.extend(data[offset:offset+size])
    (root/"engrams.cq2").write_bytes(engrams)
    (root/"tokenizer.json").write_text(json.dumps(parse_tokenizer_blob(extra["tokenizer"])))

def convert(S, extra, root, name, fp32, masked=False, half_io=False):
    kind = wt.Encoder if name == "Encoder" else wt.DecoderStep
    net = kind(S, extra, wt.cq_transposed_names(HERE/"cactmap.json")).eval()
    if name == "Encoder":
        shapes = dict(mel=(800,80))
        outputs = ["cross_k", "cross_v"]
    else:
        shapes = dict(token=(1,),pos=(1,),efeat=(2,4,512),prev=(8,2,608),
                      past_k=(8,2,96,48),past_v=(8,2,96,64),
                      cross_k=(8,8,100,48),cross_v=(8,8,100,64), mask=(97,))
        outputs = ["logits","prev_out","new_k","new_v"]
    if masked:
        if name == "Encoder":
            shapes["valid"] = (800,)
        else:
            shapes["audio_mask"] = (100,)
    examples = tuple(torch.zeros(sh, dtype=torch.int32 if k in ("token","pos") else torch.float32)
                     for k,sh in shapes.items())
    traced = torch.jit.trace(net,examples,check_trace=False)
    print("traced",name,flush=True)
    half = {"cross_k", "cross_v", "past_k", "past_v", "new_k", "new_v"} if half_io else set()
    def half_op(op):
        # Keep the cache in fp16 on both sides. Otherwise Core ML inserts
        # full-sized fp32 copies ahead of slicing and after stacking.
        if half_io and op.op_type == "slice_by_index" and op.x.shape in (
                (8,8,100,48),(8,8,100,64),(8,2,96,48),(8,2,96,64)):
            return True
        if half_io and op.op_type == "stack" and op.outputs[0].shape in (
                (8,8,100,48),(8,8,100,64),(8,2,1,48),(8,2,1,64)):
            return True
        return op.op_type in {"matmul","linear","conv","gather"}

    model = ct.convert(traced, convert_to="mlprogram",
        inputs=[ct.TensorType(name=k,shape=x.shape,dtype=np.float16 if k in half else x.numpy().dtype) for k,x in zip(shapes,examples)],
        outputs=[ct.TensorType(name=k,dtype=np.float16 if k in half else np.float32) for k in outputs],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32 if fp32 else ct.transform.FP16ComputePrecision(
            op_selector=half_op),
        skip_model_load=True)
    model.short_description=f"Whistle {name} for short 16 kHz speech. Independent Core ML conversion."
    model.license="Apache-2.0"
    model.user_defined_metadata["source_sha256"]=CACT
    model.save(str(root/(name+".mlpackage")))
    print("saved",name)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cact",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--part",choices=["Encoder","Decoder","assets","all"],default="all")
    parser.add_argument("--fp32",action="store_true")
    parser.add_argument("--masked",action="store_true",help="Ignore padded frames throughout the audio path.")
    parser.add_argument("--half-io",action="store_true",help="Use float16 for attention key and value tensors.")
    args=parser.parse_args()
    if args.fp32 and args.half_io:
        parser.error("--half-io requires mixed precision")
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    args.out.mkdir(exist_ok=True,parents=True)
    S,extra=load(args.cact,args.checkpoint)
    if args.part in ("all","assets"):
        assets(args.cact,extra,args.out)
    for part in ("Encoder","Decoder"):
        if args.part in ("all",part): convert(S,extra,args.out,part,args.fp32,args.masked,args.half_io)
