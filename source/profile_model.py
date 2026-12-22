"""Check planned device placement and measure Core ML inference on one Mac."""
import argparse, json, time, statistics
from collections import Counter
from pathlib import Path
import coremltools as ct
import numpy as np
from coremltools.models.compute_plan import MLComputePlan
from run import RefTokenizer, read_tables, run

def plan(model, units):
    p = MLComputePlan.load_from_path(model.get_compiled_model_path(),compute_units=units)
    counts, weights = Counter(), Counter()
    for op in p.model_structure.program.functions["main"].block.operations:
        usage = p.get_compute_device_usage_for_mlprogram_operation(op)
        cost = p.get_estimated_cost_for_mlprogram_operation(op)
        if usage:
            device=type(usage.preferred_compute_device).__name__
            counts[device]+=1
            if cost: weights[device]+=cost.weight
    return dict(preferred=counts,estimatedCost=weights)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("clip",type=Path)
    ap.add_argument("--units",choices=[x.name for x in ct.ComputeUnit],default="ALL")
    ap.add_argument("--repeats",type=int,default=3)
    args=ap.parse_args()
    a=args.root
    units=ct.ComputeUnit[args.units]
    fb=np.fromfile(a/"mel.f32",dtype="<f4").reshape(257,80)
    tokenizer=RefTokenizer(json.loads((a/"tokenizer.json").read_text()))
    tables=read_tables(a/"engrams.cq2")
    models=[]
    for name in ("Encoder","Decoder"):
        t=time.perf_counter()
        model=ct.models.MLModel(str(a/(name+".mlpackage")),compute_units=units)
        elapsed=time.perf_counter()-t
        models.append(model.predict)
        print(json.dumps(dict(model=name,load=round(elapsed,3),**plan(model,units))),flush=True)
    for i in range(args.repeats):
        print(json.dumps(run(args.clip,"auto",fb,tables,tokenizer,*models),ensure_ascii=False),flush=True)
