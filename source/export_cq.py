"""Preserve the original Whistle CQ2 and CQ4 codes in iOS 18 Core ML programs.

Usage: python export_cq.py whistle.cact Models CQModels
Models must contain the mixed-precision output of export.py. Uses internal
coremltools MIL APIs, so keep the conversion environment pinned.
"""
import argparse
import hashlib
from pathlib import Path
import shutil

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
import numpy as np

from cact import CQ, hadamard, read_cact, unpack_lsb
from export import CACT

EXPECTED = {"Encoder": {2: 17334272, 4: 393216}, "Decoder": {2: 13500416, 4: 4591104}}


def key(a):
    return a.shape, hashlib.sha256(a.tobytes()).digest()


def archive(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CACT:
        raise ValueError("Unexpected Whistle archive")
    _, records, tensors = read_cact(path)
    lookup = {}
    for n, (rec, mat) in enumerate(zip(records, tensors)):
        if rec["dtype"] != CQ or n in (228, 232):  # sidecar engrams
            continue
        rows, cols = mat.shape
        bits, offset = rec["bits"], rec["offset"]
        if rec["group"] != 128 or cols % 128 or bits not in (2,4):
            raise ValueError(f"Unsupported CQ record {n}")
        lut = np.frombuffer(raw, "<f4", 1 << bits, 196 if bits == 2 else 244)
        codes = np.frombuffer(raw, np.uint8, mat.size * bits // 8, offset)
        ids = unpack_lsb(codes.reshape(rows, -1), bits, cols)
        scales = np.frombuffer(raw, "<f2", mat.size // 128, offset + codes.size).reshape(rows, -1)
        # Routing projections contain eight stacked layers in a single record.
        step = rows // 8 if n in (223,224,225,669,670,671) else rows
        for start in range(0, rows, step):
            ix = slice(start, start + step)
            weight = mat[ix].astype(np.float16)
            for w, i, s in [(weight, ids[ix], scales[ix]), (weight.T, ids[ix].T, scales[ix].T)]:
                lookup[key(w)] = i, s, lut
    return lookup


class Pack(AbstractGraphPass):
    def __init__(self, lookup, name):
        self.lookup = lookup
        self.name = name

    def apply(self, prog):
        block = prog.functions["main"]
        counts = {2: 0, 4: 0}
        rotations = {}

        def rotate(x, before):
            # H is symmetric and H H^T = I. Rotate each 128-wide input
            # group instead of applying H to every row of the stored matrix.
            if x not in rotations:
                flat = mb.reshape(x=x, shape=[-1,128], before_op=before)
                y = mb.matmul(x=flat, y=hadamard(128).astype(np.float16), before_op=before)
                rotations[x] = mb.reshape(x=y, shape=list(x.shape), before_op=before)
            return rotations[x]

        with block:
            for op in list(block.operations):
                if op.op_type != "const":
                    continue
                old = op.outputs[0]
                a = old.val
                if not isinstance(a, np.ndarray) or a.size < 8192:
                    continue
                info = self.lookup.get(key(a))
                if info is None:
                    continue
                ids, scales, cb = info
                bits = int(np.log2(len(cb)))
                counts[bits] += ids.size
                dtype = types.nptype_from_builtin(types.uint2 if bits == 2 else types.uint4)
                data = mb.constexpr_lut_to_dense(indices=ids.astype(dtype),
                    lut=cb.astype(a.dtype).reshape(1,1,-1,1), before_op=op)
                out = mb.constexpr_blockwise_shift_scale(data=data, scale=scales, before_op=op)
                for use in list(old.child_ops):
                    if use.op_type in ("linear","matmul"):
                        if (use.weight if use.op_type == "linear" else use.y) is not old:
                            raise ValueError(f"Unexpected matrix operand {use.name}")
                        use.set_inputs(x=rotate(use.x,use))
                    elif use.op_type == "gather" and use.x is old:
                        # The tied token embedding also needs rotation after lookup.
                        x = use.outputs[0]
                        first = next(u for u in block.operations if u in x.child_ops)
                        y = rotate(x,first)
                        block.replace_uses_of_var_after_op(anchor_op=y.op, old_var=x, new_var=y)
                    else:
                        raise ValueError(f"Unexpected CQ consumer {use.name}")
                block.replace_uses_of_var_after_op(anchor_op=op, old_var=old, new_var=out, force_replace=True)
                block.remove_ops([op])
        if counts != EXPECTED[self.name]:
            raise ValueError(f"Wrong source model for {self.name}: matched {counts}")
        print(self.name, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cact", "src", "dst"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--part", choices=["Encoder","Decoder","all"], default="all")
    args = parser.parse_args()
    if args.src.resolve() == args.dst.resolve():
        parser.error("Use a separate output directory")
    lookup = archive(args.cact)
    args.dst.mkdir(exist_ok=True, parents=True)
    for name in EXPECTED:
        if args.part not in (name, "all"):
            continue
        file = name + ".mlpackage"
        model = ct.models.MLModel(str(args.src/file), skip_model_load=True)
        result = ct.models.utils._apply_graph_pass(model, Pack(lookup,name), skip_model_load=True)
        result.save(str(args.dst/file))
    for asset in ["tokenizer.json","engrams.cq2","mel.f32"]:
        shutil.copyfile(args.src/asset,args.dst/asset)
