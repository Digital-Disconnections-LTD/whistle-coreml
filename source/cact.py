"""Standalone reader for Needle 3 .cact archives (tag 0x05E12A84).

Dequantises every record to float32 exactly as the reference exporter's
read_export does: CQ records are LSB-packed Lloyd-Max indices per group of 128
along the input axis, scaled by an fp16 norm and rotated back by the
Walsh-Hadamard matrix.
"""
import struct

import numpy as np

TAG = 0x05E12A84
FP16, FP32, CQ, RAW = 1, 2, 3, 4
HDR_FMT = "<48If"
REC_FMT = "<BBHIIIIQQII"
REC_SIZE = struct.calcsize(REC_FMT)
CB_BITS = (2, 3, 4)


def hadamard(n):
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(n)).astype(np.float32)


def unpack_lsb(packed, bits, in_pad):
    out = packed.shape[0]
    chunks = packed.reshape(out, in_pad // 8, bits).astype(np.uint64)
    word = np.zeros(chunks.shape[:-1], np.uint64)
    for b in range(bits):
        word |= chunks[..., b] << np.uint64(8 * b)
    idx = np.empty((out, in_pad // 8, 8), np.uint8)
    mask = np.uint64((1 << bits) - 1)
    for i in range(8):
        idx[..., i] = (word >> np.uint64(i * bits)) & mask
    return idx.reshape(out, in_pad)


def read_cact(path):
    raw = open(path, "rb").read()
    hdr = struct.unpack_from(HDR_FMT, raw, 0)
    tag, n, cb_n = hdr[:3]
    if tag != TAG:
        raise ValueError("not a Needle 3 .cact archive")
    names = ("kv_window", "kv_bits", "vocab_size", "out_vocab", "d_model", "num_heads",
             "num_kv_heads", "num_layers", "qk_head_dim", "v_head_dim", "max_seq_len",
             "hada_n", "mhc_lanes", "sliding_window", "gmask_lo", "gmask_hi",
             "qkv_conv_taps", "engram_slots", "engram_sub_dim", "num_engram_tables",
             "engram_conv_taps", "engram_conv_dilation", "engram_seed_heads")
    cfg = dict(zip(names, hdr[3:26]))
    gmask = cfg.pop("gmask_lo") | (cfg.pop("gmask_hi") << 32)
    cfg["global_layers"] = [i for i in range(cfg["num_layers"]) if gmask >> i & 1]
    cfg["engram_orders"] = list(hdr[27:27 + hdr[26]])
    cfg["engram_layers"] = list(hdr[32:32 + hdr[31]])
    cfg["rope_theta"] = hdr[48]
    off = struct.calcsize(HDR_FMT)
    cbs = np.frombuffer(raw[off:off + cb_n * 4], np.float32)
    codebooks, o = {}, 0
    for b in CB_BITS:
        codebooks[b] = cbs[o:o + (1 << b)]
        o += 1 << b
    off += cb_n * 4
    recs = []
    for _ in range(n):
        r = struct.unpack(REC_FMT, raw[off:off + REC_SIZE])
        off += REC_SIZE
        recs.append(dict(dtype=r[0], shape=tuple(r[3:3 + r[1]]), offset=r[7],
                         nbytes=r[8], group=r[9], bits=r[10]))
    tensors = []
    for r in recs:
        blob = raw[r["offset"]:r["offset"] + r["nbytes"]]
        if r["dtype"] == FP16:
            tensors.append(np.frombuffer(blob, np.float16).reshape(r["shape"]).astype(np.float32))
        elif r["dtype"] == FP32:
            tensors.append(np.frombuffer(blob, np.float32).reshape(r["shape"]).copy())
        elif r["dtype"] == CQ:
            out, ind = r["shape"]
            g, bits = r["group"], r["bits"]
            in_pad = (ind + g - 1) // g * g
            npk = out * in_pad * bits // 8
            packed = np.frombuffer(blob[:npk], np.uint8).reshape(out, -1)
            norms = np.frombuffer(blob[npk:], np.float16).reshape(out, in_pad // g, 1).astype(np.float32)
            unit = codebooks[bits][unpack_lsb(packed, bits, in_pad)].reshape(out, in_pad // g, g)
            w = ((unit * norms) @ hadamard(g)).reshape(out, in_pad)[:, :ind]
            tensors.append(np.ascontiguousarray(w, dtype=np.float32))
        else:
            tensors.append(bytes(blob))
    return cfg, recs, tensors
