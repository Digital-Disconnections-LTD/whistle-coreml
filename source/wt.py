# Adapted for Core ML from mrfakename/whistle-ONNX (Apache-2.0).
# Changes: normalized Sinkhorn probabilities, fixed-capacity attention with
# an explicit additive mask, single-slot cache updates, export-safe head tiling.
"""Whistle (Cactus-Compute/whistle) PyTorch port: encoder + incremental decoder.

Weights are the deployed .cact values (dequantised). Layout follows the original
checkpoint names; the export-friendly modules take explicit state tensors.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, NL, LANES = 512, 8, 4
LANGS = ['en', 'de', 'fr', 'es', 'it', 'nl', 'pl']
LANG0 = 8192
SEED, PRIME, SLOTS = 0x9E3779B9, 0x01000193, 18432
TS_LAYERS = (4, 5, 6, 7)


def zn(x, s, eps=1e-6):
    return (1 + s) * x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def runit(x, eps=1e-6):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def kron(z, a, b):
    sh = z.shape[:-1]
    z = z.reshape(*sh, a.shape[0], b.shape[0])
    z = torch.matmul(torch.matmul(a.transpose(0, 1), z), b)  # a^T z b == einsum('ij,ik,jl->kl')
    return z.reshape(*sh, a.shape[0] * b.shape[0])


def sinkhorn(L, it=20):
    # Cactus applies 20 row/column pairs of log-domain normalization.
    # Even an entire column can underflow after the first row softmax.
    # Normalize the rows in log space, then use softmax on the columns.
    # Each row now sums to at least 1/4, because no column total could
    # exceed 4. The same bound alternates through all remaining steps.
    # coremltools 9 lowers log_softmax as log(softmax(x)), risking
    # underflow. Subtract the row maximum before exponentiation.
    z = L - torch.amax(L, dim=-1, keepdim=True)
    p = torch.softmax(z - torch.log(torch.exp(z).sum(-1, keepdim=True)), dim=-2)
    for _ in range(1, it):
        p = p / p.sum(-1, keepdim=True)
        p = p / p.sum(-2, keepdim=True)
    return p


def heads(x):
    return torch.cat([x[:1]] * 4 + [x[1:2]] * 4, dim=0)


def rope_half(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class P(nn.Module):
    """Parameter bag keyed by flattened checkpoint names."""

    def __init__(self, S, tnames=()):
        super().__init__()
        self.names = {}
        self.tn = set(tnames)
        for k, v in S.items():
            n = k.replace('/', '__')
            self.names[k] = n
            a = np.asarray(v, np.float32)
            if k in self.tn:  # stored [.., out, in] like the .cact records; transposed in-graph
                a = np.ascontiguousarray(np.swapaxes(a, -1, -2))
            self.register_parameter(n, nn.Parameter(torch.tensor(a), requires_grad=False))

    def __call__(self, k, l=None):
        t = getattr(self, self.names[k])
        t = t if l is None else t[l]
        return t.transpose(-1, -2) if k in self.tn else t


def cq_transposed_names(path='cactmap.json'):
    import json, re
    out = set()
    for i, name, f, *_ in json.load(open(path)):
        if f in ('T', 'T21') and name:
            out.add(re.sub(r'\[\d+\]$', '', name))
    return out


class Common(nn.Module):
    def __init__(self, S, extra, tnames=None):
        super().__init__()
        self.p = P(S, cq_transposed_names() if tnames is None else tnames)
        self.register_buffer('perm1', torch.tensor(extra['perm1'], dtype=torch.int64))
        self.register_buffer('perm2', torch.tensor(extra['perm2'], dtype=torch.int64))

    def hada(self, x, pre, l):
        g = lambda n: self.p(pre + n, l)
        cond = 1 + torch.softmax(x @ g('cond_v'), -1) @ g('cond_u')
        z = kron(g('d1') * x, g('w1a'), g('w1b'))[..., self.perm1]
        z = kron(F.silu(g('d2') * cond * z + g('b2')), g('w2a'), g('w2b'))[..., self.perm2]
        z = kron(g('d3') * z, g('w3a'), g('w3b'))
        return g('d4') * z

    def mhc_step(self, st, l, pre, block_fn):
        """st: [T, 4, D]."""
        T = st.shape[0]
        lane = [1.0 if i == l % LANES else 0.0 for i in range(LANES)]
        pre_off = torch.tensor([8 * a - 4 for a in lane]); post_off = torch.tensor([-4 * (1 - a) for a in lane])
        nx = runit(st.reshape(T, LANES * D))
        g = lambda k: self.p(pre + k, l)
        hpre = torch.sigmoid(g('a_pre') * (nx @ g('phi_pre')) + g('b_pre') + pre_off)
        u = (hpre[..., None] * st).sum(1)
        y = block_fn(u) - u
        hpost = 2 * torch.sigmoid(g('a_post') * (nx @ g('phi_post')) + g('b_post') + post_off)
        hres = sinkhorn(g('a_res') * (nx @ g('phi_res')).reshape(T, LANES, LANES) + g('b_res'))
        return torch.matmul(hres, st) + hpost[..., None] * y[:, None, :]


class Encoder(Common):
    """mel [T, 80] (normalised log-mel) -> cross-attention K [8, 8, S, 48], V [8, 8, S, 64]."""

    def stem(self, m, valid):
        x = m[None, None]
        cw = lambda k: self.p(k).permute(3, 2, 0, 1)
        x = F.silu(F.conv2d(x, cw('stem/w'), stride=2, padding=1))
        if valid is not None: x = x * valid[::2][None,None,:,None]
        x = F.conv2d(x, cw('stem/dw_1'), stride=2, padding=1, groups=128)
        x = F.silu(torch.matmul(x.permute(0, 2, 3, 1), self.p('stem/pw_1/kernel')).permute(0, 3, 1, 2))
        if valid is not None: x = x * valid[::4][None,None,:,None]
        x = F.conv2d(x, cw('stem/dw_2'), stride=2, padding=1, groups=128)
        x = F.silu(torch.matmul(x.permute(0, 2, 3, 1), self.p('stem/pw_2/kernel')).permute(0, 3, 1, 2))
        if valid is not None: x = x * valid[::8][None,None,:,None]
        H = x.shape[2]
        x = x[0].permute(1, 0, 2).reshape(H, 128 * x.shape[3])
        return x @ self.p('stem/out/kernel')

    def attn(self, x, l, cos, sin, bias):
        B = 'encoder/layers/block/self_attn/'
        g = lambda n: self.p(B + n, l)
        T = x.shape[0]
        q = (x @ g('q_proj/kernel')).reshape(T, 8, 48).transpose(0, 1)
        k = (x @ g('k_proj/kernel')).reshape(T, 2, 48).transpose(0, 1)
        v = (x @ g('v_proj/kernel')).reshape(T, 2, 64).transpose(0, 1)
        q = rope_half(zn(q, g('q_norm/scale')), cos, sin)
        k = rope_half(zn(k, g('k_norm/scale')), cos, sin)
        k = heads(k); v = heads(v)
        scores = q @ k.transpose(1, 2) * (1 / math.sqrt(48))
        a = torch.softmax(scores if bias is None else scores + bias, -1)
        o = (a @ v).transpose(0, 1).reshape(T, 512)
        o = o * torch.sigmoid(x @ g('gate_proj/kernel'))
        return o @ g('out_proj/kernel')

    def conv(self, x, l, valid):
        B = 'encoder/layers/block/'
        c = zn(x, self.p(B + 'conv_norm/scale', l)) @ self.p(B + 'pw1/kernel', l)
        c = c[:, :512] * torch.sigmoid(c[:, 512:])
        if valid is not None: c = c * valid[:,None]
        dw = self.p(B + 'dw', l)[:, 0, :]  # 9, 512
        c = F.conv1d(c.transpose(0, 1)[None], dw.transpose(0, 1)[:, None, :], padding=4, groups=512)[0].transpose(0, 1)
        c = F.silu(zn(c, self.p(B + 'conv_out_norm/scale', l)))
        return c @ self.p(B + 'pw2/kernel', l)

    def block(self, u, l, cos, sin, valid, bias):
        B = 'encoder/layers/block/'
        g = lambda n: self.p(B + n, l)
        h = u + 0.5 * self.hada(zn(u, g('pre_hada_norm_0/scale')), B + 'hadamard_mlp_0/', l)
        h = h + torch.sigmoid(g('attn_gate')) * zn(self.attn(zn(h, g('ZCRMSNorm_0/scale')), l, cos, sin, bias), g('post_attn_norm/scale'))
        h = h + self.conv(h, l, valid)
        return h + 0.5 * self.hada(zn(h, g('pre_hada_norm/scale')), B + 'hadamard_mlp/', l)

    def encode(self, mel, valid=None):
        # The stem halves time three times. Round up at each stage just as
        # the training model does. Padding must never enter a neighbor's conv.
        x = self.stem(mel, valid)
        valid = None if valid is None else valid[::8]
        bias = None if valid is None else (valid - 1) * 10000
        T = x.shape[0]
        pos = torch.arange(T, dtype=torch.float32)[:, None]
        f = torch.exp(torch.arange(0, 48, 2, dtype=torch.float32) * (-math.log(1e5) / 48))
        cos, sin = torch.cos(pos * f), torch.sin(pos * f)
        st = x[:, None, :].expand(T, LANES, D)
        for l in range(8):
            st = self.mhc_step(st, l, 'encoder/mhc_', lambda u, l=l: self.block(u, l, cos, sin, valid, bias))
        enc = zn(st.mean(1), self.p('encoder/final_norm/scale'))
        # sinusoidal position signal on the memory (gated, pe_gate ~ -6.1)
        i = torch.arange(256, dtype=torch.float32)
        fr = torch.exp(i * (-math.log(10000.0) / 255))
        a = pos * fr
        return enc + torch.sigmoid(self.p('pe_gate')) * torch.cat([torch.sin(a), torch.cos(a)], -1)

    def forward(self, mel, valid=None):
        mem = self.encode(mel, valid)
        S_ = mem.shape[0]
        B = 'stack/layers/block/cross_attn/'
        ks, vs = [], []
        for l in range(8):
            k = (mem @ self.p(B + 'k_proj/kernel', l)).reshape(S_, 8, 48).transpose(0, 1)
            ks.append(zn(k, self.p(B + 'k_norm/scale', l)))
            vs.append((mem @ self.p(B + 'v_proj/kernel', l)).reshape(S_, 8, 64).transpose(0, 1))
        return torch.stack(ks), torch.stack(vs)


class DecoderStep(Common):
    """One decoder token per call.

    tok [1] int64, pos [1] int64, efeat [2,4,512] f32 (engram table rows for taps t,t-3,t-6,t-9, masked),
    prev [8,2,608] f32 (pre-tap q|k|v of the 2 previous tokens, newest last),
    kc [8,2,P,48], vc [8,2,P,64], ck [8,8,S,48], cv [8,8,S,64]
    mask [P+1] -> logits [8199], updated prev, single new K and V slots
    """

    def engram(self, e, efeat):
        f = efeat[e]  # [4 taps, 512] masked table rows (looked up on the host)
        k = f[0:1] @ self.p(f'engrams_{e}/key_proj/kernel')
        v = (f @ self.p(f'engrams_{e}/value_proj/kernel')) * self.p(f'engrams_{e}/taps')
        return k, v.sum(0, keepdim=True)

    def self_attn(self, x, l, prev_l, kc_l, vc_l, cos, sin, mask):
        B = 'stack/layers/block/self_attn/'
        g = lambda n: self.p(B + n, l)
        cur = torch.cat([x @ g('q_proj/kernel'), x @ g('k_proj/kernel'), x @ g('v_proj/kernel')], -1)  # 1,608
        hist = torch.cat([cur, prev_l[1:2], prev_l[0:1]], 0)  # shift 0,1,2
        taps = torch.cat([g('q_taps'), g('k_taps'), g('v_taps')], -1)  # 3,608
        z = (hist * taps).sum(0, keepdim=True)
        q = z[:, :384].reshape(8, 1, 48)
        k = z[:, 384:480].reshape(2, 1, 48)
        v = z[:, 480:].reshape(2, 1, 64)
        q = rope_half(zn(q, g('q_norm/scale')), cos, sin)
        k = rope_half(zn(k, g('k_norm/scale')), cos, sin)
        K = torch.cat([kc_l, k], 1); V = torch.cat([vc_l, v], 1)
        Kr = heads(K); Vr = heads(V)
        a = torch.softmax(q @ Kr.transpose(1, 2) * (1 / math.sqrt(48)) + mask, -1)
        o = (a @ Vr).reshape(1, 512)  # 8 heads x 64
        o = o * torch.sigmoid(x @ g('gate_proj/kernel'))
        new_prev = torch.cat([prev_l[1:2], cur], 0)
        return o @ g('out_proj/kernel'), new_prev, k, v

    def cross(self, x, l, ck_l, cv_l, audio_mask):
        B = 'stack/layers/block/cross_attn/'
        g = lambda n: self.p(B + n, l)
        q = zn((x @ g('q_proj/kernel')).reshape(8, 1, 48), g('q_norm/scale'))
        scores = q @ ck_l.transpose(1, 2) * (1 / math.sqrt(48))
        a = torch.softmax(scores if audio_mask is None else scores + audio_mask, -1)  # 8,1,S
        o = (a @ cv_l).reshape(1, 512)
        o = o * torch.sigmoid(x @ g('gate_proj/kernel'))
        return o @ g('out_proj/kernel'), a[:, 0]

    def forward(self, tok, pos, efeat, prev, kc, vc, ck, cv, mask, audio_mask=None):
        B = 'stack/layers/block/'
        x = self.p('embedding/embedding')[tok] * math.sqrt(D)  # 1,512
        f = torch.exp(torch.arange(0, 48, 2, dtype=torch.float32) * (-math.log(1e5) / 48))
        ang = pos.to(torch.float32)[:, None] * f
        cos, sin = torch.cos(ang), torch.sin(ang)
        eks = [self.engram(0, efeat), self.engram(1, efeat)]
        st = x[:, None, :].expand(1, LANES, D)
        outs = {}
        atts = []

        def blk(u, l):
            g = lambda n: self.p(B + n, l)
            h = u
            if l in (3, 7):
                ek, ev = eks[0 if l == 3 else 1]
                al = torch.sigmoid((runit(h) * runit(ek)).sum(-1, keepdim=True) * (1 / math.sqrt(D)))
                h = h + al * ev
            sa, npv, K, V = self.self_attn(zn(h, g('ZCRMSNorm_0/scale')), l, prev[l], kc[l], vc[l], cos, sin, mask)
            outs[l] = (npv, K, V)
            h = h + torch.sigmoid(g('attn_gate')) * zn(sa, g('post_attn_norm/scale'))
            ca, a = self.cross(zn(h, g('cross_norm/scale')), l, ck[l], cv[l], audio_mask)
            if l in TS_LAYERS: atts.append(a)
            h = h + torch.sigmoid(g('cross_gate')) * zn(ca, g('post_cross_norm/scale'))
            return h + self.hada(zn(h, g('pre_hada_norm/scale')), B + 'hadamard_mlp/', l)

        for l in range(8):
            st = self.mhc_step(st, l, 'stack/mhc_', lambda u, l=l: blk(u, l))
        h = zn(st.mean(1), self.p('stack/final_norm/scale'))
        logits = (h @ self.p('embedding/embedding').transpose(0, 1))[0]
        prev_n = torch.stack([outs[l][0] for l in range(8)])
        kc_n = torch.stack([outs[l][1] for l in range(8)])
        vc_n = torch.stack([outs[l][2] for l in range(8)])
        return logits, prev_n, kc_n, vc_n


# ---------------------------------------------------------------- host-side helpers

def mel_features(x, fb):
    """x: float64 mono 16 kHz. fb: [257, 80]. Returns normalised log-mel [T, 80]."""
    x = np.asarray(x, np.float64)
    nch = len(x) // 320
    if nch > 0:
        r = np.sqrt((x[:nch * 320].reshape(nch, 320) ** 2).mean(1))
        p = np.sort(r)[int((nch - 1) * 0.99)]
        if p > 1e-6:
            x = x * (0.1 / p)
    T = len(x) // 160
    w = np.hanning(400)
    xp = np.pad(x, (200, 200 + 1000))
    fr = np.stack([xp[t * 160:t * 160 + 400] for t in range(T)]) * w
    Pw = np.abs(np.fft.rfft(fr, 512)) ** 2
    L = np.log(Pw @ fb + 2.0 ** -24)
    return ((L - L.mean(0)) / (L.std(0, ddof=1) + 1e-5)).astype(np.float32)


def engram_hash(toks, t):
    """Indices [4 tables] for position t of token list toks (orders 2,3 x 2 heads)."""
    out = []
    for oi, o in enumerate((2, 3)):
        for h in range(2):
            acc = (SEED * (oi * 2 + h + 1)) & 0xFFFFFFFF
            for j in range(o):
                u = toks[t - j] if t - j >= 0 else 0
                acc = ((acc ^ u) * PRIME) & 0xFFFFFFFF
            acc ^= acc >> 15
            out.append(acc % SLOTS)
    return out


def engram_inputs(toks, t):
    eidx = np.zeros((4, 4), np.int64); em = np.zeros((4, 4), np.float32)
    for j in range(4):
        p = t - 3 * j
        if p < 0: continue
        eidx[j] = engram_hash(toks, p)
        em[j] = [1.0 if p >= o - 1 else 0.0 for o in (2, 2, 3, 3)]
    return eidx, em


def engram_feat(tables, toks, t):
    eidx, em = engram_inputs(toks, t)
    f = np.zeros((2, 4, 4, 128), np.float32)
    for e in range(2):
        for j in range(4):
            for i in range(4):
                if em[j, i]: f[e, j, i] = tables[e][i, eidx[j, i]]
    return f.reshape(2, 4, 512)
