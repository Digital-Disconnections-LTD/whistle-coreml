"""Build checkpoint-named weights from whistle.cact (the deployed quantised values)."""
import numpy as np, json, re
from cact import read_cact

def build(cact_path, st_path, fp16map='fp16map.json', cqmap='cactmap.json'):
    from safetensors.numpy import load_file
    S = {k: v.copy() for k, v in load_file(st_path).items()}
    cfg, recs, T = read_cact(cact_path)
    m16 = json.load(open(fp16map)); mcq = json.load(open(cqmap))
    def put(name, val):
        mm = re.match(r'(.*)\[(\d+)\]$', name)
        if mm:
            k, l = mm.group(1), int(mm.group(2))
            assert S[k][l].size == val.size, (name, S[k][l].shape, val.shape)
            S[k][l] = val.reshape(S[k][l].shape)
        else:
            assert S[name].size == val.size, (name, S[name].shape, val.shape)
            S[name] = val.reshape(S[name].shape)
    done = set()
    for i, (r, t) in enumerate(zip(recs, T)):
        if r['dtype'] == 1 and t.size >= 2:
            put(m16[str(i)][0][0], t); done.add(i)
        elif r['dtype'] == 3:
            n, f = mcq[i][1], mcq[i][2]
            if i in (228, 232): n, f = 'engrams_%d/embedding' % (i == 232), 'flat'
            if f == 'T': put(n, t.T.copy())
            elif f == 'T21':
                a = S[n]; put(n, t.reshape(a.shape[0], a.shape[2], a.shape[1]).transpose(0, 2, 1).copy())
            elif f in ('id', 'flat', 'r'): put(n, t)
            else: raise ValueError((i, n, f))
            done.add(i)
    # scalars by position
    sc = {}
    for l in range(8):
        pass
    scal = [i for i, (r, t) in enumerate(zip(recs, T)) if r['dtype'] == 1 and t.size == 1]
    # decoder attn gates: first 8, then cross gates 8, then pe_gate, then encoder attn gates
    names = [f'stack/layers/block/attn_gate[{l}]' for l in range(8)] + \
            [f'stack/layers/block/cross_gate[{l}]' for l in range(8)] + ['pe_gate'] + \
            [f'encoder/layers/block/attn_gate[{l}]' for l in range(8)]
    assert len(scal) == len(names), len(scal)
    for i, n in zip(scal, names):
        mm = re.match(r'(.*)\[(\d+)\]$', n)
        ref = S[mm.group(1)][int(mm.group(2))] if mm else S[n]
        assert abs(float(ref) - float(T[i][0])) < 0.02 * max(1, abs(float(ref))), (n, ref, T[i])
        if mm: S[mm.group(1)][int(mm.group(2))] = T[i][0]
        else: S[n] = np.array(T[i][0], np.float32)
        done.add(i)
    extra = {'perm1': T[226].astype(np.int64), 'perm2': T[227].astype(np.int64), 'manifest': T[237],
             'melfb': T[679], 'tokenizer': T[680]}
    left = [i for i in range(len(T)) if i not in done and i not in (226, 227, 237, 679, 680)]
    assert not left, left
    return S, extra, cfg

if __name__ == '__main__':
    S, extra, cfg = build('whistle.cact', 'whistle.safetensors')
    from safetensors.numpy import load_file; R = load_file('whistle.safetensors')
    for k in ['engrams_0/embedding','engrams_1/embedding','stem/out/kernel','encoder/mhc_phi_res']: print(k, np.corrcoef(R[k].ravel(), S[k].ravel())[0,1])
    import pickle; pickle.dump((S, extra, cfg), open('wq.pkl', 'wb'))
    print('ok', len(S), extra['manifest'])
