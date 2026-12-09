"""NumPy reference for RadixArk's DFlash2 draft of Qwen4-35B-A3B (sglang models/dflash.py, DFlash2DraftModel).

Reads a token file (--save-tokens) and the engine's context captures for it (MYNF_CAPLAYERS=19,23,27,31,35
MYNF_CAPDUMP=...), runs the draft for a block anchored at each position and reports how many of its 7 proposals
match the target's own greedy continuation.

usage: python tools/dflash_ref.py TOKENS CAPTURES [--every k] [--out ref.npz]
"""
import argparse, glob, json, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ref import Model, DEF_DIR

DRAFT_DIR = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/*'))


def load_safetensors(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        mm = np.memmap(path, dtype=np.uint8, mode='r')
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            a, b = v['data_offsets']
            raw = mm[base + a: base + b]
            assert v['dtype'] == 'BF16', v['dtype']
            u = raw.view(np.uint16).astype(np.uint32) << 16
            out[k] = u.view(np.float32).reshape(v['shape'])
        return out


def rms(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps).astype(np.float32) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, pos, theta=1e7):
    # x [T, H, 128], neox halves
    d = x.shape[-1]
    inv = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def grouped_conv(x, coef, base, block_size=8):
    # x [T, 2048] (T a whole number of blocks), coef [T, taps, 128] (delta), base [taps, 2048]
    T = x.shape[0]
    taps = base.shape[0]
    k = base[None] + np.repeat(coef, 16, axis=-1)   # [T, taps, 2048]
    out = k[:, 0] * x
    pos = np.arange(T) % block_size
    for t in range(1, taps):
        sh = np.zeros_like(x)
        sh[t:] = x[:-t]
        sh[pos < t] = 0
        out = out + k[:, t] * sh
    return out


class Draft:
    def __init__(self, target):
        self.w = load_safetensors(os.path.join(DRAFT_DIR[0], 'model.safetensors'))
        self.cfg = json.load(open(os.path.join(DRAFT_DIR[0], 'config.json')))
        self.L = self.cfg['num_hidden_layers']
        self.tgt = target
        cache = '/private/tmp/claude-501/s/224389836683/scratchpad/output_f16.npy'
        if os.path.exists(cache):
            self.head = np.load(cache, mmap_mode='r')
        else:
            t0 = time.time()
            self.head = target.W('output.weight').astype(np.float16)
            np.save(cache, self.head)
            print(f'head dequant {time.time() - t0:.1f}s', file=sys.stderr)
        self.mask_id = self.cfg['dflash_config']['mask_token_id']

    def embed(self, ids):
        return self.tgt.rows('token_embd.weight', ids)

    def context(self, cap):
        # cap [T, 5, 2048] -> normalized context rows [T, 2048]
        w = self.w
        return rms(cap.reshape(cap.shape[0], -1) @ w['fc.weight'].T, w['hidden_norm.weight'])

    def ctx_kv(self, ctx, pos):
        out = []
        for i in range(self.L):
            p = f'layers.{i}.self_attn.'
            k = (ctx @ self.w[p + 'k_proj.weight'].T).reshape(-1, 2, 128)
            v = (ctx @ self.w[p + 'v_proj.weight'].T).reshape(-1, 2, 128)
            k = rope(rms(k, self.w[p + 'k_norm.weight']), pos)
            out.append((k, v))
        return out

    def block(self, anchor, p0, kv):
        """Run one block anchored at position p0 (anchor token), context kv for positions < p0. Returns final hidden [8, 2048]."""
        w = self.w
        x = self.embed([anchor] + [self.mask_id] * 7)
        pos = np.arange(p0, p0 + 8)
        residual = x
        h = None
        for i in range(self.L):
            p = f'layers.{i}.'
            if i == 0:
                hn = rms(residual, w[p + 'input_layernorm.weight'])
            else:
                residual = residual + h
                hn = rms(residual, w[p + 'input_layernorm.weight'])
            # attention conv prepare
            pr = (hn @ w[p + 'attention_conv.kernel_projection.weight'].T).reshape(8, 2, 2, 128)
            a_in = grouped_conv(hn, pr[:, 0], w[p + 'attention_conv.base_kernel'][0])
            q = (a_in @ w[p + 'self_attn.q_proj.weight'].T).reshape(8, 16, 128)
            k = (a_in @ w[p + 'self_attn.k_proj.weight'].T).reshape(8, 2, 128)
            v = (a_in @ w[p + 'self_attn.v_proj.weight'].T).reshape(8, 2, 128)
            q = rope(rms(q, w[p + 'self_attn.q_norm.weight']), pos)
            k = rope(rms(k, w[p + 'self_attn.k_norm.weight']), pos)
            kc, vc = kv[i]
            lo = max(0, p0 - 2047)   # sliding window of 2048: row r (position p0 + r) sees positions >= p0 + r - 2047
            K = np.concatenate([kc[lo:], k], 0)   # [n, 2, 128]
            V = np.concatenate([vc[lo:], v], 0)
            n_ctx = kc[lo:].shape[0]
            kpos = np.concatenate([np.arange(lo, p0), pos])
            o = np.zeros((8, 16, 128), np.float32)
            for hq in range(16):
                g = hq // 8
                s = (K[:, g] @ q[:, hq].T).T / np.sqrt(128.0)   # [8, n]
                for r in range(8):
                    s[r, n_ctx + r + 1:] = -np.inf
                    s[r, kpos < p0 + r - 2047] = -np.inf
                s = s - s.max(-1, keepdims=True)
                e = np.exp(s)
                e /= e.sum(-1, keepdims=True)
                o[:, hq] = e @ V[:, g]
            ao = o.reshape(8, 2048) @ w[p + 'self_attn.o_proj.weight'].T
            ao = grouped_conv(ao, pr[:, 1], w[p + 'attention_conv.base_kernel'][1])
            residual = residual + ao
            hn = rms(residual, w[p + 'post_attention_layernorm.weight'])
            pm = (hn @ w[p + 'mlp_conv.kernel_projection.weight'].T).reshape(8, 2, 2, 128)
            m_in = grouped_conv(hn, pm[:, 0], w[p + 'mlp_conv.base_kernel'][0])
            m = silu(m_in @ w[p + 'mlp.gate_proj.weight'].T) * (m_in @ w[p + 'mlp.up_proj.weight'].T)
            m = m @ w[p + 'mlp.down_proj.weight'].T
            h = grouped_conv(m, pm[:, 1], w[p + 'mlp_conv.base_kernel'][1])
        residual = residual + h
        return rms(residual, w['norm.weight'])

    def propose(self, hid, anchor, top_k=16):
        """hid [8, 2048] final hidden; rows 1..7 propose. Returns (selector path, plain argmax path, details)."""
        w = self.w
        hs = hid[1:]
        logits = hs @ self.head.T.astype(np.float32) if False else (self.head @ hs.T).T.astype(np.float32)
        cand = np.argsort(-logits, axis=-1)[:, :top_k]
        unary = np.take_along_axis(logits, cand, -1)
        proj = hs @ w['candidate_selector.hidden_projection.weight'].T   # [7, 256]
        A = w['candidate_selector.predecessor_codebook']
        Bt = w['candidate_selector.successor_codebook']
        n = hs.shape[0]
        scores = np.zeros((n, top_k, top_k), np.float32)
        for e in range(n):
            preds = np.full(top_k, anchor) if e == 0 else cand[e - 1]
            scores[e] = unary[e][None, :] + (A[preds] * proj[e][None, :]) @ Bt[cand[e]].T
        idx = int(np.argmax(scores[0, 0]))
        path = [idx]
        for e in range(1, n):
            idx = int(np.argmax(scores[e, idx]))
            path.append(idx)
        toks = [int(cand[e, path[e]]) for e in range(n)]
        return toks, [int(c) for c in cand[:, 0]], scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tokens')
    ap.add_argument('caps')
    ap.add_argument('--every', type=int, default=8)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--out')
    a = ap.parse_args()
    toks = np.fromfile(a.tokens, dtype=np.int32)
    cap = np.fromfile(a.caps, dtype=np.float32).reshape(len(toks), 5, 2048)
    tgt = Model(DEF_DIR[0])
    d = Draft(tgt)
    t0 = time.time()
    ctx = d.context(cap)
    kv = d.ctx_kv(ctx, np.arange(len(toks)))
    print(f'context {time.time() - t0:.1f}s', file=sys.stderr)
    start = a.start or 1
    acc_sel, acc_arg, n = 0, 0, 0
    dump = {}
    for p in range(start, len(toks) - 8, a.every):
        kvp = [(k[:p], v[:p]) for k, v in kv]
        hid = d.block(int(toks[p]), p, kvp)
        sel, arg, sc = d.propose(hid, int(toks[p]))
        truth = [int(t) for t in toks[p + 1: p + 8]]
        def run(x):
            r = 0
            while r < 7 and x[r] == truth[r]:
                r += 1
            return r
        acc_sel += run(sel); acc_arg += run(arg); n += 1
        print(f'p={p:4d} sel {run(sel)} arg {run(arg)}  {tgt.tok.decode(truth)!r} | {tgt.tok.decode(sel)!r}')
        if a.out and 'hid' not in dump:
            dump = {'p': p, 'hid': hid, 'sel': np.array(sel), 'scores': sc}
    print(f'blocks {n}: selector {acc_sel / n:.2f} accepted/block, argmax {acc_arg / n:.2f}')
    if a.out:
        np.savez(a.out, **dump)


if __name__ == '__main__':
    main()
