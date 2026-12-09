"""Slow NumPy reference forward pass for qwen4exp (Qwen4-35B-A3B GGUF).

Follows llama.cpp's src/models/qwen4exp.cpp. Processes a whole token sequence from position 0
(no cache) and returns logits for every position, plus optional per-layer residual dumps.
Short contexts only (<= 2051 tokens), where QSA keeps every visible cell, i.e. dense attention.

usage: python tools/ref.py --prompt "..." [--dump out.npz] [--gen 8]
"""
import argparse, glob, os, sys, time
QSA_TOP = int(os.environ.get('QSA_TOP', '512'))
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, os.path.dirname(__file__))
from pytok import Tokenizer, chat_prompt

DEF_DIR = glob.glob(os.path.expanduser(
    '~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q4_K_XL'))


def silu(x): return x / (1.0 + np.exp(-x))
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Model:
    def __init__(self, d):
        files = sorted(glob.glob(os.path.join(d, '*.gguf')))
        self.readers = [GGUFReader(f) for f in files]
        self.t = {}
        for r in self.readers:
            for t in r.tensors:
                self.t[t.name] = t
        f = self.readers[0].fields
        g = lambda k: f['qwen4exp.' + k].contents()
        self.eps = g('attention.layer_norm_rms_epsilon')
        self.n_layer = g('block_count') - g('nextn_predict_layers')
        self.recr = g('attention.recurrent_layers')
        self.base = g('rope.freq_base')
        self.n_rot = g('rope.dimension_count')
        self.ple_layers = g('ple.layers')
        self.ple_mult = g('ple.layer_multipliers')
        self.ple_off = g('ple.head_offsets')
        self.ple_voc = g('ple.head_vocab_sizes')
        self.ple_eos = g('ple.eos_token_id')
        self.tok = Tokenizer(self.readers[0])

    def W(self, name):
        t = self.t[name]
        return dequantize(t.data, t.tensor_type).astype(np.float32)

    def Wexp(self, name, e):
        t = self.t[name]
        return dequantize(t.data[e], t.tensor_type).astype(np.float32)

    def rows(self, name, idx):
        t = self.t[name]
        return dequantize(t.data[np.asarray(idx)], t.tensor_type).astype(np.float32)

    # ---------------------------------------------------------------- pieces
    def rms(self, x, w=None):
        y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + self.eps).astype(np.float32)
        return y * w if w is not None else y

    def hc_mix(self, x, pre, with_inject=True):
        T = x.shape[0]
        wn = self.W(pre + 'norm.weight').reshape(4, 2048)
        xn = self.rms(x, wn).reshape(T, 8192)
        if with_inject:
            li = xn @ self.W(pre + 'down_inject.weight').T / 4.0
            lo, inj = li[:, :256], li[:, 256:260]
        else:
            lo, inj = xn @ self.W(pre + 'down.weight').T / 4.0, None
        gate = silu(lo) @ self.W(pre + 'up.weight').T
        mixed = (xn * sigmoid(gate)).reshape(T, 4, 2048).mean(axis=1)
        return mixed, inj

    @staticmethod
    def hc_combine(res, out, inj):
        return res + out[:, None, :] * (2.0 * sigmoid(inj))[:, :, None]

    def rope(self, x, pos):
        # neox rotation of the first n_rot dims; x [T, H, D]
        half = self.n_rot // 2
        inv = self.base ** (-np.arange(half, dtype=np.float64) * 2.0 / self.n_rot)
        ang = pos[:, None].astype(np.float64) * inv[None, :]
        c, s = np.cos(ang)[:, None, :].astype(np.float32), np.sin(ang)[:, None, :].astype(np.float32)
        x = x.copy()
        x0, x1 = x[..., :half].copy(), x[..., half:self.n_rot].copy()
        x[..., :half] = x0 * c - x1 * s
        x[..., half:self.n_rot] = x0 * s + x1 * c
        return x

    def gdn(self, cur, il):
        p = f'blk.{il}.'
        T = cur.shape[0]
        qkvz = cur @ self.W(p + 'attn_qkv_gate.weight').T
        qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
        ba = cur @ self.W(p + 'ssm_beta_alpha.weight').T
        beta = sigmoid(ba[:, :32])
        g = softplus(ba[:, 32:] + self.W(p + 'ssm_dt.bias')) * self.W(p + 'ssm_a')
        cw = self.W(p + 'ssm_conv1d.weight')  # (8192, 4)
        xp = np.concatenate([np.zeros((3, 8192), np.float32), qkv], 0)
        conv = sum(cw[:, k][None, :] * xp[k:k + T] for k in range(4))
        conv = silu(conv)
        q = conv[:, :2048].reshape(T, 16, 128)
        k = conv[:, 2048:4096].reshape(T, 16, 128)
        v = conv[:, 4096:].reshape(T, 32, 128)
        l2 = lambda a: a / np.sqrt(np.sum(a * a, -1, keepdims=True) + self.eps)
        q = l2(q) / np.sqrt(128.0)
        k = l2(k)
        S = np.zeros((32, 128, 128), np.float32)  # S[h, j(value), i(key)]
        o = np.zeros((T, 32, 128), np.float32)
        kh = np.arange(32) % 16
        for t in range(T):
            S *= np.exp(g[t])[:, None, None]
            kk = k[t, kh]  # [32,128]
            sk = np.einsum('hji,hi->hj', S, kk)
            d = (v[t] - sk) * beta[t][:, None]
            S += d[:, :, None] * kk[:, None, :]
            o[t] = np.einsum('hji,hi->hj', S, q[t, kh])
        o = self.rms(o, self.W(p + 'ssm_norm.weight')) * sigmoid(z.reshape(T, 32, 128))
        return o.reshape(T, 4096) @ self.W(p + 'ssm_out.weight').T

    def attn(self, cur, il, pos):
        p = f'blk.{il}.'
        T = cur.shape[0]
        qf = (cur @ self.W(p + 'attn_q.weight').T).reshape(T, 16, 512)
        q, gate = qf[:, :, :256], qf[:, :, 256:]
        q = self.rms(q, self.W(p + 'attn_q_norm.weight'))
        k = self.rms((cur @ self.W(p + 'attn_k.weight').T).reshape(T, 2, 256), self.W(p + 'attn_k_norm.weight'))
        v = (cur @ self.W(p + 'attn_v.weight').T).reshape(T, 2, 256)
        q, k = self.rope(q, pos), self.rope(k, pos)
        out = np.zeros((T, 16, 256), np.float32)
        mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
        if p + 'indexer.k_proj.weight' in self.t:
            # QSA: per query keep the top QSA_TOP blocks of 4 cells (by the indexer) plus the incomplete tail
            kraw = cur @ self.W(p + 'indexer.k_proj.weight').T
            npool = T // 4
            pooled = kraw[:npool * 4].reshape(npool, 4, 128).mean(1)
            pooled = self.rope(self.rms(pooled, self.W(p + 'indexer.k_norm.weight'))[:, None, :], pos[:npool * 4:4])[:, 0]
            qi = self.rope(self.rms((cur @ self.W(p + 'indexer.q_proj.weight').T).reshape(T, 4, 128), self.W(p + 'indexer.q_norm.weight')), pos)
            for t in range(T):
                nvis = (t + 1) // 4
                if nvis <= QSA_TOP: continue
                sc = np.maximum(qi[t] @ pooled[:nvis].T, 0).sum(0) / np.sqrt(128.0)
                keep = np.argsort(-sc, kind='stable')[:QSA_TOP]
                allowed = np.zeros(T, bool)
                for j in keep: allowed[4 * j:4 * j + 4] = True
                allowed[4 * nvis:t + 1] = True
                mask[t, ~allowed] = -np.inf
        for h in range(16):
            kv = h // 8
            s = q[:, h] @ k[:, kv].T / 16.0 + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            out[:, h] = s @ v[:, kv]
        out = out * sigmoid(gate)
        return out.reshape(T, 4096) @ self.W(p + 'attn_output.weight').T

    def moe(self, x, il):
        p = f'blk.{il}.'
        T = x.shape[0]
        logits = x @ self.W(p + 'ffn_gate_inp.weight').T
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind='stable')[:, :8]
        out = np.zeros((T, 2048), np.float32)
        for t in range(T):
            w = pr[t, top[t]]
            w = w / max(w.sum(), 6.103515625e-5)
            for e, we in zip(top[t], w):
                gt = self.Wexp(p + 'ffn_gate_exps.weight', e) @ x[t]
                up = self.Wexp(p + 'ffn_up_exps.weight', e) @ x[t]
                out[t] += we * (self.Wexp(p + 'ffn_down_exps.weight', e) @ (silu(gt) * up))
        hs = silu(x @ self.W(p + 'ffn_gate_shexp.weight').T) * (x @ self.W(p + 'ffn_up_shexp.weight').T)
        hs = hs @ self.W(p + 'ffn_down_shexp.weight').T
        sg = sigmoid(x @ self.W(p + 'ffn_gate_inp_shexp.weight'))
        return out + hs * sg[:, None], top

    def ple_rows(self, toks):
        M = (1 << 64) - 1
        rows = []
        for i, t in enumerate(toks):
            ctx, cut = [t], False
            for s in (1, 2):
                pt = toks[i - s] if i - s >= 0 else -1
                cut = cut or pt < 0 or pt == self.ple_eos
                ctx.append(self.ple_eos if cut else pt)
            r = []
            for n in (2, 3):
                mixed = (ctx[0] * self.ple_mult[0]) & M
                for j in range(1, n):
                    mixed ^= (ctx[j] * self.ple_mult[j]) & M
                for g in range(8):
                    h = (n - 2) * 8 + g
                    r.append(mixed % self.ple_voc[h] + self.ple_off[h])
            rows.append(r)
        return np.array(rows, np.int64)

    def ple(self, res, emb, il):
        p = f'blk.{il}.'
        T = res.shape[0]
        key = (emb @ self.W(p + 'ple_key.weight').T).reshape(T, 4, 2048)
        val = emb @ self.W(p + 'ple_value.weight').T
        key = self.rms(key, self.W(p + 'ple_norm_key.weight').reshape(4, 2048))
        qry = self.rms(res, self.W(p + 'ple_norm_query.weight').reshape(4, 2048))
        s = np.sum(key * qry, -1) / np.sqrt(2048.0)  # [T,4]
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = val[:, None, :] * gate[:, :, None]  # [T,4,2048]
        nrm = self.rms(gated, self.W(p + 'ple_norm_conv.weight').reshape(4, 2048)).reshape(T, 8192)
        w = self.W(p + 'ple_conv1d.weight')  # (8192, 4)
        pad = np.concatenate([np.zeros((9, 8192), np.float32), nrm], 0)
        conv = sum(w[:, k][None, :] * pad[9 - (3 - k) * 3: 9 - (3 - k) * 3 + T] for k in range(4))
        conv = silu(conv).reshape(T, 4, 2048)
        return res + gated + conv

    def forward(self, toks, dump=None):
        T = len(toks)
        pos = np.arange(T)
        x = self.rows('token_embd.weight', toks)
        res = np.repeat(x[:, None, :], 4, axis=1)
        emb = self.rows('per_layer_token_embd.weight', self.ple_rows(toks).reshape(-1)).reshape(T, 2048)
        for il in range(self.n_layer):
            t0 = time.time()
            if il in self.ple_layers:
                res = self.ple(res, emb, il)
            cur, inj = self.hc_mix(res, f'blk.{il}.hc_attn_')
            cur = self.gdn(cur, il) if self.recr[il] else self.attn(cur, il, pos)
            res = self.hc_combine(res, cur, inj)
            cur, inj = self.hc_mix(res, f'blk.{il}.hc_ffn_')
            cur, top = self.moe(cur, il)
            res = self.hc_combine(res, cur, inj)
            if dump is not None:
                dump[f'res{il}'] = res.copy()
                dump[f'top{il}'] = top
            print(f'  layer {il:2d} {"gdn " if self.recr[il] else "attn"} {time.time() - t0:5.2f}s', file=sys.stderr)
        h, _ = self.hc_mix(res, 'output_hc_', with_inject=False)
        return h @ self.W('output.weight').T, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=DEF_DIR[0] if DEF_DIR else None)
    ap.add_argument('--prompt', default='The capital of France is')
    ap.add_argument('--chat', action='store_true')
    ap.add_argument('--gen', type=int, default=0)
    ap.add_argument('--dump')
    a = ap.parse_args()
    m = Model(a.model)
    text = chat_prompt(a.prompt) if a.chat else a.prompt
    toks = m.tok.encode(text)
    print('tokens:', toks)
    dump = {} if a.dump else None
    for step in range(max(1, a.gen)):
        logits, _ = m.forward(toks, dump if step == 0 else None)
        last = logits[-1]
        top = np.argsort(-last)[:5]
        print('top5:', [(int(i), repr(m.tok.decode([int(i)])), round(float(last[i]), 3)) for i in top])
        if step == 0 and dump is not None:
            dump['tokens'] = np.array(toks)
            dump['logits'] = logits
            np.savez(a.dump, **dump)
        toks = toks + [int(top[0])]
        print('text so far:', repr(m.tok.decode(toks)))


if __name__ == '__main__':
    main()
