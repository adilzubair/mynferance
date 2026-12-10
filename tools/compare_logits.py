"""Compare mynf's logits (--dump-logits, float32) with tools/ref.py's (--dump, .npz) for the same prompt.

usage: python tools/compare_logits.py mynf.bin ref.npz
"""
import sys

import numpy as np


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip())
    ref = np.load(sys.argv[2])['logits'].astype(np.float64)
    got = np.fromfile(sys.argv[1], dtype=np.float32).astype(np.float64)
    if got.size != ref.size:
        sys.exit(f'size mismatch: {got.size} logits from mynf, {ref.size} from the reference (same prompt?)')
    got = got.reshape(ref.shape)
    lp, lq = log_softmax(ref), log_softmax(got)
    kl = (np.exp(lp) * (lp - lq)).sum(-1)
    rel = np.abs(got - ref).max(-1) / np.abs(ref).max(-1)
    agree = (got.argmax(-1) == ref.argmax(-1)).mean()
    print(f'positions:          {ref.shape[0]}')
    print(f'top token agrees:   {agree:.2%}')
    for i in np.flatnonzero(got.argmax(-1) != ref.argmax(-1)):   # a disagreement within rounding is a tie, not a bug
        a, b = int(ref[i].argmax()), int(got[i].argmax())
        print(f'  position {i}: reference picks {a}, mynf {b}; reference margin {ref[i, a] - ref[i, b]:.4f}')
    print(f'max relative error: {rel.max():.2e} (mean {rel.mean():.2e})')
    print(f'KL(ref || mynf):    mean {kl.mean():.2e}, max {kl.max():.2e}')


if __name__ == '__main__':
    main()
