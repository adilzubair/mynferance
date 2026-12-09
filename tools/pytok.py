"""Reference byte-level BPE tokenizer for the Qwen4 GGUF (used to cross-check the C++ tokenizer)."""
import regex

PAT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tokenizer:
    def __init__(self, reader):
        f = reader.fields
        self.tokens = f['tokenizer.ggml.tokens'].contents()
        self.types = f['tokenizer.ggml.token_type'].contents()
        merges = f['tokenizer.ggml.merges'].contents()
        self.ranks = {tuple(m.split(' ', 1)): i for i, m in enumerate(merges)}
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.special = sorted([t for t, ty in zip(self.tokens, self.types) if ty == 3], key=len, reverse=True)
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.pat = regex.compile(PAT)
        self.sp_pat = regex.compile('(' + '|'.join(regex.escape(s) for s in self.special) + ')')

    def _bpe(self, piece):
        word = list(piece)
        while len(word) > 1:
            best = None
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            word = word[:i] + [word[i] + word[i + 1]] + word[i + 2:]
        return [self.vocab[w] for w in word]

    def encode(self, text):
        ids = []
        for part in self.sp_pat.split(text):
            if not part:
                continue
            if part in self.vocab and self.types[self.vocab[part]] == 3:
                ids.append(self.vocab[part])
                continue
            for m in self.pat.findall(part):
                ids += self._bpe(''.join(self.b2u[b] for b in m.encode('utf-8')))
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            t = self.tokens[i]
            if self.types[i] == 3:
                out += t.encode('utf-8')
            else:
                out += bytes(self.u2b[c] for c in t)
        return out.decode('utf-8', errors='replace')


def chat_prompt(user, think=False):
    effort = 'high' if think else 'off'
    s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
    if not think:
        s += "</think>"
    return s
