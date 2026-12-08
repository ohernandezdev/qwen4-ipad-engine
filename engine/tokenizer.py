"""Qwen4 byte-level BPE tokenizer (pure Python), read from the GGUF header.

Matches llama.cpp for tokenizer.ggml.pre = "qwen4": the QWEN35 pre-tokenizer
regex, ignore_merges (a pre-token that is itself a vocabulary entry is emitted
as is), and special-token parsing for control / user-defined tokens (the way
llama-server tokenizes rendered chat templates). Checked against
llama-tokenize in tests/test_tokenizer.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ashell"))
import gguf_ref  # noqa: E402

try:                                   # the real \p{L}/\p{M}/\p{N} classes if the module exists
    import regex as _re
    PAT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
           r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    UNICODE_CLASSES = True
except ImportError:                    # stdlib approximation: letters = [^\W\d_], numbers = \d, no \p{M}
    import re as _re
    PAT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|(?:[^\r\n\w]|_)?[^\W\d_]+|\d"
           r"| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    UNICODE_CLASSES = False


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _read_array(path, h, key):
    a, b, _ = h["kv_spans"][key]
    with open(path, "rb") as f:
        f.seek(a)
        buf = f.read(b - a)
    r = gguf_ref.Reader(buf)
    r.s()
    r.u("<I")
    et = r.u("<I")
    n = r.u("<Q")
    return [r.value(et) for _ in range(n)]


class Tokenizer:
    def __init__(self, gguf_path):
        h = gguf_ref.parse(_read_header(gguf_path))
        kv = h["kv"]
        self.tokens = _read_array(gguf_path, h, "tokenizer.ggml.tokens")
        types = _read_array(gguf_path, h, "tokenizer.ggml.token_type")
        merges = _read_array(gguf_path, h, "tokenizer.ggml.merges")
        self.ranks = {tuple(m.split(" ", 1)): i for i, m in enumerate(merges)}
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.eos = kv.get("tokenizer.ggml.eos_token_id")
        self.ignore_merges = kv.get("tokenizer.ggml.pre") == "qwen4"
        self.special = sorted((t for t, ty in zip(self.tokens, types) if ty in (3, 4)), key=len, reverse=True)
        self.special_set = set(self.special)
        self._split_special = _re.compile("(" + "|".join(_re.escape(t) for t in self.special) + ")") if self.special else None
        self._pat = _re.compile(PAT)
        self.byte_enc = bytes_to_unicode()
        self.byte_dec = {v: k for k, v in self.byte_enc.items()}
        self._cache = {}

    # ------------------------------------------------------------- encode
    def _bpe(self, word):
        if word in self._cache:
            return self._cache[word]
        if self.ignore_merges and word in self.vocab:
            out = [self.vocab[word]]
        else:
            parts = list(word)
            while len(parts) > 1:
                best = None
                for i in range(len(parts) - 1):
                    r = self.ranks.get((parts[i], parts[i + 1]))
                    if r is not None and (best is None or r < best[0]):
                        best = (r, i)
                if best is None:
                    break
                i = best[1]
                parts[i:i + 2] = [parts[i] + parts[i + 1]]
            out = [self.vocab[p] for p in parts]
        self._cache[word] = out
        return out

    def encode(self, text, special=True):
        ids = []
        chunks = self._split_special.split(text) if (special and self._split_special) else [text]
        for ch in chunks:
            if not ch:
                continue
            if special and ch in self.special_set:
                ids.append(self.vocab[ch])
                continue
            for piece in self._pat.findall(ch):
                word = "".join(self.byte_enc[b] for b in piece.encode("utf-8"))
                ids.extend(self._bpe(word))
        return ids

    # ------------------------------------------------------------- decode
    def token_bytes(self, i):
        t = self.tokens[i]
        if t in self.special_set:
            return t.encode("utf-8")
        return bytes(self.byte_dec.get(c, ord("?")) for c in t)

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")


def _read_header(path):
    size = os.path.getsize(path)
    want = 16 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(min(want, size))
            try:
                gguf_ref.parse(buf)
                return buf
            except gguf_ref.Truncated:
                want *= 2


def render_chat(messages, effort="off"):
    """Qwen4 chat template (tokenizer.chat_template) for system/user/assistant text messages, no tools."""
    out = ["<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n"]
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", None))
        if role in ("system", "user"):
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "assistant":
            out.append(f"<|im_start|>assistant\n<think></think>{content.strip()}<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
    return "".join(out)
