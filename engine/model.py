"""GGUF model access for the Qwen4-35B-A3B engine (Linux and a-Shell).

Weights are never loaded wholesale: a tensor is a (file, offset, nbytes,
type, dims) record. Dense tensors are read once into RAM (they are the
"resident" set of the 8 GB expert-stream plan); routed experts are read per
token with pread from the main file, the Engram rows from the second file.
"""
import mmap
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ashell"))
sys.path.insert(0, os.path.dirname(HERE))      # on the iPad gguf_ref.py sits next to engine/
import gguf_ref  # noqa: E402
from ggufq import quants as gq  # noqa: E402
from ggufq.constants import GGMLQuantizationType as QT  # noqa: E402

F_NOCACHE = 48


def read_header(path):
    size = os.path.getsize(path)
    want = 16 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(min(want, size))
            try:
                return gguf_ref.parse(buf, size)
            except gguf_ref.Truncated:
                want *= 2


def kv_list(h, key):
    v = h["kv"][key]
    return v["items"] if isinstance(v, dict) else v


class Tensor:
    __slots__ = ("name", "dims", "type", "type_id", "offset", "nbytes", "file")

    def __init__(self, t, data_offset, file):
        self.name, self.dims, self.type, self.type_id = t["name"], t["dims"], t["type"], t["type_id"]
        self.offset = data_offset + t["offset"]
        self.nbytes = t["nbytes"]
        self.file = file

    @property
    def rows(self):
        n = 1
        for d in self.dims[1:]:
            n *= d
        return n

    @property
    def row_bytes(self):
        return self.nbytes // self.rows


def row_bytes(type_id, cols):
    bs, ts = gq.GGML_QUANT_SIZES[QT(type_id)]
    return cols // bs * ts


def _kscales(sc):
    lo, mid, hi = sc[:, 0:4], sc[:, 4:8], sc[:, 8:12]
    scales = np.concatenate([lo & 63, (hi & 15) | ((lo >> 6) << 4)], axis=1).astype(np.float32)
    mins = np.concatenate([mid & 63, (hi >> 4) | ((mid >> 6) << 4)], axis=1).astype(np.float32)
    return scales, mins


def _dq_q4_k(a):
    nb = a.shape[0]
    d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = a[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales, mins = _kscales(a[:, 4:16])
    qs = a[:, 16:144].reshape(nb, 4, 1, 32)
    q = ((qs >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)) & 15).reshape(nb, 8, 32).astype(np.float32)
    return (d[:, :, None] * scales[:, :, None] * q - dmin[:, :, None] * mins[:, :, None]).reshape(nb, 256)


def _dq_q5_k(a):
    nb = a.shape[0]
    d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = a[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales, mins = _kscales(a[:, 4:16])
    qh = a[:, 16:48].reshape(nb, 1, 32)
    qs = a[:, 48:176].reshape(nb, 4, 1, 32)
    ql = ((qs >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)) & 15).reshape(nb, 8, 32)
    hb = (qh >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)) & 1
    q = (ql | (hb << 4)).astype(np.float32)
    return (d[:, :, None] * scales[:, :, None] * q - dmin[:, :, None] * mins[:, :, None]).reshape(nb, 256)


# gguf-py's Q4_K/Q5_K paths run at ~6 MB/s; these give identical values much faster
# (checked bit for bit in tests/test_engine.py).
_FAST = {12: (_dq_q4_k, 144), 13: (_dq_q5_k, 176)}


def dequant(raw, type_id, cols):
    """raw: uint8 buffer holding whole rows -> float32 [rows, cols]."""
    a = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
    if type_id in _FAST:
        f, bb = _FAST[type_id]
        return f(a.reshape(-1, bb)).reshape(-1, cols)
    rb = row_bytes(type_id, cols)
    return gq.dequantize(a.reshape(-1, rb), QT(type_id)).reshape(-1, cols).astype(np.float32, copy=False)


def dequant_reference(raw, type_id, cols):
    """gguf-py only (the oracle for the fast paths and the Metal kernels)."""
    a = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
    return gq.dequantize(a.reshape(-1, row_bytes(type_id, cols)), QT(type_id)).reshape(-1, cols)


class GGUFFile:
    def __init__(self, path, nocache=False):
        self.path = path
        self.h = read_header(path)
        self.size = os.path.getsize(path)
        self.fd = os.open(path, os.O_RDONLY)
        if nocache and os.uname().sysname == "Darwin":
            import fcntl
            fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.tensors = {t["name"]: Tensor(t, self.h["data_offset"], self) for t in self.h["tensors"]}

    def pread(self, offset, n):
        out = bytearray(n)
        view = memoryview(out)
        got = 0
        while got < n:
            k = os.preadv(self.fd, [view[got:]], offset + got)
            if k <= 0:
                raise IOError(f"short read at {offset + got}")
            got += k
        return out


class Qwen4Model:
    """Hyperparameters and tensor table of a qwen4exp checkpoint (split 1 + Engram split)."""

    def __init__(self, main_path, engram_path, nocache=False):
        self.main = GGUFFile(main_path, nocache)
        self.engram = GGUFFile(engram_path, nocache)
        kv = self.main.h["kv"]
        A = "qwen4exp."
        if kv.get("general.architecture") != "qwen4exp":
            raise ValueError("not a qwen4exp GGUF")
        g = lambda k: kv[A + k]  # noqa: E731
        self.n_block = g("block_count")
        self.n_layer = self.n_block - g("nextn_predict_layers")
        self.n_embd = g("embedding_length")
        self.hc = g("hyper_connection.count")
        self.hc_rank = g("hyper_connection.low_rank")
        self.n_head = g("attention.head_count")
        self.n_head_kv = g("attention.head_count_kv")
        self.head_dim = g("attention.key_length")
        self.n_rot = g("rope.dimension_count")
        self.rope_base = g("rope.freq_base")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.n_expert = g("expert_count")
        self.n_expert_used = g("expert_used_count")
        self.n_ff_exp = g("expert_feed_forward_length")
        self.conv_kernel = g("ssm.conv_kernel")
        self.ssm_dk = g("ssm.state_size")
        self.ssm_nk = g("ssm.group_count")
        self.ssm_nv = g("ssm.time_step_rank")
        self.ssm_inner = g("ssm.inner_size")
        self.ssm_dv = self.ssm_inner // self.ssm_nv
        self.recurrent = [bool(x) for x in kv_list(self.main.h, A + "attention.recurrent_layers")][: self.n_layer]
        self.ple_layer = kv_list(self.main.h, A + "ple.layers")[0]
        self.ple_ngram = g("ple.ngram_size")
        self.ple_per = g("ple.heads_per_ngram")
        self.ple_heads = (self.ple_ngram - 1) * self.ple_per
        self.ple_eos = g("ple.eos_token_id")
        self.ple_mult = kv_list(self.main.h, A + "ple.layer_multipliers")
        self.ple_offs = kv_list(self.main.h, A + "ple.head_offsets")
        self.ple_vocab = kv_list(self.main.h, A + "ple.head_vocab_sizes")
        self.ple_conv_kernel = g("ple.conv_kernel")
        self.ple_dim = g("embedding_length_per_layer_input")
        self.expert_weights_scale = kv.get(A + "expert_weights_scale", 0.0)
        self.t = dict(self.main.tensors)
        self.t.update(self.engram.tensors)
        self.vocab = self.t["token_embd.weight"].dims[1]
        tok = self.main.h["kv"].get("tokenizer.ggml.tokens")
        self.tokens = None if tok is None else tok  # head only; full vocab via load_vocab()

    def tensor(self, name):
        return self.t[name]

    def read(self, name):
        t = self.t[name]
        return t.file.pread(t.offset, t.nbytes)

    def load_f32(self, name):
        t = self.t[name]
        return dequant(np.frombuffer(self.read(name), np.uint8), t.type_id, t.dims[0]).reshape(t.dims[::-1]).squeeze()

    def engram_rows(self, rows):
        """Raw IQ4_NL bytes of the given Engram rows (pread, 72 B each)."""
        t = self.t["per_layer_token_embd.weight"]
        rb = t.row_bytes
        return [t.file.pread(t.offset + r * rb, rb) for r in rows]

    def ple_rows_for(self, ctx):
        """ctx = [t, t-1, ..., t-n+1] after EOS handling. Port of llama.cpp set_input."""
        rows = []
        for n in range(2, self.ple_ngram + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & 0xFFFFFFFFFFFFFFFF
            for gi in range(self.ple_per):
                hh = (n - 2) * self.ple_per + gi
                rows.append(mixed % self.ple_vocab[hh] + self.ple_offs[hh])
        return rows

    def ple_context(self, history, tok):
        """history: previous tokens of the sequence (oldest first)."""
        ctx = [tok]
        cut = False
        for s in range(1, self.ple_ngram):
            t = history[-s] if len(history) >= s else -1
            t = -1 if cut else t
            cut = cut or t < 0 or t == self.ple_eos
            ctx.append(self.ple_eos if cut else t)
        return ctx

    def load_vocab(self):
        """Full token strings (reads the tokenizer KV from the header)."""
        h = self.main.h
        a, b, _ = h["kv_spans"]["tokenizer.ggml.tokens"]
        with open(self.main.path, "rb") as f:
            f.seek(a)
            buf = f.read(b - a)
        r = gguf_ref.Reader(buf)
        r.s(); r.u("<I"); r.u("<I")
        n = r.u("<Q")
        return [r.s() for _ in range(n)]


_BYTE_DECODER = None


def detokenize(vocab, ids):
    """GPT-2 byte-level BPE decode."""
    global _BYTE_DECODER
    if _BYTE_DECODER is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BYTE_DECODER = {chr(c): b for b, c in zip(bs, cs)}
    out = bytearray()
    for i in ids:
        for ch in vocab[i]:
            out.append(_BYTE_DECODER.get(ch, ord("?")))
    return out.decode("utf-8", errors="replace")
