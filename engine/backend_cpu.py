"""CPU backend: gguf-py dequantization + numpy matmuls. This is the reference
path used on Linux to validate the forward pass against llama.cpp, and the
oracle the Metal backend is checked against on the iPad."""
import time

import numpy as np

from model import dequant


# ggml CPU vec_dot activation types: K/IQ-quant weights see Q8_K activations
# (256-value blocks), Q8_0/IQ4_NL see Q8_0 (32), BF16 sees BF16, F32 sees F32.
_ACT = {12: 256, 13: 256, 16: 256, 17: 256, 19: 256, 29: 256, 8: 32, 20: 32}


def emulate_act_quant(X, type_id):
    """Round activations the way llama.cpp's CPU backend does before a dot product."""
    if type_id == 30:
        return ((X.astype(np.float32).view(np.uint32) + 0x8000) & 0xFFFF0000).view(np.float32)
    bs = _ACT.get(type_id)
    if bs is None or X.shape[1] % bs:
        return X
    b = X.reshape(-1, bs)
    amax = np.abs(b).max(axis=1, keepdims=True)
    d = np.where(amax == 0, 1.0, amax / 127.0)
    return (np.round(b / d) * d).reshape(X.shape).astype(np.float32)


class CPUBackend:
    def __init__(self, model, cache_bytes=8 << 30, f32=False, emulate_ggml=False):
        self.m = model
        self.f32 = f32
        self.emulate = emulate_ggml
        self.cache = {}
        self.cache_bytes = cache_bytes
        self.used = 0
        self.stats = {"expert_bytes": 0, "expert_s": 0.0, "dequant_s": 0.0, "mm_s": 0.0}

    def _weight(self, name):
        w = self.cache.get(name)
        if w is not None:
            return w
        t = self.m.tensor(name)
        t0 = time.perf_counter()
        w = dequant(np.frombuffer(self.m.read(name), np.uint8), t.type_id, t.dims[0])
        if not self.f32:
            w = w.astype(np.float16)
        self.stats["dequant_s"] += time.perf_counter() - t0
        if self.used + w.nbytes <= self.cache_bytes:
            self.cache[name] = w
            self.used += w.nbytes
        return w

    @staticmethod
    def _matmul(w, X, chunk=16384):
        if w.dtype == np.float32:
            return X @ w.T
        out = np.empty((X.shape[0], w.shape[0]), np.float32)
        for i in range(0, w.shape[0], chunk):
            out[:, i:i + chunk] = X @ w[i:i + chunk].astype(np.float32).T
        return out

    def mm(self, name, X):
        w = self._weight(name)
        t0 = time.perf_counter()
        X = np.asarray(X, np.float32)
        if self.emulate:
            X = emulate_act_quant(X, self.m.tensor(name).type_id)
        y = self._matmul(w, X)
        self.stats["mm_s"] += time.perf_counter() - t0
        return y

    def embed(self, tokens):
        t = self.m.tensor("token_embd.weight")
        rb = t.row_bytes
        rows = [t.file.pread(t.offset + tok * rb, rb) for tok in tokens]
        return dequant(np.frombuffer(b"".join(rows), np.uint8), t.type_id, t.dims[0])

    def prefetch_engram(self, rows_per_token):
        pass

    def engram_embed(self, rows_per_token):
        t = self.m.tensor("per_layer_token_embd.weight")
        out = []
        for rows in rows_per_token:
            raw = b"".join(self.m.engram_rows(rows))
            out.append(dequant(np.frombuffer(raw, np.uint8), t.type_id, t.dims[0]).reshape(-1))
        return np.stack(out)

    def expert_matrix(self, name, e):
        t = self.m.tensor(name)
        per = t.nbytes // t.dims[2]
        t0 = time.perf_counter()
        raw = t.file.pread(t.offset + e * per, per)
        self.stats["expert_s"] += time.perf_counter() - t0
        self.stats["expert_bytes"] += per
        return dequant(np.frombuffer(raw, np.uint8), t.type_id, t.dims[0])     # [out, in]

    def experts(self, L, X, top, wts):
        b = f"blk.{L}."
        out = np.zeros_like(X)
        tg, td = self.m.tensor(b + "ffn_gate_exps.weight"), self.m.tensor(b + "ffn_down_exps.weight")
        for e in np.unique(top):
            tok, slot = np.nonzero(top == e)
            xe = emulate_act_quant(X[tok], tg.type_id) if self.emulate else X[tok]
            g = xe @ self.expert_matrix(b + "ffn_gate_exps.weight", e).T
            u = xe @ self.expert_matrix(b + "ffn_up_exps.weight", e).T
            h = g / (1.0 + np.exp(-np.clip(g, -80, 80))) * u
            if self.emulate:
                h = emulate_act_quant(h, td.type_id)
            d = h @ self.expert_matrix(b + "ffn_down_exps.weight", e).T
            out[tok] += d * wts[tok, slot][:, None]
        return out

    def layer_done(self, L):
        pass
