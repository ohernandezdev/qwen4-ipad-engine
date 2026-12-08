"""Qwen4-35B-A3B forward pass (numpy), ported from llama.cpp src/models/qwen4exp.cpp.

Structure per token (decode) or per ubatch (prefill):
  embedding row -> 4 identical hyper-connection streams
  40 layers: [PLE at layer 1] -> hc mix -> Gated DeltaNet | sparse attention
             -> hc combine -> hc mix -> MoE (8 routed + gated shared) -> hc combine
  head hc mix -> output.weight -> logits

Every matrix product goes through a backend (backend_cpu: gguf-py dequant,
the Linux oracle path; backend_metal: Metal kernels on the iPad). Everything
else is small elementwise work done here in numpy.

Sparse attention note: QSA keeps the top 512 blocks of 4 cells plus the tail.
While the context is <= 2048 tokens every block is kept, so QSA equals dense
causal attention and the indexer is skipped (exact, not an approximation).
Longer contexts raise NotImplementedError.
"""
import math
import time

import numpy as np

QSA_DENSE_LIMIT = 2048


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, k, dt):
        self.t[k] = self.t.get(k, 0.0) + dt


class Qwen4Engine:
    def __init__(self, model, backend, max_ctx=QSA_DENSE_LIMIT):
        self.m = model
        self.be = backend
        self.max_ctx = max_ctx
        self.small = {}  # small F32/F16 tensors (norms, biases, conv kernels, router) as float32
        self.timer = Timer()
        self.trace = None      # dict name -> list of arrays, llama.cpp tensor names (debugging)
        self.reset()

    def tr(self, name, a):
        if self.trace is not None:
            self.trace.setdefault(name, []).append(np.array(a, np.float64, copy=True))

    # ---------------------------------------------------------------- state
    def reset(self):
        m = self.m
        self.pos = 0
        self.history = []
        conv_ch = m.ssm_nk * m.ssm_dk * 2 + m.ssm_nv * m.ssm_dv
        self.conv_state = {L: np.zeros((m.conv_kernel - 1, conv_ch), np.float32)
                           for L in range(m.n_layer) if m.recurrent[L]}
        self.ssm_state = {L: np.zeros((m.ssm_nv, m.ssm_dk, m.ssm_dv), np.float32)
                          for L in range(m.n_layer) if m.recurrent[L]}
        self.k_cache = {L: np.zeros((self.max_ctx, m.n_head_kv, m.head_dim), np.float32)
                        for L in range(m.n_layer) if not m.recurrent[L]}
        self.v_cache = {L: np.zeros((self.max_ctx, m.n_head_kv, m.head_dim), np.float32)
                        for L in range(m.n_layer) if not m.recurrent[L]}
        hist = (m.ple_conv_kernel - 1) * m.ple_ngram
        self.ple_hist = np.zeros((hist, m.hc * m.n_embd), np.float32)

    def mmm(self, jobs):
        """Several independent products in one backend round trip when supported."""
        f = getattr(self.be, "mm_multi", None)
        return f(jobs) if f else [self.be.mm(n, X) for n, X in jobs]

    def w(self, name):
        a = self.small.get(name)
        if a is None:
            a = self.m.load_f32(name).astype(np.float32)
            self.small[name] = a
        return a

    # ---------------------------------------------------------------- blocks
    def hc_mix(self, res, prefix, inject=True):
        """res [T, hc, n] -> mixed [T, n], inject weights [T, hc] (or None)."""
        m = self.m
        T = res.shape[0]
        norm = self.w(prefix + "norm.weight").reshape(m.hc, m.n_embd)
        xn = (rms(res, m.eps) * norm).reshape(T, m.hc * m.n_embd)
        if inject:
            li = self.be.mm(prefix + "down_inject.weight", xn) / m.hc
            lo, inj = li[:, : m.hc_rank], li[:, m.hc_rank: m.hc_rank + m.hc]
        else:
            lo, inj = self.be.mm(prefix + "down.weight", xn) / m.hc, None
        gate = self.be.mm(prefix + "up.weight", silu(lo))
        mixed = (xn * sigmoid(gate)).reshape(T, m.hc, m.n_embd).mean(axis=1)
        self.tr("hc_norm", xn)
        self.tr("hc_gate", gate)
        return mixed, inj

    @staticmethod
    def hc_combine(res, out, inj):
        return res + (2.0 * sigmoid(inj))[:, :, None] * out[:, None, :]

    def ple(self, res, tokens):
        m = self.m
        T = res.shape[0]
        b = f"blk.{m.ple_layer}."
        emb = self.be.engram_embed(self.ple_rows)                     # [T, heads*128]
        key, value = self.mmm([(b + "ple_key.weight", emb), (b + "ple_value.weight", emb)])
        key = key.reshape(T, m.hc, m.n_embd)
        key = rms(key, m.eps) * self.w(b + "ple_norm_key.weight").reshape(m.hc, m.n_embd)
        query = rms(res, m.eps) * self.w(b + "ple_norm_query.weight").reshape(m.hc, m.n_embd)
        s = (key * query).sum(-1) / math.sqrt(m.n_embd)               # [T, hc]
        gate = sigmoid(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
        gated = value[:, None, :] * gate[:, :, None]                  # [T, hc, n]
        normed = (rms(gated, m.eps) * self.w(b + "ple_norm_conv.weight").reshape(m.hc, m.n_embd)).reshape(T, -1)
        wconv = self.w(b + "ple_conv1d.weight").reshape(m.hc * m.n_embd, m.ple_conv_kernel)  # [c, k]
        padded = np.concatenate([self.ple_hist, normed], axis=0)
        dil, K = m.ple_ngram, m.ple_conv_kernel
        out = np.zeros_like(normed)
        for k in range(K):
            out += wconv[:, k] * padded[k * dil: k * dil + T]
        self.ple_hist = padded[-self.ple_hist.shape[0]:].copy()
        self.tr(f"ple_gate-{m.ple_layer}", gate)
        self.tr(f"ple_conv_out-{m.ple_layer}", silu(out))
        return res + gated + silu(out).reshape(T, m.hc, m.n_embd)

    def deltanet(self, x, L):
        m = self.m
        T = x.shape[0]
        b = f"blk.{L}."
        qkvz, ba = self.mmm([(b + "attn_qkv_gate.weight", x), (b + "ssm_beta_alpha.weight", x)])
        n_qkv = m.ssm_nk * m.ssm_dk * 2 + m.ssm_nv * m.ssm_dv
        qkv, z = qkvz[:, :n_qkv], qkvz[:, n_qkv:]
        beta = sigmoid(ba[:, : m.ssm_nv])
        alpha = ba[:, m.ssm_nv: 2 * m.ssm_nv]
        g = softplus(alpha + self.w(b + "ssm_dt.bias")) * self.w(b + "ssm_a")    # [T, nv]
        wconv = self.w(b + "ssm_conv1d.weight").reshape(n_qkv, m.conv_kernel)   # [c, k]
        padded = np.concatenate([self.conv_state[L], qkv], axis=0)
        conv = np.zeros_like(qkv)
        for k in range(m.conv_kernel):
            conv += wconv[:, k] * padded[k: k + T]
        self.conv_state[L] = padded[-(m.conv_kernel - 1):].copy()
        conv = silu(conv)
        nq = m.ssm_nk * m.ssm_dk
        q = conv[:, :nq].reshape(T, m.ssm_nk, m.ssm_dk)
        k = conv[:, nq: 2 * nq].reshape(T, m.ssm_nk, m.ssm_dk)
        v = conv[:, 2 * nq:].reshape(T, m.ssm_nv, m.ssm_dv)
        # build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n) = x / sqrt(|x|^2 + eps)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + m.eps)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + m.eps)
        hmap = np.arange(m.ssm_nv) % m.ssm_nk       # ggml: iq1 = iv1 % neq1
        S = self.ssm_state[L]
        out = np.empty((T, m.ssm_nv, m.ssm_dv), np.float32)
        scale = 1.0 / math.sqrt(m.ssm_dv)
        for t in range(T):
            kk, qq = k[t][hmap], q[t][hmap]                        # [nv, dk]
            S *= np.exp(g[t])[:, None, None]
            delta = (v[t] - np.einsum("hij,hi->hj", S, kk)) * beta[t][:, None]
            S += kk[:, :, None] * delta[:, None, :]
            out[t] = np.einsum("hij,hi->hj", S, qq) * scale
        self.tr(f"conv_output_silu-{L}", conv)
        self.tr(f"beta_alpha-{L}", ba)
        y = rms(out, m.eps) * self.w(b + "ssm_norm.weight") * sigmoid(z.reshape(T, m.ssm_nv, m.ssm_dv))
        self.tr(f"final_output-{L}", y)
        return self.be.mm(b + "ssm_out.weight", y.reshape(T, -1))

    def rope(self, x, pos):
        """NEOX rotation of the first n_rot dims (IMRoPE with equal t/h/w positions)."""
        m = self.m
        half = m.n_rot // 2
        inv = m.rope_base ** (-np.arange(half, dtype=np.float64) * 2.0 / m.n_rot)
        ang = np.outer(pos, inv)                                     # [T, half]
        c = np.cos(ang).astype(np.float32)[:, None, :]
        s = np.sin(ang).astype(np.float32)[:, None, :]
        x = x.copy()
        x1, x2 = x[..., :half].copy(), x[..., half: m.n_rot].copy()
        x[..., :half] = x1 * c - x2 * s
        x[..., half: m.n_rot] = x1 * s + x2 * c
        return x

    def attention(self, x, L):
        m = self.m
        T = x.shape[0]
        b = f"blk.{L}."
        if self.pos + T > self.max_ctx:
            raise NotImplementedError("context beyond 2048 tokens needs the QSA indexer (phase 3)")
        qf, k, v = self.mmm([(b + "attn_q.weight", x), (b + "attn_k.weight", x), (b + "attn_v.weight", x)])
        qf = qf.reshape(T, m.n_head, 2 * m.head_dim)
        q, gate = qf[:, :, : m.head_dim], qf[:, :, m.head_dim:].reshape(T, -1)
        q = rms(q, m.eps) * self.w(b + "attn_q_norm.weight")
        k = rms(k.reshape(T, m.n_head_kv, m.head_dim), m.eps) * self.w(b + "attn_k_norm.weight")
        v = v.reshape(T, m.n_head_kv, m.head_dim)
        pos = np.arange(self.pos, self.pos + T)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if getattr(self.be, "emulate", False):      # llama.cpp keeps an f16 KV cache
            k, v = k.astype(np.float16).astype(np.float32), v.astype(np.float16).astype(np.float32)
        self.k_cache[L][self.pos: self.pos + T] = k
        self.v_cache[L][self.pos: self.pos + T] = v
        n = self.pos + T
        K, V = self.k_cache[L][:n], self.v_cache[L][:n]
        grp = m.n_head // m.n_head_kv
        out = np.empty((T, m.n_head, m.head_dim), np.float32)
        scale = 1.0 / math.sqrt(m.head_dim)
        mask = np.arange(n)[None, :] > pos[:, None]                   # causal [T, n]
        for h in range(m.n_head):
            kv = h // grp
            sc = (q[:, h, :] @ K[:, kv, :].T) * scale
            sc[mask] = -np.inf
            sc -= sc.max(axis=1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=1, keepdims=True)
            out[:, h, :] = p @ V[:, kv, :]
        self.tr(f"attn_pregate-{L}", out)
        y = out.reshape(T, -1) * sigmoid(gate)
        return self.be.mm(b + "attn_output.weight", y)

    def moe(self, x, L):
        m = self.m
        b = f"blk.{L}."
        logits = x @ self.w(b + "ffn_gate_inp.weight").T              # router, F32, CPU
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        top = np.argsort(-p, axis=1, kind="stable")[:, : m.n_expert_used]
        wts = np.take_along_axis(p, top, axis=1)
        wts /= wts.sum(axis=1, keepdims=True)
        if m.expert_weights_scale not in (0.0, 1.0):
            wts *= m.expert_weights_scale
        start = getattr(self.be, "start_experts", None)
        handle = start(L, top) if start else None          # flash reads overlap the shared expert
        sg = sigmoid(x @ self.w(b + "ffn_gate_inp_shexp.weight"))[:, None]
        sgt, sup = self.mmm([(b + "ffn_gate_shexp.weight", x), (b + "ffn_up_shexp.weight", x)])
        sh = self.be.mm(b + "ffn_down_shexp.weight", silu(sgt) * sup)
        if handle is not None:
            moe = self.be.experts(L, x, top, wts.astype(np.float32), handle=handle)
        else:
            moe = self.be.experts(L, x, top, wts.astype(np.float32))
        return moe + sh * sg

    # ---------------------------------------------------------------- forward
    def forward(self, tokens, logits_for="last"):
        m = self.m
        T = len(tokens)
        t0 = time.perf_counter()
        self.ple_rows = []
        for tok in tokens:
            self.ple_rows.append(m.ple_rows_for(m.ple_context(self.history, tok)))
            self.history.append(tok)
        self.be.prefetch_engram(self.ple_rows)
        x = self.be.embed(tokens)                                     # [T, n]
        self.tr("model.input_embed", x)
        res = np.repeat(x[:, None, :], m.hc, axis=1)
        for L in range(m.n_layer):
            if L == m.ple_layer:
                res = self.ple(res, tokens)
            b = f"blk.{L}."
            cur, inj = self.hc_mix(res, b + "hc_attn_")
            self.tr(f"hc_mixed-{L}", cur)
            cur = self.deltanet(cur, L) if m.recurrent[L] else self.attention(cur, L)
            self.tr(f"linear_attn_out-{L}" if m.recurrent[L] else f"attn_output-{L}", cur)
            res = self.hc_combine(res, cur, inj)
            self.tr(f"hc_combine-{L}", res)
            cur, inj = self.hc_mix(res, b + "hc_ffn_")
            self.tr(f"hc_mixed-{L}", cur)
            ffn = self.moe(cur, L)
            self.tr(f"ffn_out-{L}", ffn)
            res = self.hc_combine(res, ffn, inj)
            self.tr(f"l_last-{L}", res)
            self.be.layer_done(L)
        if logits_for == "last":
            res = res[-1:]
        mixed, _ = self.hc_mix(res, "output_hc_", inject=False)
        self.tr("result_norm", mixed)
        logits = self.be.mm("output.weight", mixed)
        self.tr("result_output", logits)
        self.pos += T
        self.timer.add("forward", time.perf_counter() - t0)
        return logits
