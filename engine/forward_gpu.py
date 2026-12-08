"""GPU-resident Qwen4-35B-A3B forward pass for the iPad (Metal through ctypes).

Same math as engine/forward.py (the numpy reference), but activations, the
hyper-connection residual, DeltaNet/conv states and the KV cache live in
Metal buffers. Per layer there is ONE CPU<->GPU synchronisation: the router
logits are read back, the CPU picks the top-8 experts and issues their flash
reads, the shared expert runs on the GPU while the bytes arrive, then the
experts, the MoE combine, the residual update and the whole next layer up to
its router are encoded into a single command buffer.

The PLE (Engram) block at layer 1 runs on the CPU (one extra sync per call).
"""
import collections
import ctypes
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from metal_rt import GPU, MVArgs
from model import dequant
from backend_metal import KERNEL, find_kernels_dir
from forward import rms, silu, sigmoid

u32, f32 = ctypes.c_uint32, ctypes.c_float


def S(name, fields):
    return type(name, (ctypes.Structure,), {"_fields_": fields})


NormArgs = S("NormArgs", [("n", u32), ("in_stride", u32), ("out_stride", u32), ("w_rows", u32), ("eps", f32),
                          ("mode", u32), ("rows_per_group", u32), ("group_stride_in", u32), ("group_stride_out", u32)])
HCLoArgs = S("HCLoArgs", [("rank", u32), ("hc", u32), ("li_stride", u32), ("s", f32)])
HCMixArgs = S("HCMixArgs", [("n", u32), ("hc", u32)])
ConvArgs = S("ConvArgs", [("ch", u32), ("T", u32), ("in_stride", u32), ("K", u32)])
GdnPrepArgs = S("GdnPrepArgs", [("nv", u32)])
GdnArgs = S("GdnArgs", [("S", u32), ("nk", u32), ("nv", u32), ("T", u32), ("ch", u32), ("scale", f32)])
NormGatedArgs = S("NormGatedArgs", [("S", u32), ("nv", u32), ("z_stride", u32), ("z_off", u32), ("eps", f32)])
RopeArgs = S("RopeArgs", [("hd", u32), ("heads", u32), ("in_stride", u32), ("tok_in", u32), ("tok_out", u32),
                          ("n_rot", u32), ("pos0", u32), ("base", f32), ("eps", f32)])
AttnArgs = S("AttnArgs", [("hd", u32), ("nh", u32), ("nkv", u32), ("pos0", u32), ("scale", f32)])
GateArgs = S("GateArgs", [("hd", u32), ("nh", u32)])
CombineArgs = S("CombineArgs", [("n", u32), ("k", u32)])
MVGArgs = S("MVGArgs", [("rows", u32), ("cols", u32), ("row_bytes", u32), ("n", u32), ("x_stride", u32),
                        ("y_stride", u32), ("lanes", u32), ("x_tok", u32), ("y_tok", u32)])


def mv_dispatch_shape(prefix, rows, T):
    """Threadgroup grid for a mat-vec kernel family."""
    if prefix == "mv2_":
        return ((rows + 7) // 8, (T + 7) // 8, 1), (128, 1, 1)
    return (rows, (T + 7) // 8, 1), (32, 1, 1)


def gpu_source():
    d = find_kernels_dir()
    parts = ["#include <metal_stdlib>\nusing namespace metal;\n"]
    for name in ("Qwen4QuantTables.metal", "Qwen4MatVec.metal", "Qwen4Forward.metal"):
        parts.append(open(os.path.join(d, name)).read())
    return "\n".join(parts)


class Qwen4GPUEngine:
    def __init__(self, model, max_t=64, max_ctx=2048, queue_depth=16, progress=None, cache_bytes=0, kernels="mvg"):
        m = self.m = model
        self.gpu = GPU(gpu_source())
        self.max_t, self.max_ctx = max_t, max_ctx
        self.pool = ThreadPoolExecutor(queue_depth)
        self.progress = progress or (lambda **k: None)
        self.wb = {}
        self.small = {}
        self.np_small = {}
        self.stats = {"expert_bytes": 0, "flash_s": 0.0, "flash_wait_s": 0.0, "load_s": 0.0, "cpu_s": 0.0,
                      "experts_unique": 0, "gpu_name": self.gpu.name, "msl_compile_s": self.gpu.compile_s}
        n, hc = m.n_embd, m.hc
        T = max_t
        k = m.n_expert_used
        F = m.n_ff_exp
        conv_ch = m.ssm_nk * m.ssm_dk * 2 + m.ssm_nv * m.ssm_dv
        self.conv_ch = conv_ch
        B = self.gpu.buffer
        self.b = {
            "res": B(T * hc * n * 4), "xn": B(T * hc * n * 4), "li": B(T * 512 * 4), "lo": B(T * 256 * 4),
            "gate": B(T * hc * n * 4), "mixed": B(T * n * 4), "inj_a": B(T * hc * 4), "inj_f": B(T * hc * 4),
            "blk": B(T * n * 4), "qkvz": B(T * 12288 * 4), "ba": B(T * 64 * 4), "conv": B(T * conv_ch * 4),
            "g": B(T * 64 * 4), "beta": B(T * 64 * 4), "gdn": B(T * m.ssm_inner * 4), "y": B(T * 8192 * 4),
            "qf": B(T * m.n_head * 2 * m.head_dim * 4), "kx": B(T * m.n_head_kv * m.head_dim * 4),
            "qr": B(T * m.n_head * m.head_dim * 4), "att": B(T * m.n_head * m.head_dim * 4),
            "logits": B(T * m.n_expert * 4), "sgv": B(T * 4), "sg_g": B(T * F * 4), "sg_u": B(T * F * 4),
            "sg_h": B(T * F * 4), "sh": B(T * n * 4), "xg": B(T * k * n * 4), "eg": B(T * k * F * 4),
            "eu": B(T * k * F * 4), "eh": B(T * k * F * 4), "D": B(T * k * n * 4), "ffn": B(T * n * 4),
            "wts": B(T * k * 4), "ridx": B(T * k * 4), "out": B(m.vocab * 4), "tmpx": B(T * hc * n * 4),
            "tmpy": B(T * 12288 * 4),
        }
        self.state = {}
        for L in range(m.n_layer):
            if m.recurrent[L]:
                self.state[L] = (B((m.conv_kernel - 1) * conv_ch * 4), B(m.ssm_nv * m.ssm_dk * m.ssm_dv * 4))
            else:
                kv = max_ctx * m.n_head_kv * m.head_dim * 4
                self.state[L] = (B(kv), B(kv))
        self.stage = None
        self.stage_bytes = 0
        self.kernels = kernels                     # "mvg" (batched experts, narrow-row layout) or "mv" (phase 2)
        self.b["offs0"] = B(64)                    # offsets buffer for single-matrix dispatches (all zero)
        self.b["offs_gu"] = B(4 * 2 * k)            # gate + up of the routed experts
        self.b["offs_d"] = B(4 * k)                 # downs
        self.b["egu"] = B(2 * k * F * 4)
        # LRU expert cache: one big buffer of fixed-size slots keyed by (layer, expert).
        spans = []
        for L in range(m.n_layer):
            ts = [m.tensor(f"blk.{L}.ffn_{x}_exps.weight") for x in ("gate", "up", "down")]
            spans.append(sum(t.nbytes // t.dims[2] for t in ts))
        self.slot_bytes = (max(spans) + 255) // 256 * 256
        self.n_slots = cache_bytes // self.slot_bytes if cache_bytes else 0
        self.cache = self.gpu.buffer(self.n_slots * self.slot_bytes) if self.n_slots else None
        self.lru = collections.OrderedDict()
        self.stats.update(cache_slots=self.n_slots, cache_bytes=self.n_slots * self.slot_bytes,
                          cache_hits=0, cache_misses=0)
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        m = self.m
        self.pos = 0
        self.history = []
        for L, (a, b) in self.state.items():
            a.view(np.uint8)[:] = 0
            b.view(np.uint8)[:] = 0
        self.ple_hist = np.zeros(((m.ple_conv_kernel - 1) * m.ple_ngram, m.hc * m.n_embd), np.float32)

    # ---------------------------------------------------------------- weights
    def _pread_into(self, fd, buf, boff, foff, n):
        mv = buf.memview(boff, n)
        got = 0
        while got < n:
            k = os.preadv(fd, [mv[got:]], foff + got)
            if k <= 0:
                raise IOError("short read")
            got += k

    def W(self, name):
        b = self.wb.get(name)
        if b is None:
            t = self.m.tensor(name)
            t0 = time.perf_counter()
            b = self.gpu.buffer(t.nbytes)
            chunk = 8 << 20
            for f in [self.pool.submit(self._pread_into, t.file.fd, b, o, t.offset + o, min(chunk, t.nbytes - o))
                      for o in range(0, t.nbytes, chunk)]:
                f.result()
            self.stats["load_s"] += time.perf_counter() - t0
            self.wb[name] = b
        return b

    def Wf(self, name):
        """Small F32/F16 tensors as float32 GPU buffers."""
        b = self.small.get(name)
        if b is None:
            a = self.npw(name).reshape(-1)
            b = self.gpu.buffer(a.nbytes)
            b.view(np.float32)[:] = a
            self.small[name] = b
        return b

    def npw(self, name):
        a = self.np_small.get(name)
        if a is None:
            a = self.np_small[name] = self.m.load_f32(name).astype(np.float32)
        return a

    def preload(self):
        """Read every resident (dense) weight once: the resident set of the plan."""
        for name, t in self.m.main.tensors.items():
            if name.endswith("_exps.weight") or name.startswith(f"blk.{self.m.n_layer}.") or name == "token_embd.weight":
                continue
            if t.type_id in KERNEL and len(t.dims) >= 2 and t.dims[0] % 32 == 0 and "ffn_gate_inp.weight" not in name:
                self.W(name)
        return sum(b.length for b in self.wb.values())

    # ---------------------------------------------------------------- encoding helpers
    def mvg(self, enc, t, wbuf, woff, offs, n_mat, x, xoff, x_stride, y, yoff, y_stride, T):
        rows = t.dims[1] if len(t.dims) >= 2 else 1
        cols = t.dims[0]
        rb = t.row_bytes if len(t.dims) == 3 else t.nbytes // max(1, getattr(t, "rows", rows))
        lanes = min(32, cols // 32)
        assert lanes & (lanes - 1) == 0, cols
        per_tg = 4 * (32 // lanes)
        self.gpu.dispatch(enc, "mvg_" + KERNEL[t.type_id][3:], [(wbuf, woff), (x, xoff), (y, yoff), None, (offs, 0)],
                          [(3, MVGArgs(rows, cols, rb, T, x_stride, y_stride, lanes, cols, rows))],
                          ((rows + per_tg - 1) // per_tg, n_mat, (T + 7) // 8), (128, 1, 1))

    def mv(self, enc, name, x, xoff, y, yoff, T, wbuf=None, woff=0, tensor=None):
        t = tensor or self.m.tensor(name)
        if self.kernels == "mvg":
            return self.mvg(enc, t, wbuf or self.W(name), woff, self.b["offs0"], 1, x, xoff, 0, y, yoff, 0, T)
        rows = t.dims[1] if len(t.dims) >= 2 else 1
        cols = t.dims[0]
        rb = t.nbytes // (t.rows if len(t.dims) >= 2 else 1)
        if len(t.dims) == 3:
            rows = t.dims[1]
            rb = t.row_bytes
        self.gpu.dispatch(enc, KERNEL[t.type_id], [(wbuf or self.W(name), woff), (x, xoff), (y, yoff)],
                          [(3, MVArgs(rows, cols, rb, T))], (rows, (T + 7) // 8, 1), (32, 1, 1))

    def k(self, enc, kernel, bufs, params, groups, tg):
        self.gpu.dispatch(enc, kernel, [(b, 0) if not isinstance(b, tuple) else b for b in bufs], params, groups, tg)

    def hc_mix(self, enc, prefix, T, inj_name):
        m, b = self.m, self.b
        n, hc = m.n_embd, m.hc
        self.k(enc, "norm_rows", [b["res"], self.Wf(prefix + "norm.weight"), b["xn"]],
               [(3, NormArgs(n, n, n, hc, m.eps, 0, 1, n, n))], (T * hc, 1, 1), (256, 1, 1))
        if inj_name:
            t = m.tensor(prefix + "down_inject.weight")
            self.mv(enc, prefix + "down_inject.weight", b["xn"], 0, b["li"], 0, T)
            li_stride = t.dims[1]
        else:
            t = m.tensor(prefix + "down.weight")
            self.mv(enc, prefix + "down.weight", b["xn"], 0, b["li"], 0, T)
            li_stride = t.dims[1]
        self.k(enc, "hc_lo", [b["li"], b["lo"], b[inj_name] if inj_name else b["inj_a"]],
               [(3, HCLoArgs(m.hc_rank, hc if inj_name else 0, li_stride, 1.0 / hc))],
               ((m.hc_rank + hc + 31) // 32, T, 1), (32, 1, 1))
        self.mv(enc, prefix + "up.weight", b["lo"], 0, b["gate"], 0, T)
        self.k(enc, "hc_finish", [b["xn"], b["gate"], b["mixed"]], [(3, HCMixArgs(n, hc))], ((n + 255) // 256, T, 1), (256, 1, 1))

    def hc_combine(self, enc, out, inj, T):
        m = self.m
        self.k(enc, "hc_combine", [self.b["res"], out, inj], [(3, HCMixArgs(m.n_embd, m.hc))],
               ((m.n_embd + 255) // 256, m.hc, T), (256, 1, 1))

    def deltanet(self, enc, L, T):
        m, b = self.m, self.b
        p = f"blk.{L}."
        convst, ssm = self.state[L]
        self.mv(enc, p + "attn_qkv_gate.weight", b["mixed"], 0, b["qkvz"], 0, T)
        self.mv(enc, p + "ssm_beta_alpha.weight", b["mixed"], 0, b["ba"], 0, T)
        ch = self.conv_ch
        self.k(enc, "ssm_conv_silu", [b["qkvz"], convst, self.Wf(p + "ssm_conv1d.weight"), b["conv"]],
               [(4, ConvArgs(ch, T, 12288, m.conv_kernel))], ((ch + 255) // 256, 1, 1), (256, 1, 1))
        nq = m.ssm_nk * m.ssm_dk
        # L2 norm of q and k heads in place: rows = T * (2 * nk), stride dk within a token of ch floats
        self.k(enc, "norm_rows", [b["conv"], b["conv"], b["conv"]],
               [(3, NormArgs(m.ssm_dk, m.ssm_dk, m.ssm_dk, 1, m.eps, 1, 2 * m.ssm_nk, ch, ch))],
               (T * 2 * m.ssm_nk, 1, 1), (128, 1, 1))
        self.k(enc, "gdn_prep", [b["ba"], self.Wf(p + "ssm_dt.bias"), self.Wf(p + "ssm_a"), b["g"], b["beta"]],
               [(5, GdnPrepArgs(m.ssm_nv))], (1, T, 1), (m.ssm_nv, 1, 1))
        self.k(enc, "gdn_steps", [ssm, b["conv"], b["g"], b["beta"], b["gdn"]],
               [(5, GdnArgs(m.ssm_dk, m.ssm_nk, m.ssm_nv, T, ch, 1.0 / math.sqrt(m.ssm_dv)))],
               (m.ssm_nv, 1, 1), (m.ssm_dk, 1, 1))
        self.k(enc, "norm_gated", [b["gdn"], self.Wf(p + "ssm_norm.weight"), b["qkvz"], b["y"]],
               [(4, NormGatedArgs(m.ssm_dv, m.ssm_nv, 12288, ch, m.eps))], (T * m.ssm_nv, 1, 1), (m.ssm_dv, 1, 1))
        self.mv(enc, p + "ssm_out.weight", b["y"], 0, b["blk"], 0, T)
        _ = nq

    def attention(self, enc, L, T):
        m, b = self.m, self.b
        p = f"blk.{L}."
        kc, vc = self.state[L]
        hd, nh, nkv = m.head_dim, m.n_head, m.n_head_kv
        if self.pos + T > self.max_ctx:
            raise NotImplementedError("context beyond 2048 tokens needs the QSA indexer")
        self.mv(enc, p + "attn_q.weight", b["mixed"], 0, b["qf"], 0, T)
        self.mv(enc, p + "attn_k.weight", b["mixed"], 0, b["kx"], 0, T)
        row = nkv * hd * 4
        self.mv(enc, p + "attn_v.weight", b["mixed"], 0, vc, self.pos * row, T)      # V straight into the cache
        self.k(enc, "norm_rope", [b["qf"], self.Wf(p + "attn_q_norm.weight"), b["qr"]],
               [(3, RopeArgs(hd, nh, 2 * hd, nh * 2 * hd, nh * hd, m.n_rot, self.pos, m.rope_base, m.eps))],
               (T * nh, 1, 1), (hd, 1, 1))
        self.k(enc, "norm_rope", [b["kx"], self.Wf(p + "attn_k_norm.weight"), (kc, self.pos * row)],
               [(3, RopeArgs(hd, nkv, hd, nkv * hd, nkv * hd, m.n_rot, self.pos, m.rope_base, m.eps))],
               (T * nkv, 1, 1), (hd, 1, 1))
        self.k(enc, "attn_causal", [b["qr"], kc, vc, b["att"]],
               [(4, AttnArgs(hd, nh, nkv, self.pos, 1.0 / math.sqrt(hd)))], (nh, T, 1), (32, 1, 1))
        self.k(enc, "attn_gate", [b["att"], b["qf"]], [(2, GateArgs(hd, nh))], ((nh * hd + 255) // 256, T, 1), (256, 1, 1))
        self.mv(enc, p + "attn_output.weight", b["att"], 0, b["blk"], 0, T)

    # ---------------------------------------------------------------- PLE (CPU)
    def mm_now(self, name, X):
        b = self.b
        X = np.ascontiguousarray(X, np.float32)
        T = X.shape[0]
        rows = self.m.tensor(name).dims[1]
        b["tmpx"].view(np.float32)[: X.size] = X.reshape(-1)
        cb, enc = self.gpu.begin()
        self.mv(enc, name, b["tmpx"], 0, b["tmpy"], 0, T)
        self.gpu.end(cb, enc)
        return b["tmpy"].view(np.float32, T * rows).reshape(T, rows).copy()

    def ple_cpu(self, T):
        m = self.m
        n, hc = m.n_embd, m.hc
        res = self.b["res"].view(np.float32, T * hc * n).reshape(T, hc, n)
        p = f"blk.{m.ple_layer}."
        emb = self._engram
        key = self.mm_now(p + "ple_key.weight", emb).reshape(T, hc, n)
        value = self.mm_now(p + "ple_value.weight", emb)
        key = rms(key, m.eps) * self.npw(p + "ple_norm_key.weight").reshape(hc, n)
        query = rms(res, m.eps) * self.npw(p + "ple_norm_query.weight").reshape(hc, n)
        s = (key * query).sum(-1) / math.sqrt(n)
        gate = sigmoid(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
        gated = value[:, None, :] * gate[:, :, None]
        normed = (rms(gated, m.eps) * self.npw(p + "ple_norm_conv.weight").reshape(hc, n)).reshape(T, -1)
        wconv = self.npw(p + "ple_conv1d.weight").reshape(hc * n, m.ple_conv_kernel)
        padded = np.concatenate([self.ple_hist, normed], axis=0)
        out = np.zeros_like(normed)
        for kk in range(m.ple_conv_kernel):
            out += wconv[:, kk] * padded[kk * m.ple_ngram: kk * m.ple_ngram + T]
        self.ple_hist = padded[-self.ple_hist.shape[0]:].copy()
        res[:] = res + gated + silu(out).reshape(T, hc, n)

    # ---------------------------------------------------------------- experts
    def _ensure_stage(self, n):
        if self.stage is None or self.stage_bytes < n:
            if self.stage is not None:
                self.stage.release()
            self.stage = self.gpu.buffer(n)
            self.stage_bytes = n

    def route_and_read(self, L, T):
        m = self.m
        logits = self.b["logits"].view(np.float32, T * m.n_expert).reshape(T, m.n_expert)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        top = np.argsort(-p, axis=1, kind="stable")[:, : m.n_expert_used]
        wts = np.take_along_axis(p, top, axis=1)
        wts = (wts / wts.sum(axis=1, keepdims=True)).astype(np.float32)
        pre = f"blk.{L}."
        ts = [m.tensor(pre + f"ffn_{x}_exps.weight") for x in ("gate", "up", "down")]
        E = ts[0].dims[2]
        per = [t.nbytes // E for t in ts]
        span = sum(per)
        uniq = [int(e) for e in np.unique(top)]
        t0 = time.perf_counter()
        jobs = []
        offs = []
        if self.cache is not None and len(uniq) <= self.n_slots:
            buf = self.cache
            missing = []
            for e in uniq:
                key = (L, e)
                slot = self.lru.get(key)
                if slot is not None:
                    self.lru.move_to_end(key)
                    self.stats["cache_hits"] += 1
                else:
                    self.stats["cache_misses"] += 1
                    missing.append(key)
                offs.append(None if slot is None else slot * self.slot_bytes)
            # allocate slots for the misses, evicting the least recently used
            in_use = {(L, e) for e in uniq}
            for i, e in enumerate(uniq):
                if offs[i] is not None:
                    continue
                if len(self.lru) < self.n_slots:
                    slot = len(self.lru)
                else:
                    victim = next(k for k in self.lru if k not in in_use)
                    slot = self.lru.pop(victim)
                self.lru[(L, e)] = slot
                offs[i] = slot * self.slot_bytes
                for kk, t in enumerate(ts):
                    jobs.append(self.pool.submit(self._pread_into, t.file.fd, buf, offs[i] + sum(per[:kk]), t.offset + e * per[kk], per[kk]))
            read_bytes = span * len(missing)
        else:
            self._ensure_stage(span * len(uniq))
            buf = self.stage
            offs = [i * span for i in range(len(uniq))]
            jobs = [self.pool.submit(self._pread_into, t.file.fd, buf, offs[i] + sum(per[:kk]), t.offset + e * per[kk], per[kk])
                    for i, e in enumerate(uniq) for kk, t in enumerate(ts)]
            read_bytes = span * len(uniq)
        return {"top": top, "wts": wts, "uniq": uniq, "per": per, "span": span, "ts": ts, "jobs": jobs, "t0": t0,
                "buf": buf, "offs": offs, "read_bytes": read_bytes}

    def encode_experts_batched(self, enc, L, h):
        """Decode: gate+up of all routed experts in ONE dispatch, all downs in one more."""
        m, b = self.m, self.b
        n, F, k = m.n_embd, m.n_ff_exp, m.n_expert_used
        top, wts, uniq, per, ts = h["top"], h["wts"], h["uniq"], h["per"], h["ts"]
        buf, offs = h["buf"], h["offs"]
        assert ts[0].type_id == ts[1].type_id, "gate/up types differ"
        ne = len(uniq)
        gu = b["offs_gu"].view(np.uint32, 2 * k)
        gu[:ne] = offs
        gu[ne:2 * ne] = [o + per[0] for o in offs]
        b["offs_d"].view(np.uint32, k)[:ne] = [o + per[0] + per[1] for o in offs]
        pos = {e: i for i, e in enumerate(uniq)}
        b["ridx"].view(np.uint32, k)[:] = [pos[int(e)] for e in top[0]]
        b["wts"].view(np.float32, k)[:] = wts[0]
        # gate rows [0, ne), up rows [ne, 2ne), each F long, all reading the same mixed vector
        self.mvg(enc, ts[0], buf, 0, b["offs_gu"], 2 * ne, b["mixed"], 0, 0, b["egu"], 0, F, 1)
        self.k(enc, "swiglu2", [b["egu"], (b["egu"], ne * F * 4), b["eh"]], [(3, u32(ne * F))],
               ((ne * F + 255) // 256, 1, 1), (256, 1, 1))
        self.mvg(enc, ts[2], buf, 0, b["offs_d"], ne, b["eh"], 0, F, b["D"], 0, n, 1)
        self.k(enc, "moe_combine_idx", [b["D"], b["wts"], b["ridx"], b["sh"], b["sgv"], b["ffn"]],
               [(6, CombineArgs(n, k))], ((n + 255) // 256, 1, 1), (256, 1, 1))

    def encode_shared(self, enc, L, T):
        m, b = self.m, self.b
        p = f"blk.{L}."
        F = m.n_ff_exp
        self.mv(enc, p + "ffn_gate_shexp.weight", b["mixed"], 0, b["sg_g"], 0, T)
        self.mv(enc, p + "ffn_up_shexp.weight", b["mixed"], 0, b["sg_u"], 0, T)
        self.k(enc, "swiglu2", [b["sg_g"], b["sg_u"], b["sg_h"]], [(3, u32(T * F))], ((T * F + 255) // 256, 1, 1), (256, 1, 1))
        self.mv(enc, p + "ffn_down_shexp.weight", b["sg_h"], 0, b["sh"], 0, T)

    def encode_experts(self, enc, L, T, h):
        if T == 1 and self.kernels == "mvg":
            return self.encode_experts_batched(enc, L, h)
        m, b = self.m, self.b
        n, F, k = m.n_embd, m.n_ff_exp, m.n_expert_used
        top, wts, uniq, per, span, ts = h["top"], h["wts"], h["uniq"], h["per"], h["span"], h["ts"]
        buf, offs = h["buf"], h["offs"]
        mixed = b["mixed"].view(np.float32, T * n).reshape(T, n)
        xg = b["xg"].view(np.float32)
        ridx = np.zeros((T, k), np.uint32)
        base = 0
        plan = []
        for i, e in enumerate(uniq):
            toks, slots = np.nonzero(top == e)
            nrow = len(toks)
            xg[base * n:(base + nrow) * n] = mixed[toks].reshape(-1)
            ridx[toks, slots] = base + np.arange(nrow)
            plan.append((i, base, nrow))
            base += nrow
        b["ridx"].view(np.uint32, T * k)[:] = ridx.reshape(-1)
        b["wts"].view(np.float32, T * k)[:] = wts.reshape(-1)
        for i, r0, nrow in plan:
            off = offs[i]
            self.mv(enc, None, b["xg"], r0 * n * 4, b["eg"], r0 * F * 4, nrow, wbuf=buf, woff=off, tensor=ts[0])
            self.mv(enc, None, b["xg"], r0 * n * 4, b["eu"], r0 * F * 4, nrow, wbuf=buf, woff=off + per[0], tensor=ts[1])
        self.k(enc, "swiglu2", [b["eg"], b["eu"], b["eh"]], [(3, u32(base * F))], ((base * F + 255) // 256, 1, 1), (256, 1, 1))
        for i, r0, nrow in plan:
            self.mv(enc, None, b["eh"], r0 * F * 4, b["D"], r0 * n * 4, nrow, wbuf=buf,
                    woff=offs[i] + per[0] + per[1], tensor=ts[2])
        self.k(enc, "moe_combine_idx", [b["D"], b["wts"], b["ridx"], b["sh"], b["sgv"], b["ffn"]],
               [(6, CombineArgs(n, k))], ((n + 255) // 256, T, 1), (256, 1, 1))

    # ---------------------------------------------------------------- forward
    def forward(self, tokens):
        m, b = self.m, self.b
        T = len(tokens)
        assert T <= self.max_t
        n, hc = m.n_embd, m.hc
        tc = time.perf_counter()
        rows = []
        for tok in tokens:
            rows.append(m.ple_rows_for(m.ple_context(self.history, tok)))
            self.history.append(tok)
        te = m.tensor("per_layer_token_embd.weight")
        flat = [r for rr in rows for r in rr]
        t0 = time.perf_counter()
        parts = list(self.pool.map(lambda r: te.file.pread(te.offset + r * te.row_bytes, te.row_bytes), flat))
        self.stats["flash_s"] += time.perf_counter() - t0
        self._engram = dequant(np.frombuffer(b"".join(parts), np.uint8), te.type_id, te.dims[0]).reshape(T, -1)
        tt = m.tensor("token_embd.weight")
        emb = dequant(np.frombuffer(b"".join(tt.file.pread(tt.offset + t * tt.row_bytes, tt.row_bytes) for t in tokens), np.uint8),
                      tt.type_id, tt.dims[0])
        b["res"].view(np.float32, T * hc * n)[:] = np.repeat(emb[:, None, :], hc, axis=1).reshape(-1)
        self.stats["cpu_s"] += time.perf_counter() - tc
        cb, enc = self.gpu.begin()
        for L in range(m.n_layer):
            p = f"blk.{L}."
            if L == m.ple_layer:
                self.gpu.end(cb, enc)
                tc = time.perf_counter()
                self.ple_cpu(T)
                self.stats["cpu_s"] += time.perf_counter() - tc
                cb, enc = self.gpu.begin()
            self.hc_mix(enc, p + "hc_attn_", T, "inj_a")
            if m.recurrent[L]:
                self.deltanet(enc, L, T)
            else:
                self.attention(enc, L, T)
            self.hc_combine(enc, b["blk"], b["inj_a"], T)
            self.hc_mix(enc, p + "hc_ffn_", T, "inj_f")
            self.mv(enc, p + "ffn_gate_inp.weight", b["mixed"], 0, b["logits"], 0, T)
            self.mv(enc, p + "ffn_gate_inp_shexp.weight", b["mixed"], 0, b["sgv"], 0, T,
                    tensor=_Vec(m.tensor(p + "ffn_gate_inp_shexp.weight")))
            self.gpu.end(cb, enc)                                     # the one sync of the layer
            tc = time.perf_counter()
            h = self.route_and_read(L, T)
            self.stats["cpu_s"] += time.perf_counter() - tc
            cb, enc = self.gpu.begin()
            self.encode_shared(enc, L, T)
            send_commit(cb, enc)                                      # shared expert runs during the flash reads
            tw = time.perf_counter()
            for j in h["jobs"]:
                j.result()
            self.stats["flash_wait_s"] += time.perf_counter() - tw
            self.stats["flash_s"] += time.perf_counter() - h["t0"]
            self.stats["expert_bytes"] += h["read_bytes"]
            self.stats["experts_unique"] += len(h["uniq"])
            cb, enc = self.gpu.begin()
            tc = time.perf_counter()
            self.encode_experts(enc, L, T, h)
            self.hc_combine(enc, b["ffn"], b["inj_f"], T)
            self.stats["cpu_s"] += time.perf_counter() - tc
            self.progress(event="layer", layer=L)
        # head: mix the last token's streams, then the output projection
        self.hc_mix(enc, "output_hc_", T, None)
        self.mv(enc, "output.weight", b["mixed"], (T - 1) * n * 4, b["out"], 0, 1)
        self.gpu.end(cb, enc)
        self.pos += T
        return b["out"].view(np.float32, m.vocab).reshape(1, -1).copy()


class _Vec:
    """A [n] F32 vector viewed as a 1 x n matrix for the mat-vec kernel."""
    def __init__(self, t):
        self.dims = [t.dims[0], 1]
        self.type_id = t.type_id
        self.nbytes = t.nbytes
        self.rows = 1
        self.row_bytes = t.nbytes


def send_commit(cb, enc):
    from metal_rt import send
    send(enc, "endEncoding", None)
    send(cb, "commit", None)
