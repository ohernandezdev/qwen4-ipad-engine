"""Metal backend for the iPad (expert-stream plan, 8 GB).

Residency, as planned by Qwen4Core.MemoryPlanner:
  * dense weights (DeltaNet, attention, hyper-connections, shared experts,
    PLE projections, output head): RESIDENT MTLBuffers, filled once with
    preadv straight into the buffer memory (no intermediate copy)
  * router (F32), norms, small kernels: resident numpy arrays (CPU)
  * routed experts: STREAMED per layer with concurrent preads into a staging
    MTLBuffer, then the type-specific mat-vec kernels
  * Engram rows + token embedding rows: preads + numpy dequant (tiny)
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from metal_rt import GPU, MVArgs, kernel_source
from model import dequant

KERNEL = {0: "mv_f32", 1: "mv_f16", 30: "mv_bf16", 8: "mv_q8_0", 20: "mv_iq4_nl", 12: "mv_q4_K",
          13: "mv_q5_K", 16: "mv_iq2_xxs", 17: "mv_iq2_xs", 22: "mv_iq2_s", 19: "mv_iq1_s", 29: "mv_iq1_m"}
TILE = 8


def find_kernels_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "kernels"), os.path.join(os.path.dirname(here), "Sources", "Qwen4Metal", "Kernels")):
        if os.path.exists(os.path.join(d, "Qwen4MatVec.metal")):
            return d
    raise FileNotFoundError("Qwen4MatVec.metal not found")


class MetalBackend:
    def __init__(self, model, progress=None, max_tokens=64, queue_depth=16):
        self.m = model
        self.gpu = GPU(kernel_source(find_kernels_dir()))
        self.progress = progress or (lambda **k: None)
        self.dense = {}
        self.resident_bytes = 0
        self.pool = ThreadPoolExecutor(queue_depth)
        self.max_tokens = max_tokens
        n = model.n_embd * model.hc
        k, F = model.n_expert_used, model.n_ff_exp
        self.xbuf = self.gpu.buffer(max_tokens * max(n, 12288, k * model.n_embd) * 4)
        self.ybuf = self.gpu.buffer(max(max_tokens * 12288, max_tokens * k * 2 * F, max_tokens * k * model.n_embd, max_tokens * model.vocab) * 4)
        self.stage = None
        self.stage_bytes = 0
        self.stats = {"expert_bytes": 0, "flash_s": 0.0, "load_s": 0.0, "experts_unique": 0,
                      "gpu_name": self.gpu.name, "msl_compile_s": self.gpu.compile_s}

    # ------------------------------------------------------------ weights
    def _pread_into(self, fd, buf, boff, foff, n):
        mv = buf.memview(boff, n)
        got = 0
        while got < n:
            k = os.preadv(fd, [mv[got:]], foff + got)
            if k <= 0:
                raise IOError("short read")
            got += k

    def _dense(self, name):
        b = self.dense.get(name)
        if b is None:
            t = self.m.tensor(name)
            t0 = time.perf_counter()
            b = self.gpu.buffer(t.nbytes)
            chunk = 8 << 20
            futs = [self.pool.submit(self._pread_into, t.file.fd, b, o, t.offset + o, min(chunk, t.nbytes - o))
                    for o in range(0, t.nbytes, chunk)]
            for f in futs:
                f.result()
            self.stats["load_s"] += time.perf_counter() - t0
            self.dense[name] = b
            self.resident_bytes += t.nbytes
        return b

    def preload(self, names):
        for n in names:
            self._dense(n)

    # ------------------------------------------------------------ matmul
    def _encode_mv(self, enc, t_type, wbuf, woff, rows, cols, row_bytes, xoff, yoff, n):
        self.gpu.dispatch(enc, KERNEL[t_type], [(wbuf, woff), (self.xbuf, xoff), (self.ybuf, yoff)],
                          [(3, MVArgs(rows, cols, row_bytes, n))], (rows, (n + TILE - 1) // TILE, 1), (32, 1, 1))

    def mm_multi(self, jobs):
        """jobs: list of (tensor name, X [T, in]) sharing one GPU round trip."""
        cb, enc = self.gpu.begin()
        xoff = yoff = 0
        outs = []
        xv = self.xbuf.view(np.float32)
        for name, X in jobs:
            t = self.m.tensor(name)
            X = np.ascontiguousarray(X, np.float32)
            T, cols = X.shape
            rows = t.rows
            xv[xoff // 4: xoff // 4 + X.size] = X.reshape(-1)
            self._encode_mv(enc, t.type_id, self._dense(name), 0, rows, cols, t.row_bytes, xoff, yoff, T)
            outs.append((yoff, T, rows))
            xoff += X.nbytes
            yoff += T * rows * 4
        self.gpu.end(cb, enc)
        yv = self.ybuf.view(np.float32)
        return [yv[o // 4: o // 4 + T * r].reshape(T, r).copy() for o, T, r in outs]

    def mm(self, name, X):
        return self.mm_multi([(name, X)])[0]

    # ------------------------------------------------------------ embeddings
    def embed(self, tokens):
        t = self.m.tensor("token_embd.weight")
        rb = t.row_bytes
        raw = b"".join(t.file.pread(t.offset + tok * rb, rb) for tok in tokens)
        return dequant(np.frombuffer(raw, np.uint8), t.type_id, t.dims[0])

    def prefetch_engram(self, rows_per_token):
        t = self.m.tensor("per_layer_token_embd.weight")
        rb = t.row_bytes
        t0 = time.perf_counter()
        flat = [r for rows in rows_per_token for r in rows]
        parts = list(self.pool.map(lambda r: t.file.pread(t.offset + r * rb, rb), flat))
        self.stats["flash_s"] += time.perf_counter() - t0
        raw = np.frombuffer(b"".join(parts), np.uint8)
        self._engram = dequant(raw, t.type_id, t.dims[0]).reshape(len(rows_per_token), -1)

    def engram_embed(self, rows_per_token):
        return self._engram

    # ------------------------------------------------------------ experts
    def _ensure_stage(self, n):
        if self.stage is None or self.stage_bytes < n:
            if self.stage is not None:
                self.stage.release()
            self.stage = self.gpu.buffer(n)
            self.stage_bytes = n

    def start_experts(self, L, top):
        """Issue the preads of this layer's routed experts and return at once, so
        the shared expert can run on the GPU while flash delivers the bytes."""
        m = self.m
        b = f"blk.{L}."
        tg, tu, td = (m.tensor(b + f"ffn_{p}_exps.weight") for p in ("gate", "up", "down"))
        E = tg.dims[2]
        per = [t.nbytes // E for t in (tg, tu, td)]
        uniq = [int(e) for e in np.unique(top)]
        span = sum(per)
        self._ensure_stage(span * len(uniq))
        t0 = time.perf_counter()
        jobs = []
        for i, e in enumerate(uniq):
            base = i * span
            for k, t in enumerate((tg, tu, td)):
                jobs.append(self.pool.submit(self._pread_into, t.file.fd, self.stage, base + sum(per[:k]),
                                             t.offset + e * per[k], per[k]))
        return {"L": L, "jobs": jobs, "uniq": uniq, "per": per, "span": span, "t": (tg, tu, td), "t0": t0}

    def experts(self, L, X, top, wts, handle=None):
        h = handle or self.start_experts(L, top)
        tg, tu, td = h["t"]
        per, span, uniq = h["per"], h["span"], h["uniq"]
        tw = time.perf_counter()
        for j in h["jobs"]:
            j.result()
        self.stats["flash_wait_s"] = self.stats.get("flash_wait_s", 0.0) + time.perf_counter() - tw
        self.stats["flash_s"] += time.perf_counter() - h["t0"]
        self.stats["expert_bytes"] += span * len(uniq)
        self.stats["experts_unique"] += len(uniq)
        X = np.ascontiguousarray(X, np.float32)
        T, H = X.shape
        F = tg.dims[1]
        # 2. gate + up for every expert in one round trip (tokens routed to it)
        groups = [np.nonzero((top == e).any(axis=1))[0] for e in uniq]
        xv = self.xbuf.view(np.float32)
        cb, enc = self.gpu.begin()
        xoff = yoff = 0
        plan = []
        for i, (e, toks) in enumerate(zip(uniq, groups)):
            n = len(toks)
            xv[xoff // 4: xoff // 4 + n * H] = X[toks].reshape(-1)
            base = i * span
            self._encode_mv(enc, tg.type_id, self.stage, base, F, H, tg.row_bytes, xoff, yoff, n)
            self._encode_mv(enc, tu.type_id, self.stage, base + per[0], F, H, tu.row_bytes, xoff, yoff + n * F * 4, n)
            plan.append((xoff, yoff, n))
            xoff += n * H * 4
            yoff += 2 * n * F * 4
        self.gpu.end(cb, enc)
        yv = self.ybuf.view(np.float32)
        # 3. SwiGLU on the CPU, then every down projection in one round trip
        cb, enc = self.gpu.begin()
        xoff2 = 0
        down_plan = []
        for i, (e, (xo, yo, n)) in enumerate(zip(uniq, plan)):
            g = yv[yo // 4: yo // 4 + n * F].reshape(n, F)
            u = yv[yo // 4 + n * F: yo // 4 + 2 * n * F].reshape(n, F)
            h = (g / (1.0 + np.exp(-g)) * u).astype(np.float32)
            xv[xoff2 // 4: xoff2 // 4 + n * F] = h.reshape(-1)
            down_plan.append((xoff2, n))
            xoff2 += n * F * 4
        yoff = 0
        outs = []
        for i, (xo, n) in enumerate(down_plan):
            self._encode_mv(enc, td.type_id, self.stage, i * span + per[0] + per[1], H, F, td.row_bytes, xo, yoff, n)
            outs.append((yoff, n))
            yoff += n * H * 4
        self.gpu.end(cb, enc)
        out = np.zeros_like(X)
        for (yo, n), e, toks in zip(outs, uniq, groups):
            d = yv[yo // 4: yo // 4 + n * H].reshape(n, H)
            w = (wts[toks] * (top[toks] == e)).sum(axis=1)[:, None]
            out[toks] += d * w
        return out

    def layer_done(self, L):
        self.progress(event="layer", layer=L)
