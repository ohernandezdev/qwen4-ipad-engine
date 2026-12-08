#!/usr/bin/env python3
"""metal_probe.py: run the Qwen4 Metal kernels on the iPad from a-Shell.

a-Shell has no Swift or Metal compiler, but its CPython ships ctypes, and
Metal compiles MSL source at runtime (newLibraryWithSource:). This script
drives Metal through the Objective-C runtime with ctypes, compiles
Qwen4Kernels.metal ON THE DEVICE and checks every kernel against a numpy
reference. It is how the phase-1 kernels get verified without a Mac.

Checks (all on real M4 hardware when run on the iPad):
  device     name, Apple GPU family, unified memory, working-set limit
  compile    Qwen4Kernels.metal compiles; every kernel gets a pipeline
  rmsnorm    vs numpy, n = 2048
  gdn        gated delta rule step vs numpy, real dims (32 V / 16 QK heads, S=128), 2 steps
  iq4nl      mat-vec on REAL Engram rows (IQ4_NL) vs numpy dequant
  engram     engram_dequant_iq4_nl on real rows vs numpy
  moe        swiglu + moe_combine vs numpy
  bandwidth  GPU read bandwidth over a 512 MiB buffer (planner input)

Writes metal_result.json next to the job (or prints when run by hand).
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
c_void_p, c_char_p, c_ulong, c_uint, c_bool, c_double = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong,
                                                          ctypes.c_uint32, ctypes.c_bool, ctypes.c_double)

objc = None
Metal = None
_MSG = None
_cache = {}


def _load():
    """Load libobjc and Metal (Apple platforms only; lazy so Linux can import this module)."""
    global objc, Metal, _MSG
    if objc is not None:
        return
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.restype = c_void_p
    objc.objc_getClass.argtypes = [c_char_p]
    objc.sel_registerName.restype = c_void_p
    objc.sel_registerName.argtypes = [c_char_p]
    objc.objc_autoreleasePoolPush.restype = c_void_p
    objc.objc_autoreleasePoolPop.argtypes = [c_void_p]
    _MSG = ctypes.cast(objc.objc_msgSend, c_void_p).value
    Metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    Metal.MTLCreateSystemDefaultDevice.restype = c_void_p


def send(obj, sel, restype=c_void_p, argtypes=(), *args):
    key = (restype, tuple(argtypes))
    fn = _cache.get(key)
    if fn is None:
        fn = ctypes.CFUNCTYPE(restype, c_void_p, c_void_p, *argtypes)(_MSG)
        _cache[key] = fn
    return fn(obj, objc.sel_registerName(sel.encode()), *args)


def nsstr(s):
    return send(objc.objc_getClass(b"NSString"), "stringWithUTF8String:", c_void_p, [c_char_p], s.encode())


def pystr(ns):
    if not ns:
        return None
    return send(ns, "UTF8String", c_char_p).decode()


class MTLSize(ctypes.Structure):
    _fields_ = [("width", c_ulong), ("height", c_ulong), ("depth", c_ulong)]


SHARED = 0  # MTLResourceStorageModeShared


class GPU:
    def __init__(self, source):
        self.dev = Metal.MTLCreateSystemDefaultDevice()
        if not self.dev:
            raise RuntimeError("MTLCreateSystemDefaultDevice returned nil")
        self.queue = send(self.dev, "newCommandQueue")
        err = c_void_p(0)
        t0 = time.perf_counter()
        self.lib = send(self.dev, "newLibraryWithSource:options:error:", c_void_p,
                        [c_void_p, c_void_p, ctypes.POINTER(c_void_p)], nsstr(source), None, ctypes.byref(err))
        self.compile_s = time.perf_counter() - t0
        if not self.lib:
            raise RuntimeError("MSL compile failed: " + str(pystr(send(err.value, "localizedDescription"))))
        self.pipes = {}

    def info(self):
        fam = {f"apple{n}": bool(send(self.dev, "supportsFamily:", c_bool, [ctypes.c_long], 1000 + n)) for n in (7, 8, 9, 10)}
        return {"name": pystr(send(self.dev, "name")),
                "families": fam,
                "unified_memory": bool(send(self.dev, "hasUnifiedMemory", c_bool)),
                "recommended_max_working_set": send(self.dev, "recommendedMaxWorkingSetSize", ctypes.c_uint64),
                "max_buffer_length": send(self.dev, "maxBufferLength", c_ulong),
                "msl_compile_seconds": self.compile_s}

    def pipe(self, name):
        if name not in self.pipes:
            fn = send(self.lib, "newFunctionWithName:", c_void_p, [c_void_p], nsstr(name))
            if not fn:
                raise RuntimeError(f"kernel {name} not found")
            err = c_void_p(0)
            ps = send(self.dev, "newComputePipelineStateWithFunction:error:", c_void_p,
                      [c_void_p, ctypes.POINTER(c_void_p)], fn, ctypes.byref(err))
            if not ps:
                raise RuntimeError(f"pipeline {name}: {pystr(send(err.value, 'localizedDescription'))}")
            self.pipes[name] = ps
        return self.pipes[name]

    def buffer(self, arr_or_len):
        if isinstance(arr_or_len, int):
            return send(self.dev, "newBufferWithLength:options:", c_void_p, [c_ulong, c_ulong], arr_or_len, SHARED), None
        a = np.ascontiguousarray(arr_or_len)
        b = send(self.dev, "newBufferWithBytes:length:options:", c_void_p, [c_void_p, c_ulong, c_ulong],
                 a.ctypes.data, a.nbytes, SHARED)
        return b, a

    @staticmethod
    def view(buf, dtype, count):
        ptr = send(buf, "contents", c_void_p)
        return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(np.ctypeslib.as_ctypes_type(dtype))), (count,))

    def run(self, name, buffers, params, grid, tg, threads_grid=False):
        """buffers: list of MTLBuffer ids; params: list of (index, ctypes object) via setBytes."""
        cb = send(self.queue, "commandBuffer")
        enc = send(cb, "computeCommandEncoder")
        send(enc, "setComputePipelineState:", None, [c_void_p], self.pipe(name))
        for i, b in enumerate(buffers):
            send(enc, "setBuffer:offset:atIndex:", None, [c_void_p, c_ulong, c_ulong], b, 0, i)
        for idx, obj in params:
            send(enc, "setBytes:length:atIndex:", None, [c_void_p, c_ulong, c_ulong],
                 ctypes.addressof(obj), ctypes.sizeof(obj), idx)
        sel = "dispatchThreads:threadsPerThreadgroup:" if threads_grid else "dispatchThreadgroups:threadsPerThreadgroup:"
        send(enc, sel, None, [MTLSize, MTLSize], MTLSize(*grid), MTLSize(*tg))
        send(enc, "endEncoding", None)
        send(cb, "commit", None)
        send(cb, "waitUntilCompleted", None)
        err = send(cb, "error")
        if err:
            raise RuntimeError(f"{name}: {pystr(send(err, 'localizedDescription'))}")
        return send(cb, "GPUEndTime", c_double) - send(cb, "GPUStartTime", c_double)


# ---------------------------------------------------------------- references

KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def deq_iq4nl(raw, width):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:]
    lo, hi = KV[q & 15], KV[q >> 4]
    return (np.concatenate([lo, hi], axis=1) * d).reshape(-1, width)


def gdn_ref(Mt, q, k, v, g, beta, qk):
    """Mt: [H][S][S] in ggml layout (row j = column j of S)."""
    H, S, _ = Mt.shape
    Mt = Mt.astype(np.float64).copy()
    out = np.zeros((H, S))
    for h in range(H):
        kh, qh = k[h % qk], q[h % qk]
        Mt[h] *= np.exp(g[h])
        delta = (v[h] - Mt[h] @ kh) * beta[h]
        Mt[h] += np.outer(delta, kh)
        out[h] = Mt[h] @ qh / np.sqrt(S)
    return Mt, out


def maxerr(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


# ---------------------------------------------------------------- checks

def main(engram_path=None, out_path=None):
    _load()
    pool = objc.objc_autoreleasePoolPush()
    res = {"ok": False}
    rng = np.random.default_rng(7)
    try:
        src = open(os.path.join(HERE, "Qwen4Kernels.metal")).read()
        gpu = GPU(src)
        res["device"] = gpu.info()
        names = ["rms_norm_f32", "gated_delta_net_step_f32", "mul_mv_iq4_nl_f32", "engram_dequant_iq4_nl",
                 "moe_combine_f32", "swiglu_f32", "bandwidth_read"]
        res["compile"] = {n: bool(gpu.pipe(n)) for n in names}

        # RMSNorm
        n = 2048
        x = rng.normal(size=(4, n)).astype(np.float32)
        w = rng.normal(size=n).astype(np.float32)
        bx, _ = gpu.buffer(x); bw, _ = gpu.buffer(w); by, _ = gpu.buffer(x.nbytes)

        class RP(ctypes.Structure): _fields_ = [("n", c_uint), ("eps", ctypes.c_float)]
        gpu.run("rms_norm_f32", [bx, bw, by], [(3, RP(n, 1e-6))], (4, 1, 1), (256, 1, 1))
        ref = x / np.sqrt((x.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + 1e-6) * w
        res["rmsnorm"] = {"max_abs_err": maxerr(gpu.view(by, np.float32, x.size).reshape(4, n), ref)}

        # Gated DeltaNet, real dims
        S, qk, H = 128, 16, 32
        Mt = rng.normal(0, 0.05, (H, S, S)).astype(np.float32)
        def l2(a): return (a / np.linalg.norm(a, axis=-1, keepdims=True)).astype(np.float32)
        q, k = l2(rng.normal(size=(qk, S))), l2(rng.normal(size=(qk, S)))
        v = rng.normal(size=(H, S)).astype(np.float32)
        g = (np.log1p(np.exp(rng.normal(size=H))) * -np.exp(rng.normal(size=H))).astype(np.float32)
        beta = (1 / (1 + np.exp(-rng.normal(size=H)))).astype(np.float32)
        bs, _ = gpu.buffer(Mt); bq, _ = gpu.buffer(q); bk, _ = gpu.buffer(k); bv, _ = gpu.buffer(v)
        bg, _ = gpu.buffer(g); bb, _ = gpu.buffer(beta); bo, _ = gpu.buffer(H * S * 4)

        class GP(ctypes.Structure): _fields_ = [("S", c_uint), ("qk", c_uint), ("vh", c_uint), ("scale", ctypes.c_float)]
        errs, refM, t_gpu = [], Mt, 0.0
        for step in range(2):
            t_gpu += gpu.run("gated_delta_net_step_f32", [bs, bq, bk, bv, bg, bb, bo], [(7, GP(S, qk, H, S ** -0.5))],
                             (H, 1, 1), (S, 1, 1))
            refM, refo = gdn_ref(refM, q, k, v, g, beta, qk)
            errs.append({"out": maxerr(gpu.view(bo, np.float32, H * S).reshape(H, S), refo),
                         "state": maxerr(gpu.view(bs, np.float32, H * S * S).reshape(H, S, S), refM)})
        res["gdn"] = {"steps": errs, "gpu_seconds_per_step": t_gpu / 2}

        # IQ4_NL mat-vec and Engram dequant on real rows
        if engram_path and os.path.exists(engram_path):
            sys.path.insert(0, HERE)
            import gguf_ref
            with open(engram_path, "rb") as f:
                h = gguf_ref.parse(f.read(4096))
                rows = 4096
                f.seek(h["data_offset"] + 12345 * 72)
                raw = f.read(rows * 72)
            source = "real Engram rows 12345..16440"
        else:
            blocks = np.zeros((4096 * 4, 18), np.uint8)
            blocks[:, :2] = np.frombuffer(np.full(4096 * 4, 0.01, np.float16).tobytes(), np.uint8).reshape(-1, 2)
            blocks[:, 2:] = rng.integers(0, 256, (4096 * 4, 16), dtype=np.uint8)
            raw, rows, source = blocks.tobytes(), 4096, "synthetic"
        W = deq_iq4nl(raw, 128)
        xv = rng.normal(size=128).astype(np.float32)
        bW, _ = gpu.buffer(np.frombuffer(raw, np.uint8)); bxv, _ = gpu.buffer(xv); byv, _ = gpu.buffer(rows * 4)

        class MV(ctypes.Structure): _fields_ = [("rows", c_uint), ("cols", c_uint)]
        gpu.run("mul_mv_iq4_nl_f32", [bW, bxv, byv], [(3, MV(rows, 128))], (rows, 1, 1), (32, 1, 1))
        res["iq4nl_matvec"] = {"source": source, "rows": rows,
                               "max_abs_err": maxerr(gpu.view(byv, np.float32, rows), W.astype(np.float64) @ xv)}
        bD, _ = gpu.buffer(rows * 128 * 4)
        gpu.run("engram_dequant_iq4_nl", [bW, bD], [(2, MV(rows, 128))], (4, rows, 1), (4, 1, 1), threads_grid=True)
        res["engram_dequant"] = {"max_abs_err": maxerr(gpu.view(bD, np.float32, rows * 128).reshape(rows, 128), W)}

        # SwiGLU + MoE combine
        nn, kk = 2048, 8
        ga, up = rng.normal(size=nn).astype(np.float32), rng.normal(size=nn).astype(np.float32)
        b1, _ = gpu.buffer(ga); b2, _ = gpu.buffer(up); b3, _ = gpu.buffer(nn * 4)
        gpu.run("swiglu_f32", [b1, b2, b3], [(3, c_uint(nn))], (nn, 1, 1), (256, 1, 1), threads_grid=True)
        sw = ga / (1 + np.exp(-ga.astype(np.float64))) * up
        outs = rng.normal(size=(kk, nn)).astype(np.float32)
        wts = rng.dirichlet(np.ones(kk)).astype(np.float32)
        sh = rng.normal(size=nn).astype(np.float32)
        sg = np.array([0.3], np.float32)
        c1, _ = gpu.buffer(outs); c2, _ = gpu.buffer(wts); c3, _ = gpu.buffer(sh); c4, _ = gpu.buffer(sg); c5, _ = gpu.buffer(nn * 4)

        class CP(ctypes.Structure): _fields_ = [("n", c_uint), ("k", c_uint)]
        gpu.run("moe_combine_f32", [c1, c2, c3, c4, c5], [(5, CP(nn, kk))], (nn, 1, 1), (256, 1, 1), threads_grid=True)
        comb = wts @ outs + sh / (1 + np.exp(-0.3))
        res["moe"] = {"swiglu_max_abs_err": maxerr(gpu.view(b3, np.float32, nn), sw),
                      "combine_max_abs_err": maxerr(gpu.view(c5, np.float32, nn), comb)}

        # GPU read bandwidth
        nbytes = 512 << 20
        big, _ = gpu.buffer(nbytes)
        sink, _ = gpu.buffer(16)
        n4 = c_uint(nbytes // 16)
        gpu.run("bandwidth_read", [big, sink], [(2, n4)], (64 * 1024, 1, 1), (256, 1, 1), threads_grid=True)
        times = [gpu.run("bandwidth_read", [big, sink], [(2, n4)], (64 * 1024, 1, 1), (256, 1, 1), threads_grid=True)
                 for _ in range(10)]
        res["bandwidth"] = {"bytes": nbytes, "best_GBps": nbytes / min(times) / 1e9,
                            "median_GBps": nbytes / sorted(times)[5] / 1e9}
        tol = {"rmsnorm": 1e-4, "gdn": 1e-4, "iq4nl_matvec": 1e-2, "engram_dequant": 1e-6, "moe": 1e-4}
        res["pass"] = {
            "rmsnorm": res["rmsnorm"]["max_abs_err"] < tol["rmsnorm"],
            "gdn": all(e["out"] < tol["gdn"] and e["state"] < tol["gdn"] for e in res["gdn"]["steps"]),
            "iq4nl_matvec": res["iq4nl_matvec"]["max_abs_err"] < tol["iq4nl_matvec"],
            "engram_dequant": res["engram_dequant"]["max_abs_err"] < tol["engram_dequant"],
            "moe": max(res["moe"].values()) < tol["moe"],
        }
        res["tolerances"] = tol
        res["ok"] = all(res["pass"].values())
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        objc.objc_autoreleasePoolPop(pool)
    text = json.dumps(res, indent=1)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    print(text)
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)
