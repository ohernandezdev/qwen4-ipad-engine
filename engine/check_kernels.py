#!/usr/bin/env python3
"""On-device check of every quantized mat-vec kernel against gguf-py.

For each weight type in the model it takes real rows from a real tensor,
runs the Metal kernel with T=1 and T=11 token vectors (tiles of 8), and
compares with gguf-py dequantize (the reference, not our fast paths) times X.
  check_kernels.py <main.gguf> <engram.gguf> [out.json]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Qwen4Model, dequant_reference  # noqa: E402
from metal_rt import GPU, MVArgs, kernel_source  # noqa: E402
from backend_metal import KERNEL, find_kernels_dir  # noqa: E402


def main():
    m = Qwen4Model(sys.argv[1], sys.argv[2])
    gpu = GPU(kernel_source(find_kernels_dir()))
    rng = np.random.default_rng(3)
    picked = {}
    for name, t in m.t.items():
        if t.type_id in KERNEL and t.type_id not in picked and t.dims[0] % 32 == 0 and len(t.dims) >= 2:
            picked[t.type_id] = name
    res = {"device": gpu.name, "msl_compile_s": gpu.compile_s, "kernels": {}}
    for tid, name in sorted(picked.items()):
        t = m.tensor(name)
        cols = t.dims[0]
        rows = min(96, t.rows)
        start = (t.rows // 3) // 8 * 8
        rb = t.row_bytes
        raw = t.file.pread(t.offset + start * rb, rows * rb)
        W = dequant_reference(np.frombuffer(raw, np.uint8), tid, cols).astype(np.float64)
        wbuf = gpu.buffer(len(raw))
        wbuf.memview(0, len(raw))[:] = raw
        out = {}
        for T in (1, 11):
            X = rng.normal(size=(T, cols)).astype(np.float32)
            xb = gpu.buffer(X.nbytes)
            xb.view(np.float32)[:] = X.reshape(-1)
            yb = gpu.buffer(T * rows * 4)
            cb, enc = gpu.begin()
            gpu.dispatch(enc, KERNEL[tid], [(wbuf, 0), (xb, 0), (yb, 0)], [(3, MVArgs(rows, cols, rb, T))],
                         (rows, (T + 7) // 8, 1), (32, 1, 1))
            gpu.end(cb, enc)
            got = yb.view(np.float32, T * rows).reshape(T, rows)
            ref = X.astype(np.float64) @ W.T
            err = float(np.max(np.abs(got - ref)))
            scale = float(np.max(np.abs(ref))) or 1.0
            out[f"T{T}"] = {"max_abs_err": err, "rel_err": err / scale}
        ok = all(v["rel_err"] < 1e-4 for v in out.values())
        res["kernels"][KERNEL[tid]] = {"tensor": name, "type": t.type, "rows": rows, "cols": cols, **out, "pass": ok}
        print(KERNEL[tid], t.type, name, out, "PASS" if ok else "FAIL", flush=True)
    res["ok"] = all(k["pass"] for k in res["kernels"].values())
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            json.dump(res, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
    print("ALL PASS" if res["ok"] else "SOME FAILED")


if __name__ == "__main__":
    main()
