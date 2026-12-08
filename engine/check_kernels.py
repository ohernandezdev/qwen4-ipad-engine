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
from forward_gpu import MVGArgs, gpu_source  # noqa: E402

EXTRA = ["blk.0.hc_attn_up.weight", "blk.0.ffn_down_shexp.weight", "blk.0.ffn_down_exps.weight"]


def main():
    m = Qwen4Model(sys.argv[1], sys.argv[2])
    gpu = GPU(gpu_source())
    rng = np.random.default_rng(3)
    picked = {}
    for name, t in m.t.items():
        if t.type_id in KERNEL and t.type_id not in picked and t.dims[0] % 32 == 0 and len(t.dims) >= 2:
            picked[t.type_id] = name
    jobs = [(tid, name) for tid, name in sorted(picked.items())] + [(m.tensor(n).type_id, n) for n in EXTRA]
    res = {"device": gpu.name, "msl_compile_s": gpu.compile_s, "kernels": {}}
    offs = gpu.buffer(16)
    for tid, name in jobs:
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
        lanes = min(32, cols // 32)
        per_tg = 4 * (32 // lanes)
        half = (rows // 2) * rb
        for T in (1, 3, 11):
            X = rng.normal(size=(T, cols)).astype(np.float32)
            xb = gpu.buffer(X.nbytes)
            xb.view(np.float32)[:] = X.reshape(-1)
            ref = X.astype(np.float64) @ W.T
            scale = float(np.max(np.abs(ref))) or 1.0
            for fam in ("mv", "mvg", "mvg2", "mvgN"):
                yb = gpu.buffer(T * rows * 4)
                cb, enc = gpu.begin()
                if fam == "mv":
                    gpu.dispatch(enc, KERNEL[tid], [(wbuf, 0), (xb, 0), (yb, 0)], [(3, MVArgs(rows, cols, rb, T))],
                                 (rows, (T + 7) // 8, 1), (32, 1, 1))
                elif fam == "mvgN":
                    nt = 1 if T == 1 else 4 if T <= 4 else 8
                    offs.view(np.uint32, 4)[:] = 0
                    gpu.dispatch(enc, f"mvg{nt}_" + KERNEL[tid][3:], [(wbuf, 0), (xb, 0), (yb, 0), None, (offs, 0)],
                                 [(3, MVGArgs(rows, cols, rb, T, 0, 0, lanes, cols, rows))],
                                 ((rows + per_tg - 1) // per_tg, 1, (T + nt - 1) // nt), (128, 1, 1))
                elif fam == "mvg":
                    offs.view(np.uint32, 4)[:] = 0
                    gpu.dispatch(enc, "mvg_" + KERNEL[tid][3:], [(wbuf, 0), (xb, 0), (yb, 0), None, (offs, 0)],
                                 [(3, MVGArgs(rows, cols, rb, T, 0, 0, lanes, cols, rows))],
                                 ((rows + per_tg - 1) // per_tg, 1, (T + 7) // 8), (128, 1, 1))
                else:   # two matrices in one dispatch (how routed experts run): rows split in halves
                    r2 = rows // 2
                    offs.view(np.uint32, 4)[:2] = [0, half]
                    gpu.dispatch(enc, "mvg_" + KERNEL[tid][3:], [(wbuf, 0), (xb, 0), (yb, 0), None, (offs, 0)],
                                 [(3, MVGArgs(r2, cols, rb, T, 0, r2 * T, lanes, cols, r2))],
                                 ((r2 + per_tg - 1) // per_tg, 2, (T + 7) // 8), (128, 1, 1))
                gpu.end(cb, enc)
                got = yb.view(np.float32, T * rows)
                if fam == "mvg2":
                    r2 = rows // 2
                    got = np.concatenate([got[:T * r2].reshape(T, r2), got[T * r2:2 * T * r2].reshape(T, r2)], axis=1)
                    refc = ref[:, :2 * r2]
                else:
                    got, refc = got.reshape(T, rows), ref
                err = float(np.max(np.abs(got - refc)))
                out[f"{fam}_T{T}"] = {"max_abs_err": err, "rel_err": err / scale}
        ok = all(v["rel_err"] < 1e-4 for v in out.values())
        res["kernels"][f"{KERNEL[tid]}:{name}"] = {"tensor": name, "type": t.type, "rows": rows, "cols": cols, **out, "pass": ok}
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
