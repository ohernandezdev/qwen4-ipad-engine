#!/usr/bin/env python3
"""Mat-vec kernel bandwidth on real tensors (decode shape, T=1).

  bench_kernels.py <main.gguf> <engram.gguf> <out.json> [kernel-prefix]

For each tensor: upload it, run the kernel `reps` times inside one command
buffer, and report GPU execution time per call and effective GB/s
(weight bytes / time). kernel-prefix selects a kernel family ("mv_" default,
"mv2_" for the optimised variants) so both can be compared on the same rows.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Qwen4Model  # noqa: E402
from metal_rt import MVArgs, send, c_double  # noqa: E402
from backend_metal import KERNEL  # noqa: E402
from forward_gpu import gpu_source, mv_dispatch_shape  # noqa: E402
from metal_rt import GPU  # noqa: E402

TENSORS = ["output.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.hc_attn_down_inject.weight",
           "blk.0.hc_attn_up.weight", "blk.0.ffn_gate_inp.weight", "blk.3.attn_q.weight", "blk.0.ffn_down_shexp.weight",
           "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.32.ffn_down_exps.weight"]


def main():
    m = Qwen4Model(sys.argv[1], sys.argv[2])
    prefix = sys.argv[4] if len(sys.argv) > 4 else "mv_"
    gpu = GPU(gpu_source())
    res = {"device": gpu.name, "prefix": prefix, "kernels": []}
    for name in TENSORS:
        t = m.tensor(name)
        if len(t.dims) == 3:                      # one expert slice
            rows, rb = t.dims[1], t.row_bytes
            nbytes = rows * rb
        else:
            rows, rb, nbytes = t.dims[1], t.row_bytes, t.nbytes
        cols = t.dims[0]
        w = gpu.buffer(nbytes)
        w.memview(0, nbytes)[:] = t.file.pread(t.offset, nbytes)
        x = gpu.buffer(cols * 4)
        x.view(np.float32)[:] = np.random.default_rng(0).normal(size=cols).astype(np.float32)
        y = gpu.buffer(rows * 4)
        kern = KERNEL[t.type_id].replace("mv_", prefix)
        groups, tg = mv_dispatch_shape(prefix, rows, 1)
        reps = max(3, min(200, int(2e9 // max(nbytes, 1))))
        for warm in range(2):
            cb, enc = gpu.begin()
            for _ in range(reps if warm else 1):
                gpu.dispatch(enc, kern, [(w, 0), (x, 0), (y, 0)], [(3, MVArgs(rows, cols, rb, 1))], groups, tg)
            send(enc, "endEncoding", None)
            send(cb, "commit", None)
            send(cb, "waitUntilCompleted", None)
            dt = send(cb, "GPUEndTime", c_double) - send(cb, "GPUStartTime", c_double)
        per = dt / reps
        r = {"tensor": name, "type": t.type, "rows": rows, "cols": cols, "bytes": nbytes, "reps": reps,
             "us_per_call": per * 1e6, "GBps": nbytes / per / 1e9}
        res["kernels"].append(r)
        print(f"{kern:14s} {t.type:8s} {name:34s} {rows:7d}x{cols:5d} {nbytes/1e6:8.2f} MB {per*1e6:9.1f} us {nbytes/per/1e9:7.1f} GB/s",
              flush=True)
        w.release(); x.release(); y.release()
    with open(sys.argv[3], "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
