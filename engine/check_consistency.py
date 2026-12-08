#!/usr/bin/env python3
"""State-handling check: one prefill of N tokens must give the same logits as
prefill(k) followed by N-k single-token decode steps (recurrent DeltaNet and
conv states, KV cache, PLE conv history, Engram n-gram window).
  check_consistency.py <main> <engram> <backend cpu|metal> <ids,comma> <k> [out.json]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Qwen4Model  # noqa: E402
from forward import Qwen4Engine  # noqa: E402


def logsm(z):
    z = z.astype(np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def main():
    main_p, eng_p, backend, ids, k = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], int(sys.argv[5])
    m = Qwen4Model(main_p, eng_p, nocache=(backend == "metal"))
    if backend == "cpu":
        from backend_cpu import CPUBackend
        be = CPUBackend(m)
    else:
        from backend_metal import MetalBackend
        be = MetalBackend(m)
    eng = Qwen4Engine(m, be)
    full = logsm(eng.forward(ids, logits_for="all"))[k - 1:]
    eng.reset()
    inc = [logsm(eng.forward(ids[:k]))[-1]]
    for t in ids[k:]:
        inc.append(logsm(eng.forward([t]))[-1])
    inc = np.stack(inc)
    diff = np.abs(full - inc).max(axis=1)
    top_full, top_inc = full.argmax(axis=1), inc.argmax(axis=1)
    res = {"backend": backend, "ids": ids, "k": k, "max_abs_dlogp_per_pos": diff.tolist(),
           "argmax_equal": bool((top_full == top_inc).all()),
           "top1_full": top_full.tolist(), "top1_inc": top_inc.tolist(),
           "full_top5_last": np.argsort(-full[-1])[:5].tolist(),
           "full_logp_top5_last": np.sort(full[-1])[::-1][:5].tolist()}
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 6:
        with open(sys.argv[6], "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
