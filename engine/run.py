#!/usr/bin/env python3
"""Run Qwen4-35B-A3B end to end: prefill a prompt (token ids), greedy-decode N
tokens, report top log-probs per step and measured prefill/decode tok/s.

  run.py --main M.gguf --engram E.gguf --backend cpu|metal --prompt-ids 760,6511,... \
         --n-predict 12 [--out result.json] [--progress progress.jsonl] [--ubatch 64]

The prompt is given as token ids (tokenizer: llama.cpp /tokenize or the GGUF
vocab); the engine decodes generated ids with the GGUF vocab for display.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Qwen4Model, detokenize  # noqa: E402
from forward import Qwen4Engine  # noqa: E402


def log_softmax(z):
    z = z.astype(np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def progress_writer(path):
    if not path:
        return lambda **k: None
    f = open(path, "a")

    def w(**rec):
        rec["t"] = round(time.time(), 3)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--engram", required=True)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "metal", "gpu"],
                    help="cpu: numpy oracle; metal: numpy + Metal mat-vecs; gpu: GPU-resident forward")
    ap.add_argument("--prompt-ids", required=True)
    ap.add_argument("--n-predict", type=int, default=12)
    ap.add_argument("--ubatch", type=int, default=64)
    ap.add_argument("--out")
    ap.add_argument("--progress")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--expert-cache-mb", type=int, default=0, help="gpu backend: LRU expert cache size")
    ap.add_argument("--kernels", default="mvg", choices=["mvg", "mv"], help="gpu backend: mat-vec kernel family")
    ap.add_argument("--page-cache", action="store_true",
                    help="let iPadOS cache expert reads in its unified buffer cache (no F_NOCACHE): a second, "
                         "OS-managed RAM tier outside the app's memory limit")
    ap.add_argument("--emulate-ggml", action="store_true", help="CPU only: llama.cpp-style activation rounding")
    ap.add_argument("--f32-weights", action="store_true", help="CPU only: keep dequantized weights in f32")
    ap.add_argument("--cpu-cache-mb", type=int, default=6144, help="CPU only: dequantized-weight cache")
    a = ap.parse_args()

    prog = progress_writer(a.progress)
    t0 = time.perf_counter()
    m = Qwen4Model(a.main, a.engram, nocache=(a.backend != "cpu" and not a.page_cache))
    if a.backend == "cpu":
        from backend_cpu import CPUBackend
        be = CPUBackend(m, cache_bytes=a.cpu_cache_mb << 20, f32=a.f32_weights, emulate_ggml=a.emulate_ggml)
        eng = Qwen4Engine(m, be)
    elif a.backend == "metal":
        from backend_metal import MetalBackend
        be = MetalBackend(m, progress=prog)
        eng = Qwen4Engine(m, be)
    else:
        from forward_gpu import Qwen4GPUEngine
        eng = be = Qwen4GPUEngine(m, max_t=a.ubatch, progress=prog, cache_bytes=a.expert_cache_mb << 20, kernels=a.kernels)
        resident = eng.preload()
        prog(event="preloaded", resident_bytes=resident)
    load_s = time.perf_counter() - t0
    prog(event="loaded", seconds=load_s)
    vocab = m.load_vocab()

    ids = [int(x) for x in a.prompt_ids.split(",")]
    steps = []
    # prefill in ubatches
    tp = time.perf_counter()
    for i in range(0, len(ids), a.ubatch):
        logits = eng.forward(ids[i:i + a.ubatch])
    prefill_s = time.perf_counter() - tp
    prog(event="prefill", tokens=len(ids), seconds=prefill_s)

    def snap():
        st = dict(getattr(be, "stats", {}))
        g = getattr(be, "gpu", None)
        if g is not None:
            st["gpu_s"], st["gpu_syncs"], st["gpu_exec_s"] = g.gpu_s, g.syncs, g.gpu_exec_s
        return st

    out_ids = []
    decode_times = []
    s0 = snap()
    for step in range(a.n_predict):
        lp = log_softmax(logits[-1])
        top = np.argsort(-lp)[: a.top]
        nxt = int(top[0])
        steps.append({"id": nxt, "token": vocab[nxt], "top": [[int(i), float(lp[i])] for i in top]})
        out_ids.append(nxt)
        prog(event="token", step=step, id=nxt, top=steps[-1]["top"][:3])
        if step == a.n_predict - 1:
            break
        td = time.perf_counter()
        logits = eng.forward([nxt])
        decode_times.append(time.perf_counter() - td)

    s1 = snap()
    nd = max(1, len(decode_times))
    per_tok = {k: (s1[k] - s0.get(k, 0)) / nd for k in s1 if isinstance(s1[k], (int, float)) and k in s0}
    res = {
        "decode_per_token": per_tok,
        "backend": a.backend, "prompt_ids": ids, "generated_ids": out_ids,
        "text": detokenize(vocab, out_ids), "steps": steps, "load_s": load_s,
        "prefill_tokens": len(ids), "prefill_s": prefill_s, "prefill_tok_s": len(ids) / prefill_s,
        "decode_tokens": len(decode_times), "decode_s": sum(decode_times),
        "decode_tok_s": len(decode_times) / sum(decode_times) if decode_times else None,
        "decode_ms_each": [round(x * 1e3, 1) for x in decode_times],
        "backend_stats": getattr(be, "stats", {}),
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
    prog(event="done", prefill_tok_s=res["prefill_tok_s"], decode_tok_s=res["decode_tok_s"])
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}, indent=1))
    for s in steps[:4]:
        print(s["id"], repr(s["token"]), [(i, round(l, 3)) for i, l in s["top"]])


if __name__ == "__main__":
    main()
