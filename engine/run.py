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
    ap.add_argument("--expert-cache-mb", type=int, default=0,
                    help="gpu backend: LRU expert cache size in MB; -1 = auto (what the OS still allows after the "
                         "resident weights, minus --headroom-mb)")
    ap.add_argument("--headroom-mb", type=int, default=700, help="auto cache: memory left free for iPadOS / Python")
    ap.add_argument("--profile-token", action="store_true", help="gpu backend: time every kernel of one extra decode step")
    ap.add_argument("--prefetch", action="store_true", help="gpu backend: prefetch predicted next-layer experts")
    ap.add_argument("--spec", type=int, default=0,
                    help="gpu backend: speculative decoding with the built-in MTP head, this many drafts per step")
    ap.add_argument("--mv-chunks-per-lane", type=int, default=4, help="gpu backend: mvg lanes per row = chunks / this")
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
        from forward_gpu import available_memory
        eng = be = Qwen4GPUEngine(m, max_t=a.ubatch, progress=prog, kernels=a.kernels)
        eng.chunks_per_lane = a.mv_chunks_per_lane
        eng.prefetch = a.prefetch
        resident = eng.preload()
        if a.spec:
            resident += eng.load_mtp()
            resident += eng.alloc_snapshots(a.spec + 1)
        avail = available_memory()
        if a.expert_cache_mb < 0 and avail:
            cache = max(0, avail - (a.headroom_mb << 20))
        else:
            cache = max(0, a.expert_cache_mb) << 20
        eng.set_cache(cache)
        from forward_gpu import thermal_state
        eng.stats["thermal_start"] = thermal_state()
        eng.stats["avail_after_preload"] = avail
        eng.stats["avail_after_cache"] = available_memory()
        prog(event="preloaded", resident_bytes=resident, avail=avail, cache_bytes=eng.stats["cache_bytes"])
    load_s = time.perf_counter() - t0
    prog(event="loaded", seconds=load_s)
    vocab = m.load_vocab()

    ids = [int(x) for x in a.prompt_ids.split(",")]
    steps = []
    # prefill in ubatches (with --spec, the MTP head also reads the prompt to fill its own KV cache)
    tp = time.perf_counter()
    h_prev = None
    for i in range(0, len(ids), a.ubatch):
        chunk = ids[i:i + a.ubatch]
        logits = eng.forward(chunk)
        if a.spec:
            hr = eng.res_rows(len(chunk))
            # MTP at position q reads (h_{q-1}, x_q)
            pairs_h = ([h_prev] if h_prev is not None else []) + [hr[r] for r in range(len(chunk) - 1)]
            pairs_t = chunk if h_prev is not None else chunk[1:]
            pos0 = i if h_prev is not None else i + 1
            if pairs_t:
                eng.mtp_forward(np.stack(pairs_h), pairs_t, pos0, want_logits=False)
            h_prev = hr[-1]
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
    spec_stats = None
    if a.spec:
        # Greedy speculative decoding: K MTP drafts, one verify pass of K+1 tokens, keep the longest
        # prefix the main model agrees with, roll the recurrent states back to it.
        K = a.spec
        x = int(np.argmax(logits[-1]))
        h = h_prev
        out_ids.append(x)
        steps.append({"id": x, "token": vocab[x], "top": []})
        acc_hist = []
        draft_s = verify_s = 0.0
        td0 = time.perf_counter()
        while len(out_ids) < a.n_predict:
            P = eng.pos
            t1 = time.perf_counter()
            drafts, tok, hh = [], x, h
            for i in range(K):
                lg, hr = eng.mtp_forward(hh[None], [tok], P + i)
                tok = int(np.argmax(lg[0]))
                drafts.append(tok)
                hh = hr[0]
            t2 = time.perf_counter()
            lg = eng.forward([x] + drafts, all_logits=True, snap=True)
            preds = [int(v) for v in np.argmax(lg, axis=1)]
            j = 0
            while j < K and preds[j] == drafts[j]:
                j += 1
            h = eng.res_rows(K + 1)[j]
            eng.rollback(j)
            t3 = time.perf_counter()
            draft_s += t2 - t1
            verify_s += t3 - t2
            acc_hist.append(j)
            new = drafts[:j] + [preds[j]]
            for i, tkn in enumerate(new):
                lp = log_softmax(lg[i])
                top = np.argsort(-lp)[: a.top]
                steps.append({"id": tkn, "token": vocab[tkn], "top": [[int(q), float(lp[q])] for q in top]})
            out_ids.extend(new)
            x = preds[j]
            prog(event="spec_step", accepted=j, tokens=len(out_ids))
        total = time.perf_counter() - td0
        out_ids = out_ids[: a.n_predict]
        steps = steps[: a.n_predict]
        n_new = len(out_ids) - 1
        decode_times = [total / max(1, n_new)] * n_new
        spec_stats = {"drafts_per_step": K, "steps": len(acc_hist), "accepted_hist": acc_hist,
                      "mean_accepted": float(np.mean(acc_hist)), "tokens_per_step": float(np.mean(acc_hist)) + 1,
                      "draft_s": draft_s, "verify_s": verify_s}
    for step in range(0 if not a.spec else a.n_predict, a.n_predict):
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
    if a.backend == "gpu":
        from forward_gpu import thermal_state
        be.stats["thermal_end"] = thermal_state()
    gpu_profile = None
    if a.profile_token and getattr(be, "gpu", None) is not None:
        be.gpu.profile = {}
        if a.spec:
            eng.forward(out_ids[-(a.spec + 1):], all_logits=True, snap=True)    # one verify-shaped pass
        else:
            eng.forward([out_ids[-1]])
        gpu_profile = {k: {"count": v[0], "us": round(v[1] * 1e6, 1)} for k, v in
                       sorted(be.gpu.profile.items(), key=lambda kv: -kv[1][1])}
        be.gpu.profile = None
    nd = max(1, len(decode_times))
    per_tok = {k: (s1[k] - s0.get(k, 0)) / nd for k in s1 if isinstance(s1[k], (int, float)) and k in s0}
    res = {
        "decode_per_token": per_tok,
        "spec": spec_stats,
        "gpu_profile": gpu_profile,
        "backend": a.backend, "prompt_ids": ids, "generated_ids": out_ids,
        "text": detokenize(vocab, out_ids), "steps": steps, "load_s": load_s,
        "prefill_tokens": len(ids), "prefill_s": prefill_s, "prefill_tok_s": len(ids) / prefill_s,
        "decode_tokens": len(decode_times), "decode_s": sum(decode_times),
        "decode_tok_s": len(decode_times) / sum(decode_times) if decode_times else None,
        "decode_ms_each": [round(x * 1e3, 1) for x in decode_times],
        "backend_stats": getattr(be, "stats", {}),
    }
    if a.out and getattr(be, "route_log", None):
        with open(os.path.splitext(a.out)[0] + "_routes.json", "w") as f:
            json.dump(be.route_log, f)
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
