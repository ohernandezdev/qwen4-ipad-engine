#!/usr/bin/env python3
"""Compare the engine's traced tensors with llama.cpp llama-eval-callback output.

  compare_evalcb.py <evalcb.txt> <main.gguf> <engram.gguf> <ids,comma>

Runs the CPU backend with tracing on the same tokens, then prints, per
llama.cpp tensor name (in graph order), the relative difference of the sums.
"""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))


def parse(path):
    out = []
    name = None
    rx = re.compile(r"common_debug_cb_eval:\s+(.+?) = \((\w+)\)\s+(\w+)\(.*\) = \{([\d, ]+)\}")
    for line in open(path):
        m = rx.match(line)
        if m:
            name = (m.group(1).strip(), m.group(3), m.group(4))
            continue
        s = line.strip()
        if s.startswith("sum = ") and name:
            out.append((name[0], name[1], name[2], float(s[6:])))
            name = None
    return out


def main():
    from model import Qwen4Model
    from backend_cpu import CPUBackend
    from forward import Qwen4Engine
    ref = parse(sys.argv[1])
    m = Qwen4Model(sys.argv[2], sys.argv[3])
    eng = Qwen4Engine(m, CPUBackend(m))
    eng.trace = {}
    ids = [int(x) for x in sys.argv[4].split(",")]
    eng.forward(ids)
    seen = {}
    rows = []
    for name, op, shape, s in ref:
        if name not in eng.trace:
            continue
        i = seen.get(name, 0)
        seen[name] = i + 1
        if i >= len(eng.trace[name]):
            continue
        mine = eng.trace[name][i]
        ms = float(mine.sum())
        rel = abs(ms - s) / max(abs(s), 1e-6)
        rows.append((name, op, shape, s, ms, rel))
        print(f"{name:28s} {op:12s} {shape:18s} llama {s:16.6f} engine {ms:16.6f} rel {rel:9.2e}", flush=True)


if __name__ == "__main__":
    main()
