#!/usr/bin/env python3
"""Offline expert-cache simulation on a routing trace recorded on the iPad
(result_routes.json from engine/run.py --backend gpu).

  cache_sim.py <routes.json> [slot_mb=0.805]

Prints hit rates over the decode part for LRU (what the engine runs), LFU
with decay, LRU with a frequency-pinned partition, and Belady's optimal
(an upper bound no online policy can beat), at several cache sizes.
"""
import collections
import json
import sys


def calls(trace):
    """One access set per (forward call, layer): the unique experts of that layer."""
    out = []
    for pos, L, top in trace:
        out.append((pos, len(top), sorted({(L, e) for row in top for e in row})))
    return out


def lru(seq, cap):
    c = collections.OrderedDict()
    h = m = 0
    for _, _, keys in seq:
        for k in keys:
            if k in c:
                c.move_to_end(k); h += 1
            else:
                m += 1
                if len(c) >= cap:
                    c.popitem(last=False)
                c[k] = 1
    return h, m


def lfu_decay(seq, cap, decay=0.995):
    score, c, h, m = collections.defaultdict(float), set(), 0, 0
    for _, _, keys in seq:
        for k in list(score):
            score[k] *= decay
        for k in keys:
            score[k] += 1.0
            if k in c:
                h += 1
            else:
                m += 1
                if len(c) >= cap:
                    victim = min((x for x in c if x not in keys), key=lambda x: score[x])
                    c.discard(victim)
                c.add(k)
    return h, m


def belady(seq, cap):
    flat = [k for _, _, keys in seq for k in keys]
    nxt = [0] * len(flat)
    last = {}
    for i in range(len(flat) - 1, -1, -1):
        nxt[i] = last.get(flat[i], 1 << 60)
        last[flat[i]] = i
    c, h, m = {}, 0, 0
    import heapq
    heap = []
    for i, k in enumerate(flat):
        if k in c:
            h += 1
        else:
            m += 1
            if len(c) >= cap:
                while True:
                    nx, key = heapq.heappop(heap)
                    nx = -nx
                    if key in c and c[key] == nx:
                        del c[key]
                        break
        c[k] = nxt[i]
        heapq.heappush(heap, (-nxt[i], k))
    return h, m


def main():
    trace = json.load(open(sys.argv[1]))
    slot_mb = float(sys.argv[2]) if len(sys.argv) > 2 else 0.805
    seq = calls(trace)
    n_prefill = sum(1 for _, T, _ in seq if T > 1)
    dec_start = max(i for i, (_, T, _) in enumerate(seq) if T > 1) + 1 if n_prefill else 0
    print(f"{len(seq)} layer-calls ({n_prefill} prefill), decode accesses from call {dec_start}")
    for mb in (1536, 2048, 2560, 3072, 3584, 4096):
        cap = int(mb / slot_mb)
        row = [f"{mb:5d} MB ({cap:5d} slots)"]
        for name, f in (("LRU", lru), ("LFUdecay", lfu_decay), ("Belady", belady)):
            # warm on prefill, count decode only
            h0, m0 = f(seq[:dec_start], cap) if dec_start else (0, 0)
            h1, m1 = f(seq, cap)
            h, m = h1 - h0, m1 - m0
            row.append(f"{name} {100 * h / (h + m):5.1f}%")
        print("  ".join(row), flush=True)


if __name__ == "__main__":
    main()
