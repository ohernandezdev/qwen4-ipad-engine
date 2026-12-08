#!/usr/bin/env python3
"""qbench.py: on-device storage/memory benchmark for qwen4-ipad-engine.

Runs inside a-Shell on the iPad (CPython, stdlib; numpy optional) and also on
Linux/macOS for testing. It measures the planner inputs that are assumptions
today, using the REAL GGUF files and their real tensor offsets:

  env      device, OS, memory available to the app, free disk, toolchains
  seq      sequential flash read bandwidth (8 MiB reads, F_NOCACHE)
  engram   16 random 72-byte Engram rows per token (the real n-gram hash)
  experts  expert-stream replay: per layer, 8 random experts x gate/up/down,
           read from the real file with a barrier per layer (the router of
           layer L decides layer L's experts, so no cross-layer prefetch)
  replay   experts + engram per token = flash-side decode tok/s for the
           8 GB expert-stream strategy. No math runs: this is an UPPER BOUND
           on decode speed from storage alone, not a model benchmark.
  mem      CPU memory read bandwidth with numpy (GPU bandwidth needs Metal)

Every probe appends to progress.jsonl with flush+fsync after each batch, so a
suspended or killed app loses at most one batch. Re-running the same job
skips probes already finished (resume). The last line of a finished run is
{"event": "done"} and result.json holds the summary.

Usage:
  qbench.py run <job.json>
  qbench.py selftest            (tiny synthetic GGUF, used by the Linux tests)
"""
import json
import os
import platform
import random
import shutil
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_ref  # noqa: E402  (shipped next to this file)

F_NOCACHE = 48  # Darwin <sys/fcntl.h>; bypasses the unified buffer cache
VERSION = 1


# ---------------------------------------------------------------- utilities

def open_nocache(path):
    fd = os.open(path, os.O_RDONLY)
    if sys.platform == "darwin" or platform.system() in ("Darwin", "iOS"):
        try:
            import fcntl
            fcntl.fcntl(fd, F_NOCACHE, 1)
        except (ImportError, OSError):
            pass
    elif hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return fd


def read_header(path):
    size = os.path.getsize(path)
    want = 16 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(min(want, size))
            try:
                return gguf_ref.parse(buf, size), size
            except gguf_ref.Truncated:
                if want >= size:
                    raise
                want *= 2


def kv_items(h, key):
    v = h["kv"][key]
    return v["items"] if isinstance(v, dict) else v


def percentile(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


class Progress:
    """Append-only JSONL with fsync per record."""

    def __init__(self, path):
        self.path = path
        self.done = set()
        self.started = set()
        if os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("event") == "probe_done":
                    self.done.add(r["probe"])
                elif r.get("event") == "probe_start":
                    self.started.add(r["probe"])
        self.f = open(path, "a")

    def write(self, **rec):
        rec["t"] = round(time.time(), 3)
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())


# ---------------------------------------------------------------- model map

class ModelMap:
    """Real expert and Engram offsets from the GGUF headers."""

    def __init__(self, main_path, engram_path):
        self.h, self.main_size = read_header(main_path)
        kv = self.h["kv"]
        A = "qwen4exp."
        if kv.get("general.architecture") != "qwen4exp":
            raise SystemExit(f"not a Qwen4 GGUF: {kv.get('general.architecture')}")
        self.n_main = kv[A + "block_count"] - kv[A + "nextn_predict_layers"]
        self.E = kv[A + "expert_count"]
        self.k = kv[A + "expert_used_count"]
        byname = {t["name"]: t for t in self.h["tensors"]}
        self.layers = []
        for L in range(self.n_main):
            parts = []
            for p in ("gate", "up", "down"):
                t = byname[f"blk.{L}.ffn_{p}_exps.weight"]
                parts.append((self.h["data_offset"] + t["offset"], t["nbytes"] // self.E))
            self.layers.append(parts)
        self.ple = dict(
            n_gram=kv[A + "ple.ngram_size"], per=kv[A + "ple.heads_per_ngram"],
            eos=kv[A + "ple.eos_token_id"], mult=kv_items(self.h, A + "ple.layer_multipliers"),
            offs=kv_items(self.h, A + "ple.head_offsets"), vocab=kv_items(self.h, A + "ple.head_vocab_sizes"))
        self.vocab = byname["token_embd.weight"]["dims"][1]
        he, self.engram_size = read_header(engram_path)
        t = he["tensors"][0]
        if t["name"] != "per_layer_token_embd.weight":
            raise SystemExit("second file is not the Engram split")
        self.engram_off = he["data_offset"]
        self.engram_row = t["nbytes"] // t["dims"][1]
        self.engram_rows = t["dims"][1]

    def engram_rows_for(self, ctx):
        """ctx = [t, t-1, t-2] after EOS handling (see EngramIndexer.swift)."""
        p = self.ple
        rows = []
        for n in range(2, p["n_gram"] + 1):
            mixed = (ctx[0] * p["mult"][0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * p["mult"][j]) & 0xFFFFFFFFFFFFFFFF
            for g in range(p["per"]):
                h = (n - 2) * p["per"] + g
                rows.append(mixed % p["vocab"][h] + p["offs"][h])
        return rows

    def expert_bytes_per_token(self):
        return sum(sum(sz for _, sz in parts) for parts in self.layers) * self.k


# ---------------------------------------------------------------- probes

def probe_env(job, prog, mm):
    info = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "uname": list(os.uname()), "cpu_count": os.cpu_count(),
        "tools": {t: bool(shutil.which(t)) for t in ("swift", "swiftc", "clang", "metal", "xcrun", "wasm")},
    }
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        info["numpy"] = None
    try:
        import ctypes
        import ctypes.util
        info["ctypes"] = True
        libc = ctypes.CDLL(None)
        for fn in ("os_proc_available_memory",):
            if hasattr(libc, fn):
                f = getattr(libc, fn)
                f.restype = ctypes.c_size_t
                info[fn] = int(f())
        for name in ("hw.memsize", "hw.machine", "hw.model", "hw.physicalcpu"):
            if hasattr(libc, "sysctlbyname"):
                size = ctypes.c_size_t(0)
                if libc.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) == 0:
                    buf = ctypes.create_string_buffer(size.value)
                    libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0)
                    raw = buf.raw[:size.value]
                    info[name] = struct.unpack("<Q", raw)[0] if name == "hw.memsize" and len(raw) == 8 else \
                        struct.unpack("<i", raw)[0] if name == "hw.physicalcpu" and len(raw) == 4 else \
                        raw.rstrip(b"\0").decode(errors="replace")
    except Exception as e:  # ctypes missing or restricted
        info["ctypes"] = f"unavailable: {e}"
    st = os.statvfs(HERE)
    info["free_disk_bytes"] = st.f_bavail * st.f_frsize
    if mm is not None:
        info["model"] = {"main_bytes": mm.main_size, "engram_bytes": mm.engram_size,
                         "expert_bytes_per_token": mm.expert_bytes_per_token(),
                         "engram_row_bytes": mm.engram_row, "layers": mm.n_main}
    return info


def probe_seq(job, prog, mm):
    path = job["main"]
    chunk = 8 << 20
    budget_s = job.get("seconds", 20)
    fd = open_nocache(path)
    rng = random.Random(1)
    start = rng.randrange(0, max(1, mm.main_size - (4 << 30))) // chunk * chunk
    total = 0
    t0 = time.perf_counter()
    off = start
    batch_t = t0
    while time.perf_counter() - t0 < budget_s:
        n = len(os.pread(fd, chunk, off))
        total += n
        off += chunk
        if off + chunk > mm.main_size:
            off = 0
        if time.perf_counter() - batch_t > 2:
            prog.write(event="heartbeat", probe="seq", bytes=total, s=round(time.perf_counter() - t0, 3))
            batch_t = time.perf_counter()
    dt = time.perf_counter() - t0
    os.close(fd)
    return {"bytes": total, "seconds": dt, "GBps": total / dt / 1e9, "chunk": chunk}


def _pool_reads(pool, fd, reqs):
    futs = [pool.submit(os.pread, fd, n, off) for off, n in reqs]
    got = 0
    for f in futs:
        got += len(f.result())
    return got


def probe_engram(job, prog, mm):
    fd = open_nocache(job["engram"])
    qd = job.get("queue_depth", 16)
    tokens = job.get("tokens", 256)
    rng = random.Random(2)
    lat = []
    got = 0
    with ThreadPoolExecutor(qd) as pool:
        t0 = time.perf_counter()
        for i in range(tokens):
            ctx = [rng.randrange(mm.vocab) for _ in range(mm.ple["n_gram"])]
            rows = mm.engram_rows_for(ctx)
            s = time.perf_counter()
            got += _pool_reads(pool, fd, [(mm.engram_off + r * mm.engram_row, mm.engram_row) for r in rows])
            lat.append(time.perf_counter() - s)
            if i % 32 == 31:
                prog.write(event="heartbeat", probe="engram", tokens=i + 1)
        dt = time.perf_counter() - t0
    os.close(fd)
    return {"tokens": tokens, "reads_per_token": len(rows), "queue_depth": qd, "bytes": got,
            "seconds": dt, "tokens_per_s": tokens / dt, "reads_per_s": tokens * len(rows) / dt,
            "token_latency_ms_p50": percentile(lat, 50) * 1e3, "token_latency_ms_p99": percentile(lat, 99) * 1e3}


def _expert_token(pool, fd, mm, rng):
    got = 0
    for parts in mm.layers:  # barrier per layer
        experts = rng.sample(range(mm.E), mm.k)
        reqs = [(off + e * sz, sz) for e in experts for off, sz in parts]
        got += _pool_reads(pool, fd, reqs)
    return got


def probe_experts(job, prog, mm, with_engram=False):
    fd = open_nocache(job["main"])
    efd = open_nocache(job["engram"]) if with_engram else None
    qd = job.get("queue_depth", 16)
    tokens = job.get("replay_tokens", 32)
    rng = random.Random(3)
    lat = []
    got = 0
    name = "replay" if with_engram else "experts"
    with ThreadPoolExecutor(qd) as pool:
        t0 = time.perf_counter()
        for i in range(tokens):
            s = time.perf_counter()
            if with_engram:
                ctx = [rng.randrange(mm.vocab) for _ in range(mm.ple["n_gram"])]
                rows = mm.engram_rows_for(ctx)
                got += _pool_reads(pool, efd, [(mm.engram_off + r * mm.engram_row, mm.engram_row) for r in rows])
            got += _expert_token(pool, fd, mm, rng)
            lat.append(time.perf_counter() - s)
            prog.write(event="heartbeat", probe=name, tokens=i + 1, last_ms=round(lat[-1] * 1e3, 2))
        dt = time.perf_counter() - t0
    os.close(fd)
    if efd is not None:
        os.close(efd)
    return {"tokens": tokens, "queue_depth": qd, "bytes": got, "seconds": dt,
            "GBps": got / dt / 1e9, "tokens_per_s": tokens / dt,
            "token_ms_p50": percentile(lat, 50) * 1e3, "token_ms_p99": percentile(lat, 99) * 1e3,
            "expert_bytes_per_token": mm.expert_bytes_per_token(),
            "note": "flash-side upper bound for expert-stream decode; no compute, uniform random routing, no expert cache"}


def probe_mem(job, prog, mm):
    try:
        import numpy as np
    except ImportError:
        return {"skipped": "numpy not available"}
    n = job.get("mem_bytes", 256 << 20) // 8
    a = np.ones(n, dtype=np.float64)
    a.sum()
    reps = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < job.get("mem_seconds", 5):
        a.sum()
        reps += 1
    dt = time.perf_counter() - t0
    return {"bytes_per_rep": n * 8, "reps": reps, "GBps": reps * n * 8 / dt / 1e9,
            "note": "single-thread CPU read bandwidth; GPU bandwidth needs the Metal path"}


def probe_metal(job, prog, mm):
    if platform.system() not in ("Darwin", "iOS") and sys.platform != "darwin":
        return {"skipped": "Metal needs Apple hardware"}
    import metal_probe
    kernels = os.path.join(HERE, "Qwen4Kernels.metal")
    if not os.path.exists(kernels):
        return {"skipped": "Qwen4Kernels.metal not pushed"}
    return metal_probe.main(job.get("engram"), os.path.join(HERE, "metal_result.json"))


PROBES = {
    "env": probe_env,
    "seq": probe_seq,
    "engram": probe_engram,
    "experts": probe_experts,
    "replay": lambda j, p, m: probe_experts(j, p, m, with_engram=True),
    "mem": probe_mem,
    "metal": probe_metal,
}


def run(job_path):
    job = json.load(open(job_path))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("main", "engram"):
        if k in job and not os.path.isabs(job[k]):
            job[k] = os.path.join(base, job[k])
    out = os.path.join(base, "out", job["job_id"])
    os.makedirs(out, exist_ok=True)
    prog = Progress(os.path.join(out, "progress.jsonl"))
    prog.write(event="start", version=VERSION, job=job["job_id"], resumed=sorted(prog.done))
    needs_model = any(p != "env" for p in job.get("probes", list(PROBES)))
    mm = ModelMap(job["main"], job["engram"]) if needs_model or os.path.exists(job.get("main", "")) else None
    results = {}
    rpath = os.path.join(out, "result.json")
    if os.path.exists(rpath):
        results = json.load(open(rpath)).get("probes", {})
    for name in job.get("probes", list(PROBES)):
        if name in prog.done and name in results:
            continue
        if name in prog.started and name not in prog.done:
            # started in an earlier attempt and never finished: the app died in it.
            results[name] = {"error": "crashed or suspended during a previous attempt; not retried"}
            prog.write(event="probe_done", probe=name, result=results[name])
            continue
        prog.write(event="probe_start", probe=name)
        try:
            results[name] = PROBES[name](job, prog, mm)
        except Exception as e:  # report and continue with the next probe
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        prog.write(event="probe_done", probe=name, result=results[name])
        with open(rpath + ".tmp", "w") as f:
            json.dump({"version": VERSION, "job": job["job_id"], "probes": results}, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(rpath + ".tmp", rpath)
    prog.write(event="done")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))}
                      for k, v in results.items()}, indent=1))


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
