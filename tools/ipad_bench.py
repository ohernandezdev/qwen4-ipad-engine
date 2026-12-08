#!/usr/bin/env python3
"""Drive ashell/qbench.py on the iPad over USB, without a Mac.

Run with pymobiledevice3's interpreter (pipx):
  ~/.local/share/pipx/venvs/pymobiledevice3/bin/python tools/ipad_bench.py <cmd>

Commands:
  preflight                       device, iPadOS, a-Shell, free space
  push --main F --engram F        upload bench + model files (skips same-size files)
  run  --job-id ID [--probes a,b] [--timeout S] [--stall S]
                                  install the .profile trigger, launch a-Shell
                                  via dvt, follow progress.jsonl, relaunch on stall
  pull --job-id ID --out DIR      copy result.json/progress.jsonl/last_run.log
  clean [--models]                remove what this tool uploaded (never anything else)

Safety rules (Omar): require >= 30 GB free after any upload; only touch
Documents/qbench/ and our marked block inside Documents/.profile; leave the
device consistent if a step fails (the trigger is removed on every exit path).
"""
import argparse
import asyncio
import inspect
import json
import os
import subprocess
import sys
import time

BUNDLE = "AsheKube.app.a-Shell"
REMOTE = "/Documents/qbench"
PROFILE = "/Documents/.profile"
MARK_BEGIN = "# >>> qwen4-qbench (tools/ipad_bench.py) >>>"
MARK_END = "# <<< qwen4-qbench <<<"
TRIGGER_LINE = "python3 ~/Documents/qbench/trigger.py"
MARGIN = 30_000_000_000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_FILES = ["ashell/qbench.py", "ashell/gguf_ref.py", "ashell/trigger.py", "ashell/metal_probe.py",
               "Sources/Qwen4Metal/Kernels/Qwen4Kernels.metal"]


async def _await(x):
    return await x if inspect.isawaitable(x) else x


class Device:
    async def open(self):
        from pymobiledevice3.lockdown import create_using_usbmux
        from pymobiledevice3.services.house_arrest import HouseArrestService
        self.ld = await create_using_usbmux()
        self.ha = await HouseArrestService.create(self.ld, BUNDLE, documents_only=True)
        return self

    async def call(self, name, *a, **kw):
        return await _await(getattr(self.ha, name)(*a, **kw))

    async def free_bytes(self):
        v = await _await(self.ld.get_value(domain="com.apple.disk_usage", key="AmountDataAvailable"))
        return int(v)

    async def size(self, path):
        try:
            st = await self.call("stat", path)
        except Exception:
            return None
        return int(st.get("st_size", 0))

    async def read(self, path):
        try:
            return await self.call("get_file_contents", path)
        except Exception:
            return None

    async def write(self, path, data):
        await self.call("set_file_contents", path, data)


async def preflight(dev):
    info = {k: await _await(dev.ld.get_value(key=k)) for k in ("ProductType", "ProductVersion")}
    info["free_bytes"] = await dev.free_bytes()
    info["qbench_dir"] = await dev.size(REMOTE) is not None
    print(json.dumps(info, indent=1))
    return info


async def push_bench(dev):
    try:
        await dev.call("makedirs", REMOTE)
    except Exception:
        pass
    for rel in BENCH_FILES:
        await dev.write(f"{REMOTE}/{os.path.basename(rel)}", open(os.path.join(ROOT, rel), "rb").read())
    print("bench files pushed")


async def push(dev, main, engram, main_name="main.gguf"):
    await push_bench(dev)
    for local, name in ((main, main_name), (engram, "engram.gguf")):
        size = os.path.getsize(local)
        remote = f"{REMOTE}/{name}"
        if await dev.size(remote) == size:
            print(f"{name}: already on device ({size} B)")
            continue
        free = await dev.free_bytes()
        if free - size < MARGIN:
            raise SystemExit(f"refusing to upload {name}: {free/1e9:.1f} GB free, {size/1e9:.1f} GB needed + 30 GB margin")
        t0 = time.time()
        # CLI push streams the file; the API's set_file_contents would load it in RAM.
        subprocess.run(["pymobiledevice3", "apps", "push", "--documents", BUNDLE, local, remote], check=True)
        got = await dev.size(remote)
        if got != size:
            raise SystemExit(f"{name}: uploaded size {got} != {size}; delete with `clean --models` and retry")
        print(f"{name}: {size/1e9:.2f} GB in {time.time()-t0:.0f} s")


async def set_trigger(dev, on):
    cur = (await dev.read(PROFILE) or b"").decode()
    lines, skip = [], False
    for line in cur.splitlines():
        if line == MARK_BEGIN:
            skip = True
        elif line == MARK_END:
            skip = False
        elif not skip:
            lines.append(line)
    if on:
        lines += [MARK_BEGIN, TRIGGER_LINE, MARK_END]
    new = "\n".join(lines) + ("\n" if lines else "")
    if new == cur:
        return
    if not new:
        # a-Shell had no .profile of its own before us: remove it rather than leave an empty file
        await dev.call("rm", PROFILE)
    else:
        await dev.write(PROFILE, new.encode())


def dvt_launch():
    r = subprocess.run(["pymobiledevice3", "developer", "dvt", "launch", BUNDLE],
                       capture_output=True, text=True, timeout=240)
    if r.returncode != 0:
        raise RuntimeError(f"dvt launch failed: {r.stderr.strip()[-400:]}")


def last_event(blob):
    recs = []
    for line in (blob or b"").decode(errors="replace").splitlines():
        try:
            recs.append(json.loads(line))
        except ValueError:
            pass
    return recs


async def fresh(timeout=45):
    """A new AFC connection. A dvt launch can leave earlier usbmux sessions
    dead, so the run loop never reuses a connection across a launch."""
    return await asyncio.wait_for(Device().open(), timeout)


def restart_usbmuxd():
    """usbmuxd on this Linux host wedges after some dvt tunnels; restart it if sudo allows it non-interactively."""
    r = subprocess.run(["sudo", "-n", "systemctl", "restart", "usbmuxd"], capture_output=True, text=True)
    time.sleep(5)
    return r.returncode == 0


async def guarded(coro, timeout=45):
    try:
        return await asyncio.wait_for(coro, timeout)
    except (asyncio.TimeoutError, OSError, ConnectionError) as e:
        ok = restart_usbmuxd()
        print(f"  usb: {type(e).__name__}; usbmuxd restart {'done' if ok else 'not permitted (run: sudo systemctl restart usbmuxd)'}",
              flush=True)
        return None


ENGINE_FILES = ["engine/__init__.py", "engine/model.py", "engine/forward.py", "engine/backend_cpu.py",
                "engine/backend_metal.py", "engine/metal_rt.py", "engine/run.py", "engine/check_kernels.py",
                "engine/check_consistency.py", "engine/forward_gpu.py", "engine/bench_kernels.py",
                "engine/port_probe.py", "engine/tokenizer.py", "engine/chat_server.py", "engine/demo_tui.py",
                "engine/ggufq/__init__.py", "engine/ggufq/constants.py", "engine/ggufq/lazy.py",
                "engine/ggufq/quants.py", "engine/ggufq/LICENSE"]
KERNEL_FILES = ["Qwen4QuantTables.metal", "Qwen4MatVec.metal", "Qwen4Kernels.metal", "Qwen4Forward.metal"]


async def push_engine(dev):
    """The phase-2 engine: pure Python + numpy + ctypes, ~0.3 MB."""
    await push_bench(dev)
    for d in ("engine", "engine/ggufq", "engine/kernels"):
        try:
            await dev.call("makedirs", f"{REMOTE}/{d}")
        except Exception:
            pass
    for rel in ENGINE_FILES:
        await dev.write(f"{REMOTE}/{rel}", open(os.path.join(ROOT, rel), "rb").read())
    for k in KERNEL_FILES:
        await dev.write(f"{REMOTE}/engine/kernels/{k}",
                        open(os.path.join(ROOT, "Sources/Qwen4Metal/Kernels", k), "rb").read())
    print("engine pushed")


async def run(dev, job_id, probes, timeout, stall, retries=3, script=None, args=(), until_log=None):
    job = {"job_id": job_id, "probes": probes, "seconds": 20, "tokens": 256,
           "replay_tokens": 32, "queue_depth": 16}
    if script:
        job = {"job_id": job_id, "script": script, "args": list(args)}
    elif probes != ["env"]:
        job.update(main="main.gguf", engram="engram.gguf")
    await dev.write(f"{REMOTE}/job.json", json.dumps(job).encode())
    prog_path = f"{REMOTE}/out/{job_id}/progress.jsonl"
    await set_trigger(dev, True)
    try:
        for attempt in range(retries + 1):
            d = await guarded(fresh(), 60) or await fresh()
            await d.write(f"{REMOTE}/RUN", b"1")
            await asyncio.to_thread(dvt_launch)
            print(f"attempt {attempt}: a-Shell launched", flush=True)
            t_start = last_change = time.time()
            n_seen = 0
            while time.time() - t_start < timeout:
                await asyncio.sleep(10)
                d = await guarded(fresh())
                blob = await guarded(d.read(prog_path)) if d else None
                recs = last_event(blob)
                if len(recs) > n_seen:
                    n_seen, last_change = len(recs), time.time()
                    r = recs[-1]
                    print(f"  {r.get('event')} {r.get('probe', '')} {r.get('tokens', '')}", flush=True)
                    if r.get("event") == "done":
                        return r.get("status", "ok") == "ok"
                if until_log and d:
                    log = await guarded(d.read(f"{REMOTE}/out/{job_id}/log.txt"))
                    if log and until_log.encode() in log:
                        print(f"  '{until_log}' seen in the log: leaving the job running", flush=True)
                        return True
                if time.time() - last_change > stall:
                    print(f"  no progress for {stall:.0f} s (suspended app, locked screen or crash); relaunching", flush=True)
                    break
        return False
    finally:
        d = await guarded(fresh())
        if d:
            await guarded(set_trigger(d, False))
            await guarded(d.call("rm", f"{REMOTE}/RUN"))


async def pull(dev, job_id, out):
    os.makedirs(out, exist_ok=True)
    try:
        extra = await dev.call("listdir", f"{REMOTE}/out/{job_id}")
    except Exception:
        extra = []
    for name in extra:
        if name not in ("result.json", "progress.jsonl"):
            data = await dev.read(f"{REMOTE}/out/{job_id}/{name}")
            if data is not None:
                open(os.path.join(out, name), "wb").write(data)
                print(f"pulled {name} ({len(data)} B)")
    for name, path in (("result.json", f"{REMOTE}/out/{job_id}/result.json"),
                       ("progress.jsonl", f"{REMOTE}/out/{job_id}/progress.jsonl"),
                       ("last_run.log", f"{REMOTE}/last_run.log")):
        data = await dev.read(path)
        if data is not None:
            open(os.path.join(out, name), "wb").write(data)
            print(f"pulled {name} ({len(data)} B)")


async def clean(dev, models):
    await set_trigger(dev, False)
    names = ["qbench.py", "gguf_ref.py", "trigger.py", "metal_probe.py", "Qwen4Kernels.metal",
             "metal_result.json", "job.json", "RUN", "last_run.log"]
    for rel in ENGINE_FILES:
        try:
            await dev.call("rm", f"{REMOTE}/{rel}")
        except Exception:
            pass
    for k in KERNEL_FILES:
        try:
            await dev.call("rm", f"{REMOTE}/engine/kernels/{k}")
        except Exception:
            pass
    for d in ("engine/kernels", "engine/ggufq/__pycache__", "engine/__pycache__", "engine/ggufq", "engine", "__pycache__"):
        try:
            await dev.call("rm", f"{REMOTE}/{d}", force=True)
        except Exception:
            pass
    if models:
        names += ["main.gguf", "main-iq1m.gguf", "engram.gguf"]
    for n in names:
        try:
            await dev.call("rm", f"{REMOTE}/{n}")
        except Exception:
            pass
    try:
        await dev.call("rm", f"{REMOTE}/out", force=True)
    except Exception:
        pass
    if models:
        try:
            await dev.call("rm", REMOTE)
        except Exception:
            pass
    print("cleaned", "(models removed)" if models else "(models kept)")


async def amain(a):
    try:
        dev = await fresh()
    except asyncio.TimeoutError:
        restart_usbmuxd()
        dev = await fresh()
    if a.cmd == "preflight":
        await preflight(dev)
    elif a.cmd == "push":
        await push(dev, a.main, a.engram, a.main_name)
    elif a.cmd == "push-bench":
        await push_bench(dev)
    elif a.cmd == "push-engine":
        await push_engine(dev)
    elif a.cmd == "run":
        ok = await run(dev, a.job_id, a.probes.split(","), a.timeout, a.stall,
                       script=a.script, args=a.args.split() if a.args else (), until_log=a.until_log)
        print("finished" if ok else "did not finish; see pull + last_run.log")
        sys.exit(0 if ok else 1)
    elif a.cmd == "pull":
        await pull(dev, a.job_id, a.out)
    elif a.cmd == "clean":
        await clean(dev, a.models)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("push-bench")
    sub.add_parser("push-engine")
    s = sub.add_parser("push"); s.add_argument("--main", required=True); s.add_argument("--engram", required=True)
    s.add_argument("--main-name", default="main.gguf", help="remote name, to keep several quants (they share the Engram split)")
    s = sub.add_parser("run"); s.add_argument("--job-id", required=True)
    s.add_argument("--probes", default="env,seq,engram,experts,replay,mem")
    s.add_argument("--timeout", type=float, default=1800); s.add_argument("--stall", type=float, default=90)
    s.add_argument("--script", help="run a script from Documents/qbench instead of the probes")
    s.add_argument("--args", default="", help="space-separated script arguments")
    s.add_argument("--until-log", help="return as soon as the job's log contains this text (servers)")
    s = sub.add_parser("pull"); s.add_argument("--job-id", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("clean"); s.add_argument("--models", action="store_true")
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
