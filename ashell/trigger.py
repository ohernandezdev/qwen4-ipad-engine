"""One-shot trigger run from a-Shell's ~/Documents/.profile.

a-Shell executes ~/Documents/.profile every time it opens a window. The host
driver (tools/ipad_bench.py) creates qbench/RUN and launches a-Shell over USB;
this script consumes RUN and runs the job, so opening a-Shell by hand later
does nothing. Kept to plain Python because ios_system (a-Shell's command
runner) does not guarantee shell control flow in .profile.

job.json either names qbench probes ({"probes": [...]}) or a script to run
({"script": "engine/run.py", "args": [...]}). For scripts, a heartbeat
thread appends to out/<job>/progress.jsonl every 5 s; it stops when iPadOS
suspends the app, which is how the host detects a locked or frozen iPad.
"""
import json
import os
import runpy
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
run_flag = os.path.join(HERE, "RUN")


def run_script(job):
    out = os.path.join(HERE, "out", job["job_id"])
    os.makedirs(out, exist_ok=True)
    prog_path = os.path.join(out, "progress.jsonl")
    lock = threading.Lock()

    def write(**rec):
        rec["t"] = round(time.time(), 3)
        with lock, open(prog_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    stop = threading.Event()

    def beat():
        while not stop.wait(5):
            write(event="heartbeat")

    write(event="start", script=job["script"], args=job.get("args", []))
    threading.Thread(target=beat, daemon=True).start()
    log = open(os.path.join(out, "log.txt"), "a")
    old = sys.stdout, sys.stderr, sys.argv[:], os.getcwd()
    sys.stdout = sys.stderr = log
    status = "ok"
    try:
        os.chdir(HERE)
        script = os.path.join(HERE, job["script"])
        sys.argv = [script] + list(job.get("args", []))
        sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        status = f"exit {e.code}"
    except BaseException:
        status = "error"
        traceback.print_exc()
    finally:
        stop.set()
        log.flush()
        os.fsync(log.fileno())
        sys.stdout, sys.stderr, sys.argv, cwd = old[0], old[1], old[2], old[3]
        os.chdir(cwd)
        write(event="done", status=status)


if os.path.exists(run_flag):
    os.remove(run_flag)
    sys.path.insert(0, HERE)
    job = json.load(open(os.path.join(HERE, "job.json")))
    if "script" in job:
        run_script(job)
    else:
        log = open(os.path.join(HERE, "last_run.log"), "a")
        sys.stdout = sys.stderr = log
        import qbench
        try:
            qbench.run(os.path.join(HERE, "job.json"))
        except BaseException as e:  # leave a trace for the host, never crash the shell
            print(f"qbench failed: {type(e).__name__}: {e}")
        finally:
            log.flush()
            os.fsync(log.fileno())
