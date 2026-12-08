"""One-shot trigger run from a-Shell's ~/Documents/.profile.

a-Shell executes ~/Documents/.profile every time it opens a window. The host
driver (tools/ipad_bench.py) creates qbench/RUN and launches a-Shell over USB;
this script consumes RUN and runs the job, so opening a-Shell by hand later
does nothing. Kept to plain Python because ios_system (a-Shell's command
runner) does not guarantee shell control flow in .profile.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
run_flag = os.path.join(HERE, "RUN")
if os.path.exists(run_flag):
    os.remove(run_flag)
    sys.path.insert(0, HERE)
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
