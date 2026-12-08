#!/bin/sh
# Phase-3 decode bench: same prompt as phase 2 (69 tokens), 64 new tokens.
#   tools/bench_decode.sh <job-id> <extra run.py args...>
# Results land in bench-results/<job-id>/.
set -e
P=${P:-$HOME/.local/share/pipx/venvs/pymobiledevice3/bin/python}
JOB=$1; shift
IDS=760,21580,1253,369,264,1500,314,20071,17943,5995,539,7905,13,561,220,17,15,17,19,1558,5533,279,380,19,15911,11,864,682,264,220,16,15,22728,21966,321,220,16,17,15,18295,2600,314,41275,4779,32288,13,27119,264,220,18,20,6873,5555,20340,8404,17830,15089,1558,383,424,7225,16350,279,11312,494,7960,5638,11,1521
cd "$(dirname "$0")/.."
timeout 2400 $P -u tools/ipad_bench.py run --job-id "$JOB" --script engine/run.py --timeout 2200 --stall 150 \
  --args "--main main.gguf --engram engram.gguf --backend gpu --prompt-ids $IDS --n-predict ${NPRED:-64} --ubatch 64 --out out/$JOB/result.json --progress out/$JOB/run.jsonl $*" | tail -1
timeout 200 $P -u tools/ipad_bench.py pull --job-id "$JOB" --out "bench-results/$JOB" > /dev/null
python3 - "$JOB" <<'PY'
import json, sys
r = json.load(open(f"bench-results/{sys.argv[1]}/result.json"))
d = r["decode_per_token"]
print(sys.argv[1], "| prefill", round(r["prefill_tok_s"], 2), "| decode", round(r["decode_tok_s"], 2), "tok/s |",
      "ms/token", round(1000 / r["decode_tok_s"], 1), "| flash_wait", round(d.get("flash_wait_s", 0) * 1e3, 1),
      "gpu_wait", round(d.get("gpu_s", 0) * 1e3, 1), "gpu_exec", round(d.get("gpu_exec_s", 0) * 1e3, 1),
      "cpu", round(d.get("cpu_s", 0) * 1e3, 1), "syncs", round(d.get("gpu_syncs", 0)),
      "hits", round(d.get("cache_hits", 0), 1), "/", round(d.get("cache_hits", 0) + d.get("cache_misses", 0), 1))
st = r["backend_stats"]
print("thermal start/end:", st.get("thermal_start"), st.get("thermal_end"), "| cache MB", round(st.get("cache_bytes", 0) / 2**20))
print("text:", repr(r["text"][:100]))
PY
