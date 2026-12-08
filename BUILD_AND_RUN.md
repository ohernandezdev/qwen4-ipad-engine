# Build and run on the iPad

Reference device: iPad Pro 11" M4, model A2836: 256 GB storage, **8 GB RAM**, iPadOS 27.2.1
(the only iPadOS version tested so far). The primary strategy is `expert-stream`: routed experts and the Engram table are
read from flash, and everything else stays in RAM.

Three routes are listed in order of preference. Route A needs no Mac and no taps on the
iPad. It is the one that has actually been run.

| route | needs | measures | status |
|---|---|---|---|
| **A. a-Shell + USB from Linux** | a-Shell (App Store, installed), USB cable, Developer Mode on | flash bandwidth and IOPS, expert-stream replay tok/s, app memory budget, CPU memory bandwidth, **Metal kernels compiled and checked on the M4 GPU** (through ctypes) | **run on 2026-12-08**; results in `bench-results/`, summary in README |
| B. Swift Playgrounds on iPad | — | — | **ruled out**: the App Store lists Swift Playgrounds as Mac-only for the test account (checked 2026-12-08) |
| C. Xcode on a Mac (fallback) | Mac with Xcode 16+, Apple ID | everything in A plus `qbench selftest` from Swift | documented below, not run |

a-Shell ships **no Swift compiler and no Metal compiler**. Its `clang` targets WebAssembly
only. We checked on the device: `swift`, `swiftc`, `metal` and `xcrun` are all absent;
`clang` and `wasm` are present. But it ships CPython 3.13 with numpy 2.3 and **ctypes**.
Metal compiles MSL source at runtime (`newLibraryWithSource:`), so `ashell/metal_probe.py`
reaches Metal through the Objective-C runtime and runs the real kernels on the GPU.

## Route A: zero-touch from this Linux PC

### What you need on the PC

Tested on Ubuntu with these versions:

- **pymobiledevice3 11.71.0**: `pipx install pymobiledevice3==11.71.0`. On iOS 17+, its
  developer commands open a userspace tunnel by themselves. They need Developer Mode (step 2
  below) and the developer disk image, which `pymobiledevice3 mounter auto-mount` mounts.
- **usbmuxd**, from the distribution packages (`apt install usbmuxd`).
- About 22 GB free for the UD-IQ1_S model files, and the same free on the iPad.
- Optional: Swift 6 toolchain for Linux (`swift test`, `swift run qbench plan`); Python 3 with
  numpy for the Linux tests.
- For the Pi demo: [Pi](https://pi.dev) 1.7.0 (`npm i -g @earendil-works/pi-coding-agent`),
  plus asciinema 2.4 and agg 1.9 (`pipx install asciinema`, agg from its GitHub releases).

`tools/ipad_bench.py` restarts usbmuxd with `sudo -n systemctl restart usbmuxd` when USB
hangs. Without passwordless sudo it prints the command, and you run it yourself.

### One-time device setup

1. Install a-Shell (full version, bundle `AsheKube.app.a-Shell`).
2. Pair the iPad over USB and enable Developer Mode: `pymobiledevice3 amfi reveal-developer-mode`,
   then Settings > Privacy & Security > Developer Mode > On.
3. Settings > Display & Brightness > Auto-Lock > **Never**. A locked iPad suspends
   a-Shell and freezes the benchmark. USB and AFC keep working, but the run stops.
4. Keep the iPad on the charger (USB-C to the PC is enough).

### Commands

Run from the repo root. `P` is pymobiledevice3's own interpreter (installed with pipx):

```sh
P=~/.local/share/pipx/venvs/pymobiledevice3/bin/python
M=~/models/qwen4-35b-a3b-gguf/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4-35b-a3b-gguf/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf

# 0. model files (pinned revision), then check them against the LFS hashes
R=252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c
for p in 1 2; do f=Qwen4-35B-A3B-UD-IQ1_S-0000$p-of-00002.gguf
  curl -fL -C - --retry 5 --create-dirs -o ~/models/qwen4-35b-a3b-gguf/UD-IQ1_S/$f \
    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$R/UD-IQ1_S/$f; done
sha256sum $M $E   # must print, in order:
# 4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee  (quants.UD-IQ1_S in Tests/Fixtures/manifest.json)
# 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  (engram; the split is shared by the IQ1 quants)

$P tools/ipad_bench.py preflight                 # iPadOS, free space
$P tools/ipad_bench.py push --main $M --engram $E # ~21.3 GB over AFC (~38 MB/s, ~10 min)
$P tools/ipad_bench.py run --job-id iq1s-1 --probes env,seq,engram,experts,replay,mem,metal
$P tools/ipad_bench.py pull --job-id iq1s-1 --out bench-results/iq1s-1
swift run qbench plan $M $E --measured bench-results/iq1s-1/result.json --residency
```

What `run` does:

1. Writes `Documents/qbench/job.json` and a marker file `RUN`.
2. Adds one guarded line to `Documents/.profile`, between
   `# >>> qwen4-qbench` and `# <<< qwen4-qbench` markers.
3. Launches a-Shell with `pymobiledevice3 developer dvt launch`. a-Shell runs `.profile`
   when it opens a window, and `trigger.py` consumes `RUN` and starts the job. Opening
   a-Shell by hand later does nothing.
4. Every 10 s, reads `progress.jsonl` over a **new** AFC connection. A dvt launch can kill
   older usbmux sessions, so it never reuses one.
5. If `progress.jsonl` stops growing for 90 s, the app was suspended, locked or crashed.
   `run` relaunches it, up to 3 times. The job resumes and skips the probes it already
   finished. A probe that was running when the app died is marked `crashed` and is not
   retried, so a crashing probe cannot loop.
6. On every exit path it removes the `.profile` block and the `RUN` marker.

How to tell the iPad locked or froze mid-run: `progress.jsonl` stops growing. Every probe
writes heartbeats at least every few seconds, each with flush + fsync, so at most one batch
is lost.

Optional keep-alive: a-Shell itself has no background mode. The known trick (an app
playing silent audio keeps running) needs an audio session that a-Shell does not open
for Python. We do not rely on it: Auto-Lock = Never is the requirement.

If USB gets stuck (`Mux error -8`, `Connect rejected Number 3`, or commands hanging):
`sudo systemctl restart usbmuxd`.

### Storage rules (do not fill the iPad)

- `push` refuses any upload that would leave less than **30 GB** free.
- Everything lives in `a-Shell/Documents/qbench/`. Nothing else is touched apart from our
  marked block in `.profile`, which is removed after each run.
- `clean` removes the bench files and results and keeps the 21 GB of models.
  `clean --models` removes the models too. Neither ever deletes a file this tool did not
  upload.
- Builds leave nothing behind. The Metal kernels compile in memory at runtime, so there is
  no build directory on the device.

### Numbers that come back (`bench-results/<job>/result.json`)

| probe | field | meaning | planner input |
|---|---|---|---|
| env | `os_proc_available_memory` | bytes a-Shell may still allocate | `appBudgetBytes` |
| env | `hw.memsize`, `tools` | 8 GB check; Swift/Metal compilers present? | — |
| seq | `GBps` | sequential flash read, 8 MiB reads, F_NOCACHE | sanity |
| engram | `reads_per_s`, `token_latency_ms_p50/p99` | 16 concurrent 72 B Engram reads per token, real hash | `flashIOPS` |
| experts | `GBps`, `tokens_per_s` | expert-stream replay: 40 layers x 8 random experts x 3 matrices per token, per-layer barrier | `flashBandwidth` |
| replay | `tokens_per_s` | experts + Engram per token = **flash-side decode upper bound** for expert-stream (no math, no cache, uniform routing) | check against the ceiling |
| mem | `GBps` | single-thread CPU read bandwidth (numpy) | — |
| metal | `pass.*`, `*.max_abs_err` | each kernel vs numpy on the M4 GPU | kernel status in README |
| metal | `bandwidth.best_GBps` | GPU read bandwidth | `ramBandwidth` |

Numbers to report, per quant and stream mode (see also CONTRIBUTING.md):

```
quant=UD-IQ1_S mode=expert-stream device=A2836-8GB-256GB iPadOS=<ver>
flash: seq=<seq.GBps> GB/s  experts=<experts.GBps> GB/s  engram=<engram.reads_per_s> reads/s (p99 <ms>)
replay decode upper bound (flash only): <replay.tokens_per_s> tok/s
app budget: <os_proc_available_memory> B   GPU bandwidth: <metal.bandwidth.best_GBps> GB/s
metal kernels: rmsnorm=<pass> gdn=<pass> iq4nl=<pass> engram=<pass> moe=<pass>
planner ceilings with measured inputs: decode <x> tok/s, prefill <y> tok/s
```

Real end-to-end **prefill and decode tok/s** need the full forward pass, which comes in
phase 2. That means IQ1_M / IQ2_XXS mat-vec kernels for the UD-IQ1_* experts, plus
attention and hyper-connections. Phase 1 reports the storage-side upper bound (`replay`)
and the planner ceilings, both labelled as such.

To bench another quant, push its two files and use a new `--job-id`. Keep the 30 GB
margin: UD-IQ2_XS is 12.95 + 11.52 GB, so with UD-IQ1_S still on the iPad run
`clean --models` first.

## Phase 2: run the real model end to end (route A)

The engine in `engine/` is Python, numpy and ctypes, about 0.3 MB. `push-engine` uploads
it together with the Metal sources. The kernels compile on the iPad at start-up, in about
0.2 s.

```sh
P=~/.local/share/pipx/venvs/pymobiledevice3/bin/python
$P tools/ipad_bench.py push-engine

# 1. every quantized mat-vec kernel against gguf-py, with real rows of each type
$P tools/ipad_bench.py run --job-id kchk --script engine/check_kernels.py \
   --args "main.gguf engram.gguf out/kchk/kernels.json"

# 2. decode: GPU-resident forward, 1.5 GB LRU expert cache, 69-token prompt, 64 new tokens
IDS=760,21580,1253,369,264,1500,314,20071,17943,5995,539,7905,13,561,220,17,15,17,19,1558,5533,279,380,19,15911,11,864,682,264,220,16,15,22728,21966,321,220,16,17,15,18295,2600,314,41275,4779,32288,13,27119,264,220,18,20,6873,5555,20340,8404,17830,15089,1558,383,424,7225,16350,279,11312,494,7960,5638,11,1521
$P tools/ipad_bench.py run --job-id long --timeout 2200 --stall 150 --script engine/run.py \
   --args "--main main.gguf --engram engram.gguf --backend gpu --prompt-ids $IDS --n-predict 64 --ubatch 64 --expert-cache-mb 1536 --out out/long/result.json --progress out/long/run.jsonl"
$P tools/ipad_bench.py pull --job-id long --out bench-results/long
```

Prompts are token ids. To get them from text, run
`llama-tokenize -m <main.gguf> --ids -p "..."` with any llama.cpp build that knows qwen4exp.
The output is decoded with the GGUF vocabulary.

`result.json` reports these fields:

| field | meaning |
|---|---|
| `prefill_tok_s`, `decode_tok_s`, `decode_ms_each` | measured speed |
| `decode_per_token` | per-token breakdown: `flash_wait_s`, `gpu_s`, `gpu_syncs`, `cpu_s`, `expert_bytes`, `cache_hits` / `cache_misses` |
| `steps[*].top` | top-5 log-probs for every generated token |
| `text` | the generated text |

Backends:

| backend | what it is | use |
|---|---|---|
| `gpu` | GPU-resident forward, one CPU-GPU sync per layer | **use this one** |
| `metal` | numpy forward + Metal mat-vecs | reference for the GPU kernels |
| `cpu` | numpy + gguf-py | the Linux oracle, minutes per token |

Memory: the dense weights (about 1.9 GB) plus the expert cache must fit in what a-Shell may
allocate (5.28 GB measured). A 1.5 GB cache leaves about 1.5 GB of headroom.

Cleanup after measuring: `$P tools/ipad_bench.py clean` removes the engine, the bench files
and every `out/` result on the iPad, and keeps the 21 GB of models. `clean --models`
removes everything this tool uploaded.

### Numbers to report, per quant and stream mode

```
quant=UD-IQ1_S mode=expert-stream cache=<MB> prompt=<n> device=A2836 iPadOS=<ver>
prefill=<prefill_tok_s> tok/s  decode=<decode_tok_s> tok/s
per token: flash_wait=<ms> gpu=<ms> syncs=<n> cpu=<ms> hits=<cache_hits>/<cache_hits+cache_misses>
text=<first 80 chars>
```

### What would move to a Swift host

Today, without a cache, about 77 ms per token goes to GPU command buffers, 44 per token.
Python encodes about 30 dispatches per layer through ctypes. A Swift host, or layers fused
into fewer kernels, cuts the encode and sync cost; it does not change flash or GPU
bandwidth. Building it without a Mac means signing an .ipa on Linux: zsign with a free
Apple ID certificate, installed with pymobiledevice3. That has not been run.

## Phase 3: speed options, chat server and Pi demo (route A)

### Decode bench

`tools/bench_decode.sh` runs the same prompt as phase 2 (69 tokens) and pulls the results to
`bench-results/<job>/`. It prints prefill and decode tok/s, the per-token split (flash wait,
GPU wait and execution, CPU, syncs), cache hits and the thermal state.

```sh
P=~/.local/share/pipx/venvs/pymobiledevice3/bin/python
$P tools/ipad_bench.py push-engine
tools/bench_decode.sh p3-best --expert-cache-mb -1                    # best: auto-sized expert cache
NPRED=256 tools/bench_decode.sh p3-best256 --expert-cache-mb -1       # 256 new tokens
tools/bench_decode.sh p3-spec --expert-cache-mb -1 --spec 3           # exact MTP speculative decoding
tools/bench_decode.sh p3-prof --expert-cache-mb -1 --profile-token    # per-kernel GPU time of one token
```

`engine/run.py --backend gpu` options:

| option | effect | measured on the A2836 |
|---|---|---|
| `--expert-cache-mb -1` | sizes the LRU expert cache from `os_proc_available_memory` after the resident weights, minus `--headroom-mb` (700) | ~2.9 GB, 88% hits |
| `--spec K` | K MTP drafts per step, verify of K+1, exact rollback | output identical to greedy; 2.78 tokens per step at K=3; slower than plain decode today |
| `--profile-token` | one extra decode step with every kernel timed in its own command buffer | — |
| `--prefetch` | read guessed next-layer experts early | slower (off) |
| `--page-cache` | leave expert reads in iPadOS's file cache | no gain (off) |
| `--kernels mv` | phase-2 kernels | for A/B runs |

Cache policy study: `python3 tools/cache_sim.py bench-results/p3-trace256/result_routes.json`.

### Chat with the model on the iPad (OpenAI-compatible)

`engine/chat_server.py` serves `/v1/models`, `/v1/chat/completions` (SSE streaming), `/stats`
and `/shutdown` on the iPad's `127.0.0.1:8080`. It uses the Qwen4 tokenizer and chat template
from the GGUF; both match llama.cpp (`bench-results/oracle-linux/tokenizer-check.json`,
`template-check.json`). Reasoning is off. The PC reaches the server through a usbmux port
forward:

```sh
$P tools/ipad_bench.py push-engine
$P tools/ipad_bench.py run --job-id chat --script engine/chat_server.py \
   --args "--main main.gguf --engram engram.gguf --port 8080" --until-log listening
pymobiledevice3 usbmux forward -d 18080 8080          # PC 127.0.0.1:18080 -> iPad 127.0.0.1:8080
curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
   -d '{"model":"qwen4-35b-a3b-ipad","messages":[{"role":"user","content":"Hi!"}],"max_tokens":60}'
curl -s http://127.0.0.1:18080/stats                  # last request: prefill/decode tok/s, ms/token
curl -s -X POST http://127.0.0.1:18080/shutdown       # stop the server
```

The first time a-Shell serves HTTP, iPadOS asks **"Allow a-Shell to find devices on local
networks?"**. a-Shell freezes until someone taps **Allow**. iPadOS saves the answer: the three
server launches after that tap (2026-12-08) started and served without the dialog. The
engine's transcript of every request (messages, answer, timings) is at
`a-Shell/Documents/qbench/out/chat/transcript.jsonl`; pull it with
`$P tools/ipad_bench.py pull --job-id chat --out <dir>`.

All engine work (Metal through ctypes) runs on the script's main thread. The HTTP handler
threads queue jobs to it (`Engine.call`). A first version generated directly in the handler
thread. Its first `forward` froze the whole a-Shell process, heartbeat thread included. The
same request on the main thread worked (`--selftest` generates once before serving).

Three things stop the server, all outside the engine:

- **a-Shell leaves the foreground.** Opening another app, or the app switcher, suspends
  a-Shell. The request then waits until a-Shell is back in front. Closing apps from the
  switcher killed the server once.
- **usbmuxd stalls.** Twice, the PC's usbmuxd stopped passing traffic for minutes with
  nothing in its journal. The iPad had already finished the answer (it is in the transcript).
  `sudo systemctl restart usbmuxd` brings it back; then restart the forward.
- **Pi's output cap.** Pi keeps a fixed 4096-token safety margin under `contextWindow`
  (`CONTEXT_SAFETY_TOKENS` in pi-coding-agent 1.7.0). With `contextWindow: 2048` it sends
  `max_completion_tokens: 1`. `models.json` therefore declares 8192. The server still
  enforces the engine's real 2048-token context and returns an error past it.

### On-device terminal demo

`engine/demo_tui.py` runs a scripted chat directly in a-Shell, on the iPad's own screen. The
boot log, speeds and cache hits on screen are measured live; only the questions are fixed.
It needs no PC once the engine and the model are on the iPad, so it also runs in airplane
mode. In a-Shell:

```sh
cd ~/Documents/qbench && python3 engine/demo_tui.py
```

From the PC: `$P tools/ipad_bench.py run --job-id demo --script engine/demo_tui.py --until-log "'done'"`.
To record it, use iPadOS screen recording (Control Center), or film the iPad in landscape.

### Pi as the harness

`demo/pi-agent/models.json` is a separate Pi agent directory, so your own Pi configuration
is untouched. It defines a custom provider with these values:

```json
{"providers": {"ipad": {"baseUrl": "http://127.0.0.1:18080/v1", "api": "openai-completions", "apiKey": "local",
  "models": [{"id": "qwen4-35b-a3b-ipad", "contextWindow": 8192, "maxTokens": 200,
              "samplingParams": {"temperature": 0}}]}}}
```

```sh
pi --agent-dir demo/pi-agent --model ipad/qwen4-35b-a3b-ipad --no-tools --no-context-files \
   --no-skills --no-extensions --no-session --system-prompt "You are a concise assistant." \
   -p "Why can a 35B MoE run on an 8 GB tablet?"
```

Pi's default system prompt is a long coding-agent prompt. On the iPad, prefill runs at 14 to
18 tok/s, so the demo passes a short `--system-prompt` and disables tools and context files.
Pi still appends a `<cwd>` block to the system prompt. Each Pi call is a new conversation, so
the engine cannot reuse the previous prefix and prefills about 160 tokens per question
(9 to 11 s).

### Record the mini demo

`demo/run_demo.sh` runs three scripted prompts through Pi in JSON mode. It tees Pi's events to
`demo/pi-session.jsonl`. `demo/pi_view.py` renders the streamed answers plus the iPad's
measured speed from `/stats`. Keep a-Shell in front and do not touch the iPad while
recording. To record:

```sh
asciinema rec --overwrite --cols 120 --rows 30 -c "sh demo/run_demo.sh" demo/qwen4-ipad-demo.cast
agg --font-size 18 --last-frame-duration 5 --idle-time-limit 60 demo/qwen4-ipad-demo.cast demo.gif
ffmpeg -y -i demo.gif -movflags +faststart -pix_fmt yuv420p -c:v libx264 -crf 18 \
       -vf "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2" demo/qwen4-ipad-demo.mp4
$P tools/ipad_bench.py pull --job-id chat --out /tmp/chat && cp /tmp/chat/transcript.jsonl demo/
```

The PC desktop is Wayland, so `ffmpeg x11grab` cannot capture it. The terminal session is
recorded instead and rendered to video. `--idle-time-limit 60` keeps the prefill pauses real;
agg's default cuts every pause to 5 s, which speeds the video up. In the committed JSONL
files, the PC's working directory (part of the `<cwd>` block Pi adds) was replaced with
`/path/to/qwen4-ipad-engine` after recording, so `prompt_tokens` there counts the original,
slightly longer text.

## Route C: Xcode on a Mac (fallback, not run)

1. The package builds as-is: `swift build` for macOS, and Xcode opens `Package.swift`
   directly. An iOS app wrapper is needed to run on the iPad:
2. In Xcode: File > New > Project > iOS App "QBench" (SwiftUI). Add the local package
   (`File > Add Package Dependencies > Add Local…`, this repo) and link `Qwen4Core` and
   `Qwen4Metal`.
3. In `ContentView`, call `MetalSelfTest.run()` and `MemoryPlanner` (see
   `Sources/qbench/main.swift`). Add `UIFileSharingEnabled` and
   `LSSupportsOpeningDocumentsInPlace` = YES to Info.plist, so the GGUFs can be copied in
   with Finder.
4. Signing & Capabilities: Team = your Apple ID (a free account works for 7 days). Add the
   `com.apple.developer.kernel.increased-memory-limit` entitlement (paid accounts).
5. Run on the iPad (Developer Mode on). If signing fails, use AltStore or SideStore to
   sideload the `.ipa` from `Product > Archive > Distribute > Development`.
6. Build for an iPad target, which runs `DeviceCapability.check`. It throws on anything
   that is not iPad16,3-6 with an Apple9 GPU. Set `QWEN4_ALLOW_ANY_DEVICE=1` in the scheme
   to try on a Mac.
7. Report the same numbers as route A plus the `qbench selftest` output.
