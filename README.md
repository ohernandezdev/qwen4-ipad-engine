<div align="center">

# Turbina

**A native LLM engine for the iPad: Rust + Metal, everything on the device's GPU.**

NVIDIA Nemotron 3.5 Bolt E4B at 18.5 tok/s and Qwen4-35B-A3B (a 35B mixture-of-experts) at
15.5 tok/s on an 8 GB iPad Pro M4. No cloud, no network.

[![CI](https://github.com/ohernandezdev/turbina/actions/workflows/ci.yml/badge.svg)](https://github.com/ohernandezdev/turbina/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Nemotron 18.5 tok/s](https://img.shields.io/badge/Nemotron%20E4B-18.5%20tok%2Fs-2ea44f)
![Qwen4-35B 15.5 tok/s](https://img.shields.io/badge/Qwen4--35B-15.5%20tok%2Fs-2ea44f)
![iPad Pro M4 8 GB](https://img.shields.io/badge/iPad%20Pro%20M4-8%20GB%20RAM-555)
![Rust + Metal](https://img.shields.io/badge/engine-Rust%20%2B%20Metal-orange)

<img src="docs/turbina-nemotron-tasks.gif" alt="Turbina on an iPad Pro M4 running NVIDIA Nemotron 3.5 Bolt E4B through five everyday tasks" width="820">

<sub>Real time, not sped up, recorded from the iPad's screen over USB. Nemotron 3.5 Bolt E4B
writes an email, plans a trip, fixes a shell error, makes a budget and a recipe in Spanish:
312 tokens at 18.0 tok/s. Video: <a href="demo/turbina-nemotron-tasks.mp4"><code>demo/turbina-nemotron-tasks.mp4</code></a></sub>

</div>

## At a glance

| | measured on an iPad Pro 11" M4, 8 GB RAM, iPadOS 27.2.1 |
|---|---|
| **Engine** | ~2,800 lines of Rust drive ~2,000 lines of Metal kernels compiled on the device; Swift is only the UI |
| **Nemotron 3.5 Bolt E4B** | **18.5 tok/s** decode, loads in 2.3 s, 3.0 GB resident; the first 32 tokens are identical to llama.cpp's |
| **Qwen4-35B-A3B** | **15.5 tok/s** decode with 21 GB of weights on an 8 GB device: experts streamed from flash through a 3 GB cache (85 to 93 % hits while answering) |
| **Correctness** | every kernel matches gguf-py; every model decodes the same greedy tokens as a reference ([validation](docs/VALIDATION.md)) |
| **App** | interactive chat with a model picker, a scripted demo and a JSON bench, all from the same Rust library |

## Supported models

| model | architecture | GGUF used | size | iPad M4 decode | checked against |
|---|---|---|---|---|---|
| [NVIDIA Nemotron 3.5 Bolt E4B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | `gemma4` (sliding window, shared KV, per-layer embeddings) | UD-Q4_K_XL | 5.06 GB | **18.5 tok/s** | llama.cpp b12966: 32/32 tokens on the Mac GPU and on the iPad |
| [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `qwen4exp` (35B MoE, Gated DeltaNet, Engram) | UD-IQ1_S, 2 files | 9.75 + 11.5 GB | **15.5 tok/s** | the Python engine (64/64 tokens), itself checked against llama.cpp and an f32 reference |
| [Qwen3.5 4B / 2B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | `qwen35` (hybrid DeltaNet + attention) | IQ4_NL | 2.6 / 1.2 GB | not measured yet (Mac M2 Pro: 28.2 / 52.8 tok/s) | llama.cpp: 2B 32/32 tokens; 4B 17 tokens, then a near-tie |
| Gemma 4 E2B / E4B | `gemma4` | | | not tested | same architecture as Nemotron 3.5 Bolt, so expected to load |

GPU mat-vec kernels: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S,
IQ1_S, IQ1_M. Tokenizers: byte-level BPE (Qwen) and SPM-style BPE (Gemma 4), both checked
token for token against llama.cpp.

## Same tasks, two models

<img src="docs/turbina-qwen4-tasks.gif" alt="Qwen4-35B-A3B on the same iPad answering the same five tasks" width="820">

<sub>Qwen4-35B-A3B on the same iPad with the same five prompts, real time. The 23-second pause
before the first answer is the 223-token prompt going through the MoE while the experts are
read from flash. Video: <a href="demo/turbina-qwen4-tasks.mp4"><code>demo/turbina-qwen4-tasks.mp4</code></a></sub>

| | Nemotron 3.5 Bolt E4B | Qwen4-35B-A3B |
|---|---|---|
| decode, average over the 5 tasks | 18.0 tok/s | 15.0 tok/s |
| time to the first answer | ~5 s | ~23 s |
| later answers start after | ~1 s | 2 to 4 s |
| answers | short and correct; the budget adds up to 100 % | longer and richer, in Markdown; the budget adds up to 90 % |

## How it works

```mermaid
flowchart TB
  subgraph APP["Turbina.app · iPad Pro M4 · 8 GB RAM"]
    direction TB
    UI["SwiftUI console<br/>chat · demo · bench"]
    FFI["q4ffi<br/>C ABI"]
    Core["q4core<br/>GGUF · config · tokenizers · CPU dequant"]
    Eng["q4metal<br/>forward pass per architecture · chat session"]
    GPU["Metal GPU<br/>kernels compiled on the device"]
    Cache["expert cache (MoE)<br/>3 GB of RAM"]
    Flash[("flash storage<br/>GGUF files, memory-mapped")]
    UI --> FFI --> Eng
    Core --> Eng
    Eng -- "command buffers" --> GPU
    Flash -- "dense weights at load" --> GPU
    Flash -- "experts on a cache miss" --> Cache --> GPU
    Flash -- "per-layer embedding rows" --> Eng
  end
```

The Rust workspace in [`native/`](native) has four crates. `q4core` parses GGUF, reads each
architecture's config, tokenizes and dequantizes on the CPU; it builds and is tested on Linux.
`q4metal` drives Metal through `objc2-metal`: it compiles the kernels in
[`Sources/Qwen4Metal/Kernels/`](Sources/Qwen4Metal/Kernels) at startup and runs one forward
pass per architecture (`qwen4exp`, `qwen35`, `gemma4`), plus the chat session with prefix
reuse across turns. `q4ffi` exposes it to Swift as a C ABI, and `q4cli` runs the same bench
and chat on a Mac.

Dense models keep every weight resident on the GPU. Qwen4-35B keeps its dense weights and the
most used experts in RAM and reads the rest from flash for every token. Details:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Before the native engine: Python in a-Shell

Phases 1 to 3 ran Qwen4-35B-A3B from Python inside a-Shell, with Metal reached through
`ctypes`. No Mac was involved. That engine reached 12.65 tok/s (13.45 over 64 tokens) and is
still in [`engine/`](engine). Moving the host to Rust took the same model to 15.5 tok/s with
identical tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/decode-steps-dark.svg">
  <img src="docs/decode-steps-light.svg" alt="Decode speed of the Python engine by optimization step: 8.81, 9.43, 10.82, 12.93 and 13.45 tok/s" width="820">
</picture>

The original goal was 30 tok/s for Qwen4-35B on 8 GB. It is not reached: the rest of the
time per token goes to GPU work, flash reads on cache misses and CPU-GPU synchronization.
The analysis, the cache simulation and the speculative decoding results (exact with the
model's MTP head, but not faster here) are in [docs/RESULTS.md](docs/RESULTS.md).

## Quickstart

### Native app (needs a Mac with Xcode)

```sh
brew install xcodegen
rustup target add aarch64-apple-ios
# set DEVELOPMENT_TEAM and the bundle id in ios/project.yml to your own
cd ios && xcodegen generate
xcodebuild -project Q4App.xcodeproj -scheme Q4App -configuration Release \
  -destination "id=<iPad UDID>" -allowProvisioningUpdates build
xcrun devicectl device install app --device <device> \
  ~/Library/Developer/Xcode/DerivedData/Q4App-*/Build/Products/Release-iphoneos/Turbina.app

# models go into the app's Documents folder
curl -fLO https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/resolve/b738967d6da3441a7d1c71fcec15e49e32e16ecd/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
xcrun devicectl device copy to --device <device> --domain-type appDataContainer \
  --domain-identifier <bundle id> --source NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf \
  --destination Documents/nemotron-e4b.gguf
```

Qwen4-35B goes in as `Documents/main.gguf` and `Documents/engram.gguf` (the two UD-IQ1_S
files below). Open the app to chat. Launch arguments, through
`xcrun devicectl device process launch --device <device> <bundle id> <args>`:

| arguments | what it does |
|---|---|
| (none) | chat; with two models in Documents, a picker comes first |
| `--demo` | scripted questions; `--demo --tasks` asks the five everyday tasks |
| `--bench --ids 2,818,...` | greedy decode bench, JSON on the console |
| `--model qwen4` or `--model <file.gguf>` | forces one model |

`tools/mac/record_ipad.swift` records the iPad's screen from the Mac over USB without
slowing the engine down. On a Mac, `native/target/release/q4cli chat <model.gguf> - "question"`
runs the same chat on the Mac's GPU. The Nemotron SHA-256 is
`84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6`.

### Python engine in a-Shell (no Mac)

You need an iPad with a-Shell, Developer Mode on, Auto-Lock off, and a Linux PC with
`usbmuxd`. Step-by-step setup, every option and the troubleshooting notes are in
[BUILD_AND_RUN.md](BUILD_AND_RUN.md).

```sh
pipx install pymobiledevice3==11.71.0
P=~/.local/share/pipx/venvs/pymobiledevice3/bin/python

# 1. model: Unsloth UD-IQ1_S, pinned revision (21.3 GB)
R=252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c; D=~/models/qwen4-35b-a3b-gguf/UD-IQ1_S
for p in 1 2; do f=Qwen4-35B-A3B-UD-IQ1_S-0000$p-of-00002.gguf
  curl -fL -C - --create-dirs -o $D/$f \
    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$R/UD-IQ1_S/$f
done

# 2. copy the model and the engine to the iPad over USB (~10 min)
$P tools/ipad_bench.py push --main $D/*00001-of-00002.gguf --engram $D/*00002-of-00002.gguf
$P tools/ipad_bench.py push-engine

# 3. benchmark: 64 new tokens, results in bench-results/my-run/
tools/bench_decode.sh my-run

# 4. or chat: OpenAI-compatible server on the iPad, reachable from the PC
$P tools/ipad_bench.py run --job-id chat --script engine/chat_server.py \
   --args "--main main.gguf --engram engram.gguf --port 8080" --until-log listening
pymobiledevice3 usbmux forward 18080 8080 &
curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
   -d '{"messages":[{"role":"user","content":"Hello from the iPad!"}],"max_tokens":60}'
```

On Linux alone you can run the tests (`swift test`, `python3 -m unittest discover -s tests`)
and a slow CPU reference of the whole model (`engine/run.py --backend cpu`).

## Repository layout

| path | what is there |
|---|---|
| [`native/`](native) | the Rust engine: `q4core` (GGUF, configs, tokenizers), `q4metal` (Metal forward passes, chat), `q4ffi` (C ABI), `q4cli` (Mac bench and chat) |
| [`ios/`](ios) | the Turbina app: SwiftUI console, model picker, demo and bench modes, XcodeGen project |
| [`Sources/Qwen4Metal/Kernels/`](Sources/Qwen4Metal/Kernels) | Metal kernels: quantized mat-vecs, Gated DeltaNet, attention (full and sliding window), MoE, Gemma 4 ops |
| [`engine/`](engine) | the earlier Python engine for a-Shell: loader, GPU forward pass, tokenizer, chat server |
| [`Sources/Qwen4Core/`](Sources/Qwen4Core) | Swift: GGUF parser, architecture detection, memory planner (tested on Linux) |
| [`ashell/`](ashell) | what runs inside a-Shell: trigger, on-device probes, Metal through ctypes |
| [`tools/`](tools) | USB driver, decode bench, cache simulator, tokenizer check, scrubber, chart generator, Mac screen recorder |
| [`bench-results/`](bench-results) | every measurement behind the numbers in this README |
| [`demo/`](demo) | the demo videos and the earlier Pi demo |
| [`docs/`](docs) | [results](docs/RESULTS.md), [architecture](docs/ARCHITECTURE.md), [validation](docs/VALIDATION.md), [planner](docs/PLANNER.md) |

## Roadmap

- [x] GGUF parser, memory planner, Metal kernels checked on the M4 (phase 1)
- [x] End-to-end decode on the iPad, validated against llama.cpp and an f32 reference (phase 2)
- [x] 8.81 → 13.45 tok/s in Python, exact MTP speculative decoding, chat server, Pi demo (phase 3)
- [x] Native Rust + Metal engine and iPad app: Qwen4-35B at 15.5 tok/s
- [x] More models: Qwen3.5 (Mac) and NVIDIA Nemotron 3.5 Bolt / Gemma 4 (iPad, 18.5 tok/s)
- [x] Interactive chat in the app with a model picker
- [ ] Render Markdown in the chat
- [ ] Faster prefill (the first answer of Qwen4-35B waits ~23 s)
- [ ] Qwen3.5 measured on the iPad, Gemma 4 E2B / E4B tested
- [ ] Measured runs on 16 GB iPads and other Apple chips: [help wanted](CONTRIBUTING.md)

## Contributing

The most valuable contribution is a **measured run on a device we have not covered**, above
all a 16 GB iPad. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the bench, strip
personal data with `tools/scrub.py`, and share the result with a short GIF through the
*Device result* issue template.

## Credits

- [@redp314](https://x.com/redp314/status/2130027338125721705), for the approach: Engram
  streamed from storage, fused MoE, custom DeltaNet kernels on a phone NPU.
- [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), for the Qwen4-35B-A3B
  GGUFs, the split Engram layout and the documentation.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The PLE n-gram hash, the gated
  delta rule and the MoE gating are ported from `src/models/qwen4exp.cpp` and
  `ggml-cpu/ops.cpp`; the Gemma 4 graph and tokenizer from `src/models/gemma4.cpp` and
  `src/llama-vocab.cpp`. gguf-py is the parsing and dequant oracle. llama.cpp is a numerics
  oracle only, never the engine.
- [a-Shell](https://github.com/holzschu/a-shell), which makes the Mac-free on-device path
  possible.
- Qwen team, for Qwen4-35B-A3B and Qwen3.5 (Apache-2.0); NVIDIA, for Nemotron 3.5 Bolt
  (OpenMDW 1.1); Unsloth, for their GGUFs.

## Citation

If this work helps yours, please cite it ([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{turbina,
  author = {Hernandez, Omar},
  title  = {Turbina: a native LLM engine for the iPad},
  year   = {2026},
  url    = {https://github.com/ohernandezdev/turbina}
}
```

## License

[MIT](LICENSE). The model weights are not part of this repository: Qwen4-35B-A3B and Qwen3.5
are released by the Qwen team under Apache-2.0, Nemotron 3.5 Bolt by NVIDIA under OpenMDW 1.1.
