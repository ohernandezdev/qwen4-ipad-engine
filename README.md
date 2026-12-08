<div align="center">

# qwen4-ipad-engine

**A 35-billion-parameter LLM running on an 8 GB iPad. No Mac, no Xcode, no cloud.**

Qwen4-35B-A3B on an iPad Pro M4: Metal kernels compiled on the device, driven from Python
inside a-Shell, with the model streamed from flash because it does not fit in RAM.

[![CI](https://github.com/ohernandezdev/qwen4-ipad-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ohernandezdev/qwen4-ipad-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![decode 12.65 tok/s](https://img.shields.io/badge/decode-12.65%20tok%2Fs%20measured-2ea44f)
![iPad Pro M4 8 GB](https://img.shields.io/badge/iPad%20Pro%20M4-8%20GB%20RAM-555)
![Metal](https://img.shields.io/badge/GPU-Metal-orange)
![No Mac required](https://img.shields.io/badge/Mac-not%20required-8a2be2)

<img src="docs/demo.gif" alt="Pi on a PC chatting with Qwen4-35B-A3B running on an 8 GB iPad Pro M4" width="820">

<sub>Real time, not sped up. <a href="https://pi.dev">Pi</a> on a PC sends each question over USB to an
OpenAI-compatible server inside a-Shell; the iPad's GPU generates the answer.
Full video: <a href="demo/qwen4-ipad-demo.mp4"><code>demo/qwen4-ipad-demo.mp4</code></a></sub>

</div>

## At a glance

| | measured on an iPad Pro 11" M4, 8 GB RAM, UD-IQ1_S |
|---|---|
| **Decode** | **12.65 tok/s** over 256 tokens (13.45 over 64), up from 8.81 at the start of phase 3 |
| **Prefill** | 13 to 18 tok/s on 69- to 171-token prompts; 20.7 tok/s on a 512-token prompt |
| **Memory** | 9.75 GB of weights + an 11.5 GB Engram table, streamed from flash; 2.9 GB expert cache, 88% hits during decode |
| **Correctness** | every kernel matches gguf-py to ~1e-7; every speedup decodes the same tokens as before it; the engine matches a Linux f32 reference ([validation](docs/VALIDATION.md)) |
| **Speculative decoding** | exact with the model's built-in MTP head (2.78 tokens per step), still slower than plain decode here |
| **Needs** | an iPad, a USB cable to a Linux PC, the a-Shell app and [pymobiledevice3](https://github.com/doronz88/pymobiledevice3) |

## Why this is hard

- **The model is bigger than the memory.** Qwen4-35B-A3B is a 35B mixture-of-experts:
  each token uses 8 of 256 experts per layer (3B active parameters). Even in the smallest
  usable quant (UD-IQ1_S, about 2.2 bits per weight on average) it is 9.75 GB, plus an 11.5 GB n-gram "Engram" table, on a device that lets an app
  use about 5 GB. The engine keeps dense weights and the hottest experts in RAM and reads
  the rest from flash for every token.
- **There is no compiler on the device.** iPadOS apps cannot ship a Swift or Metal
  toolchain, and a-Shell's `clang` only targets WebAssembly. Metal itself can still compile
  shader source at runtime, so the engine reaches it through the Objective-C runtime from
  Python `ctypes`. It compiles its own kernels on the GPU it runs on.
- **No hands on the iPad.** A Linux PC pushes files, launches a-Shell and collects results
  over USB (`tools/ipad_bench.py`). A benchmark needs zero taps.
- **Exactness first.** Every kernel is checked on the M4 against gguf-py. Every optimization
  must decode exactly the same tokens as the step before it. Speculative decoding rolls the
  model's state back exactly.

## How it works

```mermaid
flowchart TB
  subgraph PC["Linux PC"]
    direction LR
    Pi["Pi, or any OpenAI client"]
    Drv["tools/ipad_bench.py<br/>push · launch · pull"]
  end
  subgraph IPAD["iPad Pro M4 · 8 GB RAM · a-Shell app"]
    direction TB
    Srv["chat_server.py<br/>OpenAI-compatible API"]
    Eng["forward_gpu.py<br/>Python + numpy + ctypes"]
    GPU["Metal GPU<br/>kernels compiled on the device"]
    Cache["expert cache<br/>2.9 GB of RAM"]
    Flash[("flash storage<br/>9.75 GB weights · 11.5 GB Engram")]
    Srv --> Eng
    Eng -- "~44 command buffers per token" --> GPU
    Flash -- "experts on a cache miss" --> Cache
    Cache --> GPU
    Flash -- "16 Engram rows per token" --> Eng
  end
  Pi -- "HTTP over USB" --> Srv
  Drv -- "files + launch over USB" --> Eng
```

One decode step runs 40 layers: 30 Gated DeltaNet layers and 10 sparse-attention layers.
Each layer has a mixture-of-experts block, and the residuals are 4-stream hyper-connections.
The engine routes each layer, gathers the 8 chosen experts from the cache (or from flash),
and runs all of them in 2 batched Metal dispatches (24 before phase 3). A token takes 44
command buffers. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/decode-steps-dark.svg">
  <img src="docs/decode-steps-light.svg" alt="Decode speed by optimization step: 8.81, 9.43, 10.82, 12.93 and 13.45 tok/s" width="820">
</picture>

The goal was 30 tok/s. **It is not reached on 8 GB with this engine**, and the profile
shows why. Per token (79 ms over 256 tokens):

| | ms per token |
|---|---|
| GPU execution (floor for the dense weights: ~15) | 29 |
| waiting on flash for cache misses | 17 to 21 |
| Python, numpy and Metal encoding | ~16 |
| CPU-GPU synchronization | ~13 |

The hardware is not the binding limit; orchestration is. These are estimates, not
measurements: a 16 GB iPad ~17 tok/s; a native Swift/Metal host ~20; multi-token kernels
that make MTP pay ~22; all three together ~30+.
The full analysis, the cache simulation and the MTP results are in
[docs/RESULTS.md](docs/RESULTS.md).

## Quickstart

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
| [`engine/`](engine) | the engine: GGUF model loader, GPU forward pass, tokenizer, chat server, kernel checks |
| [`Sources/Qwen4Metal/Kernels/`](Sources/Qwen4Metal/Kernels) | Metal kernels: quantized mat-vecs (IQ1/IQ2/K-quants), Gated DeltaNet, attention, MoE |
| [`Sources/Qwen4Core/`](Sources/Qwen4Core) | Swift: GGUF parser, architecture detection, memory planner (tested on Linux) |
| [`ashell/`](ashell) | what runs inside a-Shell: trigger, on-device probes, Metal through ctypes |
| [`tools/`](tools) | USB driver, decode bench, cache simulator, tokenizer check, scrubber, chart generator |
| [`bench-results/`](bench-results) | every measurement behind the numbers in this README |
| [`demo/`](demo) | the Pi demo: script, provider config, video, transcripts |
| [`docs/`](docs) | [results](docs/RESULTS.md), [architecture](docs/ARCHITECTURE.md), [validation](docs/VALIDATION.md), [planner](docs/PLANNER.md) |

## Roadmap

- [x] GGUF parser, memory planner, Metal kernels checked on the M4 (phase 1)
- [x] End-to-end decode on the iPad, validated against llama.cpp and an f32 reference (phase 2)
- [x] 8.81 → 13.45 tok/s, exact MTP speculative decoding, chat server, Pi demo (phase 3)
- [ ] Native Swift/Metal host with fused per-layer kernels (needs a Mac or zsign)
- [ ] Multi-token mat-vec kernels so that MTP verification pays off
- [ ] Measured runs on 16 GB iPads and other Apple chips: [help wanted](CONTRIBUTING.md)
- [ ] Kernels for larger quants (IQ3_XXS, Q6_K, IQ3_S, IQ4_XS)
- [ ] Sparse-attention indexer for contexts above 2048 tokens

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
  `ggml-cpu/ops.cpp`. gguf-py is the parsing and dequant oracle. llama.cpp is a numerics
  oracle only, never the engine.
- [a-Shell](https://github.com/holzschu/a-shell), which makes the Mac-free on-device path
  possible.
- Qwen team, for Qwen4-35B-A3B (Apache-2.0).

## Citation

If this work helps yours, please cite it ([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{qwen4_ipad_engine,
  author = {Hernandez, Omar},
  title  = {qwen4-ipad-engine: Qwen4-35B-A3B on an 8 GB iPad Pro M4},
  year   = {2026},
  url    = {https://github.com/ohernandezdev/qwen4-ipad-engine}
}
```

## License

[MIT](LICENSE). The model weights are not part of this repository; Qwen4-35B-A3B is
released by the Qwen team under Apache-2.0.
