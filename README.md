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
| **Qwen4-35B-A3B** | **15.5 tok/s** decode on an 8 GB device: 9.75 GB of weights (experts streamed from flash through a 3 GB cache, 85 to 93 % hits) plus an 11.5 GB n-gram table read a few rows per token |
| **Correctness** | the quantized mat-vec kernels match gguf-py; Nemotron matches llama.cpp's first 32 greedy tokens; Qwen4-35B matches the first Python engine 64/64, which follows llama.cpp until a near-tie caused by llama.cpp's 8-bit activation rounding ([validation](docs/VALIDATION.md)) |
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

<sub>Qwen4-35B-A3B on the same iPad with the same five prompts, real time. The 188-token system
prompt is prefilled while the model loads (20 s, the `prompt` row on screen), so the first
answer starts after ~6 s. Markdown in the answers is rendered. Video: <a href="demo/turbina-qwen4-tasks.mp4"><code>demo/turbina-qwen4-tasks.mp4</code></a></sub>

| | Nemotron 3.5 Bolt E4B | Qwen4-35B-A3B |
|---|---|---|
| decode, average over the 5 tasks | 18.0 tok/s | 15.2 tok/s |
| time to the first answer | ~5 s (system prompt included) | ~6 s (system prompt prefilled at load: 20 s) |
| later answers start after | ~1 s | 2 to 4 s |
| answers | short and correct; the budget adds up to 100 % | longer and richer, with Markdown; the budget adds up to 90 % |

## How it works

New to LLM engines? **[How it works, in plain words](docs/HOW-IT-WORKS.md)** explains each piece with five small diagrams.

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
    Flash[("flash storage<br/>GGUF files, read with pread")]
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
[`native/q4metal/kernels/`](native/q4metal/kernels) at startup and runs one forward
pass per architecture (`qwen4exp`, `qwen35`, `gemma4`), plus the chat session with prefix
reuse across turns. `q4ffi` exposes it to Swift as a C ABI, and `q4cli` runs the same bench
and chat on a Mac.

Dense models keep every weight resident on the GPU. Qwen4-35B keeps its dense weights and the
most used experts in RAM and reads the rest from flash for every token.

### Before the native engine

Phases 1 to 3 ran Qwen4-35B-A3B from Python inside the a-Shell app, with Metal reached
through `ctypes` and no Mac involved: 12.65 tok/s after phase 3 (13.45 over 64 tokens).
Moving the host to Rust took the same model to 15.5 tok/s with identical tokens. That
engine is gone from the tree (git history up to `b80f6c1`). Its analysis, the cache
simulation and the speculative decoding results (exact with the model's MTP head, but not
faster here) are in [docs/RESULTS.md](docs/RESULTS.md).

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

Qwen4-35B goes in as `Documents/main.gguf` and `Documents/engram.gguf`; the download
commands and hashes for both models are in [BUILD_AND_RUN.md](BUILD_AND_RUN.md). Open the app to chat. Launch arguments, through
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

## Repository layout

| path | what is there |
|---|---|
| [`native/`](native) | the Rust engine: `q4core` (GGUF, configs, tokenizers), `q4metal` (Metal forward passes, chat), `q4ffi` (C ABI), `q4cli` (Mac bench and chat) |
| [`ios/`](ios) | the Turbina app: SwiftUI console, model picker, demo and bench modes, XcodeGen project |
| [`native/q4metal/kernels/`](native/q4metal/kernels) | Metal kernels: quantized mat-vecs, Gated DeltaNet, attention (full and sliding window), MoE, Gemma 4 ops |
| [`tools/`](tools) | Mac screen recorder, Metal quant-table generator |
| [`bench-results/`](bench-results) | every measurement behind the numbers in this README |
| [`demo/`](demo) | the demo videos |
| [`docs/`](docs) | [validation](docs/VALIDATION.md), [results of the first engine](docs/RESULTS.md), demo GIFs |

## Roadmap

- [x] GGUF parser, memory planner, Metal kernels checked on the M4 (phase 1)
- [x] End-to-end decode on the iPad, validated against llama.cpp and an f32 reference (phase 2)
- [x] 8.81 → 13.45 tok/s in Python, exact MTP speculative decoding, chat server (phase 3)
- [x] Native Rust + Metal engine and iPad app: Qwen4-35B at 15.5 tok/s
- [x] More models: Qwen3.5 (validated on the Mac) and the Gemma 4 architecture with NVIDIA Nemotron 3.5 Bolt E4B (iPad, 18.5 tok/s)
- [x] Interactive chat in the app with a model picker
- [x] Markdown rendered in the chat
- [x] System prompt prefilled at load: Qwen4-35B's first answer starts after ~6 s instead of ~23 s
- [ ] Faster prefill with tiled multi-token kernels (12 to 14 tok/s today; Qwen4-35B spends 20 s at load on its system prompt)
- [ ] Contexts above 2048 tokens, sampling (decoding is greedy today)
- [ ] Side-by-side runs against llama.cpp and MLX on the same iPad
- [ ] Qwen3.5 measured on the iPad, Gemma 4 E2B / E4B tested
- [ ] Measured runs on 16 GB iPads and other Apple chips: [help wanted](CONTRIBUTING.md)

## Contributing

The most valuable contribution is a **measured run on a device we have not covered**, above
all a 16 GB iPad. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the bench, what to
leave out, and how to share the result with a short GIF through the *Device result* issue
template.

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
- [a-Shell](https://github.com/holzschu/a-shell), where the first, Mac-free version of the
  engine ran.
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
Code ported from llama.cpp (MIT) is credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
