# qwen4-ipad-engine

An inference engine for **Qwen4-35B-A3B** on the **iPad Pro 11" M4** (tested on iPadOS 27.2.1). The model
is a 35B MoE with 3B active parameters, Gated DeltaNet layers and a 20B-value n-gram
"Engram" table. The engine is built on Metal GPU kernels plus CPU-side streaming.

![Pi on a PC chatting with Qwen4-35B-A3B running on an 8 GB iPad Pro M4](docs/demo.gif)

*Real time. [Pi](https://pi.dev) on a PC sends each question over USB to an OpenAI-compatible
server inside a-Shell on the iPad, and the iPad's GPU generates the answer. Full video:
[`demo/qwen4-ipad-demo.mp4`](demo/qwen4-ipad-demo.mp4).*

| | measured on an iPad Pro 11" M4, 8 GB, UD-IQ1_S |
|---|---|
| decode | **12.65 tok/s** over 256 tokens (13.45 over 64), from 8.81 at the start of phase 3 |
| prefill | 13 to 18 tok/s on 69- to 171-token prompts; 20.7 tok/s on a 512-token prompt |
| memory | model (9.75 GB of weights + Engram split) streamed from flash; 2.9 GB expert cache, 88% hits during decode |
| correctness | every kernel matches gguf-py to ~1e-7; each speed step decodes the same 64 tokens as the step before; the engine matches a Linux f32 reference on a short prompt (docs/VALIDATION.md) |
| speculative decoding | exact with the built-in MTP head (2.78 tokens/step), still slower than plain decode |
| needs | an iPad with a USB cable to a PC, the a-Shell app and [pymobiledevice3](https://github.com/doronz88/pymobiledevice3). No Mac, no Xcode, no cloud |

Reproduce it with [BUILD_AND_RUN.md](BUILD_AND_RUN.md). Results from other devices are very
welcome, especially 16 GB iPads: see [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.

The approach follows [@redp314's engine for the Galaxy Z Fold 8](https://x.com/redp314/status/2130027338125721705).
That engine fuses MoE layers in the Hexagon NPU, uses custom kernels for the DeltaNet
layers, and streams the Engram table straight from storage. This repo adapts it to what
Apple hardware actually exposes.

- **Phase 1** covers the GGUF parser, the memory planner, the Metal kernels and an on-device
  benchmark.
- **Phase 2** is **real end-to-end decoding on the iPad**, measured on device. It is a full
  forward pass in Python + numpy that drives Metal through ctypes inside a-Shell, with no Mac.
- **Phase 3** covers four things:
  - the push towards 30 tok/s;
  - exact MTP speculative decoding;
  - an OpenAI-compatible chat server on the iPad;
  - a demo with the [Pi](https://pi.dev) harness.
- **Later**: a native Swift/Metal host with fused layers, and Engram quantization.

## Phase 3: towards 30 tok/s on the 8 GB iPad

Same bench throughout: UD-IQ1_S, `expert-stream`, A2836 (8 GB), the 69-token phase-2 prompt,
greedy decoding. Every row produced **the same tokens** as the row before it (log-prob drift
≤ 3e-5). The device's thermal state was nominal (`thermalState` = 0) in the A/B runs.

| step | decode ms/token | decode tok/s | notes (`bench-results/…`) |
|---|---|---|---|
| phase-2 engine, 1.5 GB LRU cache | 113.5 | 8.81 | `p3-base-c1536` |
| `mvg` kernels: all routed experts of a layer in 2 dispatches (was 24), several rows per simdgroup for narrow rows | 106.0 | 9.43 | `p3-mvg-c1536` |
| expert cache sized from `os_proc_available_memory` (2.9 GB, 88% hits over 256 tokens) | 92.4 | 10.82 | `p3-auto256` (256 tokens) |
| attention parallel over keys (3.3 → 0.4 ms per token), 4 chunks per lane | 77.5 | 12.9 | `p3-ab-c4` (A/B against `p3-ab-c1`, interleaved) |
| `mvgN`: token tile fixed at compile time | **74.4** | **13.45** | `p3-nospec-mvgn` |
| same, 256 new tokens | 79.0 | **12.65** | `p3-nopf256` |
| MTP speculative decoding, 3 drafts | 96 to 115 | 8.7 to 10.4 | `p3-spec3` to `p3-spec3d`: **2.78 tokens per step, output identical to plain greedy** (64/64 tokens) |

Tried and measured as no gain, so off by default:

| idea | result | why |
|---|---|---|
| let iPadOS's page cache hold expert reads (`--page-cache`) | 105.4 vs 106.0 ms | pages are not retained across launches |
| prefetch next-layer experts guessed by layer L+1's router (`--prefetch`) | hits 88 → 92%, but 134 vs 79 ms | GPU execution doubles while 16 read threads run |
| staging X in threadgroup memory for the verify pass | 55 vs 36 ms per verify | 32 KB of threadgroup memory leaves one threadgroup per core |

### Where the time goes (no speculation, 256 tokens)

| part | ms per token | floor |
|---|---|---|
| waiting on flash for cache misses (12%) | 17 to 21 | — |
| GPU execution | 29 | the ~1.6 GB of dense weights at the measured 107 GB/s is ~15 |
| CPU-GPU synchronisation latency (44 command buffers) | ~13 | — |
| Python, numpy and encoding | ~16 | — |
| **total** | **79** | |

Per-kernel profile of one token (`--profile-token`, `bench-results/p3-prof*`), out of 43 ms of
GPU time in 1208 dispatches before the kernel work:

| kernel group | ms |
|---|---|
| Q4_K mat-vecs | 16.5 |
| expert mat-vecs (IQ) | 9 |
| Q5_K mat-vecs | 6.4 |
| attention (now 0.4) | 3.3 |
| gated delta rule | 1.7 |

### Expert cache, simulated on the device's own routing trace

`tools/cache_sim.py` replays 256 tokens of routing recorded on the iPad. It reproduces the
engine's 73.6% hit rate at 1.5 GB exactly.

| cache | LRU | LFU with decay | Belady (optimal, unreachable) |
|---|---|---|---|
| 1.5 GB | 73.6% | 74.1% | 88.2% |
| 2.0 GB | 81.5% | 81.7% | 92.2% |
| 2.5 GB | 86.5% | 86.6% | 94.7% |
| 3.0 GB | 90.7% | 90.7% | 96.3% |
| 3.5 GB | 94.0% | 94.0% | 97.1% |

Capacity matters and the eviction policy barely does. The 8 GB iPad gives the app 5.28 GB,
of which about 1.6 GB is dense weights, so a ~2.9 GB cache (~88%) is the practical limit.

### Speculative decoding with the built-in MTP head

The head is `blk.40`: one attention + MoE layer and its own hyper-connection mixer, already
inside the GGUF. Its 256 experts (453 MB) stay resident.

Each step does this:

1. The head drafts 3 tokens.
2. The main model verifies all 4 tokens in one pass.
3. Per-token snapshots of the DeltaNet and conv states let the engine roll back exactly to
   the last accepted token.
4. The KV cache position, the PLE conv history and the n-gram window are rewound with it.

Results:

- It accepts **1.78 of 3 drafts per step, 2.78 tokens per step**.
- The output is identical to non-speculative greedy decoding.
- It does not pay off yet. A 4-token verify pass costs about 2.6× a 1-token pass, and the
  head's experts plus the snapshots shrink the cache to ~2 GB. The current mat-vec kernels
  re-read the activation vector per row, which makes them X-traffic-bound at T>1, and each
  token's experts run separately.

### Verdict: 30 tok/s is not reached on 8 GB with this engine

- **Measured best: 13.45 tok/s** (64 tokens), **12.65 tok/s** (256 tokens).
- **The hardware is not the binding limit.**
  - With ideal software, the dense-weight floor is ~15 ms per token.
  - At 88% hits, misses cost ~20 ms of flash per token.
  - MTP gives 2.78 tokens per step, so a weight-bound verify pass would amortise both.
  - That puts the physical ceiling well above 30 tok/s.
- **What binds is orchestration and kernel efficiency.** Python + ctypes costs ~29 ms per
  token: 44 synchronisations plus encoding. Mat-vecs run at about half the bandwidth floor,
  and the verify pass does not amortise.
- **No single change gets there.**

| change | estimated decode |
|---|---|
| 16 GB iPad (every expert resident, no flash) | ~17 tok/s |
| native host alone (no Python, fused layers) | ~20 tok/s |
| weight-bound multi-token kernels, which make MTP pay | ~22 tok/s |
| all three together | ~30+ tok/s |

The one that unlocks the most is the **native Swift/Metal host** with fused per-layer
kernels and multi-token mat-vecs. Building it needs a Mac, or zsign plus a free Apple
certificate; with neither, it cannot be built or run here.

### Chat on the iPad, driven by Pi from the PC

`engine/chat_server.py` runs inside a-Shell and serves an OpenAI-compatible API
(`/v1/chat/completions` with SSE streaming, `/v1/models`, `/stats`). The PC reaches it through
a usbmux port forward. [Pi](https://pi.dev) on the PC uses it as a custom provider
(`demo/pi-agent/models.json`). Setup and recording steps are in
[BUILD_AND_RUN.md](BUILD_AND_RUN.md#chat-with-the-model-on-the-ipad-openai-compatible).

The mini demo (`demo/qwen4-ipad-demo.mp4`, 45 s) is a real-time recording of the PC terminal.
Pi asks three questions; the iPad answers. Measured in that recording (greedy, warm expert
cache):

| question | prompt tokens | prefill tok/s | answer tokens | decode tok/s |
|---|---|---|---|---|
| what are you running on | 157 | 13.7 | 37 | 12.3 |
| why a 35B MoE fits in 8 GB | 171 | 17.2 | 59 | 13.3 |
| haiku about flash | 155 | 17.9 | 20 | 12.6 |

Each question waits 9 to 11 s for prefill, because every Pi call is a new conversation.
The model only knows where it runs because the demo's system prompt says so. Recorded
evidence: `demo/qwen4-ipad-demo.cast` (asciinema),
`demo/pi-session.jsonl` (Pi's events for the recorded run) and `demo/transcript.jsonl`.
The transcript is the engine's log of all 22 requests that day, including the failures
described in BUILD_AND_RUN.

## Measured end to end on the iPad (phase 2)

Omar's iPad Pro 11" M4 (A2836, 8 GB RAM, 256 GB), iPadOS 27.2.1, UD-IQ1_S and UD-IQ1_M with
the `expert-stream` plan. Routed experts and the Engram table are read from flash; everything
else is resident. Greedy decoding, real text out. Raw results are in `bench-results/`.

| run | prompt | prefill | decode | flash per token | notes |
|---|---|---|---|---|---|
| UD-IQ1_S, GPU-resident, no expert cache | 69 tokens | **13.7 tok/s** | **3.86 tok/s** | 231 MB | `long-nocache` |
| UD-IQ1_S, GPU-resident, 1.5 GB LRU expert cache | 69 tokens | 13.5 tok/s | **8.76 tok/s** | 48 MB | **79% expert hits** measured, `long-cache1536` |
| UD-IQ1_S, GPU-resident, 1.5 GB cache, ubatch 256 | 512 tokens | **20.7 tok/s** | 6.59 tok/s | 69 MB | 69% hits; attention over 512+ tokens, `p512-cache` |
| **UD-IQ1_M**, GPU-resident, no expert cache | 69 tokens | **12.5 tok/s** | **3.73 tok/s** | 265 MB | `iq1m-nocache` |
| **UD-IQ1_M**, 1.5 GB LRU expert cache | 69 tokens | 12.8 tok/s | **9.12 tok/s** | 43 MB | **84% expert hits**, `iq1m-cache1536` |
| UD-IQ1_S, numpy + Metal mat-vecs (first working version) | 5 tokens | 1.9 tok/s | 2.0 tok/s | 231 MB | 404 CPU-GPU syncs per token, `e2e-2` |

Against the planner's ceilings, which are recomputed with the inputs measured on this iPad
(`qbench plan --measured bench-results/a2836-ud-iq1_s-measured.json --hit h`):

| case | ceiling | measured | share |
|---|---|---|---|
| decode, no cache (hit 0) | 7.2 tok/s | 3.86 tok/s | 54% |
| decode, 79% hits | 33.9 tok/s | 8.76 tok/s | 26% |
| decode, 69% hits | 23.0 tok/s | 6.59 tok/s | 29% |
| prefill, ubatch 512 | 112.5 tok/s | 20.7 tok/s (at ubatch 256) | — |

Measured cost per decoded token without a cache:

| part | ms per token |
|---|---|
| waiting on flash | 154 |
| GPU work, in 44 command buffers | 77 |
| CPU | 16 |

With the cache, flash drops to 36 ms per token, and the GPU work plus the per-layer
CPU-GPU sync become the limit. That is the phase-3 target: a Swift host and fused layers.
The planner's hypothetical cache rows now have a measured hit rate (69 to 79%) behind them.

Sample output (69-token prompt about running a 35B MoE on the iPad, no cache and cache
identical): *" the unified memory is far too small to hold the full model. The bottleneck is
not the GPU but the flash-to-DRAM transfer rate."*

## Status

| part | status | evidence |
|---|---|---|
| GGUF parser + Qwen4 architecture detection (`Qwen4Core`) | **verified on Linux** against real headers of 5 quants | `swift test`: 27 tests; fixtures cut from `unsloth/Qwen4-35B-A3B-GGUF` @ `252c8a4e`, cross-checked with gguf-py |
| Engram detection and row hash | **verified on Linux** | hash ported from llama.cpp; real rows dequantized and compared with gguf-py |
| Memory planner (`resident` 16 GB, `expert-stream` 8 GB) | **verified on Linux**, then **validated on the iPad** | Swift = Python reference to the byte. Ceiling with measured inputs: 7.2 tok/s. Measured flash replay: 7.44 tok/s |
| Metal kernels (`Qwen4Kernels.metal`): RMSNorm, gated delta rule, IQ4_NL mat-vec, Engram dequant, SwiGLU, MoE combine, bandwidth | **verified on the M4 GPU** (Omar's A2836, iPadOS 27.2.1), compiled on the device and matched against numpy | `bench-results/metal-1/result.json` |
| Swift Metal host code (`Qwen4Metal`: device check, MTLResidencySet controller, streamers, MoE dispatch, `qbench selftest`) | **compile-ready, not compiled with the SDK**: no Mac available, and a-Shell has no Swift compiler | type-checked on Linux against a hand-written Metal API stub (`tools/typecheck_metal.sh`, also in CI) |
| Mat-vec kernels for every UD-IQ1_S / UD-IQ1_M weight type (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q4_K, Q5_K, Q8_0, IQ4_NL, BF16, F32) | **verified on the M4 GPU** with real rows of each type vs gguf-py, 1 and 11 tokens (relative error ~1e-7) | `bench-results/kchk-2`, `kchk-iq1m` |
| Larger quants (UD-IQ2_XS and up need IQ3_XXS, Q6_K, IQ3_S, IQ4_XS kernels) | **not yet**: the engine stops with a KeyError naming the missing type | — |
| Full forward pass (`engine/`): hyper-connections, Gated DeltaNet, gated sparse attention, PLE/Engram, MoE + shared expert | **runs end to end on the iPad**. Same tokens as llama.cpp until a near-tie; differences consistent with llama.cpp's activation quantization (docs/VALIDATION.md) | `bench-results/gpu-1`, `long-*`, `p512-cache` |
| GPU-resident kernels (`Qwen4Forward.metal`): norms, hc mix/combine, conv, gated delta rule over T tokens, RoPE, causal attention, MoE combine | **verified on the M4 GPU**: same logits to 3 decimals as the numpy+Metal path, same greedy tokens | `bench-results/gpu-1` vs `e2e-2` |
| State handling (recurrent, KV, PLE conv, n-gram window) | **verified on the M4**: one prefill of 10 tokens = prefill 5 + 5 decode steps to 8e-6 in log-prob | `bench-results/cons-2` |
| Sparse-attention indexer (context > 2048 tokens) | **not implemented**: below 2048 tokens QSA keeps every block, so dense causal attention is exact; longer contexts raise | — |

## Architecture

```
                     ┌────────────────────── iPad Pro M4, 8 GB (A2836) ──────────────────────┐
 tokens ──► Engram   │ CPU: n-gram hash (16 rows/token) ── pread F_NOCACHE ──► staging (1 KB) │
            indexer  │                                                    │                   │
                     │ GPU (Metal, runtime-compiled MSL)                  ▼                   │
                     │  token_embd row ─► 40 layers:  10 × [ 3 × Gated DeltaNet ─► MoE        │
                     │                                       1 × Sparse Attention ─► MoE ]    │
                     │   DeltaNet: qkv/gate mat-vec ─► conv ─► gated delta rule (state 60 MiB)│
                     │   MoE:      router (resident) ─► CPU top-8 ─► experts ─► SwiGLU ─► sum │
                     │             + shared expert (resident, sigmoid-gated)                  │
                     │   4-stream hyper-connections in place of plain residuals               │
                     │  ─► output head (resident) ─► logits                                   │
                     └─────────────▲──────────────────────────────────────▲──────────────────┘
                                   │ 8 experts × 3 matrices × 40 layers   │ 16 × 72 B rows
                                   │ ≈ 231 MB/token (UD-IQ1_S)            │ per token
                     ┌─────────────┴───────────── NVMe flash ─────────────┴──────────────────┐
                     │ split 1: Qwen4-35B-A3B-UD-IQ1_S-00001 (9.75 GB): routed experts 7.4 GB │
                     │ split 2: per_layer_token_embd, IQ4_NL [128 × 160,003,584] (11.52 GB)   │
                     └────────────────────────────────────────────────────────────────────────┘
```

Package layout:

- `Sources/Qwen4Core`: Metal-free, testable on Linux. GGUF parser, `Qwen4Config`, tensor roles,
  `ModelInventory`, `EngramTable`, `EngramIndexer`, IQ4_NL dequant, CPU references,
  `MemoryPlanner`.
- `Sources/Qwen4Metal`: kernels and the Metal host code (`#if canImport(Metal)`).
- `Sources/qbench`: CLI with `inspect`, `plan` (`--measured`), and `selftest` on Apple only.
- `ashell/`: the on-device benchmark run inside a-Shell (`qbench.py`, and `metal_probe.py`
  for Metal through ctypes).
- `tools/`: Python oracles (`gguf_ref.py`, `plan_ref.py`, `numerics_ref.py`), the fixture
  builder, and the USB driver `ipad_bench.py`.

## Memory map (planner)

**Primary configuration: UD-IQ1_S, `expert-stream`, on the 8 GB iPad.** Placement by tensor role:

| role | bytes | placement |
|---|---|---|
| routed experts | 7.40 GB | **flash**, 8 per layer per token |
| shared experts | 0.09 GB | RAM |
| router | 0.08 GB | RAM |
| Gated DeltaNet | 0.57 GB | RAM |
| sparse attention + indexer | 0.21 GB | RAM |
| hyper-connections | 0.28 GB | RAM |
| PLE (Engram) projections | 0.04 GB | RAM |
| token embedding | 0.29 GB | RAM |
| output head | 0.29 GB | RAM |
| MTP layer | 0.49 GB | not loaded |
| Engram table | 11.52 GB | **flash**, 16 rows per token |
| KV (4K ctx) + DeltaNet state + scratch | 0.42 GB | RAM |
| expert staging (double buffer) | 0.01 GB | RAM |
| **resident total** | **2.29 GB** | fits 3.5 GB (assumed) and 5.28 GB (measured available) |

Ceilings for every quant, with **assumed** device inputs. A ceiling is a bandwidth/FLOP
upper bound, not a promise. MTP is off and the expert-cache hit rate is 0.

| quant | device | strategy | resident | budget | fits | RAM/token | flash/token | decode ceiling tok/s | prefill ceiling tok/s |
|---|---|---|---|---|---|---|---|---|---|
| UD-IQ1_S | 8 GB / 256 GB | expert-stream | 2.29 GB | 3.50 GB | yes | 1977.0 MB | 231.5 MB | 6.9 | 108.7 |
| UD-IQ1_M | 8 GB / 256 GB | expert-stream | 2.29 GB | 3.50 GB | yes | 2010.5 MB | 265.0 MB | 6.0 | 95.2 |
| UD-IQ2_XS | 8 GB / 256 GB | expert-stream | 2.71 GB | 3.50 GB | yes | 2481.0 MB | 318.5 MB | 5.0 | 79.4 |
| UD-IQ3_S | 8 GB / 256 GB | expert-stream | 2.72 GB | 3.50 GB | yes | 2583.8 MB | 485.2 MB | 3.3 | 52.3 |
| UD-Q4_K_M | 8 GB / 256 GB | expert-stream | 3.37 GB | 3.50 GB | yes | 3366.3 MB | 629.9 MB | 2.5 | 40.4 |
| any | 8 GB | resident | 9.7 to 23.5 GB | 3.50 GB | **no** | | | | |
| UD-IQ1_S | 16 GB / 1 TB | resident | 9.68 GB | 12.00 GB | yes | 1977.0 MB | 0.3 MB | 60.7 | 601.8 |
| UD-IQ1_M | 16 GB / 1 TB | resident | 10.75 GB | 12.00 GB | yes | 2010.5 MB | 0.3 MB | 59.7 | 601.8 |
| UD-IQ2_XS | 16 GB / 1 TB | resident | 12.88 GB | 12.00 GB | **no** | 2481.0 MB | 0.3 MB | 48.4 | 601.8 |

Full table: `swift run qbench plan <main> <engram>`. Model and sources: [docs/PLANNER.md](docs/PLANNER.md).

### Measured on Omar's iPad (A2836, 8 GB / 256 GB, iPadOS 27.2.1, UD-IQ1_S)

| measurement | value | planner assumption |
|---|---|---|
| sequential flash read (8 MiB, F_NOCACHE) | 1.70 GB/s | 1.6 GB/s |
| expert-pattern flash read (24 reads/layer, QD16) | 1.66 GB/s | 1.6 GB/s |
| Engram gathers, 16 × 72 B per token, QD16 | 31,466 reads/s; 0.45 ms/token p50, 1.27 ms p99 | 40,000 IOPS |
| **expert-stream replay** (flash only, no math, no cache) | **7.44 tok/s** (1.72 GB/s in that probe) | ceiling 6.9 (assumed inputs), 7.2 (measured inputs; see note) |
| memory available to **a-Shell** (`os_proc_available_memory`) | 5.28 GB | 3.5 GB |
| GPU read bandwidth (Metal kernel) | 107 GB/s | 120 GB/s (Apple spec) |
| CPU read bandwidth, 1 thread (numpy) | 66 GB/s | — |
| Metal: "Apple M4 GPU", Apple9 family, MSL compile 0.22 s, working set 5.73 GB | 7/7 kernels pass vs numpy | — |

Note on the replay vs the ceiling: the 7.2 tok/s ceiling uses the bandwidth of the
`experts` probe (1.66 GB/s). The `replay` probe ran right after it and got 1.72 GB/s, so
the run-to-run variance is about 4%. The planner and the device agree within that
variance; the replay sits slightly above the "ceiling" because its own bandwidth was
higher. The 5.28 GB is a-Shell's own limit. An app built later gets the limit its
entitlements give it, so the planner keeps 3.5 GB as the default.

What this means: on the 8 GB iPad, decode is **flash-bound at about 7 tok/s without an
expert cache**. The dense part alone would allow about 54 tok/s at the measured 107 GB/s.
An expert cache in the ~3 GB of headroom is therefore the main phase-2 lever. With
hypothetical hit rates of 50% and 80%, the measured-input ceilings are 14.3 and 35.6 tok/s.
The real hit rate needs routing traces. Prefill in stream mode is bounded by reading all
experts per ubatch: 112 tok/s ceiling at ubatch 512.

## Honest constraints

- **No bare-metal Neural Engine.** Apple exposes the ANE only through Core ML, with no
  equivalent of Qualcomm's QNN/Hexagon raw path. You cannot fuse a MoE layer into the ANE's
  SRAM the way @redp314 does on Hexagon v81. This engine is Metal GPU kernels plus CPU.
- **Ceilings are not measurements.** Every planner tok/s is an upper bound from bandwidth
  and FLOPs. The measured end-to-end numbers are in the table above.
- **The phase-2 engine is Python.** It runs in a-Shell's CPython and drives Metal through
  ctypes, because nothing else on this iPad can compile code. The measured breakdown says
  what a Swift host would buy: 44 command buffers per token with about 1 ms of encode and
  sync each. Moving encoding to Swift (or fusing a layer into a few kernels) attacks those
  44 ms or so per token; flash and GPU bandwidth stay the same. Building it needs a Mac or
  zsign plus a free Apple certificate (see BUILD_AND_RUN.md).
- **Expert-cache hit rates depend on the text.** The 79% was measured on a prompt whose
  continuation repeats some of its content; 69% after a 512-token technical prompt.
- **Swift Metal host code has not been compiled.** No Mac was available, Swift Playgrounds
  is Mac-only on Omar's App Store account, and a-Shell has no Swift compiler. The kernels
  themselves were verified on the M4 through a-Shell's Python + ctypes. The Swift code that
  drives them is compile-ready only.
- **Corrections to the task spec**, from the real files:
  - The Engram split is **IQ4_NL**, not unquantized: 11.52 GB = 20.5B values × 4.5 bits.
  - Only UD-IQ1_S through UD-Q4_K_XL share the 11.52 GB blob. UD-Q5_* bundle Q5_1
    (15.36 GB) and UD-Q6/Q8 bundle Q8_0 (21.76 GB).
  - UD-Q4_K_M is 23.66 GB, not ~20 GB.
  - There are 41 blocks: 40 layers plus 1 MTP layer.
  - The Engram rows (128 wide) cannot use 256-value ggml blocks, so "Engram IQ2" needs a
    custom format (phase 2). It would save storage, not RAM, because the table is already
    streamed.
- **The app memory budget varies.** a-Shell measured 5.28 GB available. Reports for 8 GB
  iPads range from 3 to 6 GB depending on iPadOS and entitlements. The planner defaults to
  a conservative 3.5 GB.

## Run it

- Linux: `swift test` (Swift 6.x), then `python3 -m unittest discover -s tests` (numpy
  optional, used by the Metal reference and engine tests).
- Engine on Linux (CPU oracle, slow): `python3 engine/run.py --backend cpu --main M --engram E --prompt-ids 760,6511,314,9338,369`.
- iPad, no Mac: see [BUILD_AND_RUN.md](BUILD_AND_RUN.md). `tools/ipad_bench.py` drives
  a-Shell over USB with zero taps.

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
