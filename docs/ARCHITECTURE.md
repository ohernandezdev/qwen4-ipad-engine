# Architecture and memory

How the engine is laid out, what each part has been verified against, and the memory
plan for 8 GB and 16 GB iPads. Measurements are in [RESULTS.md](RESULTS.md).

> **History.** Sections that mention `engine/`, `ashell/`, `tools/ipad_bench.py`,
> `tools/cache_sim.py` or `tools/compare_evalcb.py` describe the first Python engine for
> a-Shell (phases 1 to 3). It was replaced by the Rust engine in `native/` and removed from the
> tree; those files are in the git history up to commit `b80f6c1`.

## Status

| part | status | evidence |
|---|---|---|
| GGUF parser + Qwen4 architecture detection (`Qwen4Core`) | **verified on Linux** against real headers of 5 quants | `swift test`: 27 tests; fixtures cut from `unsloth/Qwen4-35B-A3B-GGUF` @ `252c8a4e`, cross-checked with gguf-py |
| Engram detection and row hash | **verified on Linux** | hash ported from llama.cpp; real rows dequantized and compared with gguf-py |
| Memory planner (`resident` 16 GB, `expert-stream` 8 GB) | **verified on Linux**, then **validated on the iPad** | Swift = Python reference to the byte. Ceiling with measured inputs: 7.2 tok/s. Measured flash replay: 7.44 tok/s |
| Metal kernels (`Qwen4Kernels.metal`): RMSNorm, gated delta rule, IQ4_NL mat-vec, Engram dequant, SwiGLU, MoE combine, bandwidth | **verified on the M4 GPU** (the reference A2836, iPadOS 27.2.1), compiled on the device and matched against numpy | `bench-results/metal-1/result.json` |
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
- `native/`: the Rust engine that runs on the iPad (`q4core`, `q4metal`, `q4ffi`, `q4cli`);
  see the README.
- `ios/`: the Turbina app.
- `tools/`: Python oracles for the Swift tests (`gguf_ref.py`, `plan_ref.py`,
  `numerics_ref.py`), the fixture builder, the Metal quant-table generator and the Mac screen
  recorder.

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

Full table: `swift run qbench plan <main> <engram>`. Model and sources: [docs/PLANNER.md](PLANNER.md).

### Measured on the reference iPad (A2836, 8 GB / 256 GB, iPadOS 27.2.1, UD-IQ1_S)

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
  and FLOPs. The measured end-to-end numbers are in [RESULTS.md](RESULTS.md).
- **The phase-2 engine is Python.** It runs in a-Shell's CPython and drives Metal through
  ctypes, because nothing else on this iPad can compile code. The measured breakdown says
  what a Swift host would buy: 44 command buffers per token with about 1 ms of encode and
  sync each. Moving encoding to Swift (or fusing a layer into a few kernels) attacks those
  44 ms or so per token; flash and GPU bandwidth stay the same. Building it needs a Mac or
  zsign plus a free Apple certificate (see BUILD_AND_RUN.md).
- **Expert-cache hit rates depend on the text.** The 79% was measured on a prompt whose
  continuation repeats some of its content; 69% after a 512-token technical prompt.
- **Swift Metal host code has not been compiled.** No Mac was available, Swift Playgrounds
  is Mac-only on the test App Store account, and a-Shell has no Swift compiler. The kernels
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
