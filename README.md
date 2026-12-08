# qwen4-ipad-engine

An inference engine for **Qwen4-35B-A3B** on the **iPad Pro 11" M4** (iPadOS 18+). The model
is a 35B MoE with 3B active parameters, Gated DeltaNet layers and a 20B-value n-gram
"Engram" table. The engine is built on Metal GPU kernels plus CPU-side streaming.

The approach follows [@redp314's engine for the Galaxy Z Fold 8](https://x.com/redp314/status/2130027338125721705).
That engine fuses MoE layers in the Hexagon NPU, uses custom kernels for the DeltaNet
layers, and streams the Engram table straight from storage. This repo adapts it to what
Apple hardware actually exposes. **Phase 1** (this repo today) covers the GGUF parser, the
memory planner, the Metal kernels and an on-device benchmark. **Phase 2** covers the full
forward pass, kernel fusion and Engram quantization.

## Status

| part | status | evidence |
|---|---|---|
| GGUF parser + Qwen4 architecture detection (`Qwen4Core`) | **verified on Linux** against real headers of 5 quants | `swift test`: 27 tests; fixtures cut from `unsloth/Qwen4-35B-A3B-GGUF` @ `252c8a4e`, cross-checked with gguf-py |
| Engram detection and row hash | **verified on Linux** | hash ported from llama.cpp; real rows dequantized and compared with gguf-py |
| Memory planner (`resident` 16 GB, `expert-stream` 8 GB) | **verified on Linux**, then **validated on the iPad** | Swift = Python reference to the byte. Ceiling with measured inputs: 7.2 tok/s. Measured flash replay: 7.44 tok/s |
| Metal kernels (`Qwen4Kernels.metal`): RMSNorm, gated delta rule, IQ4_NL mat-vec, Engram dequant, SwiGLU, MoE combine, bandwidth | **verified on the M4 GPU** (Omar's A2836, iPadOS 27.2.1), compiled on the device and matched against numpy | `bench-results/metal-1/result.json` |
| Swift Metal host code (`Qwen4Metal`: device check, MTLResidencySet controller, streamers, MoE dispatch, `qbench selftest`) | **compile-ready, not compiled with the SDK**: no Mac available, and a-Shell has no Swift compiler | type-checked on Linux against a hand-written Metal API stub (`tools/typecheck_metal.sh`, also in CI) |
| Expert mat-vec kernels for the UD-IQ1_* expert types (IQ1_M, IQ2_XXS), attention, hyper-connections, full forward pass | **phase 2** | `MoEDispatcher` throws `unsupportedWeightType` instead of computing garbage |
| End-to-end prefill/decode tok/s | **not measured yet**: needs phase 2 | the only tok/s measured is the storage-side upper bound (`replay`) |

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
  and FLOPs. The only measured tok/s is the storage-side replay, which runs no math.
  End-to-end prefill/decode numbers are pending phase 2.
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
  optional, used by the Metal reference tests).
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
