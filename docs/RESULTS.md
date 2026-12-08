# Results

Everything here was measured on the reference iPad (iPad Pro 11" M4, A2836, 8 GB RAM,
iPadOS 27.2.1). Raw outputs are in [`bench-results/`](../bench-results). The README has the
summary; this page has the detail.

> **History.** Sections that mention `engine/`, `ashell/`, `tools/ipad_bench.py`,
> `tools/cache_sim.py` or `tools/compare_evalcb.py` describe the first Python engine for
> a-Shell (phases 1 to 3). It was replaced by the Rust engine in `native/` and removed from the
> tree; those files are in the git history up to commit `b80f6c1`. The Swift package
> (`Sources/`, `qbench`, the memory planner) followed; it is in the history up to `4723b70`.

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
[BUILD_AND_RUN.md](../BUILD_AND_RUN.md#chat-with-the-model-on-the-ipad-openai-compatible).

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

The reference iPad Pro 11" M4 (A2836, 8 GB RAM, 256 GB), iPadOS 27.2.1, UD-IQ1_S and UD-IQ1_M with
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
