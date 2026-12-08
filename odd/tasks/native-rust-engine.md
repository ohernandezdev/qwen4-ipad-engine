# Native engine in Rust (no Python on the hot path)

## Goal
Replace the Python + ctypes host with a native Rust engine driving the same Metal kernels,
packaged as an iPad app. Then redesign the token loop for speed.
Targets:
- step 1: the same tokens as the Python engine;
- step 2: ≥ 20 tok/s (estimate from the measured profile);
- step 3: work towards 30 tok/s.

## Why Rust
Rust, Swift and C reach Metal equally directly. The language costs microseconds per token
against 79 ms per token today. What moves speed is the kernels and the loop design.
Rust was chosen at equal speed because:
- the owner prefers it;
- it is memory-safe;
- `cargo check --target aarch64-apple-ios` validates the code on Linux.

iOS requires a thin Swift app shell for the UI. The engine is all Rust, the kernels are Metal.

## Scope
- `native/` cargo workspace:
  - `q4core`: GGUF mmap, config, tokenizer, sampling; pure Rust, tested on Linux;
  - `q4metal`: Metal host through objc2-metal, a port of `engine/forward_gpu.py`;
  - `q4cli`: a CLI for the Mac, for fast iteration on Apple silicon;
  - `q4ffi`: a C ABI for the Swift shell.
- `ios/`: SwiftUI shell, a terminal view running the on-device demo, plus the
  OpenAI-compatible server.
- Kernels: the existing MSL. On the Mac, precompiled to a .metallib.

## Phases and acceptance
0. **Go/no-go (Mac):** a minimal signed app with the increased-memory-limit entitlement
   logs `os_proc_available_memory()`.
   - ≥ 5.0 GB (a-Shell gives 5.28) → go.
   - Below that → re-plan the cache.
1. **Port:**
   - Rust engine on the iPad, same dispatch sequence as `forward_gpu.py`.
   - Accept when: the same 64 greedy tokens as `bench-results/p3-nospec-mvgn` on the 69-token
     prompt, and top-5 log-probs within 1e-3.
   - Then measure tok/s (expected ~17–20).
2. **Redesign:**
   - top-k routing on the GPU (no CPU readback per layer);
   - one command buffer per token;
   - expert loads overlapped with compute;
   - fused per-layer kernels.
   - Accept when: same tokens as phase 1, and a measured tok/s.
3. **MTP:** multi-token mat-vec kernels, so that the verify pass costs about the same as one
   token. Exact output.
4. **App:** the demo and the chat server in the Swift shell. Then replace the a-Shell demo
   video with the native one.

## Blockers
- SSH (or an Orca pairing) to the owner's Mac with Xcode, his Apple ID signed in, and the
  iPad connected to the Mac.

## Evidence
(empty)

## Next step
Phase 1 groundwork on Linux: workspace, GGUF mmap and tokenizer with tests against the Python
engine, and the Metal host type-checked for aarch64-apple-ios.
