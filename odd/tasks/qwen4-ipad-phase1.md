# qwen4-ipad-engine — phase 1

## Goal
Linux-verifiable core (GGUF parser + memory planner + Engram index) for a Qwen4-35B-A3B engine on
iPad Pro 11" M4, plus compile-ready (unverified) Metal backend and an on-device benchmark.
Primary device: A2836, 256 GB storage = 8 GB RAM, so the 8 GB expert-streaming plan is primary.

## Scope
- In: Swift package (Qwen4Core, Qwen4Metal, qbench), real-header fixtures, Python oracle,
  planner with both strategies, Metal skeleton, iOS bench app (XcodeGen), README, BUILD_AND_RUN.
- Out: fused kernels, Engram quantization, full forward pass, macOS port, App Store.

## Facts verified (2026-12-08)
- HF unsloth/Qwen4-35B-A3B-GGUF @ 252c8a4e. Exact sizes from the HF tree API.
- Engram split = `per_layer_token_embd.weight` IQ4_NL [128, 160003584] (NOT unquantized; spec was wrong).
  UD-Q5_* bundle Q5_1 (15.36 GB), UD-Q6/Q8 bundle Q8_0 (21.76 GB).
- UD-Q4_K_M main file = 23.66 GB (spec said ~20 GB).
- block_count 41 = 40 layers + 1 MTP (nextn) layer. 30 DeltaNet + 10 QSA layers.
- Engram hash: llama.cpp src/models/qwen4exp.cpp (PR #33626): 16 rows/token, 72 B each.
- M4 iPad: 120 GB/s (Apple spec). Flash seq read 256 GB ~1.6 GB/s, 512 GB/1 TB ~2.8-3.3 GB/s
  (forum JazzDisk runs, unverified). App memory budget on 8 GB: ~3-4 GB (coordinator), 6 GB older reports.
- Swift 6.4.3 toolchain installed at ~/.local/swift (user space).

## Tasks
1. [x] tools/gguf_ref.py + tools/make_fixtures.py; slim fixtures for 4 quants + engram header; gguf-py cross-check
2. [x] Qwen4Core: GGUF parser, architecture detection, roles, Engram index, IQ4_NL, DeltaNet CPU ref, router top-k, planner
3. [x] Tests (swift test on Linux) + Python oracle expected values
4. [x] Qwen4Metal skeleton + kernels (compile-ready), qbench CLI + iOS app wrapper
5. [x] README, BUILD_AND_RUN.md
6. [x] CI workflow, PR, review + red-team

## Evidence
- swift test (Linux, Swift 6.4.3): 27/27; mutation checks fail as expected. python tests: 4/4.
- CI (GitHub Actions) green on PR #1: swift-linux (build, test, Metal stub type-check) + python.
- On-device (A2836, iPadOS 27.2.1, zero taps via a-Shell + USB): bench-results/.
  flash 1.70 GB/s seq, 1.66 GB/s expert reads, replay 7.44 tok/s, Engram 31.5k reads/s,
  a-Shell budget 5.28 GB, GPU 107 GB/s, 7/7 Metal kernels match numpy on the M4.
- a-Shell has no swift/swiftc/metal/xcrun; Swift Playgrounds is Mac-only on Omar's account.
- UD-IQ1_S (21.3 GB) left on the iPad in a-Shell/Documents/qbench for phase 2;
  remove with `tools/ipad_bench.py clean --models`.

## Next step
Phase 2: IQ1_M / IQ2_XXS mat-vec kernels, attention + hyper-connections, full forward pass,
LRU expert cache; routing traces to measure the real cache hit rate.
