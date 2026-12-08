# qwen4-ipad-engine: phase 2

## Goal
Real end-to-end decoding of Qwen4-35B-A3B on Omar's iPad (A2836, 8 GB), with measured prefill
and decode tok/s for UD-IQ1_S in expert-stream mode, reported next to the 7.44 tok/s replay bound.

## Scope
- In: full forward pass running in a-Shell (Python + numpy + ctypes Metal), kernels for every
  UD-IQ1_S weight type, GPU-resident forward, LRU expert cache, validation vs llama.cpp, docs.
- Out: QSA indexer for contexts above 2048, Swift host, kernel fusion, Engram quantization.

## Decisions
- Python on the device: a-Shell has no Swift or Metal compiler; ctypes plus runtime MSL is the
  only path without a Mac. The measured cost split shows what a Swift host would buy.
- QSA is computed as dense causal attention, which is exact up to 2048 tokens.
- The oracle is llama.cpp CPU, plus eval-callback built from upstream master.

## Evidence
- `bench-results/kchk-2`: 10/10 mat-vec kernels pass against gguf-py on the M4.
- `bench-results/cons-2`: prefill equals incremental decode to 8e-6.
- `bench-results/gpu-1` vs `e2e-2`: GPU-resident path equals the numpy path.
- `bench-results/long-nocache`: prefill 13.7 tok/s (69 tokens), decode 3.86 tok/s.
- `bench-results/long-cache1536`: decode 8.76 tok/s, 79% expert-cache hits.
- `bench-results/p512-cache`: prefill 20.7 tok/s (512 tokens, ubatch 256), decode 6.59 tok/s.
- docs/VALIDATION.md: llama.cpp comparison, including the activation-quantization A/B.

## Next step
Phase 3:
- Swift host, or fused per-layer kernels, to cut the 44 syncs per token and the encode cost.
- Speculative next-layer expert prefetch.
- QSA indexer.
- Engram 2-bit custom format, for storage only.
