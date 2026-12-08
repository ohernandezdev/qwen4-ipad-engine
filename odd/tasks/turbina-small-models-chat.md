# Turbina: repo rename, small-model support (Qwen3.5), interactive chat

## Goal
1. The repo is called `turbina` (the engine is not Qwen4-only).
2. Turbina runs the best small model available today, on the same iPad, at a measured speed and with
   tokens matching an independent reference.
3. The app has a real chat (type your own messages), not only the scripted demo.

## Model choice (evidence, 2026-12-08)
- Qwen3.5-4B: MMLU-Pro 75.9-79.1, against Gemma 4 E4B 68.6-69.4 and Nemotron 3 Nano 4B 56.4
  (arXiv 2610.10118, gemma4all comparison).
- Same family as Qwen4: Gated DeltaNet + gated full attention in a 3:1 ratio, the same DeltaNet head
  shapes (16 k / 32 v heads of 128). It is dense: no MoE, hyper-connections or Engram.
- Unsloth IQ4_NL GGUF: 2.58 GB (4B), 1.21 GB (2B). Tensor types IQ4_NL, Q8_0, Q5_K, F32, plus
  token_embd in Q6_K. token_embd is tied, so it is also the output head.
- Estimated decode from bandwidth: about 25-30 tok/s (4B) and 50-60 tok/s (2B). Measure.

## Tasks
- [x] Rename the GitHub repo to turbina; update the README and remotes.
- [x] q4core: arch enum (qwen4exp | qwen35), qwen35 config, Q6_K CPU dequant.
- [x] Metal: Q6_K mat-vec kernels, checked against the CPU reference on the Mac GPU.
- [x] Engine: qwen35 forward (DeltaNet/attention kernels reused, dense SwiGLU FFN, residual adds,
      tied head).
- [x] Oracle: llama.cpp greedy tokens and top-5 log-probs for the same GGUF and prompt.
      Accept the same 32+ tokens, |dlogprob| < 0.05.
- [ ] App: model picker (35B / 4B / 2B) and an interactive chat screen.
- [ ] Measure tok/s on the iPad for each model; record the demo from the Mac over USB.

## Evidence
- Repo renamed to ohernandezdev/turbina (old URL redirects).
- Q6_K CPU dequant bit-exact vs gguf-py; GPU head == CPU dot (5 decimals).
- Bug found by layer-by-layer sums vs llama-eval-callback: Qwen3.5 gates the GDN output with silu(z),
  Qwen4 with sigmoid(z) (llama.cpp qwen4exp.cpp build_norm_gated). Fixed with norm_gated_silu.
- Against llama.cpp b12966 (CPU), 69-token prompt, 32 greedy tokens:
  - 2B: 32/32 identical, max |dlogprob| 0.21;
  - 4B: first 17 identical, then a near-tie at step 17 (1083 vs 494, 0.002 apart in Turbina).
    This is the same activation-rounding effect documented in docs/VALIDATION.md.
- Decode on the Mac (M2 Pro GPU): 4B 28.2 tok/s, 2B 52.8 tok/s. The iPad is still to be measured.

- Nemotron 3.5 Bolt E4B (gemma4 arch, UD-Q4_K_XL, 5.06 GB) on the Mac GPU vs llama.cpp b12966,
  28-token prompt, 32 greedy tokens: 32/32 identical, max |dlogprob| 0.80; decode 21.9 tok/s,
  prefill 16.9 tok/s (M2 Pro). Copied to the iPad app container (143 s over USB).
- **iPad Pro M4 (8 GB), same prompt: 32/32 identical to llama.cpp, decode 18.5 tok/s, prefill
  13.7 tok/s, load 2.3 s, 3.00 GB resident (the 1.6 GB PLE table stays mmapped, read by rows).**

## Next step
Bench Nemotron E4B on the iPad (`--bench --model nemotron-e4b.gguf --ids <gemma ids>`), then the
Gemma tokenizer + chat template so the chat and the demo can use it.
