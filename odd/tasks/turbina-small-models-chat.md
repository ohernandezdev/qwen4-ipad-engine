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

- Gemma 4 tokenizer == llama.cpp /tokenize + /detokenize on 8 cases (tests/gemma4_tokenize.json).
- Chat on the Mac (q4cli chat): coherent answers in English and Spanish, 22.5 tok/s, prefix reuse
  (turn 2 prefilled 35 of 101 tokens).
- iPad demo (`--demo`, Nemotron): 4 questions, 83 tokens at 18.6 tok/s average, thermal nominal;
  recorded from the Mac over USB (record after load: recording during the 3 GB preload stopped
  at 22 s). Video: ~/Videos/turbina/turbina-nemotron-ipad.mp4 (1668x1148, 21 s).

- Everyday-tasks demo on the iPad (same 5 prompts, recorded over USB):
  - Nemotron E4B: 312 tokens at 18.0 tok/s, first prefill 4.7 s; plain-text answers, budget adds to 100 %.
  - Qwen4-35B: 668 tokens at 15.0 tok/s, first prefill 22.8 s (223 tokens, experts from flash),
    later turns 2-4 s; richer answers in Markdown (shown raw: the app does not render it); its
    budget adds to 90 %.
  - Videos: ~/Videos/turbina/turbina-{nemotron,qwen4}-tasks.mp4 (+ -master.mov).

## Spec: interactive chat (app)
- Launch with no arguments = chat. `--demo` = scripted chat, `--bench` = bench; `--model <file>` forces a model.
- Models found in Documents: `nemotron-e4b.gguf` -> "NVIDIA Nemotron 3.5 Bolt E4B" (label `nemotron`);
  `main.gguf` + `engram.gguf` -> "Qwen4-35B-A3B (35B MoE)" (label `qwen4`). Default for bench/demo:
  Nemotron when present.
- Chat with two or more models: the bottom bar shows one button per model,
  `load ▸ <name> · <detail>`, cyan #00FFFF text on #111111, 1 px #333333 border; tap loads it.
- After loading: bottom bar ` you ▸ ` cyan bold + TextField (#EEEEEE text, placeholder
  `ask anything · runs on this iPad` in #8A8A8A), 1 px #333333 top border, return sends; while the
  model writes the field is disabled with placeholder `generating on the GPU…`.
- Each reply: ` <label> ▸ ` #5CFF00 bold, streamed text #EEEEEE, then the #FFD700 speed line
  (`⚡ X tok/s · N tokens · M ms/token · prefill P tok · thermal T`). Up to 512 tokens per reply.
- Nemotron system prompt: "You are NVIDIA Nemotron 3.5 Bolt E4B, a 4B-class language model, running
  locally on an iPad Pro with an M4 chip and 8 GB of RAM, on its GPU through Turbina, a native engine
  written in Rust that drives Metal. No internet, no cloud. Answer concisely." (+ "Answer in one or
  two short sentences." in the demo).
- Context: 4096 tokens for dense models (2048 for the MoE); when full, the oldest exchange is dropped.

## Spec: everyday-tasks demo (`--demo --tasks`, both models)
Same five prompts for Nemotron and Qwen4, up to 320 tokens each, system prompt ends "Be clear and useful: short when the
question is simple, complete when the task needs detail." ("Answer concisely." gave one-line budgets):
1. "Write a short, polite email to my landlord: the heating has been broken for three days and I need it fixed this week."
2. "Plan a cheap 3-day trip to Lisbon. One line per day."
3. "My script fails with 'Permission denied' when I run ./deploy.sh. Give the likely cause and the exact fix."
4. "I earn 2,400 euros a month. Suggest a simple monthly budget with percentages."
5. "Dame una receta rápida para cenar con huevos, espinacas y queso, en 4 pasos cortos."
`--model qwen4` picks Qwen4-35B (main + engram) when both models are in Documents.

## Next step
Bench Nemotron E4B on the iPad (`--bench --model nemotron-e4b.gguf --ids <gemma ids>`), then the
Gemma tokenizer + chat template so the chat and the demo can use it.
