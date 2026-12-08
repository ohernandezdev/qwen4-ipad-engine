# How the engine is validated

Sections 1 to 4 validated the first (Python) engine; section 5 validates the Rust engine
against it and against llama.cpp. Every check ran on the reference
iPad (A2836, iPadOS 27.2.1) unless it says Linux.

> **History.** Sections that mention `engine/`, `ashell/`, `tools/ipad_bench.py`,
> `tools/cache_sim.py` or `tools/compare_evalcb.py` describe the first Python engine for
> a-Shell (phases 1 to 3). It was replaced by the Rust engine in `native/` and removed from the
> tree; those files are in the git history up to commit `b80f6c1`. The Swift package
> (`Sources/`, `qbench`, the memory planner) followed; it is in the history up to `4723b70`.

## 1. Kernels vs gguf-py, on the M4

`engine/check_kernels.py` takes **real rows of a real tensor** for each weight type in
UD-IQ1_S. It runs the Metal mat-vec kernel with 1 and 11 token vectors, so it also
exercises the 8-token tiles, and compares the result with gguf-py's dequantizer times X
in float64. gguf-py is llama.cpp's own Python package, vendored unmodified in
`engine/ggufq/`.

| kernel | tensor | relative error (T=1 / T=11) |
|---|---|---|
| mv_q4_K | blk.0.attn_qkv_gate | 1.5e-7 / 1.7e-7 |
| mv_q5_K | blk.0.ffn_down_shexp | 1.4e-7 / 1.1e-7 |
| mv_q8_0 | blk.0.hc_attn_down_inject | 1.5e-7 / 1.3e-7 |
| mv_iq1_s | blk.0.ffn_gate_exps | 1.2e-7 / 1.1e-7 |
| mv_iq1_m | blk.24.ffn_gate_exps | 9.3e-8 / 1.3e-7 |
| mv_iq2_xxs | blk.32.ffn_gate_exps | 1.2e-7 / 1.7e-7 |
| mv_iq2_xs | blk.32.ffn_down_exps | 1.2e-7 / 1.1e-7 |
| mv_iq4_nl | token_embd | 2.3e-7 / 1.1e-7 |
| mv_bf16 | blk.1.ple_key | 1.6e-7 / 2.0e-7 |
| mv_f32 | blk.0.ffn_gate_inp | 1.4e-7 / 2.2e-7 |

The same check on UD-IQ1_M adds `mv_iq2_s` (IQ2_S, `blk.*.ffn_down_exps`), which also
passes. Raw files: `bench-results/kchk-2/kernels.json` and `bench-results/kchk-iq1m/kernels.json`. The IQ grids come from gguf-py through
`tools/gen_quant_tables.py`, and a Linux test checks that the committed table file is
current. The phase-1 kernels (RMSNorm, gated delta rule, IQ4_NL, MoE combine) are in
`bench-results/metal-1`.

## 2. State handling, on the M4

`engine/check_consistency.py` compares two ways of processing the same 10 tokens:

- one prefill of all 10 tokens;
- a prefill of 5 tokens followed by 5 single-token decode steps.

The two must give the same next-token distribution. Measured maximum |Δ log-prob| per
position: 5.3e-6 to 7.7e-6, with identical argmax (`bench-results/cons-2`). That covers the
DeltaNet recurrent and conv states, the KV cache, the PLE conv history and the n-gram
window.

## 3. GPU-resident path vs numpy path, on the M4

The GPU-resident forward (`engine/forward_gpu.py` + `Qwen4Forward.metal`) re-implements
every elementwise op of the numpy forward (`engine/forward.py`) as a kernel. On the same
prompt the two give the same top-5 log-probs to 3 decimals and the same 16 greedy tokens
(`bench-results/gpu-1` vs `bench-results/e2e-2`).

## 4. Against llama.cpp (Linux)

The oracle is llama.cpp's CPU backend running the same UD-IQ1_S files:

- `llama-server` build b12966 with `n_probs` top-5;
- `llama-eval-callback`, built from upstream master `aa16847`, for per-layer tensor dumps
  (`tools/compare_evalcb.py`).

**Greedy tokens.** For "The capital of France is", the engine and llama.cpp produce the same
first 5 tokens (" Paris. The capital of"). At token 6, "France" and "Germany" are a near-tie:
the engine gives log-probs −1.955 and −2.002, so a 0.05 margin flips. Both continuations are
fluent.

**Top-5 log-probs** over the first 5 steps: the same 5 candidates at every step, with
|Δ log-prob| from 0.13 to 0.49.

**Layer 0, element by element:**

| tensor | operations | agreement with llama.cpp |
|---|---|---|
| `hc_norm-0` | no matmul | to every printed digit |
| `node_13` | one Q8_0 matmul | about 0.1% |
| `hc_gate-0` | a second matmul, Q4_K | a few hundredths in absolute value |

That growth is what llama.cpp's CPU backend does by design: before every quantized dot
product it rounds the activations to Q8_K (256-value blocks) or Q8_0 (32), and it stores
the KV cache in f16. The engine keeps activations in f32. Over 40 layers of a 1-bit model,
that rounding moves the per-layer sums by 1 to 10% (`bench-results/oracle-linux/evalcb-layer-sums.txt`;
reproduce with `tools/compare_evalcb.py`).

**A/B check.** The engine's CPU backend can emulate that rounding (`--emulate-ggml`).
Results are below.

Same prompt, first 5 greedy steps, maximum |Δ log-prob| over the top-5 candidates:

| comparison | step 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| engine f32 on Linux vs engine on the **iPad GPU** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| engine f32 vs engine with ggml-style activation rounding | 0.152 | 0.351 | 0.158 | 0.622 | 0.322 |
| engine f32 vs llama.cpp | 0.127 | 0.244 | 0.398 | 0.457 | 0.487 |
| engine with rounding vs llama.cpp | 0.145 | 0.107 | 0.375 | 0.276 | 0.809 |

The "0.000" row compares values printed to 3 decimals.

All four runs pick the same 5 greedy tokens. Rounding the activations alone moves the
log-probs as much as the gap to llama.cpp does (mean 0.34 in both cases). The engine's
distance to llama.cpp is therefore within the noise that llama.cpp's own arithmetic
introduces on this 1-bit model.

The emulation is approximate: Q8_K rounding details and llama.cpp's attention path are not
reproduced. That is why it lands on a different noise sample instead of converging to
llama.cpp's exact numbers.

The engine on the iPad (Metal, f32 activations) reproduces the Linux numpy reference
exactly, so the Metal kernels add no error of their own.

## 5. The native Rust engine

Greedy decode, 32 new tokens, compared with llama.cpp b12966 (`llama-server`, temperature 0)
on the same GGUF and the same prompt ids. Results in `bench-results/`.

| model | where | tokens identical | max \|Δ log-prob\| over the top 5 |
|---|---|---|---|
| Nemotron 3.5 Bolt E4B, UD-Q4_K_XL | Mac M2 Pro GPU | 32/32 | 0.80 |
| Nemotron 3.5 Bolt E4B, UD-Q4_K_XL | iPad Pro M4 GPU (`nemotron-ipad-1`) | 32/32 | 0.80 |
| Qwen3.5 2B, IQ4_NL | Mac M2 Pro GPU | 32/32 | 0.21 |
| Qwen3.5 4B, IQ4_NL | Mac M2 Pro GPU | first 17, then a near-tie (0.002 apart) | |
| Qwen4-35B-A3B, UD-IQ1_S | iPad Pro M4 GPU (`rust-ipad-1`) | 64/64 against the Python engine | |

The log-prob gaps come from llama.cpp rounding activations to 8 bits inside its quantized
mat-vecs, as in section 4; Turbina keeps them in f32. The Gemma 4 tokenizer matches
llama.cpp's `/tokenize` and `/detokenize` on 8 cases (accents, emoji, CJK, code, runs of
spaces and newlines): `native/q4core/tests/gemma4_tokenize.json`.

## What is not validated

- The QSA indexer path for contexts above 2048 tokens. It is not implemented, and the engine
  raises instead.
- Long-context decode quality.
- Perplexity on a dataset. The checks above are distributional, at the logit level.
- Gemma 4 E2B / E4B checkpoints (only Nemotron 3.5 Bolt E4B, same architecture, was run).
- Qwen3.5 on the iPad, and its chat template (the app uses the Qwen4 one).
