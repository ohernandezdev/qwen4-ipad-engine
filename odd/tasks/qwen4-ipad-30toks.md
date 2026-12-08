# qwen4-ipad-engine — 30 tok/s decode on the 8 GB iPad (phase 3)

## Goal
>= 30 tok/s greedy decode, UD-IQ1_S, expert-stream, A2836 (8 GB), same bench as phase 2
(69-token prompt, 64 new tokens). Baseline: 3.86 tok/s (no cache), 8.76 tok/s (1.5 GB cache, 79% hits).
If physics forbids it, report the measured ceiling and the single change that unlocks it.

## Physics budget (33 ms/token at 30 tok/s)
- dense resident reads ~1.6-2.0 GB/token at 107 GB/s (measured GPU read) = 15-19 ms, perfect kernels
- cached experts ~0.2 GB/token = 2 ms
- expert misses at 90% hits: 23 MB / 1.66 GB/s = 14 ms (serial unless prefetched)
=> ~35 ms best case without speculation: 30 tok/s needs >= ~93% hits AND ~100% kernel bandwidth.
Speculative decoding with the built-in MTP head (blk.40, Q4_K, in the main GGUF) amortises the dense
reads over several tokens per verify step: the only lever that can clear 30 with margin.

## Plan (numeric criteria)
A. Measure GPU execution time per command buffer and per kernel (micro-bench on real tensors);
   optimise mat-vec kernels. Criterion: big Q4_K/Q8_0 mat-vecs >= 70 GB/s; decode GPU time <= 30 ms/token.
B. Expert cache: largest safe size within a-Shell's 5.28 GB, frequency-aware policy, next-layer prefetch.
   Criterion: >= 90% hits on the bench.
C. MTP speculative decoding (draft 3), DeltaNet/conv state snapshots for rollback.
   Criterion: identical greedy text to non-speculative decode; tokens/step and tok/s measured.
D. Same bench after each step; README/BUILD_AND_RUN updated; PR #3.

## Validation standard (phase 2)
Kernels vs gguf-py on the M4; engine vs Linux f32 reference (same tokens, same top-5 log-probs to 3 decimals);
speculative output must equal plain greedy output.

## Evidence
- A: mvg/mvgN kernels, attention over keys, 4 chunks/lane: 113.5 -> 74.4 ms/token (64 tok), identical tokens;
  all kernels vs gguf-py on the M4 (p3-kchk-mvgn, worst rel err 2.3e-7).
- B: auto cache 2.9 GB, 88% hits (sim reproduces engine; capacity-limited, policy irrelevant); prefetch and page
  cache measured as losses.
- C: MTP speculative decoding exact (64/64 identical), 2.78 tokens/step, but 9-10.4 tok/s (verify 2.6x).
- Best: 13.45 tok/s (64 tok), 12.65 tok/s (256 tok). 30 not reached; ceiling analysis in README.
- Chat: OpenAI-compatible server on the iPad, tokenizer == llama-tokenize (10/10), template == llama-server.

- Demo: Pi on the PC -> usbmux forward -> chat server on the iPad. 45 s recording, decode 12.3/13.3/12.6 tok/s
  (demo/qwen4-ipad-demo.mp4, .cast, pi-session.jsonl, transcript.jsonl). Fixes found on the way: engine work moved
  to the main thread (worker-thread forward froze a-Shell), Pi contextWindow 8192 (Pi's 4096-token margin capped
  output at 1 token). Local-network permission persists after one tap.

## Next step
PR #3 ready for review. Optional: MTP parity over 256 tokens.
