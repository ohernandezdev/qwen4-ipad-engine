# How Turbina works, in plain words

Turbina runs a chatbot's "brain", a large language model (LLM), entirely on an iPad: no
internet, no server. This page explains how, with five small diagrams and one analogy that
runs through all of them: **a restaurant kitchen**.

| in the kitchen | in Turbina | what it really is |
|---|---|---|
| the recipe book | the **model** | a file of billions of numbers, called *weights* (5 to 21 GB here) |
| the waiter | the **Swift app** | the screen you type in |
| the head chef | the **Rust engine** | the program that plans every step, fetches data and picks each word |
| the recipe cards | the **Metal kernels** | small programs written for the GPU |
| a kitchen with thousands of cooks | the **GPU** | the iPad's graphics chip: thousands of simple calculators working at once |
| the counter | **RAM** (8 GB) | fast memory, but small |
| the pantry | **flash storage** | the iPad's storage: big, but slower to reach |

Each section has the plain version first and a short **For engineers** note with the real
names in the code.

## 1. What an engine for running LLMs does

Think of a writer who can only add one word at a time: read everything written so far, guess
the next word, write it down, and start again.

```mermaid
flowchart TB
  Q["Your question"] --> T["Cut into tokens<br/>(pieces of words)"]
  T --> M["Run through the model<br/>(billions of multiplications)"]
  M --> S["A score for every<br/>possible next token"]
  S --> P["Pick the highest score"]
  P --> A["Show it on screen"]
  P -- "add it to the text, go again" --> M
```

A model never writes a whole sentence at once. It produces one **token** (a word or a piece
of a word), adds it to the text and runs again. Turbina does this loop 15.5 times a second
with Qwen4-35B and 18.5 with Nemotron, so the answer appears word by word.

Before the first word, the engine has to read your whole question once. That is the pause
you see before an answer starts: about 5 s for Nemotron and about 6 s for Qwen4-35B, whose
system prompt is read once while the model loads (20 s).

> **For engineers.** The tokenizers are in `native/q4core/src/tokenizer.rs` (byte-level BPE
> for Qwen, SPM-style BPE for Gemma 4). The loop is `Session::generate` in
> `native/q4metal/src/chat.rs`: prefill in chunks of 64 tokens, then one `Engine::forward`
> per token. Decoding is greedy (the argmax of the logits, no random sampling) and stops at
> the end-of-turn tokens. Tokens already processed in earlier turns are kept (prefix reuse),
> so later turns only prefill the new message.

## 2. Who does what

The waiter takes your order and brings the dish. The head chef plans the work, fetches
ingredients from the pantry and hands recipe cards to the cooks. The cooks do the chopping,
thousands at the same time.

```mermaid
flowchart TB
  You(["You"]) --> Swift["Swift app<br/>the screen"]
  Swift -- "your question" --> Rust["Rust engine<br/>plans, fetches, picks each word"]
  Rust -- "the answer, piece by piece" --> Swift
  Flash[("Flash storage<br/>model files")] -- "reads" --> Rust
  Rust -- "work orders" --> GPU["GPU running Metal<br/>does the heavy math"]
  GPU -- "results" --> Rust
```

**Swift** only draws the screen: chat box, model picker, demo and bench modes. **Rust** is
the engine: it opens the model file, turns text into tokens, decides what the GPU runs next,
reads from storage and picks every word. **Metal** is Apple's way to program the GPU; each
small Metal program is a *kernel*, run by thousands of GPU threads at once.

On Apple chips the CPU and the GPU share the same RAM, so "putting weights on the GPU" means
putting them in that shared memory, with no copy between the two.

> **For engineers.** Four Rust crates in `native/`. `q4ffi` is the C ABI that Swift calls
> (`ios/Q4App/q4ffi.h`: `q4_chat_open`, `q4_chat_add`, `q4_chat_generate`). `q4core` parses
> GGUF, reads each architecture's config, tokenizes and dequantizes on the CPU; it builds on
> Linux. `q4metal` drives Metal through `objc2-metal` (`rt.rs`), runs one forward pass per
> architecture (`engine.rs`: `qwen4exp`, `qwen35`, `gemma4`) and the chat session
> (`chat.rs`). The kernels in `native/q4metal/kernels/` (quantized mat-vecs, Gated DeltaNet,
> attention, MoE combine, Gemma 4 ops) are compiled from source on the device at startup.
> `q4cli` runs the same engine on a Mac.

## 3. One token's trip through Qwen4-35B

Picture an assembly line with 40 stations. At each station, the token first looks back at
the conversation so far. Then a manager, the *router*, picks the 8 best specialists out of
256 for this token, and they work on it together with one generalist who is always on duty.

```mermaid
flowchart TB
  In["A token comes in"] --> L
  subgraph L["One layer · repeated 40 times"]
    direction TB
    C["Look back at the text so far"]
    R["Router picks 8 of 256 experts"]
    E["The 8 experts + 1 shared expert<br/>do their math"]
    B["Blend their answers"]
    C --> R --> E --> B
  end
  L --> Out["A score for every<br/>possible next token"]
```

The specialists are called **experts**, and a model built this way is a **mixture of
experts** (MoE). Only 8 of the 256 experts in each layer work on a given token, so each token
uses about 3 billion of the model's 35 billion numbers: that is the "A3B" (3B active) in the
name. The "look back" step comes in two kinds: 30 layers keep a running summary of the text
(fast, fixed size) and 10 layers re-read every earlier token (precise, grows with the text).

> **For engineers.** `Engine::forward_inner` in `engine.rs`. Per layer: `hc_mix` (the
> residual stream is a set of hyper-connections), then `deltanet` (Gated DeltaNet:
> `ssm_conv_silu`, `gdn_steps`) on the 30 recurrent layers or `attention` (`attn_causal2`
> over the KV cache, gated output) on the other 10. The router matrix `ffn_gate_inp` runs on
> the GPU; softmax and top-8 selection run on the CPU in `route_plan`. Then the shared expert
> (`encode_shared`), the routed experts (`experts_batched` for one token) and
> `moe_combine_idx`. At one layer (`ple_layer`) the Engram block runs on the CPU
> (`ple_cpu`). The head is `output.weight`.

## 4. How a 35B model fits in an 8 GB iPad

The recipe book is far bigger than the counter, so it stays in the pantry. On the counter the
chef keeps what every dish needs, plus a shelf of the ingredients used most recently. When a
token needs an expert that is not on the shelf, someone runs to the pantry: a **cache miss**.

```mermaid
flowchart TB
  subgraph FLASH["Flash storage · 21 GB of model files"]
    Main[("main.gguf · 9.75 GB<br/>all the weights, all 256 experts")]
    Eng[("engram.gguf · 11.5 GB<br/>Engram lookup table")]
  end
  subgraph RAM["RAM · 8 GB, shared by CPU and GPU"]
    Dense["Always loaded<br/>1.48 GB every token needs"]
    Cache["Expert cache · 3 GB<br/>the experts used most recently"]
  end
  Main -- "once, at start" --> Dense
  Main -- "only on a miss" --> Cache
  Eng -- "a few rows per token" --> CPU["Rust on the CPU"]
```

Two tricks make it fit. First, the numbers are squeezed: a little over 2 bits each instead of 16
(this is *quantization*), so 35 billion of them take 9.75 GB instead of about 70 GB. Second,
only what a token needs is read. The parts every token uses (1.48 GB) stay in RAM, and a
3 GB cache keeps recently used experts. While answering, 85 to 93 % of the experts a token
asks for are already in the cache; the rest are read from flash. The **Engram** table, an
11.5 GB lookup table indexed by the last few tokens, never leaves flash: each token reads
only the few rows it needs.

With this, Qwen4-35B decodes at 15.5 tok/s on the 8 GB iPad Pro M4.

> **For engineers.** `Engine::preload` reads every non-expert weight once (1.48 GB resident in
> `bench-results/rust-ipad-1`); the token embedding rows are read from flash per token. The
> expert cache is one Metal buffer of 2,900 MiB (`cacheMB` in `ios/Q4App/Q4App.swift`) split
> into slots of one expert's gate, up and down matrices, with LRU eviction (`Lru` and
> `route_plan` in `engine.rs`). Misses and Engram rows are positioned reads (`pread`) on
> rayon threads, not `mmap`. In that run, 18,371 hits and 1,789 misses over 63 decoded tokens
> (91 %), 1,268 MB of experts read from flash. The quant is Unsloth's UD-IQ1_S; `docs/RESULTS.md` has the
> cache-size simulation.

## 5. Who works when, inside one layer

The cooks (GPU) can't start on the experts until the chef (CPU) has chosen them and brought
any missing ones from the pantry. To lose less time, the generalist starts cooking while the
chef is still in the pantry.

```mermaid
sequenceDiagram
  participant R as Rust (CPU)
  participant G as GPU
  participant F as Flash
  R->>G: look back, then score the 256 experts
  G-->>R: the scores
  R->>R: pick the top 8
  par at the same time
    R->>G: run the shared expert
  and
    R->>F: read the missing experts
    F-->>R: into the cache
  end
  R->>G: run the 8 experts and blend
```

This happens 40 times per token. The GPU does all the heavy math; the CPU makes the choices
and fetches the data. There is one moment per layer where the GPU waits for the CPU, and
running the shared expert during the flash reads hides part of that wait.

> **For engineers.** In `forward_inner`, `self.gpu.end(cb, enc)` after the router is "the
> one sync of the layer". `route_plan` then runs on the CPU, `encode_shared` is committed
> without waiting, `do_reads` fills the cache slots in parallel, and the next command buffer
> encodes the routed experts and `hc_combine`. The routed experts of layer L and the mixer of
> layer L+1 share one command buffer.

## Nemotron vs Qwen4-35B

Nemotron 3.5 Bolt E4B is the other kind of model: **dense**, meaning every weight works on
every token. It is small enough to keep all its working weights in RAM, so it needs no
expert cache.

| | Nemotron 3.5 Bolt E4B | Qwen4-35B-A3B |
|---|---|---|
| kind | dense: every weight on every token | mixture of experts: 8 of 256 per layer |
| model files | 5.06 GB | 9.75 + 11.5 GB |
| loaded at start | 3.0 GB, in 2.3 s | 1.48 GB, plus a 3 GB expert cache |
| read from flash while answering | small per-layer embedding rows | missing experts and Engram rows |
| decode on the iPad | 18.5 tok/s | 15.5 tok/s |
| time to the first answer | ~5 s | ~6 s (system prompt read at load: 20 s) |

> **For engineers.** Nemotron uses the `gemma4` path, `Engine::forward_gemma`: sliding-window
> and global attention (`attn_win`), shared KV in the last layers, GELU FFN (`geglu`) and
> per-layer embeddings, all in one command buffer per forward pass. Every measured number on
> this page comes from the [README](../README.md) or [`bench-results/`](../bench-results).
