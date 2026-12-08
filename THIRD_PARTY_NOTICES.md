# Third-party notices

Turbina's own code is MIT-licensed (see [LICENSE](LICENSE)). Parts of it are ported from the
projects below, whose notices are reproduced here.

## llama.cpp and gguf-py

Ported from [llama.cpp](https://github.com/ggml-org/llama.cpp): the Qwen4 PLE n-gram hash,
gated delta rule and MoE gating (`src/models/qwen4exp.cpp`, `ggml-cpu/ops.cpp`), the Gemma 4
graph and tokenizer (`src/models/gemma4.cpp`, `src/llama-vocab.cpp`), and the quantization
formats and IQ grids (gguf-py `gguf/quants.py`, used by `tools/gen_quant_tables.py`).

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model weights

Model weights are not part of this repository and keep their own licenses:

| model | license |
|---|---|
| Qwen4-35B-A3B, Qwen3.5 (Qwen team) | Apache-2.0 |
| NVIDIA Nemotron 3.5 Bolt E4B (NVIDIA) | [OpenMDW 1.1](https://openmdw.ai/license/1-1/) |
| GGUF conversions (Unsloth) | as published on Hugging Face |
