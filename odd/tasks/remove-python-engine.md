# Remove the old Python engine

**Goal:** the repo is the native Rust + Metal engine. The Python engine for a-Shell (phases 1-3)
goes away; git history keeps it.

**Scope (delete):** `engine/`, `ashell/`, the a-Shell route (`tools/ipad_bench.py`,
`tools/bench_decode.sh`), Python-engine tools (`cache_sim.py`, `check_tokenizer.py`,
`compare_evalcb.py`, `make_readme_charts.py` + its charts, `scrub.py`), their tests
(`tests/`), the Pi demo (it ran `engine/chat_server.py`).

**Keep:** Swift `Qwen4Core` + its Python oracles (`gguf_ref.py`, `plan_ref.py`,
`numerics_ref.py`, `make_fixtures.py`); `gen_quant_tables.py` (now reads pip gguf-py, output
must stay byte-identical); measurements in `bench-results/`; historical docs, marked as such.

**Tasks:** delete; port gen_quant_tables; rewrite BUILD_AND_RUN.md, CONTRIBUTING.md, issue
template, README, ARCHITECTURE/RESULTS/VALIDATION notes; CI without the Python unittest job;
check that no live doc links to a deleted path; Rust tests and `swift test`-relevant files intact.

**Evidence:**
- 46 files removed; `gen_quant_tables.py` on gguf-py reproduces `Qwen4QuantTables.metal` byte for byte.
- `cargo test -p q4core` passes; `plan_ref.py` reproduces `plan_expected.json`; every relative
  link in README, BUILD_AND_RUN, CONTRIBUTING and docs/ resolves.
- Language bytes after: Metal 31.9 %, Swift 31.2 %, Rust 29.0 %, Python 7.8 % (was Python 65 %).
