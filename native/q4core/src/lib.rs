//! Platform-independent core of the native engine: GGUF reader, Qwen4 config, PLE hash, CPU dequant.
//! Tested on Linux against the Python engine (engine/model.py).
pub mod gguf;
pub mod model;
pub mod quant;
pub mod tokenizer;
