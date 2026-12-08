//! Qwen4-35B-A3B (qwen4exp) checkpoint: hyperparameters, tensor table over the main split and the
//! Engram split, and the PLE n-gram hash. First ported from the earlier Python engine (model.py).
use crate::gguf::{Gguf, TensorInfo, Value};
use crate::quant;
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// Supported model architectures (GGUF general.architecture).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Qwen4-35B-A3B: DeltaNet + gated attention, hyper-connections, MoE, PLE/Engram.
    Qwen4Exp,
    /// Qwen3.5 dense (0.8B-9B): DeltaNet + gated attention 3:1, dense SwiGLU FFN, tied output head.
    Qwen35,
    /// Gemma 4 dense (E2B/E4B, and NVIDIA Nemotron 3.5 Bolt which uses it): sliding-window + global
    /// attention, shared-KV tail layers, per-layer embeddings, GELU FFN, final logit softcap.
    Gemma4,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: Arch,
    /// Dense FFN width (Qwen3.5); 0 for MoE models.
    pub n_ff: usize,
    /// Output head shares token_embd (no output.weight tensor).
    pub tied_output: bool,
    /// Gemma 4: sliding-window layers, their head size / window / RoPE, first shared-KV layer, logit softcap.
    pub is_swa: Vec<bool>,
    pub head_dim_swa: usize,
    pub n_swa: usize,
    pub rope_base_swa: f32,
    pub n_rot_swa: usize,
    pub kv_from_start: usize,
    pub softcap: f32,
    pub n_block: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub conv_kernel: usize,
    pub ssm_dk: usize,
    pub ssm_nk: usize,
    pub ssm_nv: usize,
    pub ssm_inner: usize,
    pub ssm_dv: usize,
    pub recurrent: Vec<bool>,
    pub ple_layer: usize,
    pub ple_ngram: usize,
    pub ple_per: usize,
    pub ple_heads: usize,
    pub ple_eos: i64,
    pub ple_mult: Vec<u64>,
    pub ple_offs: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_conv_kernel: usize,
    pub ple_dim: usize,
    pub vocab: usize,
}

/// Which file a tensor lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Main,
    Engram,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub info: TensorInfo,
    pub split: Split,
}

pub struct Model {
    pub main: Gguf,
    pub engram: Gguf,
    pub cfg: Config,
    pub t: HashMap<String, Tensor>,
}

fn err(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl Model {
    pub fn open(main_path: &Path, engram_path: &Path) -> io::Result<Model> {
        let main = Gguf::open(main_path)?;
        let engram = Gguf::open(engram_path)?;
        let kv = &main.kv;
        let arch = match kv.get("general.architecture").and_then(|v| v.as_str()) {
            Some("qwen4exp") => Arch::Qwen4Exp,
            Some("qwen35") => Arch::Qwen35,
            Some("gemma4") => Arch::Gemma4,
            other => return Err(err(format!("unsupported architecture {other:?} (qwen4exp or qwen35)"))),
        };
        if arch == Arch::Qwen35 {
            return Self::open_qwen35(main, engram);
        }
        if arch == Arch::Gemma4 {
            return Self::open_gemma4(main);
        }
        let a = "qwen4exp.";
        let g = |k: &str| -> io::Result<&Value> { kv.get(&format!("{a}{k}")).ok_or_else(|| err(format!("missing {a}{k}"))) };
        let u = |k: &str| -> io::Result<usize> { g(k)?.as_u64().map(|v| v as usize).ok_or_else(|| err(format!("{k}: not an int"))) };
        let f = |k: &str| -> io::Result<f32> { g(k)?.as_f64().map(|v| v as f32).ok_or_else(|| err(format!("{k}: not a float"))) };
        let arr_u = |k: &str| -> io::Result<Vec<u64>> {
            g(k)?
                .as_arr()
                .ok_or_else(|| err(format!("{k}: not an array")))?
                .iter()
                .map(|v| match v {
                    Value::I(i) => Some(*i as u64),
                    other => other.as_u64(),
                })
                .collect::<Option<Vec<u64>>>()
                .ok_or_else(|| err(format!("{k}: non-integer item")))
        };
        let n_block = u("block_count")?;
        let n_layer = n_block - u("nextn_predict_layers")?;
        let ssm_inner = u("ssm.inner_size")?;
        let ssm_nv = u("ssm.time_step_rank")?;
        let ple_ngram = u("ple.ngram_size")?;
        let ple_per = u("ple.heads_per_ngram")?;
        let recurrent = arr_u("attention.recurrent_layers")?.into_iter().take(n_layer).map(|v| v != 0).collect();
        let mut t = HashMap::new();
        for ti in &main.tensors {
            t.insert(ti.name.clone(), Tensor { info: ti.clone(), split: Split::Main });
        }
        for ti in &engram.tensors {
            t.insert(ti.name.clone(), Tensor { info: ti.clone(), split: Split::Engram });
        }
        let vocab = t.get("token_embd.weight").ok_or_else(|| err("no token_embd.weight".into()))?.info.dims[1] as usize;
        let cfg = Config {
            arch,
            n_ff: 0,
            tied_output: false,
            is_swa: vec![],
            head_dim_swa: 0,
            n_swa: 0,
            rope_base_swa: 0.0,
            n_rot_swa: 0,
            kv_from_start: n_layer,
            softcap: 0.0,
            n_block,
            n_layer,
            n_embd: u("embedding_length")?,
            hc: u("hyper_connection.count")?,
            hc_rank: u("hyper_connection.low_rank")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            conv_kernel: u("ssm.conv_kernel")?,
            ssm_dk: u("ssm.state_size")?,
            ssm_nk: u("ssm.group_count")?,
            ssm_nv,
            ssm_inner,
            ssm_dv: ssm_inner / ssm_nv,
            recurrent,
            ple_layer: arr_u("ple.layers")?[0] as usize,
            ple_ngram,
            ple_per,
            ple_heads: (ple_ngram - 1) * ple_per,
            ple_eos: g("ple.eos_token_id")?.as_u64().ok_or_else(|| err("ple.eos_token_id".into()))? as i64,
            ple_mult: arr_u("ple.layer_multipliers")?,
            ple_offs: arr_u("ple.head_offsets")?,
            ple_vocab: arr_u("ple.head_vocab_sizes")?,
            ple_conv_kernel: u("ple.conv_kernel")?,
            ple_dim: u("embedding_length_per_layer_input")?,
            vocab,
        };
        Ok(Model { main, engram, cfg, t })
    }

    /// Qwen3.5 dense checkpoint: a single GGUF (pass the same path twice).
    fn open_qwen35(main: Gguf, engram: Gguf) -> io::Result<Model> {
        let kv = &main.kv;
        let g = |k: &str| -> io::Result<&Value> { kv.get(&format!("qwen35.{k}")).ok_or_else(|| err(format!("missing qwen35.{k}"))) };
        let u = |k: &str| -> io::Result<usize> { g(k)?.as_u64().map(|v| v as usize).ok_or_else(|| err(format!("{k}: not an int"))) };
        let f = |k: &str| -> io::Result<f32> { g(k)?.as_f64().map(|v| v as f32).ok_or_else(|| err(format!("{k}: not a float"))) };
        let n_layer = u("block_count")?;
        let interval = u("full_attention_interval")?;
        let ssm_inner = u("ssm.inner_size")?;
        let ssm_nv = u("ssm.time_step_rank")?;
        let mut t = HashMap::new();
        for ti in &main.tensors {
            t.insert(ti.name.clone(), Tensor { info: ti.clone(), split: Split::Main });
        }
        let _ = engram;
        let vocab = t.get("token_embd.weight").ok_or_else(|| err("no token_embd.weight".into()))?.info.dims[1] as usize;
        let tied_output = !t.contains_key("output.weight");
        let cfg = Config {
            arch: Arch::Qwen35,
            n_ff: u("feed_forward_length")?,
            tied_output,
            is_swa: vec![],
            head_dim_swa: 0,
            n_swa: 0,
            rope_base_swa: 0.0,
            n_rot_swa: 0,
            kv_from_start: n_layer,
            softcap: 0.0,
            n_block: n_layer,
            n_layer,
            n_embd: u("embedding_length")?,
            hc: 1,
            hc_rank: 0,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            conv_kernel: u("ssm.conv_kernel")?,
            ssm_dk: u("ssm.state_size")?,
            ssm_nk: u("ssm.group_count")?,
            ssm_nv,
            ssm_inner,
            ssm_dv: ssm_inner / ssm_nv,
            recurrent: (0..n_layer).map(|i| (i + 1) % interval != 0).collect(),
            ple_layer: usize::MAX,
            ple_ngram: 0,
            ple_per: 0,
            ple_heads: 0,
            ple_eos: -1,
            ple_mult: vec![],
            ple_offs: vec![],
            ple_vocab: vec![],
            ple_conv_kernel: 0,
            ple_dim: 0,
            vocab,
        };
        // the "engram" handle is unused for dense models; keep a second open handle of the same file
        let engram = Gguf::open_handle_only(&main)?;
        Ok(Model { main, engram, cfg, t })
    }

    /// Gemma 4 dense checkpoint (single GGUF).
    fn open_gemma4(main: Gguf) -> io::Result<Model> {
        let kv = &main.kv;
        let g = |k: &str| -> io::Result<&Value> { kv.get(&format!("gemma4.{k}")).ok_or_else(|| err(format!("missing gemma4.{k}"))) };
        let u = |k: &str| -> io::Result<usize> { g(k)?.as_u64().map(|v| v as usize).ok_or_else(|| err(format!("{k}: not an int"))) };
        let f = |k: &str| -> io::Result<f32> { g(k)?.as_f64().map(|v| v as f32).ok_or_else(|| err(format!("{k}: not a float"))) };
        let n_layer = u("block_count")?;
        let pat: Vec<bool> = g("attention.sliding_window_pattern")?
            .as_arr()
            .ok_or_else(|| err("sliding_window_pattern: not an array".into()))?
            .iter()
            .map(|v| matches!(v, Value::Bool(true)) || v.as_u64() == Some(1))
            .collect();
        let is_swa: Vec<bool> = (0..n_layer).map(|i| pat[i % pat.len()]).collect();
        let shared = kv.get("gemma4.attention.shared_kv_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let mut t = HashMap::new();
        for ti in &main.tensors {
            t.insert(ti.name.clone(), Tensor { info: ti.clone(), split: Split::Main });
        }
        let vocab = t.get("token_embd.weight").ok_or_else(|| err("no token_embd.weight".into()))?.info.dims[1] as usize;
        let cfg = Config {
            arch: Arch::Gemma4,
            n_ff: u("feed_forward_length")?,
            tied_output: !t.contains_key("output.weight"),
            is_swa,
            head_dim_swa: u("attention.key_length_swa")?,
            n_swa: u("attention.sliding_window")?,
            rope_base_swa: f("rope.freq_base_swa")?,
            n_rot_swa: u("rope.dimension_count_swa")?,
            kv_from_start: n_layer - shared,
            softcap: kv.get("gemma4.final_logit_softcapping").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            n_block: n_layer,
            n_layer,
            n_embd: u("embedding_length")?,
            hc: 1,
            hc_rank: 0,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_exp: 0,
            conv_kernel: 0,
            ssm_dk: 0,
            ssm_nk: 0,
            ssm_nv: 0,
            ssm_inner: 0,
            ssm_dv: 0,
            recurrent: vec![false; n_layer],
            ple_layer: usize::MAX,
            ple_ngram: 0,
            ple_per: 0,
            ple_heads: 0,
            ple_eos: -1,
            ple_mult: vec![],
            ple_offs: vec![],
            ple_vocab: vec![],
            ple_conv_kernel: 0,
            ple_dim: u("embedding_length_per_layer_input")?,
            vocab,
        };
        let engram = Gguf::open_handle_only(&main)?;
        Ok(Model { main, engram, cfg, t })
    }

    /// Head size of layer `l` (Gemma 4 mixes 256 for sliding-window and 512 for global layers).
    pub fn head_dim_of(&self, l: usize) -> usize {
        if self.cfg.arch == Arch::Gemma4 && self.cfg.is_swa[l] { self.cfg.head_dim_swa } else { self.cfg.head_dim }
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.t.get(name).unwrap_or_else(|| panic!("tensor {name} not found"))
    }

    pub fn file(&self, s: Split) -> &Gguf {
        match s {
            Split::Main => &self.main,
            Split::Engram => &self.engram,
        }
    }

    /// Raw bytes of a whole tensor.
    pub fn read(&self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.tensor(name);
        let mut buf = vec![0u8; t.info.nbytes as usize];
        self.file(t.split).read_at(&mut buf, t.info.offset)?;
        Ok(buf)
    }

    /// A small tensor (F32/F16/BF16/IQ4_NL) as f32, flattened in file order.
    pub fn load_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.tensor(name);
        quant::dequant(&self.read(name)?, t.info.type_id).map_err(err)
    }

    /// Dequantized rows of a 2-D tensor (token embeddings, Engram rows).
    pub fn rows_f32(&self, name: &str, rows: &[u64]) -> io::Result<Vec<f32>> {
        let t = self.tensor(name);
        let rb = t.info.row_bytes() as usize;
        let mut raw = vec![0u8; rb * rows.len()];
        let f = self.file(t.split);
        for (i, r) in rows.iter().enumerate() {
            f.read_at(&mut raw[i * rb..(i + 1) * rb], t.info.offset + r * rb as u64)?;
        }
        quant::dequant(&raw, t.info.type_id).map_err(err)
    }

    /// Engram row ids for one token. ctx = [t, t-1, ..., t-n+1] after EOS handling.
    /// Port of llama.cpp's PLE set_input (via the earlier Python engine's ple_rows_for).
    pub fn ple_rows_for(&self, ctx: &[i64]) -> Vec<u64> {
        let c = &self.cfg;
        let mut rows = Vec::with_capacity(c.ple_heads);
        for n in 2..=c.ple_ngram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(c.ple_mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(c.ple_mult[j]);
            }
            for gi in 0..c.ple_per {
                let hh = (n - 2) * c.ple_per + gi;
                rows.push(mixed % c.ple_vocab[hh] + c.ple_offs[hh]);
            }
        }
        rows
    }

    /// history: previous tokens of the sequence, oldest first.
    pub fn ple_context(&self, history: &[u32], tok: u32) -> Vec<i64> {
        let c = &self.cfg;
        let mut ctx = vec![tok as i64];
        let mut cut = false;
        for s in 1..c.ple_ngram {
            let mut t: i64 = if history.len() >= s { history[history.len() - s] as i64 } else { -1 };
            if cut {
                t = -1;
            }
            cut = cut || t < 0 || t == c.ple_eos;
            ctx.push(if cut { c.ple_eos } else { t });
        }
        ctx
    }
}

// --------------------------------------------------------------------------- CPU math (f32, as numpy)

/// x / sqrt(mean(x^2) + eps) over consecutive groups of `n`.
pub fn rms_inplace(x: &mut [f32], n: usize, eps: f32) {
    for row in x.chunks_exact_mut(n) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let r = 1.0 / (ms + eps).sqrt();
        row.iter_mut().for_each(|v| *v *= r);
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-80.0, 80.0)).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-80.0, 80.0)).exp())
}
