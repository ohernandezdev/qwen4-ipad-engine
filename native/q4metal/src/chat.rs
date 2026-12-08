//! Chat session over the Rust engine: Qwen4 or Gemma 4 chat template, prefix reuse across turns, greedy
//! generation with streamed text. Port of the earlier Python chat server's Engine.generate.
use crate::engine::Engine;
use q4core::model::{Arch, Model};
use q4core::tokenizer::{render_chat, render_chat_gemma, Msg, Tokenizer};
use std::collections::HashSet;
use std::time::Instant;

pub struct Session {
    pub eng: Engine,
    pub tok: Tokenizer,
    stop: HashSet<u32>,
    ubatch: usize,
    pub messages: Vec<(String, String)>,
    pub info: String,
}

#[derive(Debug, Clone, Default)]
pub struct TurnStats {
    pub prompt_tokens: usize,
    pub prefill_tokens: usize,
    pub prefill_s: f64,
    pub completion_tokens: usize,
    pub decode_s: f64,
    pub cache_hit_rate: f64,
}

impl TurnStats {
    pub fn json(&self) -> String {
        let dec = if self.completion_tokens > 0 { self.completion_tokens as f64 / self.decode_s } else { 0.0 };
        format!("{{\"prompt_tokens\":{},\"prefill_tokens\":{},\"prefill_s\":{:.4},\"completion_tokens\":{},\"decode_s\":{:.4},\"decode_tok_s\":{:.3},\"ms_per_token\":{:.2},\"cache_hit_rate\":{:.4}}}",
                self.prompt_tokens, self.prefill_tokens, self.prefill_s, self.completion_tokens, self.decode_s, dec,
                if self.completion_tokens > 0 { 1e3 * self.decode_s / self.completion_tokens as f64 } else { 0.0 }, self.cache_hit_rate)
    }
}

impl Session {
    /// Load the model, compile the kernels, preload dense weights and size the expert cache.
    /// `log(step, seconds, detail)` is called after each step.
    pub fn open(main: &str, engram: &str, cache_mb: i64, headroom_mb: u64, log: &dyn Fn(&str, f64, &str)) -> Result<Session, String> {
        let t = Instant::now();
        let m = Model::open(main.as_ref(), engram.as_ref()).map_err(|e| e.to_string())?;
        let dense = m.cfg.arch != Arch::Qwen4Exp;
        let gb = |p: &str| std::fs::metadata(p).map(|md| md.len() as f64 / 1e9).unwrap_or(0.0);
        let name = |p: &str| std::path::Path::new(p).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let detail = if dense {
            format!("{} {:.2} GB, read from flash", name(main), gb(main))
        } else {
            format!("main.gguf {:.2} GB + engram.gguf {:.2} GB, read from flash", gb(main), gb(engram))
        };
        log("weights", t.elapsed().as_secs_f64(), &detail);
        let t = Instant::now();
        let tok = Tokenizer::from_gguf(&m.main)?;
        log("tokenizer", t.elapsed().as_secs_f64(), &format!("{} tokens (Rust BPE)", tok.tokens.len()));
        let t = Instant::now();
        // 2048 tokens: the attention kernels keep one score per position in threadgroup memory
        // (sc[2048] in Qwen4Forward.metal and Gemma4.metal)
        let mut eng = Engine::new(m, 64, 2048)?;
        let lines = crate::engine::gpu_source().lines().count();
        log("metal", t.elapsed().as_secs_f64(), &format!("{} · {} lines of Metal compiled on the device in {:.2} s", eng.gpu.name, lines, eng.gpu.compile_s));
        let t = Instant::now();
        let resident = eng.preload();
        log("resident", t.elapsed().as_secs_f64(), &format!("{:.2} GB of dense weights on the GPU", resident as f64 / 1e9));
        let t = Instant::now();
        let avail = crate::available_memory();
        let cache = if dense { 0 } else if cache_mb < 0 { avail.saturating_sub(headroom_mb << 20) } else { (cache_mb as u64) << 20 };
        eng.set_cache(cache);
        log("memory", t.elapsed().as_secs_f64(), &format!("{:.1} GB available · expert cache {:.1} GB", avail as f64 / 1e9, eng.stats.cache_bytes as f64 / 1e9));
        let v = &tok.vocab;
        let stop: HashSet<u32> = ["<|im_end|>", "<|endoftext|>", "<turn|>", "<eos>"].iter().filter_map(|s| v.get(*s).copied()).chain(tok.eos).collect();
        let info = format!("{{\"gpu\":{:?},\"resident_bytes\":{resident},\"cache_bytes\":{},\"avail\":{avail}}}", eng.gpu.name, eng.stats.cache_bytes);
        Ok(Session { eng, tok, stop, ubatch: 64, messages: Vec::new(), info })
    }

    fn render_ids(&self, messages: &[(String, String)]) -> Vec<u32> {
        let msgs: Vec<Msg> = messages.iter().map(|(r, c)| Msg { role: r, content: c }).collect();
        let prompt = if self.tok.gemma { render_chat_gemma(&msgs) } else { render_chat(&msgs, "off") };
        self.tok.encode(&prompt, true)
    }

    /// Prefill the part of the prompt that every turn shares (the system prompt) before the user
    /// asks anything, so the first answer only processes the question. The shared part is the
    /// common prefix of the prompts for two different questions, minus 2 tokens of margin at the
    /// tokenizer boundary. Returns (tokens, seconds).
    pub fn prime(&mut self) -> (usize, f64) {
        objc2::rc::autoreleasepool(|_| {
            let with = |q: &str| {
                let mut m = self.messages.clone();
                m.push(("user".into(), q.into()));
                self.render_ids(&m)
            };
            let (a, b) = (with("A"), with("B"));
            let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count().saturating_sub(2);
            let t = Instant::now();
            self.eng.reset();
            for chunk in a[..n].chunks(self.ubatch) {
                self.eng.forward(chunk);
            }
            (n, t.elapsed().as_secs_f64())
        })
    }

    /// Generate the assistant reply to the current messages; `on_text` receives decoded pieces.
    pub fn generate(&mut self, max_tokens: usize, on_text: &mut dyn FnMut(&str)) -> (String, TurnStats) {
        objc2::rc::autoreleasepool(|_| self.generate_inner(max_tokens, on_text))
    }

    fn generate_inner(&mut self, max_tokens: usize, on_text: &mut dyn FnMut(&str)) -> (String, TurnStats) {
        let ctx = self.eng.max_ctx;
        let max_tokens = max_tokens.min(ctx / 2);
        let ids = loop {
            let ids = self.render_ids(&self.messages);
            // context full: forget the oldest exchange (the system prompt and the last question stay)
            let first = self.messages.iter().position(|(r, _)| r != "system" && r != "developer");
            match first {
                Some(i) if ids.len() + max_tokens > ctx && i + 1 < self.messages.len() => {
                    self.messages.remove(i);
                    if i + 1 < self.messages.len() && self.messages[i].0 == "assistant" {
                        self.messages.remove(i);
                    }
                }
                _ => break ids,
            }
        };
        if ids.len() + 16 > ctx {
            let msg = format!("(the conversation needs {} tokens; the context holds {ctx})", ids.len());
            on_text(&msg);
            return (msg, TurnStats { prompt_tokens: ids.len(), ..Default::default() });
        }
        let hist = self.eng.history.clone();
        let todo: Vec<u32> = if hist.len() < ids.len() && ids[..hist.len()] == hist[..] {
            ids[hist.len()..].to_vec()
        } else {
            self.eng.reset();
            ids.clone()
        };
        let (h0, m0) = (self.eng.stats.cache_hits, self.eng.stats.cache_misses);
        let t0 = Instant::now();
        let mut logits = Vec::new();
        for chunk in todo.chunks(self.ubatch) {
            logits = self.eng.forward(chunk);
        }
        let t1 = Instant::now();
        let mut out_ids: Vec<u32> = Vec::new();
        let mut pending: Vec<u8> = Vec::new();
        let mut text = String::new();
        while out_ids.len() < max_tokens && self.eng.history.len() + 1 < ctx {
            let nxt = logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
            if self.stop.contains(&nxt) {
                break;
            }
            out_ids.push(nxt);
            pending.extend(self.tok.token_bytes(nxt));
            // emit the longest valid UTF-8 prefix; keep an incomplete trailing sequence for the next token
            let valid = match std::str::from_utf8(&pending) {
                Ok(_) => pending.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => pending.len(),
            };
            if valid > 0 {
                let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
                pending.drain(..valid);
                text.push_str(&piece);
                on_text(&piece);
            }
            logits = self.eng.forward(&[nxt]);
        }
        let t2 = Instant::now();
        let (h, mm) = (self.eng.stats.cache_hits - h0, self.eng.stats.cache_misses - m0);
        let st = TurnStats {
            prompt_tokens: ids.len(),
            prefill_tokens: todo.len(),
            prefill_s: (t1 - t0).as_secs_f64(),
            completion_tokens: out_ids.len(),
            decode_s: (t2 - t1).as_secs_f64(),
            cache_hit_rate: if h + mm > 0 { h as f64 / (h + mm) as f64 } else { 0.0 },
        };
        (text, st)
    }
}
