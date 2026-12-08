//! Qwen4 byte-level BPE tokenizer read from the GGUF header. Port of engine/tokenizer.py, which
//! matches llama-tokenize (pre-tokenizer "qwen4": QWEN35 regex + ignore_merges, special tokens of
//! type control/user-defined parsed in the text) and the llama-server chat template.
use crate::gguf::{Gguf, Value};
use fancy_regex::Regex;
use std::collections::{HashMap, HashSet};

const PAT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        map[*b as usize] = char::from_u32(c).unwrap();
    }
    map
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    pub eos: Option<u32>,
    ignore_merges: bool,
    special: Vec<String>, // longest first
    special_set: HashSet<String>,
    pat: Regex,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default()
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let tokens = strings(g.kv.get("tokenizer.ggml.tokens"));
        if tokens.is_empty() {
            return Err("no tokenizer.ggml.tokens".into());
        }
        let types: Vec<u64> = g.kv.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|x| match x { Value::I(i) => *i as u64, o => o.as_u64().unwrap_or(0) }).collect())
            .unwrap_or_default();
        let merges = strings(g.kv.get("tokenizer.ggml.merges"));
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), i as u32)))
            .collect();
        let vocab = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut special: Vec<String> = tokens.iter().zip(&types).filter(|(_, ty)| **ty == 3 || **ty == 4).map(|(t, _)| t.clone()).collect();
        special.sort_by_key(|s| std::cmp::Reverse(s.len())); // stable: equal lengths keep vocabulary order
        let special_set = special.iter().cloned().collect();
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        Ok(Tokenizer {
            tokens,
            vocab,
            ranks,
            eos: g.kv.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32),
            ignore_merges: g.kv.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) == Some("qwen4"),
            special,
            special_set,
            pat: Regex::new(PAT).map_err(|e| e.to_string())?,
            byte_enc,
            byte_dec,
        })
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(word) {
                out.push(id);
                return;
            }
        }
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map(|b| r < b.0).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
        for p in parts {
            out.push(*self.vocab.get(&p).unwrap_or_else(|| panic!("piece {p:?} not in vocabulary")));
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.pat.find_iter(text) {
            let piece = m.expect("regex").as_str();
            let word: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
            self.bpe(&word, out);
        }
    }

    /// Encode text; with `special`, control/user-defined token strings in the text become their ids.
    pub fn encode(&self, text: &str, special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if !special || self.special.is_empty() {
            self.encode_plain(text, &mut ids);
            return ids;
        }
        let mut start = 0;
        let mut i = 0;
        let bytes = text.as_bytes();
        while i < bytes.len() {
            if let Some(sp) = self.special.iter().find(|s| text[i..].starts_with(s.as_str())) {
                self.encode_plain(&text[start..i], &mut ids);
                ids.push(self.vocab[sp]);
                i += sp.len();
                start = i;
            } else {
                i += 1;
                while i < bytes.len() && !text.is_char_boundary(i) {
                    i += 1;
                }
            }
        }
        self.encode_plain(&text[start..], &mut ids);
        ids
    }

    /// Raw bytes of one token (special tokens as their UTF-8 text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        if self.special_set.contains(t) {
            return t.as_bytes().to_vec();
        }
        t.chars().map(|c| *self.byte_dec.get(&c).unwrap_or(&b'?')).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// One chat message for render_chat.
pub struct Msg<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Qwen4 chat template for system/user/assistant text messages, reasoning off by default.
pub fn render_chat(messages: &[Msg], effort: &str) -> String {
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    for m in messages {
        let role = if m.role == "developer" { "system" } else { m.role };
        match role {
            "system" | "user" => out.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content)),
            "assistant" => out.push_str(&format!("<|im_start|>assistant\n<think></think>{}<|im_end|>\n", m.content.trim())),
            "tool" => out.push_str(&format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.content)),
            _ => {}
        }
    }
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.push_str("</think>");
    }
    out
}
