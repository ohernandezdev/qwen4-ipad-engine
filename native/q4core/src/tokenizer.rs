//! Qwen4 byte-level BPE tokenizer read from the GGUF header. Port of the earlier Python tokenizer, which
//! matches llama-tokenize (pre-tokenizer "qwen4": QWEN35 regex + ignore_merges, special tokens of
//! type control/user-defined parsed in the text) and the llama-server chat template.
//!
//! Also the Gemma 4 tokenizer (`tokenizer.ggml.model = "gemma4"`, Nemotron 3.5 Bolt): SPM-style BPE
//! on raw UTF-8, spaces escaped to U+2581, text split only at newline runs, `<0xXX>` byte fallback
//! (llama.cpp llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4).
use crate::gguf::{Gguf, Value};
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

const GEMMA_PAT: &str = r"[^\n]+|[\n]+";
const ESC_SPACE: &str = "\u{2581}";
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
    ranks: HashMap<String, u32>, // "left right" merge line -> rank
    types: Vec<u64>,
    pub eos: Option<u32>,
    /// Gemma 4 SPM-style BPE instead of GPT-2 byte-level BPE.
    pub gemma: bool,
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
        let ranks = merges.into_iter().enumerate().map(|(i, m)| (m, i as u32)).collect();
        let gemma = g.kv.get("tokenizer.ggml.model").and_then(|v| v.as_str()) == Some("gemma4");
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
            types,
            gemma,
            eos: g.kv.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32),
            ignore_merges: g.kv.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) == Some("qwen4"),
            special,
            special_set,
            pat: Regex::new(if gemma { GEMMA_PAT } else { PAT }).map_err(|e| e.to_string())?,
            byte_enc,
            byte_dec,
        })
    }

    fn rank(&self, a: &str, b: &str) -> Option<u32> {
        let mut k = String::with_capacity(a.len() + b.len() + 1);
        k.push_str(a);
        k.push(' ');
        k.push_str(b);
        self.ranks.get(&k).copied()
    }

    /// llama.cpp llm_tokenizer_bpe_session: merge the lowest-ranked adjacent pair first (leftmost
    /// on ties), with a heap so long Gemma lines (no word pre-split) stay O(n log n).
    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let whole = (self.ignore_merges || (self.gemma && !word.contains(|c| c != '\n'))).then(|| self.vocab.get(word)).flatten();
        if let Some(&id) = whole {
            out.push(id);
            return;
        }
        // symbols as byte ranges [start, end) in a doubly linked list
        let mut start: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
        let n = start.len();
        let mut end: Vec<usize> = start[1..].iter().copied().chain([word.len()]).collect();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (1..=n as isize).map(|i| if i == n as isize { -1 } else { i }).collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new(); // (rank, left, right, len)
        let push = |heap: &mut BinaryHeap<_>, l: usize, r: usize, start: &[usize], end: &[usize]| {
            if let Some(rk) = self.rank(&word[start[l]..end[l]], &word[start[r]..end[r]]) {
                heap.push(Reverse((rk, l, r, end[r] - start[l])));
            }
        };
        for i in 1..n {
            push(&mut heap, i - 1, i, &start, &end);
        }
        while let Some(Reverse((_, l, r, len))) = heap.pop() {
            if start[l] == end[l] || start[r] == end[r] || end[r] - start[l] != len || next[l] != r as isize {
                continue; // stale
            }
            end[l] = end[r];
            start[r] = end[r]; // r is now empty
            next[l] = next[r];
            if next[r] >= 0 {
                prev[next[r] as usize] = l as isize;
            }
            if prev[l] >= 0 {
                push(&mut heap, prev[l] as usize, l, &start, &end);
            }
            if next[l] >= 0 {
                push(&mut heap, l, next[l] as usize, &start, &end);
            }
        }
        let mut i = 0isize;
        while i >= 0 {
            let piece = &word[start[i as usize]..end[i as usize]];
            match self.vocab.get(piece) {
                Some(&id) => out.push(id),
                None if self.gemma => out.extend(piece.bytes().filter_map(|b| self.vocab.get(&format!("<0x{b:02X}>")).copied())),
                None => out.extend(piece.chars().filter_map(|c| self.vocab.get(&c.to_string()).copied())),
            }
            i = next[i as usize];
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.pat.find_iter(text) {
            let piece = m.expect("regex").as_str();
            if self.gemma {
                self.bpe(&piece.replace(' ', ESC_SPACE), out);
            } else {
                let word: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
                self.bpe(&word, out);
            }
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
        if self.gemma {
            return match self.types.get(id as usize) {
                Some(1) => t.replace(ESC_SPACE, " ").into_bytes(),
                Some(6) if t.len() == 6 => vec![u8::from_str_radix(&t[3..5], 16).unwrap_or(b'?')],
                _ => t.as_bytes().to_vec(),
            };
        }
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

/// Gemma 4 / Nemotron 3.5 Bolt chat template (GGUF tokenizer.chat_template, reasoning off): text
/// messages only. Rendered with jinja2 it gives exactly this string.
pub fn render_chat_gemma(messages: &[Msg]) -> String {
    let mut out = String::from("<bos>");
    for m in messages {
        let role = match m.role {
            "developer" => "system",
            "assistant" => "model",
            r => r,
        };
        out.push_str(&format!("<|turn>{role}\n{}<turn|>\n", m.content.trim()));
    }
    out.push_str("<|turn>model\n");
    out
}
