//! Checks against the real checkpoint and the Python engine's values. Runs only when
//! Q4_MAIN and Q4_ENGRAM point at the UD-IQ1_S splits (skipped otherwise).
use q4core::model::Model;
use std::path::PathBuf;

fn model() -> Option<Model> {
    let m = std::env::var_os("Q4_MAIN")?;
    let e = std::env::var_os("Q4_ENGRAM")?;
    Some(Model::open(&PathBuf::from(m), &PathBuf::from(e)).expect("open model"))
}

#[test]
fn config_matches_python() {
    let Some(m) = model() else { return };
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.hc, c.hc_rank), (40, 2048, 4, 256));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.n_rot), (16, 2, 256, 64));
    assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp), (256, 8, 512));
    assert_eq!((c.conv_kernel, c.ssm_dk, c.ssm_nk, c.ssm_nv, c.ssm_inner), (4, 128, 16, 32, 4096));
    assert_eq!((c.ple_layer, c.ple_ngram, c.ple_per, c.ple_eos, c.ple_conv_kernel, c.ple_dim), (1, 3, 8, 248044, 4, 128));
    assert_eq!(c.vocab, 248320);
    assert_eq!(c.rope_base, 10000000.0);
    assert_eq!(c.recurrent.iter().filter(|r| **r).count(), 30);
    let t = &m.tensor("blk.0.hc_attn_down_inject.weight").info;
    assert_eq!((t.type_id, t.dims.clone()), (8, vec![8192, 260]));
}

#[test]
fn ple_rows_and_dequant_match_python() {
    let Some(m) = model() else { return };
    let path = std::env::var("Q4_PY_REF").expect("Q4_PY_REF");
    let r: serde_like::Ref = serde_like::parse(&std::fs::read_to_string(path).unwrap());
    let hist: Vec<u32> = r.hist.clone();
    let ctx = m.ple_context(&hist, r.tok);
    assert_eq!(ctx, r.ctx);
    assert_eq!(m.ple_rows_for(&ctx), r.rows);
    let emb = m.rows_f32("token_embd.weight", &[r.tok as u64]).unwrap();
    for (a, b) in emb.iter().zip(&r.emb_head) {
        assert_eq!(a, b);
    }
    let eng = m.rows_f32("per_layer_token_embd.weight", &r.rows).unwrap();
    for (a, b) in eng.iter().zip(&r.engram_head) {
        assert_eq!(a, b);
    }
    let conv = m.load_f32("blk.1.ple_conv1d.weight").unwrap();
    for (a, b) in conv.iter().zip(&r.conv_head) {
        assert_eq!(a, b);
    }
}

/// Tiny JSON reader for the reference file (no serde dependency in the core crate).
mod serde_like {
    pub struct Ref {
        pub hist: Vec<u32>,
        pub tok: u32,
        pub ctx: Vec<i64>,
        pub rows: Vec<u64>,
        pub emb_head: Vec<f32>,
        pub engram_head: Vec<f32>,
        pub conv_head: Vec<f32>,
    }
    fn arr<'a>(s: &'a str, key: &str) -> Vec<&'a str> {
        let i = s.find(&format!("\"{key}\"")).unwrap();
        let a = i + s[i..].find('[').unwrap() + 1;
        let b = a + s[a..].find(']').unwrap();
        s[a..b].split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).collect()
    }
    pub fn parse(s: &str) -> Ref {
        let tok_i = s.find("\"tok\"").unwrap();
        let rest = &s[tok_i + 6..];
        let tok = rest.trim_start_matches([':', ' ']).split([',', '}']).next().unwrap().trim().parse().unwrap();
        Ref {
            hist: arr(s, "hist").iter().map(|x| x.parse().unwrap()).collect(),
            tok,
            ctx: arr(s, "ctx").iter().map(|x| x.parse().unwrap()).collect(),
            rows: arr(s, "rows").iter().map(|x| x.parse().unwrap()).collect(),
            emb_head: arr(s, "emb_head").iter().map(|x| x.parse().unwrap()).collect(),
            engram_head: arr(s, "engram_head").iter().map(|x| x.parse().unwrap()).collect(),
            conv_head: arr(s, "conv_head").iter().map(|x| x.parse().unwrap()).collect(),
        }
    }
}

#[test]
fn tokenizer_matches_python() {
    let Some(m) = model() else { return };
    let Ok(path) = std::env::var("Q4_TOK_REF") else { return };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tok = q4core::tokenizer::Tokenizer::from_gguf(&m.main).unwrap();
    assert_eq!(tok.eos.map(|v| v as u64), r["eos"].as_u64());
    for c in r["cases"].as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode(text, true);
        assert_eq!(got, want, "text {text:?}");
        assert_eq!(tok.decode(&got), text);
    }
    let chat = q4core::tokenizer::render_chat(&[
        q4core::tokenizer::Msg { role: "system", content: "You are concise." },
        q4core::tokenizer::Msg { role: "user", content: "Who are you, and where are you running right now?" },
    ], "off");
    assert!(r["cases"].as_array().unwrap().iter().any(|c| c["text"].as_str() == Some(chat.as_str())),
            "render_chat differs from the Python engine's render_chat");
}

#[test]
fn qwen35_config_and_q6k_match_python() {
    let Ok(p) = std::env::var("Q4_QWEN35") else { return };
    let m = Model::open(&PathBuf::from(&p), &PathBuf::from(&p)).expect("open qwen35");
    let c = &m.cfg;
    assert_eq!(c.arch, q4core::model::Arch::Qwen35);
    assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.head_dim), (32, 2560, 9216, 16, 4, 256));
    assert_eq!((c.ssm_nk, c.ssm_nv, c.ssm_dk, c.ssm_inner, c.conv_kernel), (16, 32, 128, 4096, 4));
    assert!(c.tied_output);
    assert_eq!(c.recurrent.iter().filter(|r| !**r).count(), 8);
    assert!(!c.recurrent[3] && c.recurrent[0] && !c.recurrent[31]);
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("/tmp/claude-1000/q6k_ref.json").unwrap()).unwrap();
    for (row, want) in r.as_object().unwrap() {
        let got = m.rows_f32("token_embd.weight", &[row.parse().unwrap()]).unwrap();
        for (i, w) in want.as_array().unwrap().iter().enumerate() {
            assert_eq!(got[i], w.as_f64().unwrap() as f32, "row {row} col {i}");
        }
    }
}

#[test]
fn gemma4_config_and_q5k() {
    let Ok(p) = std::env::var("Q4_GEMMA4") else { return };
    let m = Model::open(&PathBuf::from(&p), &PathBuf::from(&p)).expect("open gemma4");
    let c = &m.cfg;
    assert_eq!(c.arch, q4core::model::Arch::Gemma4);
    assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv), (42, 2560, 10240, 8, 2));
    assert_eq!((c.head_dim, c.head_dim_swa, c.n_swa, c.kv_from_start, c.ple_dim), (512, 256, 512, 24, 256));
    assert_eq!((c.rope_base, c.rope_base_swa, c.n_rot, c.n_rot_swa, c.softcap), (1e6, 1e4, 512, 256, 30.0));
    assert!(c.is_swa[0] && !c.is_swa[5] && c.is_swa[22] && !c.is_swa[23]);
    assert_eq!(c.vocab, 262144);
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("/tmp/claude-1000/q5k_ref.json").unwrap()).unwrap();
    for (row, want) in r.as_object().unwrap() {
        let got = m.rows_f32("token_embd.weight", &[row.parse().unwrap()]).unwrap();
        for (i, w) in want.as_array().unwrap().iter().enumerate() {
            assert!((got[i] - w.as_f64().unwrap() as f32).abs() <= 1e-6 * w.as_f64().unwrap().abs().max(1.0) as f32, "row {row} col {i}");
        }
    }
}

/// Gemma 4 tokenizer vs llama.cpp b12966 /tokenize (parse_special, no BOS) and /detokenize;
/// q4core/tests/gemma4_tokenize.json was produced by the server running the same GGUF.
#[test]
fn gemma4_tokenizer_matches_llama_cpp() {
    let Ok(p) = std::env::var("Q4_GEMMA4") else { return };
    let g = q4core::gguf::Gguf::open(std::path::Path::new(&p)).expect("open");
    let t = q4core::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    assert!(t.gemma);
    let cases: serde_json::Value = serde_json::from_str(include_str!("gemma4_tokenize.json")).unwrap();
    for c in cases.as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(t.encode(text, true), want, "encode {text:?}");
        assert_eq!(t.decode(&want), c["detok"].as_str().unwrap(), "decode {text:?}");
    }
    let msgs = [q4core::tokenizer::Msg { role: "system", content: "SYS" }, q4core::tokenizer::Msg { role: "user", content: "Hi" },
                q4core::tokenizer::Msg { role: "assistant", content: "Hello!" }, q4core::tokenizer::Msg { role: "user", content: "Q2" }];
    // jinja2 render of the GGUF chat template, add_generation_prompt=True
    assert_eq!(q4core::tokenizer::render_chat_gemma(&msgs),
               "<bos><|turn>system\nSYS<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nQ2<turn|>\n<|turn>model\n");
}
