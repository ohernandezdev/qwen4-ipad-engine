//! Metal host for the Qwen4 engine (first ported from the earlier Python engine, forward_gpu.py). Builds on Apple targets only;
//! `cargo check --target aarch64-apple-ios` validates it on Linux.
#[cfg(target_vendor = "apple")]
pub mod chat;
#[cfg(target_vendor = "apple")]
pub mod engine;
#[cfg(target_vendor = "apple")]
pub mod rt;

/// Name of the default Metal device, e.g. "Apple M4 GPU".
#[cfg(target_vendor = "apple")]
pub fn gpu_name() -> String {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    MTLCreateSystemDefaultDevice().map(|d| d.name().to_string()).unwrap_or_default()
}

/// Bytes this process may still allocate before iOS terminates it (0 off iOS).
pub fn available_memory() -> u64 {
    #[cfg(target_os = "ios")]
    {
        extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        return unsafe { os_proc_available_memory() } as u64;
    }
    #[cfg(not(target_os = "ios"))]
    0
}

/// Greedy decode bench, same protocol as the earlier Python bench: prefill `prompt` in ubatches of 64, then
/// generate `n_predict` tokens. `cache_mb` < 0 sizes the expert cache from available memory minus
/// `headroom_mb`. Returns a JSON report (generated ids, top-5 log-probs per step, timings).
#[cfg(target_vendor = "apple")]
pub fn bench(main: &str, engram: &str, prompt: &[u32], n_predict: usize, cache_mb: i64, headroom_mb: u64,
             log: &dyn Fn(&str)) -> Result<String, String> {
    use std::fmt::Write;
    use std::time::Instant;
    let t0 = Instant::now();
    let m = q4core::model::Model::open(main.as_ref(), engram.as_ref()).map_err(|e| e.to_string())?;
    let mut eng = engine::Engine::new(m, 64, 2048)?;
    log(&format!("engine ready: {} (MSL compiled in {:.2} s)", eng.gpu.name, eng.gpu.compile_s));
    let resident = eng.preload();
    let avail = available_memory();
    let cache = if cache_mb < 0 { avail.saturating_sub(headroom_mb << 20) } else { (cache_mb as u64) << 20 };
    eng.set_cache(cache);
    let avail_after = available_memory();
    let load_s = t0.elapsed().as_secs_f64();
    log(&format!("loaded in {load_s:.1} s: resident {:.2} GB, cache {:.2} GB, available {:.2} -> {:.2} GB",
                 resident as f64 / 1e9, eng.stats.cache_bytes as f64 / 1e9, avail as f64 / 1e9, avail_after as f64 / 1e9));
    let tp = Instant::now();
    let mut logits = Vec::new();
    for chunk in prompt.chunks(64) {
        logits = eng.forward(chunk);
    }
    let prefill_s = tp.elapsed().as_secs_f64();
    log(&format!("prefill {} tokens in {prefill_s:.2} s", prompt.len()));
    let top5 = |lg: &[f32]| -> (u32, Vec<(u32, f64)>) {
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = mx + lg.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
        let mut idx: Vec<u32> = (0..lg.len() as u32).collect();
        idx.select_nth_unstable_by(5, |&a, &b| lg[b as usize].partial_cmp(&lg[a as usize]).unwrap());
        let mut t: Vec<u32> = idx[..5].to_vec();
        t.sort_by(|&a, &b| lg[b as usize].partial_cmp(&lg[a as usize]).unwrap().then(a.cmp(&b)));
        (t[0], t.iter().map(|&i| (i, lg[i as usize] as f64 - lse)).collect())
    };
    let s0 = eng.stats.clone();
    let (w0, e0, y0) = (eng.gpu.gpu_wait_s, eng.gpu.gpu_exec_s, eng.gpu.syncs);
    let mut steps = Vec::new();
    let (mut x, tp5) = top5(&logits);
    steps.push((x, tp5));
    let td = Instant::now();
    let mut per_tok = Vec::new();
    while steps.len() < n_predict {
        let ts = Instant::now();
        let lg = eng.forward(&[x]);
        per_tok.push(ts.elapsed().as_secs_f64());
        let (nx, t5) = top5(&lg);
        x = nx;
        steps.push((x, t5));
        if steps.len() % 16 == 0 {
            log(&format!("decoded {} tokens", steps.len()));
        }
    }
    let decode_s = td.elapsed().as_secs_f64();
    let nd = per_tok.len();
    let st = &eng.stats;
    let mut j = String::new();
    write!(j, "{{\"engine\":\"rust\",\"gpu\":\"{}\",\"msl_compile_s\":{:.4},\"load_s\":{load_s:.3},\"resident_bytes\":{resident},",
           eng.gpu.name, eng.gpu.compile_s).unwrap();
    write!(j, "\"avail_after_preload\":{avail},\"avail_after_cache\":{avail_after},\"cache_bytes\":{},", st.cache_bytes).unwrap();
    write!(j, "\"prompt_tokens\":{},\"prefill_s\":{prefill_s:.4},\"prefill_tok_s\":{:.3},", prompt.len(), prompt.len() as f64 / prefill_s).unwrap();
    write!(j, "\"decode_tokens\":{nd},\"decode_s\":{decode_s:.4},\"decode_tok_s\":{:.4},", nd as f64 / decode_s).unwrap();
    write!(j, "\"decode_ms_each\":[{}],", per_tok.iter().map(|v| format!("{:.2}", v * 1e3)).collect::<Vec<_>>().join(",")).unwrap();
    write!(j, "\"decode_stats\":{{\"cache_hits\":{},\"cache_misses\":{},\"expert_bytes\":{},\"flash_s\":{:.4},\"cpu_s\":{:.4},\"gpu_wait_s\":{:.4},\"gpu_exec_s\":{:.4},\"syncs\":{}}},",
           st.cache_hits - s0.cache_hits, st.cache_misses - s0.cache_misses, st.expert_bytes - s0.expert_bytes, st.flash_s - s0.flash_s,
           st.cpu_s - s0.cpu_s, eng.gpu.gpu_wait_s - w0, eng.gpu.gpu_exec_s - e0, eng.gpu.syncs - y0).unwrap();
    write!(j, "\"generated_ids\":[{}],", steps.iter().map(|s| s.0.to_string()).collect::<Vec<_>>().join(",")).unwrap();
    let tops: Vec<String> = steps.iter().map(|s| format!("[{}]", s.1.iter().map(|(i, l)| format!("[{i},{l:.6}]")).collect::<Vec<_>>().join(","))).collect();
    write!(j, "\"top5\":[{}]}}", tops.join(",")).unwrap();
    Ok(j)
}
