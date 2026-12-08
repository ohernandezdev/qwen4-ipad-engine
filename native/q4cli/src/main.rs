//! turbina bench on macOS:  q4cli <model.gguf> <engram.gguf|-> <ids,csv> <n_predict> <cache_mb>
//! Prints the same JSON report as the iPad app's --bench. Pass "-" as engram for dense models.
//! Chat:  q4cli chat <model.gguf> <engram.gguf|-> <question> [<question>...]  (streams the replies)
fn main() {
    let a: Vec<String> = std::env::args().collect();
    #[cfg(target_vendor = "apple")]
    if a.get(1).map(|s| s.as_str()) == Some("chat") && a.len() >= 5 {
        let engram = if a[3] == "-" { a[2].clone() } else { a[3].clone() };
        let log = |step: &str, secs: f64, detail: &str| eprintln!("[{step}] {secs:.2}s {detail}");
        let mut s = q4metal::chat::Session::open(&a[2], &engram, -1, 700, &log).expect("open");
        s.messages.push(("system".into(), "You are Turbina, an assistant running fully on-device. Answer briefly.".into()));
        let (n, secs) = s.prime();
        eprintln!("[prime] {n} tokens of system prompt in {secs:.2}s");
        for q in &a[4..] {
            s.messages.push(("user".into(), q.clone()));
            println!("> {q}");
            let (text, st) = s.generate(120, &mut |p| {
                print!("{p}");
                use std::io::Write;
                std::io::stdout().flush().ok();
            });
            println!("\n[turn] {}", st.json());
            s.messages.push(("assistant".into(), text));
        }
        return;
    }
    if a.len() < 6 {
        eprintln!("usage: q4cli <model.gguf> <engram.gguf|-> <ids,csv> <n_predict> <cache_mb>");
        std::process::exit(2);
    }
    #[cfg(target_vendor = "apple")]
    {
        let engram = if a[2] == "-" { a[1].clone() } else { a[2].clone() };
        let ids: Vec<u32> = a[3].split(',').map(|x| x.trim().parse().expect("token id")).collect();
        let log = |s: &str| eprintln!("[engine] {s}");
        match q4metal::bench(&a[1], &engram, &ids, a[4].parse().unwrap(), a[5].parse().unwrap(), 700, &log) {
            Ok(j) => println!("{j}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    eprintln!("Metal is only available on Apple platforms");
}
