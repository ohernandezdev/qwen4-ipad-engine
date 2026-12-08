//! turbina bench on macOS:  q4cli <model.gguf> <engram.gguf|-> <ids,csv> <n_predict> <cache_mb>
//! Prints the same JSON report as the iPad app's --bench. Pass "-" as engram for dense models.
fn main() {
    let a: Vec<String> = std::env::args().collect();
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
