//! C ABI for the Swift app shell. Every string returned is NUL-terminated and owned by Rust:
//! free it with `q4_free_string`.
use std::ffi::{c_char, CStr, CString};

fn give(s: String) -> *mut c_char {
    CString::new(s).unwrap_or_default().into_raw()
}

/// # Safety
/// `s` must come from a q4_* function of this library, and is freed once.
#[no_mangle]
pub unsafe extern "C" fn q4_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// Name of the default Metal device ("" when there is none).
#[no_mangle]
pub extern "C" fn q4_gpu_name() -> *mut c_char {
    #[cfg(target_vendor = "apple")]
    return give(q4metal::gpu_name());
    #[cfg(not(target_vendor = "apple"))]
    give(String::new())
}

/// Bytes this process may still allocate before iOS terminates it (os_proc_available_memory), 0 elsewhere.
#[no_mangle]
pub extern "C" fn q4_available_memory() -> u64 {
    q4metal::available_memory()
}

/// Engine version string, to check the app links the library it was built with.
#[no_mangle]
pub extern "C" fn q4_version() -> *mut c_char {
    give(format!("q4ffi {} (Rust)", env!("CARGO_PKG_VERSION")))
}

/// Run the greedy decode bench. Returns a JSON report, or {"error": "..."}. `log` (may be null)
/// receives progress lines.
///
/// # Safety
/// Paths must be NUL-terminated UTF-8; `ids` must point to `n_ids` values.
#[no_mangle]
pub unsafe extern "C" fn q4_bench(main: *const c_char, engram: *const c_char, ids: *const u32, n_ids: usize,
                                  n_predict: u32, cache_mb: i64, headroom_mb: u64,
                                  log: Option<extern "C" fn(*const c_char)>) -> *mut c_char {
    let main = CStr::from_ptr(main).to_string_lossy().into_owned();
    let engram = CStr::from_ptr(engram).to_string_lossy().into_owned();
    let prompt = std::slice::from_raw_parts(ids, n_ids).to_vec();
    let emit = move |s: &str| {
        if let (Some(f), Ok(c)) = (log, CString::new(s)) {
            f(c.as_ptr());
        }
    };
    #[cfg(target_vendor = "apple")]
    {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            q4metal::bench(&main, &engram, &prompt, n_predict as usize, cache_mb, headroom_mb, &emit)
        }));
        return give(match r {
            Ok(Ok(j)) => j,
            Ok(Err(e)) => format!("{{\"error\":{:?}}}", e),
            Err(p) => format!("{{\"error\":{:?}}}", p.downcast_ref::<String>().cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into())),
        });
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (main, engram, prompt, n_predict, cache_mb, headroom_mb, emit);
        give("{\"error\":\"Metal is only available on Apple platforms\"}".into())
    }
}
