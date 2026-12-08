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

// ------------------------------------------------------------------ chat session

#[cfg(target_vendor = "apple")]
pub struct Q4Chat(q4metal::chat::Session);
#[cfg(not(target_vendor = "apple"))]
pub struct Q4Chat;

fn cstr(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// Open a chat session. `log(step, seconds, detail)` is called after each loading step.
/// Returns null on failure (the reason goes to `log` with step "error").
///
/// # Safety
/// Paths must be NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn q4_chat_open(main: *const c_char, engram: *const c_char, cache_mb: i64, headroom_mb: u64,
                                      log: Option<extern "C" fn(*const c_char, f64, *const c_char)>) -> *mut Q4Chat {
    let emit = |step: &str, secs: f64, detail: &str| {
        if let (Some(f), Ok(a), Ok(b)) = (log, CString::new(step), CString::new(detail)) {
            f(a.as_ptr(), secs, b.as_ptr());
        }
    };
    #[cfg(target_vendor = "apple")]
    {
        let (main, engram) = (cstr(main), cstr(engram));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| q4metal::chat::Session::open(&main, &engram, cache_mb, headroom_mb, &emit)));
        return match r {
            Ok(Ok(s)) => Box::into_raw(Box::new(Q4Chat(s))),
            Ok(Err(e)) => { emit("error", 0.0, &e); std::ptr::null_mut() }
            Err(_) => { emit("error", 0.0, "panic while loading"); std::ptr::null_mut() }
        };
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (main, engram, cache_mb, headroom_mb);
        emit("error", 0.0, "Metal is only available on Apple platforms");
        std::ptr::null_mut()
    }
}

/// Append a message (role "system", "user" or "assistant") to the conversation.
///
/// # Safety
/// `chat` from q4_chat_open; strings NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn q4_chat_add(chat: *mut Q4Chat, role: *const c_char, content: *const c_char) {
    #[cfg(target_vendor = "apple")]
    if let Some(c) = chat.as_mut() {
        c.0.messages.push((cstr(role), cstr(content)));
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = (chat, role, content);
}

/// Generate the assistant reply (greedy), streaming text pieces to `on_text`; the reply is appended
/// to the conversation. Returns the turn's stats as JSON.
///
/// # Safety
/// `chat` from q4_chat_open.
#[no_mangle]
pub unsafe extern "C" fn q4_chat_generate(chat: *mut Q4Chat, max_tokens: u32, on_text: Option<extern "C" fn(*const c_char)>) -> *mut c_char {
    #[cfg(target_vendor = "apple")]
    if let Some(c) = chat.as_mut() {
        let mut emit = |s: &str| {
            if let (Some(f), Ok(cs)) = (on_text, CString::new(s)) {
                f(cs.as_ptr());
            }
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.0.generate(max_tokens as usize, &mut emit)));
        return match r {
            Ok((text, st)) => {
                c.0.messages.push(("assistant".into(), text));
                give(st.json())
            }
            Err(_) => give("{\"error\":\"panic during generation\"}".into()),
        };
    }
    let _ = (chat, max_tokens, on_text);
    give("{\"error\":\"no session\"}".into())
}

/// Prefill the shared system prompt now (see Session::prime). Returns {"tokens":n,"seconds":s}.
///
/// # Safety
/// `chat` from q4_chat_open.
#[no_mangle]
pub unsafe extern "C" fn q4_chat_prime(chat: *mut Q4Chat) -> *mut c_char {
    #[cfg(target_vendor = "apple")]
    if let Some(c) = chat.as_mut() {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.0.prime()));
        return match r {
            Ok((n, s)) => give(format!("{{\"tokens\":{n},\"seconds\":{s:.3}}}")),
            Err(_) => give("{\"error\":\"panic during prime\"}".into()),
        };
    }
    let _ = chat;
    give("{\"error\":\"no session\"}".into())
}

/// Session info as JSON (GPU, resident and cache bytes, available memory at load).
///
/// # Safety
/// `chat` from q4_chat_open.
#[no_mangle]
pub unsafe extern "C" fn q4_chat_info(chat: *mut Q4Chat) -> *mut c_char {
    #[cfg(target_vendor = "apple")]
    if let Some(c) = chat.as_ref() {
        return give(c.0.info.clone());
    }
    let _ = chat;
    give("{}".into())
}
