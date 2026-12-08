//! C ABI for the Swift app shell. Every string returned is NUL-terminated and owned by Rust:
//! free it with `q4_free_string`.
use std::ffi::{c_char, CString};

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

/// Engine version string, to check the app links the library it was built with.
#[no_mangle]
pub extern "C" fn q4_version() -> *mut c_char {
    give(format!("q4ffi {} (Rust)", env!("CARGO_PKG_VERSION")))
}
