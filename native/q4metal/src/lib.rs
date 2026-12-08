//! Metal host. Builds on Apple targets only; `cargo check --target aarch64-apple-ios` validates it on Linux.

/// Name of the default Metal device, e.g. "Apple M4 GPU".
#[cfg(target_vendor = "apple")]
pub fn gpu_name() -> String {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    MTLCreateSystemDefaultDevice().map(|d| d.name().to_string()).unwrap_or_default()
}
