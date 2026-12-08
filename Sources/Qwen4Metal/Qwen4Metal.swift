/// Qwen4Metal: Metal backend for the iPad (M4). On platforms without Metal
/// (Linux CI) only this file compiles, so the package still builds and the
/// Metal-free core stays testable.
public enum Qwen4MetalInfo {
    #if canImport(Metal)
    public static let isAvailable = true
    #else
    public static let isAvailable = false
    #endif
    /// Source of the kernels (compiled at runtime with makeLibrary(source:)).
    public static let kernelResource = "Qwen4Kernels.metal"
}
