/// Hardware assumptions for the planner. Every field is an input that `qbench`
/// can measure on the device and feed back (see BUILD_AND_RUN.md); the
/// defaults are sourced in docs/PLANNER.md and are NOT measurements.
public struct DeviceProfile: Codable, Equatable, Sendable {
    public var name: String
    public var ramBytes: UInt64
    /// Bytes the app may keep resident before jetsam kills it.
    public var appBudgetBytes: UInt64
    /// Unified-memory bandwidth, bytes/s (Apple spec: 120 GB/s for M4).
    public var ramBandwidth: Double
    /// Sequential flash read bandwidth for large (>= 128 KiB) reads, bytes/s.
    public var flashBandwidth: Double
    /// Small random-read IOPS at queue depth >= 16.
    public var flashIOPS: Double
    /// Effective GPU FP16 throughput, FLOP/s.
    public var gpuFlops: Double

    public init(name: String, ramBytes: UInt64, appBudgetBytes: UInt64, ramBandwidth: Double,
                flashBandwidth: Double, flashIOPS: Double, gpuFlops: Double = 4.0e12) {
        self.name = name; self.ramBytes = ramBytes; self.appBudgetBytes = appBudgetBytes
        self.ramBandwidth = ramBandwidth; self.flashBandwidth = flashBandwidth
        self.flashIOPS = flashIOPS; self.gpuFlops = gpuFlops
    }

    /// Omar's device: iPad Pro 11" M4 (A2836), 256 GB storage => 8 GB RAM. PRIMARY.
    public static let iPadM4_8GB_256GB = DeviceProfile(
        name: "ipad-m4-8gb-256gb", ramBytes: 8_000_000_000, appBudgetBytes: 3_500_000_000,
        ramBandwidth: 120e9, flashBandwidth: 1.6e9, flashIOPS: 40_000)
    public static let iPadM4_8GB_512GB = DeviceProfile(
        name: "ipad-m4-8gb-512gb", ramBytes: 8_000_000_000, appBudgetBytes: 3_500_000_000,
        ramBandwidth: 120e9, flashBandwidth: 2.8e9, flashIOPS: 40_000)
    public static let iPadM4_16GB_1TB = DeviceProfile(
        name: "ipad-m4-16gb-1tb", ramBytes: 16_000_000_000, appBudgetBytes: 12_000_000_000,
        ramBandwidth: 120e9, flashBandwidth: 2.8e9, flashIOPS: 40_000)

    public static let all: [DeviceProfile] = [iPadM4_8GB_256GB, iPadM4_8GB_512GB, iPadM4_16GB_1TB]
}

/// Planner constants that are not device properties.
public struct PlannerAssumptions: Codable, Equatable, Sendable {
    /// Read granule charged per small random flash read (NAND page).
    public var flashGranule: UInt64 = 16_384
    /// Activations, logits, command buffers.
    public var scratchBytes: UInt64 = 256 << 20
    public var contextTokens: Int = 4096
    public var ubatch: Int = 512
    public var kvBytesPerElement: Int = 2      // f16 KV cache
    public var stateBytesPerElement: Int = 4   // f32 DeltaNet state, as llama.cpp
    public var includeMTP: Bool = false
    public init() {}
}
