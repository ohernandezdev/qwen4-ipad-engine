#if canImport(Metal)
import Foundation
import Metal
import Qwen4Core

public enum MetalBackendError: Error, CustomStringConvertible {
    case noDevice
    case unsupportedDevice(String)
    case kernelSource
    case missingKernel(String)
    case unsupportedWeightType(GGMLType, tensor: String)
    case io(String)
    public var description: String {
        switch self {
        case .noDevice: return "no Metal device"
        case .unsupportedDevice(let s): return "unsupported device: \(s)"
        case .kernelSource: return "Qwen4Kernels.metal not found in the bundle"
        case .missingKernel(let n): return "kernel \(n) missing from the library"
        case .unsupportedWeightType(let t, let n): return "no mat-vec kernel for \(t.name) (\(n)); IQ1_M/IQ2_* kernels are phase 2"
        case .io(let s): return s
        }
    }
}

/// Fails loudly on anything that is not an M4 iPad Pro. The planner's numbers
/// (120 GB/s, 10-core GPU, Apple9 family) only hold there.
public enum DeviceCapability {
    /// M4 iPad Pro identifiers: 11" = iPad16,3 / iPad16,4, 13" = iPad16,5 / iPad16,6.
    public static let m4iPadPro: Set<String> = ["iPad16,3", "iPad16,4", "iPad16,5", "iPad16,6"]

    public static func machine() -> String {
        var size = 0
        _ = sysctlbyname("hw.machine", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(size, 1))
        _ = sysctlbyname("hw.machine", &buf, &size, nil, 0)
        return String(cString: buf)
    }

    /// Set QWEN4_ALLOW_ANY_DEVICE=1 to develop on a Mac; numbers are then meaningless.
    public static func check(_ device: MTLDevice) throws {
        if ProcessInfo.processInfo.environment["QWEN4_ALLOW_ANY_DEVICE"] == "1" { return }
        let m = machine()
        guard m4iPadPro.contains(m) else {
            throw MetalBackendError.unsupportedDevice("hw.machine = \(m); this engine targets the M4 iPad Pro (\(m4iPadPro.sorted()))")
        }
        guard device.supportsFamily(.apple9) else {
            throw MetalBackendError.unsupportedDevice("\(device.name) lacks MTLGPUFamily.apple9 (M4 class)")
        }
        guard device.hasUnifiedMemory else {
            throw MetalBackendError.unsupportedDevice("\(device.name) has no unified memory")
        }
    }
}

/// Device, queue and pipelines. Kernels are compiled from source at runtime,
/// the same way ashell/metal_probe.py does on the iPad.
public final class MetalBackend {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    public init(checkDevice: Bool = true) throws {
        guard let d = MTLCreateSystemDefaultDevice() else { throw MetalBackendError.noDevice }
        if checkDevice { try DeviceCapability.check(d) }
        guard let q = d.makeCommandQueue() else { throw MetalBackendError.noDevice }
        guard let url = Bundle.module.url(forResource: "Qwen4Kernels", withExtension: "metal"),
              let src = try? String(contentsOf: url, encoding: .utf8) else { throw MetalBackendError.kernelSource }
        device = d
        queue = q
        library = try d.makeLibrary(source: src, options: nil)
    }

    public func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if let p = pipelines[name] { return p }
        guard let f = library.makeFunction(name: name) else { throw MetalBackendError.missingKernel(name) }
        let p = try device.makeComputePipelineState(function: f)
        pipelines[name] = p
        return p
    }

    /// Mat-vec kernel for a weight type. Phase 1 ships IQ4_NL only; the
    /// UD-IQ1_* quants use IQ1_M / IQ2_XXS experts, which are phase 2.
    public func matVecKernel(for t: TensorInfo) throws -> String {
        switch t.type {
        case .iq4_nl: return "mul_mv_iq4_nl_f32"
        default: throw MetalBackendError.unsupportedWeightType(t.type, tensor: t.name)
        }
    }

    public func makeBuffer(floats: [Float]) -> MTLBuffer? {
        floats.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }
    }
}
#endif
