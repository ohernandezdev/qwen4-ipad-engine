#if canImport(Metal)
import Foundation
import Metal
import Qwen4Core

/// Where a buffer lives, mirroring MemoryPlan.residency.
public enum ResidencyClass: String, Sendable {
    case resident   // weights kept in RAM for the session (in the residency set)
    case streamed   // bytes pread from flash per token into a staging ring
    case state      // KV cache, DeltaNet state
    case scratch    // per-token activations
}

/// Owns every GPU allocation and keeps the MTLResidencySet in sync with the
/// active MemoryPlan. "Residency switching" = moving a tensor role between
/// `.resident` and `.streamed` at runtime (e.g. on a memory warning the 16 GB
/// plan drops routed experts to the 8 GB expert-stream plan) without
/// rebuilding the engine.
public final class ResidencyController {
    public let device: MTLDevice
    public let residencySet: MTLResidencySet
    private var byRole: [TensorRole: [MTLBuffer]] = [:]
    public private(set) var plan: MemoryPlan

    public init(device: MTLDevice, queue: MTLCommandQueue, plan: MemoryPlan) throws {
        self.device = device
        self.plan = plan
        let desc = MTLResidencySetDescriptor()
        desc.label = "qwen4-resident"
        desc.initialCapacity = 2048
        residencySet = try device.makeResidencySet(descriptor: desc)
        queue.addResidencySet(residencySet)
    }

    /// Register resident weight buffers for a role (no-op if the plan streams it).
    public func addResident(_ buffers: [MTLBuffer], role: TensorRole) {
        guard plan.residency[role] == .ram else { return }
        byRole[role, default: []].append(contentsOf: buffers)
        for b in buffers { residencySet.addAllocation(b) }
        residencySet.commit()
    }

    /// Switch to another plan: roles that became streamed are evicted from the
    /// residency set and released; roles that became resident must be loaded
    /// by the caller (returned list).
    @discardableResult
    public func switchPlan(to newPlan: MemoryPlan) -> [TensorRole] {
        var toLoad: [TensorRole] = []
        for r in TensorRole.allCases {
            let was = plan.residency[r], now = newPlan.residency[r]
            if was == .ram && now != .ram, let bufs = byRole.removeValue(forKey: r) {
                for b in bufs { residencySet.removeAllocation(b) }
            } else if was != .ram && now == .ram {
                toLoad.append(r)
            }
        }
        residencySet.commit()
        plan = newPlan
        return toLoad
    }

    public var residentBytes: Int { byRole.values.joined().reduce(0) { $0 + $1.length } }
}

/// Double-buffered staging for streamed bytes (routed experts, Engram rows):
/// while the GPU consumes slot i, the CPU preads layer L+1 into slot i^1.
public final class StagingRing {
    public let slots: [MTLBuffer]
    public private(set) var current = 0

    public init(device: MTLDevice, slotBytes: Int, count: Int = 2) throws {
        var s: [MTLBuffer] = []
        for i in 0..<count {
            guard let b = device.makeBuffer(length: slotBytes, options: [.storageModeShared, .cpuCacheModeWriteCombined]) else {
                throw MetalBackendError.io("staging slot \(i) (\(slotBytes) B) allocation failed")
            }
            b.label = "staging-\(i)"
            s.append(b)
        }
        slots = s
    }

    public func next() -> MTLBuffer {
        current = (current + 1) % slots.count
        return slots[current]
    }
}
#endif
