/// Residency strategies and theoretical ceilings. The byte math is the
/// contract; tok/s values are CEILINGS from bandwidth and FLOP limits, never
/// predictions. Reference implementation: tools/plan_ref.py (must agree to
/// the byte; Tests/Fixtures/plan_expected.json). Model: docs/PLANNER.md.
public enum Strategy: String, CaseIterable, Codable, Sendable {
    /// 16 GB devices: all main-split weights resident; Engram streamed from flash.
    case resident
    /// 8 GB devices: routed experts AND Engram streamed from flash; attention,
    /// DeltaNet, shared experts, router, embeddings, head resident.
    case expertStream = "expert-stream"
}

public enum Placement: String, Codable, Sendable { case ram, flash, notLoaded = "not-loaded" }

public struct RuntimeBuffers: Codable, Equatable, Sendable {
    public let kvCache: UInt64
    public let indexerKeys: UInt64
    public let deltaNetState: UInt64
    public let convState: UInt64
    public var total: UInt64 { kvCache + indexerKeys + deltaNetState + convState }
}

public struct PerTokenBudget: Codable, Equatable, Sendable {
    public let denseWeightBytes: UInt64
    public let embeddingRowBytes: UInt64
    public let routedActiveBytes: UInt64
    public let stateTrafficBytes: UInt64
    public let attentionTrafficBytes: UInt64
    public let engramBytes: UInt64
    public let engramReads: Int
    /// Bytes the GPU/CPU read from unified memory per decoded token.
    public let ramBytes: Double
    /// Bytes read from flash per decoded token (with granule rounding).
    public let flashBytes: Double
}

public struct MemoryPlan: Codable, Equatable, Sendable {
    public let strategy: Strategy
    public let device: DeviceProfile
    public let expertCacheHitRate: Double
    public let residency: [TensorRole: Placement]
    public let residentWeightBytes: UInt64
    public let runtime: RuntimeBuffers
    public let scratchBytes: UInt64
    public let stagingBytes: UInt64
    public var runtimeBytes: UInt64 { runtime.total + scratchBytes }
    public var residentTotalBytes: UInt64 { residentWeightBytes + runtimeBytes + stagingBytes }
    public var fits: Bool { residentTotalBytes <= device.appBudgetBytes }
    /// Budget left for an LRU expert cache (expert-stream only).
    public let expertCacheCapacityBytes: UInt64
    public let perToken: PerTokenBudget
    public let ramSecondsPerToken: Double
    public let flashSecondsPerToken: Double
    /// 1 / max(t_ram, t_flash): perfect overlap of memory and flash.
    public let decodeCeilingTokPerSec: Double
    /// 1 / (t_ram + t_flash): no overlap.
    public let decodeSerialTokPerSec: Double
    public let prefillActiveParams: Double
    public let prefillCeilingTokPerSec: Double
}

public struct MemoryPlanner: Sendable {
    public let model: ModelInventory
    public let engram: EngramTable
    public var assumptions: PlannerAssumptions

    public init(model: ModelInventory, engram: EngramTable, assumptions: PlannerAssumptions = .init()) {
        self.model = model; self.engram = engram; self.assumptions = assumptions
    }

    public func runtimeBuffers(context ctx: Int) -> RuntimeBuffers {
        let c = model.config, a = assumptions
        let kv = UInt64(c.attentionLayerCount * ctx * c.attentionKVHeads * (c.keyLength + c.valueLength) * a.kvBytesPerElement)
        let idx = UInt64(c.attentionLayerCount * ceilDiv(ctx, c.compressRatio) * c.indexerKeyLength * a.kvBytesPerElement)
        let state = UInt64(c.deltaNetLayerCount * c.ssmTimeStepRank * c.ssmStateSize * c.deltaNetHeadVDim * a.stateBytesPerElement)
        let convCh = c.ssmInnerSize + 2 * c.ssmGroupCount * c.ssmStateSize
        let conv = UInt64(c.deltaNetLayerCount * (c.ssmConvKernel - 1) * convCh * a.stateBytesPerElement)
        return RuntimeBuffers(kvCache: kv, indexerKeys: idx, deltaNetState: state, convState: conv)
    }

    /// KV + indexer bytes read per decoded token at context `ctx`.
    public func attentionTraffic(context ctx: Int) -> UInt64 {
        let c = model.config, a = assumptions
        let perTok = c.attentionKVHeads * (c.keyLength + c.valueLength) * a.kvBytesPerElement
        let kv = c.attentionLayerCount * min(ctx, c.indexerTopK) * perTok
        let idx = c.attentionLayerCount * ceilDiv(ctx, c.compressRatio) * c.indexerKeyLength * a.kvBytesPerElement
        return UInt64(kv + idx)
    }

    public func residency(_ s: Strategy) -> [TensorRole: Placement] {
        var m: [TensorRole: Placement] = [:]
        for r in TensorRole.allCases { m[r] = .ram }
        m[.engramTable] = .flash
        m[.mtp] = assumptions.includeMTP ? .ram : .notLoaded
        if s == .expertStream { m[.routedExpert] = .flash }
        return m
    }

    public func plan(_ s: Strategy, device d: DeviceProfile, expertCacheHitRate hit: Double = 0) -> MemoryPlan {
        precondition(hit >= 0 && hit <= 1)
        let a = assumptions, c = model.config
        let dense = model.denseBytes
        let routedTotal = model.bytes(.routedExpert)
        let routedActive = model.routedBytesPerToken
        let rb = runtimeBuffers(context: a.contextTokens)
        var residentWeights = dense + model.bytes(.tokenEmbedding) + (a.includeMTP ? model.bytes(.mtp) : 0)
        var staging: UInt64 = 0
        switch s {
        case .resident: residentWeights += routedTotal
        case .expertStream: staging = 2 * UInt64(c.expertsPerToken) * model.maxRoutedBytesPerExpert
        }
        let residentTotal = residentWeights + rb.total + a.scratchBytes + staging
        let cache = s == .expertStream && d.appBudgetBytes > residentTotal ? d.appBudgetBytes - residentTotal : 0

        let stateTraffic = 2 * (rb.deltaNetState + rb.convState)
        let attnTraffic = attentionTraffic(context: a.contextTokens)
        let reads = c.ple.rowsPerToken
        let engramBytes = UInt64(reads) * engram.rowBytes
        let engramFlash = Double(UInt64(reads) * max(engram.rowBytes, a.flashGranule))
        let ramBytes = Double(dense + model.embeddingRowBytes + routedActive + stateTraffic + attnTraffic + engramBytes)
        let flashBytes = s == .resident ? engramFlash : Double(routedActive) * (1 - hit) + engramFlash
        let tRam = ramBytes / d.ramBandwidth
        let tFlash = max(flashBytes / d.flashBandwidth, Double(reads) / d.flashIOPS)

        let U = Double(a.ubatch)
        let k = Double(c.expertsPerToken), E = Double(c.expertCount)
        let frac = 1 - pow(1 - k / E, U)
        let active = Double(model.denseElements) + Double(model.elements(.routedExpert)) * k / E
        let tCompute = U * 2 * active / d.gpuFlops
        let preRam = Double(dense) + Double(routedTotal) * frac + U * Double(model.embeddingRowBytes + engramBytes)
        let preFlash = (s == .expertStream ? Double(routedTotal) * frac : 0) + U * engramFlash
        let tUb = max(tCompute, preRam / d.ramBandwidth, preFlash / d.flashBandwidth)

        return MemoryPlan(
            strategy: s, device: d, expertCacheHitRate: hit, residency: residency(s),
            residentWeightBytes: residentWeights, runtime: rb, scratchBytes: a.scratchBytes, stagingBytes: staging,
            expertCacheCapacityBytes: cache,
            perToken: PerTokenBudget(denseWeightBytes: dense, embeddingRowBytes: model.embeddingRowBytes,
                                     routedActiveBytes: routedActive, stateTrafficBytes: stateTraffic,
                                     attentionTrafficBytes: attnTraffic, engramBytes: engramBytes,
                                     engramReads: reads, ramBytes: ramBytes, flashBytes: flashBytes),
            ramSecondsPerToken: tRam, flashSecondsPerToken: tFlash,
            decodeCeilingTokPerSec: 1 / max(tRam, tFlash), decodeSerialTokPerSec: 1 / (tRam + tFlash),
            prefillActiveParams: active, prefillCeilingTokPerSec: U / tUb)
    }
}

@inline(__always) func ceilDiv(_ a: Int, _ b: Int) -> Int { (a + b - 1) / b }

#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif
