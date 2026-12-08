#if canImport(Metal)
import Foundation
import Metal
import Qwen4Core

/// MoE router glue for one layer at decode time:
///   1. router logits (GPU, resident ffn_gate_inp) are read back (shared memory)
///   2. top-k on the CPU with Qwen4Core.Reference.routeTopK (softmax, normalised)
///   3. the chosen experts are streamed (expert-stream plan) or addressed in
///      the resident buffers (resident plan)
///   4. per expert: gate/up mat-vecs -> swiglu -> down mat-vec, then
///      moe_combine with the sigmoid-gated shared expert.
/// Phase 1 status: dispatch structure only; the mat-vec kernels for the
/// UD-IQ1_* expert types (IQ1_M, IQ2_XXS) are phase 2, so `encodeExperts`
/// throws `unsupportedWeightType` for them instead of computing garbage.
public final class MoEDispatcher {
    let backend: MetalBackend
    let model: ModelInventory
    let streamer: ExpertStreamer?
    let residentExperts: [Int: MTLBuffer]     // layer -> resident buffer holding the 3 expert tensors

    public init(backend: MetalBackend, model: ModelInventory, plan: MemoryPlan,
                streamer: ExpertStreamer?, residentExperts: [Int: MTLBuffer] = [:]) {
        self.backend = backend
        self.model = model
        self.streamer = plan.residency[.routedExpert] == .flash ? streamer : nil
        self.residentExperts = residentExperts
    }

    public func route(logits: UnsafePointer<Float>) -> [(expert: Int, weight: Float)] {
        let n = model.config.expertCount
        return Reference.routeTopK(logits: Array(UnsafeBufferPointer(start: logits, count: n)), k: model.config.expertsPerToken)
    }

    /// Encodes the expert FFNs of `layer` for the routed `experts`.
    public func encodeExperts(layer: Int, experts: [(expert: Int, weight: Float)], x: MTLBuffer,
                              outs: MTLBuffer, scratch: MTLBuffer, into cb: MTLCommandBuffer) throws {
        let L = model.layers[layer]
        for t in [L.gateExperts.tensor, L.upExperts.tensor, L.downExperts.tensor] {
            _ = try backend.matVecKernel(for: t)       // throws for IQ1_M / IQ2_* (phase 2)
        }
        let ids = experts.map(\.expert)
        let slots: [(MTLBuffer, Int, Int, Int)]
        if let s = streamer {
            let (slot, placements) = try s.load(layer: layer, experts: ids)
            slots = placements.map { (slot, $0.gate, $0.up, $0.down) }
        } else {
            guard let buf = residentExperts[layer] else { throw MetalBackendError.io("layer \(layer) experts not resident") }
            let base = L.gateExperts.absoluteOffset
            slots = ids.map { e in
                (buf, Int(L.gateExperts.offset(ofExpert: e) - base), Int(L.upExperts.offset(ofExpert: e) - base),
                 Int(L.downExperts.offset(ofExpert: e) - base))
            }
        }
        let H = model.config.hidden, F = model.config.expertFFN
        let mv = try backend.pipeline(try backend.matVecKernel(for: L.gateExperts.tensor))
        let swiglu = try backend.pipeline("swiglu_f32")
        guard let enc = cb.makeComputeCommandEncoder() else { throw MetalBackendError.io("encoder") }
        for (i, (buf, g, u, d)) in slots.enumerated() {
            var gp = (UInt32(F), UInt32(H))
            enc.setComputePipelineState(mv)
            enc.setBuffer(buf, offset: g, index: 0); enc.setBuffer(x, offset: 0, index: 1)
            enc.setBuffer(scratch, offset: 0, index: 2); enc.setBytes(&gp, length: 8, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: F, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setBuffer(buf, offset: u, index: 0); enc.setBuffer(scratch, offset: F * 4, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: F, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            var n = UInt32(F)
            enc.setComputePipelineState(swiglu)
            enc.setBuffer(scratch, offset: 0, index: 0); enc.setBuffer(scratch, offset: F * 4, index: 1)
            enc.setBuffer(scratch, offset: 2 * F * 4, index: 2); enc.setBytes(&n, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: F, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            var dp = (UInt32(H), UInt32(F))
            enc.setComputePipelineState(mv)
            enc.setBuffer(buf, offset: d, index: 0); enc.setBuffer(scratch, offset: 2 * F * 4, index: 1)
            enc.setBuffer(outs, offset: i * H * 4, index: 2); enc.setBytes(&dp, length: 8, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: H, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.endEncoding()
        // moe_combine_f32 (weights = experts.map(\.weight), shared expert, sigmoid gate) follows in the layer encoder.
    }
}
#endif
