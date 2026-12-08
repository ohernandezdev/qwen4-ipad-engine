#if canImport(Metal)
import Foundation
import Metal
import Qwen4Core

/// `qbench selftest`: run the kernels on the GPU and compare with the CPU
/// references in Qwen4Core (the same references the Linux tests check against
/// numpy). Mirrors ashell/metal_probe.py for builds made with Xcode.
public enum MetalSelfTest {
    public static func run() throws -> String {
        let be = try MetalBackend()
        var lines = ["device: \(be.device.name), machine \(DeviceCapability.machine())"]
        var rng = SystemRandomNumberGenerator()
        func rand(_ n: Int, _ s: Float = 1) -> [Float] { (0..<n).map { _ in Float.random(in: -s...s, using: &rng) } }

        // RMSNorm
        let n = 2048
        let x = rand(n), w = rand(n)
        let bx = be.makeBuffer(floats: x)!, bw = be.makeBuffer(floats: w)!
        let by = be.device.makeBuffer(length: n * 4, options: .storageModeShared)!
        var rp = (UInt32(n), Float(1e-6))
        try dispatch(be, "rms_norm_f32", [bx, bw, by], bytesIndex: 3, bytes: &rp, length: 8, groups: 1, threads: 256)
        let gotNorm = Array(UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: n))
        lines.append("rms_norm_f32 max |err| = \(maxErr(gotNorm, Reference.rmsNorm(x, weight: w, eps: 1e-6)))")

        // Gated DeltaNet, real dims
        let S = 128, qk = 16, H = 32
        var state = rand(H * S * S, 0.05)
        let q = (0..<qk).flatMap { _ in Reference.l2Norm(rand(S), eps: 1e-6) }
        let k = (0..<qk).flatMap { _ in Reference.l2Norm(rand(S), eps: 1e-6) }
        let v = rand(H * S), g = rand(H).map { -abs($0) }, beta = rand(H).map(Reference.sigmoid)
        let bs = be.makeBuffer(floats: state)!, bo = be.device.makeBuffer(length: H * S * 4, options: .storageModeShared)!
        var gp = (UInt32(S), UInt32(qk), UInt32(H), 1 / Float(S).squareRoot())
        try dispatch(be, "gated_delta_net_step_f32",
                     [bs, be.makeBuffer(floats: q)!, be.makeBuffer(floats: k)!, be.makeBuffer(floats: v)!,
                      be.makeBuffer(floats: g)!, be.makeBuffer(floats: beta)!, bo],
                     bytesIndex: 7, bytes: &gp, length: 16, groups: H, threads: S)
        let ref = Reference.gatedDeltaNetStep(state: &state, q: q, k: k, v: v, g: g, beta: beta, qkHeads: qk, vHeads: H, S: S)
        let got = Array(UnsafeBufferPointer(start: bo.contents().assumingMemoryBound(to: Float.self), count: H * S))
        let gotState = Array(UnsafeBufferPointer(start: bs.contents().assumingMemoryBound(to: Float.self), count: H * S * S))
        lines.append("gated_delta_net_step_f32 max |err| out = \(maxErr(got, ref)), state = \(maxErr(gotState, state))")
        return lines.joined(separator: "\n")
    }

    static func dispatch(_ be: MetalBackend, _ name: String, _ buffers: [MTLBuffer],
                         bytesIndex: Int, bytes: UnsafeRawPointer, length: Int, groups: Int, threads: Int) throws {
        let cb = be.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(try be.pipeline(name))
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setBytes(bytes, length: length, index: bytesIndex)
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
    }

    static func maxErr(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? .infinity }
}
#endif
