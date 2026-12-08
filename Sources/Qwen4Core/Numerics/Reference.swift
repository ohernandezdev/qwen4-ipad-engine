#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif

/// CPU reference implementations. The Metal kernels are checked against these
/// on-device (`qbench selftest`); they are not meant to be fast.
public enum Reference {
    /// ggml_rms_norm followed by an elementwise weight.
    public static func rmsNorm(_ x: [Float], weight: [Float], eps: Float) -> [Float] {
        precondition(x.count == weight.count)
        var ss: Float = 0
        for v in x { ss += v * v }
        let scale = 1 / (ss / Float(x.count) + eps).squareRoot()
        return zip(x, weight).map { $0 * scale * $1 }
    }

    /// L2 normalisation used on q and k before the delta rule (build_gdn_l2_norm).
    public static func l2Norm(_ x: [Float], eps: Float) -> [Float] {
        var ss: Float = 0
        for v in x { ss += v * v }
        let inv = 1 / max(ss.squareRoot(), eps)
        return x.map { $0 * inv }
    }

    public static func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }
    public static func softplus(_ x: Float) -> Float { x > 20 ? x : log1pf(expf(x)) }

    /// One decode step of the gated delta rule for all V heads, exactly as
    /// ggml_compute_forward_gated_delta_net (ggml-cpu/ops.cpp), scalar-g case.
    ///
    /// - state: [vHeads][S][S] row-major, stored transposed like ggml:
    ///   state[h][j*S + i] = S_h[i][j].
    /// - q, k: [qkHeads][S] (already L2-normalised); v: [vHeads][S].
    /// - g: [vHeads] log-decay (= softplus(alpha + dt_bias) * ssm_a, ssm_a < 0).
    /// - beta: [vHeads] (already sigmoided).
    /// V head h reads q/k head `h % qkHeads` (ggml: iq1 = iv1 % neq1).
    /// Returns the output [vHeads][S] scaled by 1/sqrt(S).
    public static func gatedDeltaNetStep(state: inout [Float], q: [Float], k: [Float], v: [Float],
                                         g: [Float], beta: [Float], qkHeads: Int, vHeads: Int, S: Int) -> [Float] {
        precondition(state.count == vHeads * S * S && q.count == qkHeads * S && k.count == qkHeads * S && v.count == vHeads * S)
        let scale = 1 / Float(S).squareRoot()
        var out = [Float](repeating: 0, count: vHeads * S)
        var delta = [Float](repeating: 0, count: S)
        for h in 0..<vHeads {
            let qh = (h % qkHeads) * S, base = h * S * S
            let decay = expf(g[h])
            for i in 0..<(S * S) { state[base + i] *= decay }
            for j in 0..<S {
                var sum: Float = 0
                for i in 0..<S { sum += state[base + j * S + i] * k[qh + i] }
                delta[j] = (v[h * S + j] - sum) * beta[h]
            }
            for j in 0..<S {
                for i in 0..<S { state[base + j * S + i] += k[qh + i] * delta[j] }
            }
            for j in 0..<S {
                var sum: Float = 0
                for i in 0..<S { sum += state[base + j * S + i] * q[qh + i] }
                out[h * S + j] = sum * scale
            }
        }
        return out
    }

    /// MoE routing as build_moe_ffn with SOFTMAX gating and normalised top-k
    /// weights (qwen4exp passes norm_w = true). Ties break toward the lower id.
    public static func routeTopK(logits: [Float], k: Int) -> [(expert: Int, weight: Float)] {
        let m = logits.max() ?? 0
        let e = logits.map { expf($0 - m) }
        let z = e.reduce(0, +)
        let p = e.map { $0 / z }
        let top = p.indices.sorted { p[$0] != p[$1] ? p[$0] > p[$1] : $0 < $1 }.prefix(k)
        let s = top.reduce(Float(0)) { $0 + p[$1] }
        return top.map { ($0, p[$0] / s) }
    }
}
