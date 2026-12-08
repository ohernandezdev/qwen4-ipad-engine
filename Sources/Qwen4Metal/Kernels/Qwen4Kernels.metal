// Qwen4 Metal kernels, phase 1 (decode path, batch 1).
//
// Compiled at runtime with MTLDevice.makeLibrary(source:) so the same file
// serves the Swift engine (Qwen4Metal) and the a-Shell ctypes probe
// (ashell/metal_probe.py). Status of every kernel is tracked in README.md:
// "verified on M4" only after metal_probe.py matched the CPU reference on the
// device; otherwise "compile-ready".
//
// RESIDENCY legend used below:
//   RESIDENT  weight buffer lives in RAM for the whole session (MTLResidencySet)
//   STREAMED  bytes are pread from flash into a staging ring buffer per token
//   STATE     per-sequence recurrent state / KV, resident
//   SCRATCH   per-token activations, resident

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------- RMSNorm
// x: SCRATCH [rows][n], w: RESIDENT [n], y: SCRATCH [rows][n]
// One threadgroup per row. Matches ggml_rms_norm followed by ggml_mul(w).
struct RMSNormParams { uint n; float eps; };

kernel void rms_norm_f32(device const float *x        [[buffer(0)]],
                         device const float *w        [[buffer(1)]],
                         device float       *y        [[buffer(2)]],
                         constant RMSNormParams &p    [[buffer(3)]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint tid  [[thread_index_in_threadgroup]],
                         uint tpg  [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[32];
    device const float *xr = x + row * p.n;
    device float *yr = y + row * p.n;
    float s = 0.0f;
    for (uint i = tid; i < p.n; i += tpg) { float v = xr[i]; s += v * v; }
    s = simd_sum(s);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tpg + 31) / 32;
        float t = lane < nsg ? partial[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) partial[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(partial[0] / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += tpg) yr[i] = xr[i] * scale * w[i];
}

// ---------------------------------------------------------------- Gated DeltaNet
// One decode step of the gated delta rule, exactly ggml-cpu's
// ggml_compute_forward_gated_delta_net (scalar g):
//   M = state^T (state[h][j*S + i] = S_h[i][j]), per V head h:
//   M *= exp(g[h]); delta_j = (v_j - M_j . k) * beta[h]; M_j += delta_j * k;
//   out_j = (M_j . q) / sqrt(S).   q/k head = h % qkHeads (ggml: iv1 % neq1).
// state: STATE [vHeads][S][S] f32, updated in place.
// q, k: SCRATCH [qkHeads][S] (L2-normalised), v: SCRATCH [vHeads][S]
// g, beta: SCRATCH [vHeads] (g = softplus(alpha + dt_bias) * ssm_a; beta sigmoided)
// Grid: vHeads threadgroups x S threads; thread j owns row j of M.
struct GDNParams { uint S; uint qkHeads; uint vHeads; float scale; };

kernel void gated_delta_net_step_f32(device float       *state [[buffer(0)]],
                                     device const float *q     [[buffer(1)]],
                                     device const float *k     [[buffer(2)]],
                                     device const float *v     [[buffer(3)]],
                                     device const float *g     [[buffer(4)]],
                                     device const float *beta  [[buffer(5)]],
                                     device float       *out   [[buffer(6)]],
                                     constant GDNParams &p     [[buffer(7)]],
                                     uint h [[threadgroup_position_in_grid]],
                                     uint j [[thread_position_in_threadgroup]]) {
    threadgroup float kq[2 * 256];             // S <= 256
    const uint S = p.S;
    const uint qh = (h % p.qkHeads) * S;
    for (uint i = j; i < S; i += S) { kq[i] = k[qh + i]; kq[S + i] = q[qh + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= S) return;
    device float *row = state + (size_t(h) * S + j) * S;
    const float decay = exp(g[h]);
    float sum = 0.0f;
    for (uint i = 0; i < S; ++i) { float s = row[i] * decay; row[i] = s; sum += s * kq[i]; }
    const float delta = (v[h * S + j] - sum) * beta[h];
    float o = 0.0f;
    for (uint i = 0; i < S; ++i) { float s = row[i] + kq[i] * delta; row[i] = s; o += s * kq[S + i]; }
    out[h * S + j] = o * p.scale;
}

// ---------------------------------------------------------------- IQ4_NL
struct block_iq4_nl { half d; uchar qs[16]; };   // 18 bytes, ggml block_iq4_nl
constant float kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// y = W x for an IQ4_NL weight matrix. One simdgroup (32 threads) per row.
// W: RESIDENT (dense layers) or STREAMED (routed experts, staged), x: SCRATCH.
struct MatVecParams { uint rows; uint cols; };

kernel void mul_mv_iq4_nl_f32(device const block_iq4_nl *W [[buffer(0)]],
                              device const float *x        [[buffer(1)]],
                              device float       *y        [[buffer(2)]],
                              constant MatVecParams &p     [[buffer(3)]],
                              uint row  [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) return;
    const uint nb = p.cols / 32;
    device const block_iq4_nl *wr = W + size_t(row) * nb;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        const float d = float(wr[b].d);
        device const float *xb = x + b * 32;
        float s = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const uchar qv = wr[b].qs[i];
            s += kvalues_iq4nl[qv & 15] * xb[i] + kvalues_iq4nl[qv >> 4] * xb[i + 16];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Engram rows: the CPU preads the 16 rows a token needs (STREAMED, 72 B each
// for 128-wide IQ4_NL rows) into a staging buffer; this dequantizes them.
// rows: STREAMED staging [nRows][width/32 blocks], out: SCRATCH [nRows][width]
struct GatherParams { uint nRows; uint width; };

kernel void engram_dequant_iq4_nl(device const block_iq4_nl *rows [[buffer(0)]],
                                  device float *out               [[buffer(1)]],
                                  constant GatherParams &p        [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint r = gid.y, b = gid.x, nb = p.width / 32;
    if (r >= p.nRows || b >= nb) return;
    device const block_iq4_nl *blk = rows + size_t(r) * nb + b;
    device float *o = out + size_t(r) * p.width + b * 32;
    const float d = float(blk->d);
    for (uint i = 0; i < 16; ++i) {
        o[i] = d * kvalues_iq4nl[blk->qs[i] & 15];
        o[i + 16] = d * kvalues_iq4nl[blk->qs[i] >> 4];
    }
}

// ---------------------------------------------------------------- MoE glue
// Weighted sum of the k expert outputs plus the gated shared expert:
//   y = sum_e w_e * out_e + sigmoid(shared_gate) * shared
// outs: SCRATCH [k][n], weights: SCRATCH [k] (normalised softmax top-k)
struct MoECombineParams { uint n; uint k; };

kernel void moe_combine_f32(device const float *outs    [[buffer(0)]],
                            device const float *weights [[buffer(1)]],
                            device const float *shared  [[buffer(2)]],
                            device const float *sgate   [[buffer(3)]],
                            device float       *y       [[buffer(4)]],
                            constant MoECombineParams &p [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float acc = 0.0f;
    for (uint e = 0; e < p.k; ++e) acc += weights[e] * outs[e * p.n + i];
    y[i] = acc + shared[i] / (1.0f + exp(-sgate[0]));
}

// SwiGLU between gate/up and down projections: h = silu(gate) * up
kernel void swiglu_f32(device const float *gate [[buffer(0)]],
                       device const float *up   [[buffer(1)]],
                       device float       *h    [[buffer(2)]],
                       constant uint &n         [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float gv = gate[i];
    h[i] = gv / (1.0f + exp(-gv)) * up[i];
}

// ---------------------------------------------------------------- bandwidth
// Reads the whole buffer once with float4 loads; used by qbench to measure
// achievable GPU memory bandwidth (planner input ramBandwidth).
kernel void bandwidth_read(device const float4 *src [[buffer(0)]],
                           device float *sink        [[buffer(1)]],
                           constant uint &n4         [[buffer(2)]],
                           uint gid [[thread_position_in_grid]],
                           uint grid [[threads_per_grid]]) {
    float4 acc = 0.0f;
    for (uint i = gid; i < n4; i += grid) acc += src[i];
    if (acc.x == 1234.5f) sink[0] = acc.y;   // keeps the loads alive
}
