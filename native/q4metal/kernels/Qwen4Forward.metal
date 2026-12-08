// Elementwise / small kernels for the GPU-resident forward pass (decode and
// prefill ubatches). Mirrored the earlier Python engine (forward.py) op for op; the on-device check
// compares the two paths' logits. Residency: every buffer here is SCRATCH or
// STATE (resident); weights come through Qwen4MatVec.metal.

// y[r][i] = x[r][i] * rsqrt(mean(x[r]^2) + eps) * w[(r % w_rows) * n + i]
// Rows are strided (row r starts at x + r * in_stride, y + r * out_stride).
// mode 1 = L2 norm instead (x / sqrt(sum(x^2) + eps)), w ignored.
struct NormArgs { uint n; uint in_stride; uint out_stride; uint w_rows; float eps; uint mode; uint rows_per_group; uint group_stride_in; uint group_stride_out; };

kernel void norm_rows(device const float *x [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device float       *y [[buffer(2)]],
                      constant NormArgs &a  [[buffer(3)]],
                      uint r    [[threadgroup_position_in_grid]],
                      uint tid  [[thread_index_in_threadgroup]],
                      uint tpg  [[threads_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    // rows are grouped: row r = g * rows_per_group + k (e.g. token g, head k)
    const uint g = r / a.rows_per_group, k = r % a.rows_per_group;
    device const float *xr = x + size_t(g) * a.group_stride_in + size_t(k) * a.in_stride;
    device float *yr = y + size_t(g) * a.group_stride_out + size_t(k) * a.out_stride;
    float s = 0.0f;
    for (uint i = tid; i < a.n; i += tpg) { float v = xr[i]; s += v * v; }
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < (tpg + 31) / 32 ? part[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) part[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = part[0];
    if (a.mode == 1) {
        const float inv = rsqrt(tot + a.eps);
        for (uint i = tid; i < a.n; i += tpg) yr[i] = xr[i] * inv;
    } else {
        const float inv = rsqrt(tot / float(a.n) + a.eps);
        device const float *wr = w + (r % a.w_rows) * a.n;
        for (uint i = tid; i < a.n; i += tpg) yr[i] = xr[i] * inv * wr[i];
    }
}

// Hyper-connection low-rank step: lo = silu(li[:, :rank] * s), inj = li[:, rank:rank+hc] * s
struct HCLoArgs { uint rank; uint hc; uint li_stride; float s; };
kernel void hc_lo(device const float *li [[buffer(0)]],
                  device float *lo       [[buffer(1)]],
                  device float *inj      [[buffer(2)]],
                  constant HCLoArgs &a   [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, t = gid.y;
    if (j < a.rank) {
        const float v = li[t * a.li_stride + j] * a.s;
        lo[t * a.rank + j] = v / (1.0f + exp(-v));
    } else if (j < a.rank + a.hc) {
        inj[t * a.hc + (j - a.rank)] = li[t * a.li_stride + j] * a.s;
    }
}

// mixed[t][i] = (1/hc) * sum_s xn[t][s*n+i] * sigmoid(gate[t][s*n+i])
struct HCMixArgs { uint n; uint hc; };
kernel void hc_finish(device const float *xn   [[buffer(0)]],
                      device const float *gate [[buffer(1)]],
                      device float *mixed      [[buffer(2)]],
                      constant HCMixArgs &a    [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= a.n) return;
    float acc = 0.0f;
    for (uint s = 0; s < a.hc; ++s) {
        const size_t o = size_t(t) * a.hc * a.n + s * a.n + i;
        acc += xn[o] / (1.0f + exp(-gate[o]));
    }
    mixed[size_t(t) * a.n + i] = acc / float(a.hc);
}

// res[t][s][i] += 2 * sigmoid(inj[t][s]) * out[t][i]
kernel void hc_combine(device float *res       [[buffer(0)]],
                       device const float *out [[buffer(1)]],
                       device const float *inj [[buffer(2)]],
                       constant HCMixArgs &a   [[buffer(3)]],
                       uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, s = gid.y, t = gid.z;
    if (i >= a.n) return;
    const float w = 2.0f / (1.0f + exp(-inj[t * a.hc + s]));
    res[(size_t(t) * a.hc + s) * a.n + i] += w * out[size_t(t) * a.n + i];
}

// Causal depthwise conv over time for the DeltaNet qkv channels, with the
// (kernel-1) previous inputs kept in `state`; output silu(conv). One thread
// per channel, sequential over the T tokens of the ubatch.
struct ConvArgs { uint ch; uint T; uint in_stride; uint K; uint snap; };
kernel void ssm_conv_silu(device const float *x  [[buffer(0)]],
                          device float *state    [[buffer(1)]],   // [K-1][ch]
                          device const float *w  [[buffer(2)]],   // [ch][K]
                          device float *y        [[buffer(3)]],   // [T][ch]
                          constant ConvArgs &a   [[buffer(4)]],
                          device float *snaps    [[buffer(5)]],   // [T][K-1][ch] when a.snap
                          uint c [[thread_position_in_grid]]) {
    if (c >= a.ch) return;
    float win[8];
    for (uint k = 0; k + 1 < a.K; ++k) win[k] = state[k * a.ch + c];
    for (uint t = 0; t < a.T; ++t) {
        win[a.K - 1] = x[size_t(t) * a.in_stride + c];
        float acc = 0.0f;
        for (uint k = 0; k < a.K; ++k) acc += w[c * a.K + k] * win[k];
        y[size_t(t) * a.ch + c] = acc / (1.0f + exp(-acc));
        for (uint k = 0; k + 1 < a.K; ++k) win[k] = win[k + 1];
        if (a.snap) for (uint k = 0; k + 1 < a.K; ++k) snaps[(size_t(t) * (a.K - 1) + k) * a.ch + c] = win[k];
    }
    for (uint k = 0; k + 1 < a.K; ++k) state[k * a.ch + c] = win[k];
}

// beta = sigmoid(ba[t][h]); g = softplus(ba[t][nv+h] + dt_bias[h]) * ssm_a[h]
struct GdnPrepArgs { uint nv; };
kernel void gdn_prep(device const float *ba  [[buffer(0)]],
                     device const float *dtb [[buffer(1)]],
                     device const float *sa  [[buffer(2)]],
                     device float *g         [[buffer(3)]],
                     device float *beta      [[buffer(4)]],
                     constant GdnPrepArgs &a [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.x, t = gid.y;
    if (h >= a.nv) return;
    const float b = ba[t * 2 * a.nv + h];
    const float al = ba[t * 2 * a.nv + a.nv + h] + dtb[h];
    const float sp = al > 20.0f ? al : log(1.0f + exp(al));
    beta[t * a.nv + h] = 1.0f / (1.0f + exp(-b));
    g[t * a.nv + h] = sp * sa[h];
}

// Gated delta rule over T tokens (sequential), state in place.
// conv: [T][ch] with q at 0, k at nk*S, v at 2*nk*S. V head h reads q/k head h % nk.
// Threadgroup per V head, S threads (thread j owns column j of the state).
struct GdnArgs { uint S; uint nk; uint nv; uint T; uint ch; float scale; uint snap; };
kernel void gdn_steps(device float *state      [[buffer(0)]],   // [nv][S(i)][S(j)], S_h[i][j]
                      device const float *conv [[buffer(1)]],
                      device const float *g    [[buffer(2)]],
                      device const float *beta [[buffer(3)]],
                      device float *out        [[buffer(4)]],   // [T][nv][S]
                      constant GdnArgs &a      [[buffer(5)]],
                      device float *snaps      [[buffer(6)]],   // [T][nv][S][S] when a.snap (speculative verify)
                      uint h [[threadgroup_position_in_grid]],
                      uint j [[thread_position_in_threadgroup]]) {
    threadgroup float kq[2 * 256];
    const uint S = a.S;
    device float *Sh = state + size_t(h) * S * S;
    // snap bit 0: write per-token snapshots; bit 1: V head h reads q/k head h / (nv/nk) (contiguous
    // groups) instead of h % nk (tiled)
    const uint qh = ((a.snap & 2u) ? h / (a.nv / a.nk) : h % a.nk) * S;
    for (uint t = 0; t < a.T; ++t) {
        device const float *row = conv + size_t(t) * a.ch;
        kq[j] = row[a.nk * S + qh + j];          // k
        kq[S + j] = row[qh + j];                 // q
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay = exp(g[t * a.nv + h]);
        float sum = 0.0f;
        for (uint i = 0; i < S; ++i) { const float v = Sh[i * S + j] * decay; Sh[i * S + j] = v; sum += v * kq[i]; }
        const float delta = (row[2 * a.nk * S + h * S + j] - sum) * beta[t * a.nv + h];
        float o = 0.0f;
        device float *sn = snaps + (size_t(t) * a.nv + h) * S * S;
        for (uint i = 0; i < S; ++i) {
            const float v = Sh[i * S + j] + kq[i] * delta;
            Sh[i * S + j] = v;
            o += v * kq[S + i];
            if (a.snap & 1u) sn[i * S + j] = v;
        }
        out[(size_t(t) * a.nv + h) * S + j] = o * a.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// y[t][h][i] = rms(o[t][h]) * w[i] * sigmoid(z[t][h*S+i]); z read with stride
struct NormGatedArgs { uint S; uint nv; uint z_stride; uint z_off; float eps; };
kernel void norm_gated(device const float *o [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device const float *z [[buffer(2)]],
                       device float *y       [[buffer(3)]],
                       constant NormGatedArgs &a [[buffer(4)]],
                       uint r    [[threadgroup_position_in_grid]],
                       uint i    [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint t = r / a.nv, h = r % a.nv;
    const float v = o[size_t(r) * a.S + i];
    float s = simd_sum(v * v);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < (a.S + 31) / 32; ++k) tot += part[k];
    const float zz = z[size_t(t) * a.z_stride + a.z_off + h * a.S + i];
    y[size_t(r) * a.S + i] = v * rsqrt(tot / float(a.S) + a.eps) * w[i] / (1.0f + exp(-zz));
}

// Qwen3.5 GDN output gate: silu(z) instead of Qwen4's sigmoid(z) (llama.cpp qwen4exp.cpp build_norm_gated)
kernel void norm_gated_silu(device const float *o [[buffer(0)]],
                       device const float *w [[buffer(1)]],
                       device const float *z [[buffer(2)]],
                       device float *y       [[buffer(3)]],
                       constant NormGatedArgs &a [[buffer(4)]],
                       uint r    [[threadgroup_position_in_grid]],
                       uint i    [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint t = r / a.nv, h = r % a.nv;
    const float v = o[size_t(r) * a.S + i];
    float s = simd_sum(v * v);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < (a.S + 31) / 32; ++k) tot += part[k];
    const float zz = z[size_t(t) * a.z_stride + a.z_off + h * a.S + i];
    y[size_t(r) * a.S + i] = v * rsqrt(tot / float(a.S) + a.eps) * w[i] * zz / (1.0f + exp(-zz));
}

// RMS-norm each head then NEOX-rotate its first n_rot dims (IMRoPE with equal
// t/h/w positions). Row r = token t * heads + head; input stride per head
// `in_stride`, per token `tok_in`; writes y[t][head][hd] at y + out_base_tok*... .
struct RopeArgs { uint hd; uint heads; uint in_stride; uint tok_in; uint tok_out; uint n_rot; uint pos0; float base; float eps; };
kernel void norm_rope(device const float *x [[buffer(0)]],
                      device const float *w [[buffer(1)]],
                      device float *y       [[buffer(2)]],
                      constant RopeArgs &a  [[buffer(3)]],
                      uint r    [[threadgroup_position_in_grid]],
                      uint i    [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    threadgroup float nx[256];
    const uint t = r / a.heads, hh = r % a.heads;
    device const float *xr = x + size_t(t) * a.tok_in + hh * a.in_stride;
    const float v = xr[i];
    float s = simd_sum(v * v);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < (a.hd + 31) / 32; ++k) tot += part[k];
    nx[i] = v * rsqrt(tot / float(a.hd) + a.eps) * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float outv = nx[i];
    const uint half_rot = a.n_rot / 2;
    if (i < a.n_rot) {
        const uint k = i % half_rot;
        const float ang = float(a.pos0 + t) * pow(a.base, -2.0f * float(k) / float(a.n_rot));
        const float c = cos(ang), sn = sin(ang);
        outv = i < half_rot ? nx[i] * c - nx[i + half_rot] * sn : nx[i - half_rot] * sn + nx[i] * c;
    }
    y[size_t(t) * a.tok_out + hh * a.hd + i] = outv;
}

// Causal GQA attention for T new queries at positions pos0..pos0+T-1 over the
// cache [ctx][nkv][hd]; one simdgroup per (query head, token). n_keys <= 2048.
struct AttnArgs { uint hd; uint nh; uint nkv; uint pos0; float scale; };
kernel void attn_causal(device const float *q  [[buffer(0)]],   // [T][nh][hd]
                        device const float *kc [[buffer(1)]],
                        device const float *vc [[buffer(2)]],
                        device float *out      [[buffer(3)]],   // [T][nh][hd]
                        constant AttnArgs &a   [[buffer(4)]],
                        uint2 tg  [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sc[2048];
    const uint h = tg.x, t = tg.y;
    const uint kvh = h / (a.nh / a.nkv);
    const uint n = a.pos0 + t + 1;
    device const float *qr = q + (size_t(t) * a.nh + h) * a.hd;
    float mx = -INFINITY;
    for (uint jj = 0; jj < n; ++jj) {
        device const float *kr = kc + (size_t(jj) * a.nkv + kvh) * a.hd;
        float d = 0.0f;
        for (uint e = lane; e < a.hd; e += 32) d += qr[e] * kr[e];
        d = simd_sum(d) * a.scale;
        if (lane == 0) sc[jj] = d;
        mx = max(mx, d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0.0f;
    for (uint jj = lane; jj < n; jj += 32) { const float p = exp(sc[jj] - mx); sc[jj] = p; den += p; }
    den = simd_sum(den);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < a.hd; e += 32) {
        float acc = 0.0f;
        for (uint jj = 0; jj < n; ++jj) acc += sc[jj] * vc[(size_t(jj) * a.nkv + kvh) * a.hd + e];
        out[(size_t(t) * a.nh + h) * a.hd + e] = acc / den;
    }
}

// out[t][h*hd+e] *= sigmoid(qf[t][h*2hd + hd + e])  (gate interleaved after each query head)
struct GateArgs { uint hd; uint nh; };
kernel void attn_gate(device float *o        [[buffer(0)]],
                      device const float *qf [[buffer(1)]],
                      constant GateArgs &a   [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint idx = gid.x, t = gid.y;
    if (idx >= a.nh * a.hd) return;
    const uint h = idx / a.hd, e = idx % a.hd;
    const float gt = qf[size_t(t) * a.nh * 2 * a.hd + h * 2 * a.hd + a.hd + e];
    o[size_t(t) * a.nh * a.hd + idx] /= (1.0f + exp(-gt));
}

// h = silu(g) * u over flat arrays
kernel void swiglu2(device const float *g [[buffer(0)]],
                    device const float *u [[buffer(1)]],
                    device float *h       [[buffer(2)]],
                    constant uint &n      [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float gv = g[i];
    h[i] = gv / (1.0f + exp(-gv)) * u[i];
}

// y[t][i] = sum_k w[t][k] * D[ridx[t][k]][i] + sigmoid(sg[t]) * sh[t][i]
struct CombineArgs { uint n; uint k; };
kernel void moe_combine_idx(device const float *D    [[buffer(0)]],
                            device const float *w    [[buffer(1)]],
                            device const uint  *ridx [[buffer(2)]],
                            device const float *sh   [[buffer(3)]],
                            device const float *sg   [[buffer(4)]],
                            device float *y          [[buffer(5)]],
                            constant CombineArgs &a  [[buffer(6)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= a.n) return;
    float acc = 0.0f;
    for (uint kk = 0; kk < a.k; ++kk) acc += w[t * a.k + kk] * D[size_t(ridx[t * a.k + kk]) * a.n + i];
    y[size_t(t) * a.n + i] = acc + sh[size_t(t) * a.n + i] / (1.0f + exp(-sg[t]));
}

// Causal GQA attention, parallel over keys: one threadgroup of `hd` threads per
// (query head, token). Phase 1: thread j scores keys j, j+hd, ...; phase 2:
// softmax with threadgroup reductions; phase 3: thread d accumulates value dim d.
kernel void attn_causal2(device const float *q  [[buffer(0)]],
                         device const float *kc [[buffer(1)]],
                         device const float *vc [[buffer(2)]],
                         device float *out      [[buffer(3)]],
                         constant AttnArgs &a   [[buffer(4)]],
                         uint2 tg   [[threadgroup_position_in_grid]],
                         uint  tid  [[thread_index_in_threadgroup]],
                         uint  lane [[thread_index_in_simdgroup]],
                         uint  sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[2048];
    threadgroup float qs[256];
    threadgroup float red[8];
    const uint h = tg.x, t = tg.y, hd = a.hd;
    const uint kvh = h / (a.nh / a.nkv);
    const uint n = a.pos0 + t + 1;
    qs[tid] = q[(size_t(t) * a.nh + h) * hd + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = tid; j < n; j += hd) {
        device const float4 *k4 = (device const float4 *)(kc + (size_t(j) * a.nkv + kvh) * hd);
        threadgroup const float4 *q4 = (threadgroup const float4 *)qs;
        float d = 0.0f;
        for (uint e = 0; e < hd / 4; ++e) d += dot(q4[e], k4[e]);
        d *= a.scale;
        sc[j] = d;
        mx = max(mx, d);
    }
    mx = simd_max(mx);
    if (lane == 0) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (uint k = 1; k < hd / 32; ++k) mx = max(mx, red[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0.0f;
    for (uint j = tid; j < n; j += hd) { const float p = exp(sc[j] - mx); sc[j] = p; den += p; }
    den = simd_sum(den);
    if (lane == 0) red[sg] = den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    den = 0.0f;
    for (uint k = 0; k < hd / 32; ++k) den += red[k];
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) acc += sc[j] * vc[(size_t(j) * a.nkv + kvh) * hd + tid];
    out[(size_t(t) * a.nh + h) * hd + tid] = acc / den;
}

// dst[i] = src[i] (float4), used to roll recurrent states back to a snapshot
kernel void copy4(device const float4 *src [[buffer(0)]],
                  device float4 *dst       [[buffer(1)]],
                  constant uint &n4        [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = src[i];
}

// res[i] += x[i] (plain residual add, dense models)
kernel void add_rows(device float *res       [[buffer(0)]],
                     device const float *x   [[buffer(1)]],
                     constant uint &n        [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) res[i] += x[i];
}
