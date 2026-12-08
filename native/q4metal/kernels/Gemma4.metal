// Gemma 4 kernels (also NVIDIA Nemotron 3.5 Bolt, which uses the Gemma 4 architecture).
// Head sizes up to 512, NEOX RoPE with optional proportional frequency factors, sliding-window
// attention, GELU (tanh) gating, per-layer-embedding gate, layer scale, final logit softcap.
// Ported op for op from llama.cpp src/models/gemma4.cpp.

inline float gelu_tanh(float x) {  // ggml_gelu
    return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// y = rope(rms_norm(x) * w) per head. use_w = 0: plain rms_norm (Gemma's V norm); n_rot = 0: no RoPE.
// NEOX pairs (i, i + n_rot/2); theta = pos * base^(-2k/n_rot) / ff[k] when use_ff.
struct RopeGArgs { uint hd; uint heads; uint in_stride; uint tok_in; uint tok_out; uint n_rot; uint pos0; float base; float eps; uint use_w; uint use_ff; };
kernel void norm_rope_g(device const float *x  [[buffer(0)]],
                        device const float *w  [[buffer(1)]],
                        device float *y        [[buffer(2)]],
                        constant RopeGArgs &a  [[buffer(3)]],
                        device const float *ff [[buffer(4)]],
                        uint r    [[threadgroup_position_in_grid]],
                        uint i    [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[16];
    threadgroup float nx[512];
    const uint t = r / a.heads, hh = r % a.heads;
    device const float *xr = x + size_t(t) * a.tok_in + hh * a.in_stride;
    const float v = xr[i];
    const float s = simd_sum(v * v);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < (a.hd + 31) / 32; ++k) tot += part[k];
    nx[i] = v * rsqrt(tot / float(a.hd) + a.eps) * (a.use_w ? w[i] : 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float outv = nx[i];
    if (i < a.n_rot) {
        const uint half_rot = a.n_rot / 2;
        const uint k = i % half_rot;
        float theta = float(a.pos0 + t) * pow(a.base, -2.0f * float(k) / float(a.n_rot));
        if (a.use_ff) theta /= ff[k];
        const float c = precise::cos(theta), sn = precise::sin(theta);
        outv = i < half_rot ? nx[i] * c - nx[i + half_rot] * sn : nx[i - half_rot] * sn + nx[i] * c;
    }
    y[size_t(t) * a.tok_out + hh * a.hd + i] = outv;
}

// Causal attention over the KV cache [pos][nkv][hd], parallel over keys, hd threads per (head, token).
// window > 0: only the last `window` positions are visible (llama.cpp LLAMA_SWA_TYPE_STANDARD).
struct AttnWArgs { uint hd; uint nh; uint nkv; uint pos0; float scale; uint window; };
kernel void attn_win(device const float *q  [[buffer(0)]],
                     device const float *kc [[buffer(1)]],
                     device const float *vc [[buffer(2)]],
                     device float *out      [[buffer(3)]],
                     constant AttnWArgs &a  [[buffer(4)]],
                     uint2 tg   [[threadgroup_position_in_grid]],
                     uint  tid  [[thread_index_in_threadgroup]],
                     uint  lane [[thread_index_in_simdgroup]],
                     uint  sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[2048];
    threadgroup float qs[512];
    threadgroup float red[16];
    const uint h = tg.x, t = tg.y, hd = a.hd, nsg = hd / 32;
    const uint kvh = h / (a.nh / a.nkv);
    const uint n = a.pos0 + t + 1;
    const uint j0 = (a.window > 0 && n > a.window) ? n - a.window : 0;
    qs[tid] = q[(size_t(t) * a.nh + h) * hd + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = j0 + tid; j < n; j += hd) {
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
    for (uint k = 1; k < nsg; ++k) mx = max(mx, red[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0.0f;
    for (uint j = j0 + tid; j < n; j += hd) { const float p = exp(sc[j] - mx); sc[j] = p; den += p; }
    den = simd_sum(den);
    if (lane == 0) red[sg] = den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    den = 0.0f;
    for (uint k = 0; k < nsg; ++k) den += red[k];
    float acc = 0.0f;
    for (uint j = j0; j < n; ++j) acc += sc[j] * vc[(size_t(j) * a.nkv + kvh) * hd + tid];
    out[(size_t(t) * a.nh + h) * hd + tid] = acc / den;
}

// h = gelu(g) * u  (Gemma FFN, LLM_FFN_GELU + LLM_FFN_PAR)
kernel void geglu(device const float *g [[buffer(0)]],
                  device const float *u [[buffer(1)]],
                  device float *h       [[buffer(2)]],
                  constant uint &n      [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < n) h[i] = gelu_tanh(g[i]) * u[i];
}

// Per-layer embedding gate: x[t][j] = gelu(x[t][j]) * pl[t * stride + off + j]
struct GeluMulArgs { uint per_tok; uint stride; uint off; uint total; };
kernel void gelu_mul(device float *x            [[buffer(0)]],
                     device const float *pl     [[buffer(1)]],
                     constant GeluMulArgs &a    [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= a.total) return;
    const uint t = i / a.per_tok, j = i % a.per_tok;
    x[i] = gelu_tanh(x[i]) * pl[size_t(t) * a.stride + a.off + j];
}

// x[i] *= s[0]  (layer_output_scale)
kernel void scale_by(device float *x        [[buffer(0)]],
                     device const float *s  [[buffer(1)]],
                     constant uint &n       [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] *= s[0];
}

// x = cap * tanh(x / cap)  (final_logit_softcapping)
struct SoftcapArgs { uint n; float cap; };
kernel void softcap(device float *x          [[buffer(0)]],
                    constant SoftcapArgs &a  [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < a.n) x[i] = a.cap * precise::tanh(x[i] / a.cap);
}
