// Quantized matrix x vector(s) for every weight type in the UD-IQ1_* quants.
// Compiled at runtime together with Qwen4QuantTables.metal (prepend it).
//
//   Y[t][row] = sum_c W[row][c] * X[t][c]      for t in [t0, t0 + 8)
//
// W: one row = `row_bytes` bytes of ggml blocks (RESIDENT for dense layers,
//    STREAMED staging slot for routed experts). X: SCRATCH [n][cols] f32.
// Grid: (rows, ceil(n / 8)) threadgroups of 32 threads (one simdgroup per row);
// each lane decodes 32-value chunks c = lane, lane + 32, ... once and dots
// them with up to 8 token vectors (prefill reuse).
// Decoding follows gguf-py's dequantize_blocks (see engine/ggufq/quants.py),
// which the on-device check compares against row by row.

struct MVArgs { uint rows; uint cols; uint row_bytes; uint n; };

inline float h16(device const uchar *p) { return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8)))); }
inline uint ld16(device const uchar *p) { return uint(p[0]) | uint(p[1]) << 8; }
inline uint ld32(device const uchar *p) { return uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16 | uint(p[3]) << 24; }
inline float gu8(ulong g, uint k) { return float(uint(g >> (8 * k)) & 0xffu); }
inline float gs8(ulong g, uint k) { return float(as_type<char>(uchar(uint(g >> (8 * k)) & 0xffu))); }

// ---- 32-value chunk decoders: chunk s of a row ----
inline void dq_f32(device const uchar *w, uint s, thread float *v) {
    device const float *f = (device const float *)w + s * 32;
    for (uint j = 0; j < 32; ++j) v[j] = f[j];
}
inline void dq_f16(device const uchar *w, uint s, thread float *v) {
    for (uint j = 0; j < 32; ++j) v[j] = h16(w + 2 * (s * 32 + j));
}
inline void dq_bf16(device const uchar *w, uint s, thread float *v) {
    for (uint j = 0; j < 32; ++j) v[j] = as_type<float>(ld16(w + 2 * (s * 32 + j)) << 16);
}
inline void dq_q8_0(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + s * 34;
    const float d = h16(b);
    for (uint j = 0; j < 32; ++j) v[j] = d * float(as_type<char>(b[2 + j]));
}
constant float kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline void dq_iq4_nl(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + s * 18;
    const float d = h16(b);
    for (uint j = 0; j < 16; ++j) { v[j] = d * kv_iq4nl[b[2 + j] & 15]; v[j + 16] = d * kv_iq4nl[b[2 + j] >> 4]; }
}
inline void scale_min_k4(uint j, device const uchar *q, thread float &sc, thread float &m) {
    if (j < 4) { sc = float(q[j] & 63); m = float(q[j + 4] & 63); }
    else { sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}
inline void dq_q4_K(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 144;
    const uint j = s % 8;
    float sc, m; scale_min_k4(j, b + 4, sc, m);
    const float d = h16(b) * sc, dm = h16(b + 2) * m;
    device const uchar *q = b + 16 + 32 * (j / 2);
    const uint sh = (j & 1) * 4;
    for (uint l = 0; l < 32; ++l) v[l] = d * float((q[l] >> sh) & 15) - dm;
}
inline void dq_q5_K(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 176;
    const uint j = s % 8;
    float sc, m; scale_min_k4(j, b + 4, sc, m);
    const float d = h16(b) * sc, dm = h16(b + 2) * m;
    device const uchar *qh = b + 16;
    device const uchar *q = b + 48 + 32 * (j / 2);
    const uint sh = (j & 1) * 4;
    for (uint l = 0; l < 32; ++l) v[l] = d * float(((q[l] >> sh) & 15) | (((qh[l] >> j) & 1) << 4)) - dm;
}
inline void dq_q6_K(device const uchar *w, uint s, thread float *v) {
    // 256 values / 210 bytes: ql[128] low nibbles, qh[64] high 2 bits, scales[16] int8, d (f16) at 208
    device const uchar *b = w + (s / 8) * 210;
    const uint j = s % 8, n = j / 4, qq = j % 4;
    device const uchar *ql = b + 64 * n + 32 * (qq & 1);
    device const uchar *qh = b + 128 + 32 * n;
    device const uchar *sc = b + 192 + 8 * n + 2 * qq;
    const float d = h16(b + 208);
    const uint sl = (qq >> 1) * 4, shh = 2 * qq;
    for (uint l = 0; l < 32; ++l) {
        const int q = int(((ql[l] >> sl) & 15) | (((qh[l] >> shh) & 3) << 4)) - 32;
        v[l] = d * float(as_type<char>(sc[l / 16])) * float(q);
    }
}
inline void dq_iq2_xxs(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 66;
    device const uchar *q = b + 2 + 8 * (s % 8);
    const uint aux1 = ld32(q + 4);
    const float db = h16(b) * (0.5f + float(aux1 >> 28)) * 0.25f;
    for (uint l = 0; l < 4; ++l) {
        const ulong g = iq2xxs_grid[q[l]];
        const uint sg = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
        for (uint k = 0; k < 8; ++k) v[8 * l + k] = db * gu8(g, k) * (((sg >> k) & 1) ? -1.0f : 1.0f);
    }
}
inline void dq_iq2_xs(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 74;
    const uint ib = s % 8;
    const float d = h16(b);
    const uint scb = b[66 + ib];
    for (uint l = 0; l < 4; ++l) {
        const uint q16 = ld16(b + 2 + 2 * (4 * ib + l));
        const ulong g = iq2xs_grid[q16 & 511];
        const uint sg = ksigns_iq2xs[q16 >> 9];
        const float db = d * (0.5f + float(l < 2 ? (scb & 15) : (scb >> 4))) * 0.25f;
        for (uint k = 0; k < 8; ++k) v[8 * l + k] = db * gu8(g, k) * (((sg >> k) & 1) ? -1.0f : 1.0f);
    }
}
inline void dq_iq2_s(device const uchar *w, uint s, thread float *v) {
    // block: d f16 | qs[32] grid low bits | signs[32] | qh[8] (2 bits per group) | scales[8] (nibble per 16 values)
    device const uchar *b = w + (s / 8) * 82;
    const uint ib = s % 8;
    const float d = h16(b);
    const uint qh = b[66 + ib], scb = b[74 + ib];
    for (uint l = 0; l < 4; ++l) {
        const uint gi = 4 * ib + l;
        const ulong g = iq2s_grid[uint(b[2 + gi]) | (((qh >> (2 * l)) & 3) << 8)];
        const uint sg = b[34 + gi];
        const float db = d * (0.5f + float(l < 2 ? (scb & 15) : (scb >> 4))) * 0.25f;
        for (uint k = 0; k < 8; ++k) v[8 * l + k] = db * gu8(g, k) * (((sg >> k) & 1) ? -1.0f : 1.0f);
    }
}
inline void dq_iq1_s(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 50;
    const uint ib = s % 8;
    const uint qh = ld16(b + 34 + 2 * ib);
    const float dl = h16(b) * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
    for (uint l = 0; l < 4; ++l) {
        const ulong g = iq1s_grid[uint(b[2 + 4 * ib + l]) | (((qh >> (3 * l)) & 7) << 8)];
        for (uint k = 0; k < 8; ++k) v[8 * l + k] = dl * (gs8(g, k) + delta);
    }
}
inline void dq_iq1_m(device const uchar *w, uint s, thread float *v) {
    device const uchar *b = w + (s / 8) * 56;
    const uint ib = s % 8;
    const uint s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
    const ushort dbits = ushort((s0 >> 12) | ((s1 & 0xF000) >> 8) | ((s2 & 0xF000) >> 4) | (s3 & 0xF000));
    const float d = float(as_type<half>(dbits));
    for (uint l = 0; l < 4; ++l) {
        const uint gi = 4 * ib + l;
        const uint si = 2 * ib + l / 2;
        const uint scl = (ld16(b + 48 + 2 * (si / 4)) >> (3 * (si % 4))) & 7;
        const float dl = d * float(2 * scl + 1);
        const uint qhb = b[32 + gi / 2];
        const uint nib = (gi & 1) ? (qhb >> 4) : (qhb & 15);
        const ulong g = iq1s_grid[uint(b[gi]) | ((nib & 7) << 8)];
        const float delta = (nib & 8) ? -0.125f : 0.125f;
        for (uint k = 0; k < 8; ++k) v[8 * l + k] = dl * (gs8(g, k) + delta);
    }
}

#define QWEN4_MV_KERNEL(NAME, DQ)                                                              \
kernel void NAME(device const uchar *W [[buffer(0)]],                                          \
                 device const float *X [[buffer(1)]],                                          \
                 device float       *Y [[buffer(2)]],                                          \
                 constant MVArgs &a    [[buffer(3)]],                                          \
                 uint2 tg   [[threadgroup_position_in_grid]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                   \
    const uint row = tg.x;                                                                     \
    if (row >= a.rows) return;                                                                 \
    const uint t0 = tg.y * 8;                                                                  \
    const uint nt = min(8u, a.n - t0);                                                         \
    device const uchar *wr = W + size_t(row) * a.row_bytes;                                    \
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};                                                   \
    float v[32];                                                                               \
    const uint nchunk = a.cols / 32;                                                           \
    for (uint s = lane; s < nchunk; s += 32) {                                                 \
        DQ(wr, s, v);                                                                          \
        for (uint t = 0; t < nt; ++t) {                                                        \
            device const float *x = X + size_t(t0 + t) * a.cols + s * 32;                      \
            float dsum = 0.0f;                                                                 \
            for (uint j = 0; j < 32; ++j) dsum += v[j] * x[j];                                 \
            acc[t] += dsum;                                                                    \
        }                                                                                      \
    }                                                                                          \
    for (uint t = 0; t < 8; ++t) {                                                             \
        const float r = simd_sum(acc[t]);                                                      \
        if (lane == 0 && t < nt) Y[size_t(t0 + t) * a.rows + row] = r;                         \
    }                                                                                          \
}

QWEN4_MV_KERNEL(mv_f32, dq_f32)
QWEN4_MV_KERNEL(mv_f16, dq_f16)
QWEN4_MV_KERNEL(mv_bf16, dq_bf16)
QWEN4_MV_KERNEL(mv_q8_0, dq_q8_0)
QWEN4_MV_KERNEL(mv_iq4_nl, dq_iq4_nl)
QWEN4_MV_KERNEL(mv_q4_K, dq_q4_K)
QWEN4_MV_KERNEL(mv_q5_K, dq_q5_K)
QWEN4_MV_KERNEL(mv_iq2_xxs, dq_iq2_xxs)
QWEN4_MV_KERNEL(mv_iq2_xs, dq_iq2_xs)
QWEN4_MV_KERNEL(mv_iq2_s, dq_iq2_s)
QWEN4_MV_KERNEL(mv_iq1_s, dq_iq1_s)
QWEN4_MV_KERNEL(mv_iq1_m, dq_iq1_m)

// ---- mvg: general mat-vec. Handles
//   * several matrices in one dispatch (grid y): matrix e lives at W + offs[e]
//     (routed experts: gate+up of 8 experts = 16 matrices, or 8 downs),
//     reads X + e * x_stride and writes Y + e * y_stride;
//   * narrow rows: `lanes` lanes per row (power of two <= 32) so a 256-column
//     row uses 8 lanes and a simdgroup computes 4 rows at once;
//   * up to 8 tokens per threadgroup (grid z), weights decoded once.
// Grid: (ceil(rows / (4 * 32 / lanes)), n_mat, ceil(n / 8)) threadgroups of 128 threads.
struct MVGArgs { uint rows; uint cols; uint row_bytes; uint n; uint x_stride; uint y_stride; uint lanes; uint x_tok; uint y_tok; };

#define QWEN4_MVG_KERNEL(NAME, DQ)                                                             \
kernel void NAME(device const uchar *W   [[buffer(0)]],                                        \
                 device const float *X   [[buffer(1)]],                                        \
                 device float       *Y   [[buffer(2)]],                                        \
                 constant MVGArgs &a     [[buffer(3)]],                                        \
                 device const uint *offs [[buffer(4)]],                                        \
                 uint3 tg   [[threadgroup_position_in_grid]],                                  \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                \
                 uint  lane [[thread_index_in_simdgroup]]) {                                   \
    const uint L = a.lanes, R = 32 / L;                                                        \
    const uint row = (tg.x * 4 + sg) * R + lane / L;                                           \
    const uint c0 = lane % L;                                                                  \
    const uint e = tg.y;                                                                       \
    const uint t0 = tg.z * 8;                                                                  \
    const uint nt = min(8u, a.n - t0);                                                         \
    const bool live = row < a.rows;                                                            \
    device const uchar *wr = W + offs[e] + size_t(live ? row : 0) * a.row_bytes;              \
    device const float *xe = X + size_t(e) * a.x_stride;                                       \
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};                                                   \
    float v[32];                                                                               \
    const uint nchunk = a.cols / 32;                                                           \
    if (live) {                                                                                \
        for (uint s = c0; s < nchunk; s += L) {                                                \
            DQ(wr, s, v);                                                                      \
            for (uint t = 0; t < nt; ++t) {                                                    \
                device const float4 *x4 = (device const float4 *)(xe + size_t(t0 + t) * a.x_tok + s * 32); \
                float d = 0.0f;                                                                \
                for (uint j = 0; j < 8; ++j) {                                                 \
                    const float4 xv = x4[j];                                                   \
                    d += v[4*j] * xv.x + v[4*j+1] * xv.y + v[4*j+2] * xv.z + v[4*j+3] * xv.w;  \
                }                                                                              \
                acc[t] += d;                                                                   \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
    for (uint t = 0; t < 8; ++t) {                                                             \
        float r = acc[t];                                                                      \
        for (uint off = L / 2; off > 0; off >>= 1) r += simd_shuffle_xor(r, off);              \
        if (live && c0 == 0 && t < nt) Y[size_t(e) * a.y_stride + size_t(t0 + t) * a.y_tok + row] = r; \
    }                                                                                          \
}

QWEN4_MVG_KERNEL(mvg_f32, dq_f32)
QWEN4_MVG_KERNEL(mvg_f16, dq_f16)
QWEN4_MVG_KERNEL(mvg_bf16, dq_bf16)
QWEN4_MVG_KERNEL(mvg_q8_0, dq_q8_0)
QWEN4_MVG_KERNEL(mvg_iq4_nl, dq_iq4_nl)
QWEN4_MVG_KERNEL(mvg_q4_K, dq_q4_K)
QWEN4_MVG_KERNEL(mvg_q5_K, dq_q5_K)
QWEN4_MVG_KERNEL(mvg_q6_K, dq_q6_K)
QWEN4_MVG_KERNEL(mvg_iq2_xxs, dq_iq2_xxs)
QWEN4_MVG_KERNEL(mvg_iq2_xs, dq_iq2_xs)
QWEN4_MVG_KERNEL(mvg_iq2_s, dq_iq2_s)
QWEN4_MVG_KERNEL(mvg_iq1_s, dq_iq1_s)
QWEN4_MVG_KERNEL(mvg_iq1_m, dq_iq1_m)

// ---- mvgN: mvg with the token tile NT fixed at compile time (1, 2, 4, 8). The accumulators stay in
// registers and the token loop unrolls; a runtime-indexed acc[8] spilled and made T>1 compute-bound.
#define QWEN4_MVGN_KERNEL(NAME, DQ, NT)                                                        \
kernel void NAME(device const uchar *W   [[buffer(0)]],                                        \
                 device const float *X   [[buffer(1)]],                                        \
                 device float       *Y   [[buffer(2)]],                                        \
                 constant MVGArgs &a     [[buffer(3)]],                                        \
                 device const uint *offs [[buffer(4)]],                                        \
                 uint3 tg   [[threadgroup_position_in_grid]],                                  \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                \
                 uint  lane [[thread_index_in_simdgroup]]) {                                   \
    const uint L = a.lanes, R = 32 / L;                                                        \
    const uint row = (tg.x * 4 + sg) * R + lane / L;                                           \
    const uint c0 = lane % L;                                                                  \
    const uint e = tg.y;                                                                       \
    const uint t0 = tg.z * NT;                                                                 \
    const uint nt = min(uint(NT), a.n - t0);                                                   \
    const bool live = row < a.rows;                                                            \
    device const uchar *wr = W + offs[e] + size_t(live ? row : 0) * a.row_bytes;              \
    device const float *xe = X + size_t(e) * a.x_stride + size_t(t0) * a.x_tok;                \
    float acc[NT];                                                                             \
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;                                               \
    float v[32];                                                                               \
    const uint nchunk = a.cols / 32;                                                           \
    if (live) {                                                                                \
        for (uint s = c0; s < nchunk; s += L) {                                                \
            DQ(wr, s, v);                                                                      \
            for (uint t = 0; t < NT; ++t) {                                                    \
                if (t < nt) {                                                                  \
                    device const float4 *x4 = (device const float4 *)(xe + size_t(t) * a.x_tok + s * 32); \
                    float d = 0.0f;                                                            \
                    for (uint j = 0; j < 8; ++j) {                                             \
                        const float4 xv = x4[j];                                               \
                        d += v[4*j] * xv.x + v[4*j+1] * xv.y + v[4*j+2] * xv.z + v[4*j+3] * xv.w; \
                    }                                                                          \
                    acc[t] += d;                                                               \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
    for (uint t = 0; t < NT; ++t) {                                                            \
        float r = acc[t];                                                                      \
        for (uint off = L / 2; off > 0; off >>= 1) r += simd_shuffle_xor(r, off);              \
        if (live && c0 == 0 && t < nt) Y[size_t(e) * a.y_stride + size_t(t0 + t) * a.y_tok + row] = r; \
    }                                                                                          \
}

QWEN4_MVGN_KERNEL(mvg1_f32, dq_f32, 1)
QWEN4_MVGN_KERNEL(mvg1_f16, dq_f16, 1)
QWEN4_MVGN_KERNEL(mvg1_bf16, dq_bf16, 1)
QWEN4_MVGN_KERNEL(mvg1_q8_0, dq_q8_0, 1)
QWEN4_MVGN_KERNEL(mvg1_iq4_nl, dq_iq4_nl, 1)
QWEN4_MVGN_KERNEL(mvg1_q4_K, dq_q4_K, 1)
QWEN4_MVGN_KERNEL(mvg1_q5_K, dq_q5_K, 1)
QWEN4_MVGN_KERNEL(mvg1_q6_K, dq_q6_K, 1)
QWEN4_MVGN_KERNEL(mvg1_iq2_xxs, dq_iq2_xxs, 1)
QWEN4_MVGN_KERNEL(mvg1_iq2_xs, dq_iq2_xs, 1)
QWEN4_MVGN_KERNEL(mvg1_iq2_s, dq_iq2_s, 1)
QWEN4_MVGN_KERNEL(mvg1_iq1_s, dq_iq1_s, 1)
QWEN4_MVGN_KERNEL(mvg1_iq1_m, dq_iq1_m, 1)
QWEN4_MVGN_KERNEL(mvg2_f32, dq_f32, 2)
QWEN4_MVGN_KERNEL(mvg2_f16, dq_f16, 2)
QWEN4_MVGN_KERNEL(mvg2_bf16, dq_bf16, 2)
QWEN4_MVGN_KERNEL(mvg2_q8_0, dq_q8_0, 2)
QWEN4_MVGN_KERNEL(mvg2_iq4_nl, dq_iq4_nl, 2)
QWEN4_MVGN_KERNEL(mvg2_q4_K, dq_q4_K, 2)
QWEN4_MVGN_KERNEL(mvg2_q5_K, dq_q5_K, 2)
QWEN4_MVGN_KERNEL(mvg2_q6_K, dq_q6_K, 2)
QWEN4_MVGN_KERNEL(mvg2_iq2_xxs, dq_iq2_xxs, 2)
QWEN4_MVGN_KERNEL(mvg2_iq2_xs, dq_iq2_xs, 2)
QWEN4_MVGN_KERNEL(mvg2_iq2_s, dq_iq2_s, 2)
QWEN4_MVGN_KERNEL(mvg2_iq1_s, dq_iq1_s, 2)
QWEN4_MVGN_KERNEL(mvg2_iq1_m, dq_iq1_m, 2)
QWEN4_MVGN_KERNEL(mvg4_f32, dq_f32, 4)
QWEN4_MVGN_KERNEL(mvg4_f16, dq_f16, 4)
QWEN4_MVGN_KERNEL(mvg4_bf16, dq_bf16, 4)
QWEN4_MVGN_KERNEL(mvg4_q8_0, dq_q8_0, 4)
QWEN4_MVGN_KERNEL(mvg4_iq4_nl, dq_iq4_nl, 4)
QWEN4_MVGN_KERNEL(mvg4_q4_K, dq_q4_K, 4)
QWEN4_MVGN_KERNEL(mvg4_q5_K, dq_q5_K, 4)
QWEN4_MVGN_KERNEL(mvg4_q6_K, dq_q6_K, 4)
QWEN4_MVGN_KERNEL(mvg4_iq2_xxs, dq_iq2_xxs, 4)
QWEN4_MVGN_KERNEL(mvg4_iq2_xs, dq_iq2_xs, 4)
QWEN4_MVGN_KERNEL(mvg4_iq2_s, dq_iq2_s, 4)
QWEN4_MVGN_KERNEL(mvg4_iq1_s, dq_iq1_s, 4)
QWEN4_MVGN_KERNEL(mvg4_iq1_m, dq_iq1_m, 4)
QWEN4_MVGN_KERNEL(mvg8_f32, dq_f32, 8)
QWEN4_MVGN_KERNEL(mvg8_f16, dq_f16, 8)
QWEN4_MVGN_KERNEL(mvg8_bf16, dq_bf16, 8)
QWEN4_MVGN_KERNEL(mvg8_q8_0, dq_q8_0, 8)
QWEN4_MVGN_KERNEL(mvg8_iq4_nl, dq_iq4_nl, 8)
QWEN4_MVGN_KERNEL(mvg8_q4_K, dq_q4_K, 8)
QWEN4_MVGN_KERNEL(mvg8_q5_K, dq_q5_K, 8)
QWEN4_MVGN_KERNEL(mvg8_q6_K, dq_q6_K, 8)
QWEN4_MVGN_KERNEL(mvg8_iq2_xxs, dq_iq2_xxs, 8)
QWEN4_MVGN_KERNEL(mvg8_iq2_xs, dq_iq2_xs, 8)
QWEN4_MVGN_KERNEL(mvg8_iq2_s, dq_iq2_s, 8)
QWEN4_MVGN_KERNEL(mvg8_iq1_s, dq_iq1_s, 8)
QWEN4_MVGN_KERNEL(mvg8_iq1_m, dq_iq1_m, 8)
