// src/mistral5/m5_main.cu - strata-mistral5: Mistral 5 Nano (NemoChonk Nano 95B-A7B) from Mistral's consolidated
// safetensors, on one 32 GB card plus system RAM.
//
//   strata-mistral5 --model DIR --ids 1,2,3|@FILE [--new N] [--top FILE] [--logits FILE] [--max-ctx N]
//
// The model (tools/mistral5/ref.py is the plain reference it is checked against): 40 blocks from hybrid_layer_pattern,
// each a mixer plus an optional feed-forward, on three residual streams. A read is rmsnorm(sum_i f_i s_i) (f =
// sigmoid(read_logit)); a write is s_i = s_i * (1 - 0.1 sigmoid(-retention_logit_i)) + 2 sigmoid(write_logit_i) * update.
// Mixers: the gated delta product (32 blocks: q 24x128, k 24x3x128, v 24x3x64 through a causal conv of 4 and silu,
// q and k l2-normed; per token the state decays once and takes three delta-rule updates; the output gated by
// silu(z) and normed per head) or attention (8 blocks: 16 query heads of 256 sharing one K/V head, no positions, no
// norms; an indexer picks the top 2048 earlier tokens - every token below 2048, so this first version attends to all
// of them). Feed-forwards: dense squared ReLU clamped by 16 tanh (4 blocks) or the latent MoE (28 blocks): the router
// and a 3072 -> 768 down projection read a shortcut taken at the block start; 512 experts, top 10 by sigmoid + bias,
// weights the normalized sigmoids times 3.16; an expert is up 768 -> 4096, the clamped squared ReLU, down 4096 -> 768;
// their sum is normed and projected back to 3072 and added to a shared expert (3072 -> 4096 -> 3072) of the
// post-mixer read.
//
// Weights: the dense ones as Q8_0 (int8 rows plus fp16 scales) made at load from the stored bf16 values; the router and
// the decay / beta projections bf16; the routed experts (48 GB) stay MXFP4 as stored, in a host arena, as many on the
// card as fit, the rest computed by the CPU (strata-gptoss's hybrid scheme). The router runs at the block start, so the
// CPU works on its experts while the card runs the block's mixer.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "m5_cpu.hpp"
#include "m5_st.hpp"

namespace {

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "strata-mistral5: %s failed: %s (%s:%d)\n", #x, hipGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int kD = 3072;
// gated delta product
constexpr int kNh = 24, kDk = 128, kDv = 64, kHh = 3;
constexpr int kQd = kNh * kDk, kKd = kNh * kHh * kDk, kVd = kNh * kHh * kDv, kZd = kNh * kDv;   // 3072 9216 4608 1536
constexpr int kConvC = kQd + kKd + kVd, kProj = kConvC + kZd, kDB = kNh + kNh * kHh;            // 16896 18432 96
// attention
constexpr int kHq = 16, kHd = 256, kAq = kHq * kHd, kQkv = kAq + 2 * kHd;                      // 4096 4608
// feed-forwards
constexpr int kFfDense = 12288, kE = 512, kTop = 10, kLat = 768, kFfE = 4096, kFfSh = 4096;
constexpr float kEps = 1e-5f, kClamp = 16.f, kRScale = 3.16f, kForget = 0.1f;
// an expert slot (the engine's MXFP4 layout): up q / e, then down q / e
constexpr size_t kUpQ = size_t(kFfE) * (kLat / 2), kUpE = size_t(kFfE) * (kLat / 32);
constexpr size_t kDnQ = size_t(kLat) * (kFfE / 2), kDnE = size_t(kLat) * (kFfE / 32);
constexpr size_t kSlotBytes = kUpQ + kUpE + kDnQ + kDnE;

// ---------------------------------------------------------------------------------------------------- helpers
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float relu2c(float x) {
    const float c = fmaxf(0.f, kClamp * tanhf(x * (1.f / kClamp)));
    return c * c;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ uint32_t perm(uint32_t a, uint32_t b, uint32_t sel) { return __builtin_amdgcn_perm(a, b, sel); }
__device__ __forceinline__ float e8_half(uint32_t e) {   // 2^(e - 128)
    return __uint_as_float(e < 2 ? (0x00200000u << e) : (e - 1) << 23);
}
// block sum over blockDim.x (<= 1024) threads
__device__ inline float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}
// x (n values) into LDS, rmsnorm(x) * nw when nw; 256 threads
__device__ inline void stage_in(float* xs, const float* x, const float* nw, int n) {
    for (int i = threadIdx.x; i < n; i += 256) xs[i] = x[i];
    __syncthreads();
    if (!nw) return;
    __shared__ float red[8];
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 256) ss += xs[i] * xs[i];
    const float r = rsqrtf(block_sum(ss, red) / n + kEps);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 256) xs[i] = xs[i] * r * nw[i];
    __syncthreads();
}

// ---- Q8_0 on the card: int8 rows (K bytes) and fp16 scales (K / 32 a row)
struct W8 { const int8_t* q; const __half* d; int rows, K; };
struct W16 { const __half* w; int rows, K; };   // fp16 rows (the prompt path's router, decay / beta and indexer)
template <int R>
__device__ inline void q8_rows(W8 W, int r0, const float* xs, int lane, float* acc) {
    const int K = W.K, nc = K / 16;
    for (int c = lane; c < nc; c += 32) {
        float xv[16];
#pragma unroll
        for (int i = 0; i < 16; i += 4) *(float4*) (xv + i) = *(const float4*) (xs + c * 16 + i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 w = *(const uint4*) (W.q + size_t(r0 + r) * K + c * 16);
            const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
            float t = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) t += float(int8_t(ww[j] >> (8 * b))) * xv[j * 4 + b];
            acc[r] += __half2float(W.d[size_t(r0 + r) * (K / 32) + (c >> 1)]) * t;
        }
    }
}
// ---- MXFP4 rows: q rows of K / 2 bytes (a 32-value block: 16 bytes, low nibbles values 0-15, high 16-31), e rows of
// K / 32 scale bytes
struct M4 { const uint8_t* q; const uint8_t* e; };
__device__ __forceinline__ void fp4x4(uint32_t u, float* f) {   // 4 nibbles (low 4 bits of each byte) -> doubled E2M1
    const uint32_t mag = perm(0x0C080604u, 0x03020100u, u & 0x07070707u);
    const uint32_t sg = (u & 0x08080808u) << 4;
    f[0] = __uint_as_float(__float_as_uint(float((mag >> 0) & 0xffu)) | ((sg & 0x80u) << 24));
    f[1] = __uint_as_float(__float_as_uint(float((mag >> 8) & 0xffu)) | ((sg & 0x8000u) << 16));
    f[2] = __uint_as_float(__float_as_uint(float((mag >> 16) & 0xffu)) | ((sg & 0x800000u) << 8));
    f[3] = __uint_as_float(__float_as_uint(float((mag >> 24) & 0xffu)) | (sg & 0x80000000u));
}
__device__ __forceinline__ float mx_block(uint4 q, uint32_t e, const float* x) {
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
    float t = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo[4], hi[4];
        fp4x4(qq[j], lo);
        fp4x4(qq[j] >> 4, hi);
        const float4 xa = *(const float4*) (x + j * 4), xb = *(const float4*) (x + 16 + j * 4);
        t += lo[0] * xa.x + lo[1] * xa.y + lo[2] * xa.z + lo[3] * xa.w + hi[0] * xb.x + hi[1] * xb.y + hi[2] * xb.z + hi[3] * xb.w;
    }
    return t * e8_half(e);
}
template <int R>
__device__ inline void mx_rows(M4 W, int K, int r0, const float* xs, int lane, float* acc) {
    const int nb = K / 32;
    for (int b = lane; b < nb; b += 32)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 q = *(const uint4*) (W.q + size_t(r0 + r) * (K / 2) + b * 16);
            acc[r] += mx_block(q, W.e[size_t(r0 + r) * nb + b], xs + b * 32);
        }
}
__device__ inline M4 up_of(const uint8_t* s) { return M4{s, s + kUpQ}; }
__device__ inline M4 down_of(const uint8_t* s) { return M4{s + kUpQ + kUpE, s + kUpQ + kUpE + kDnQ}; }

// ---------------------------------------------------------------------------------------------------- kernels
constexpr int kMvRows = 32, kMvRpw = 4;   // a block: 8 warps of 4 rows
// y (rows) = or += act(W . x), x = rmsnorm(x) * nw when nw; act 1: the clamped squared ReLU
__global__ void __launch_bounds__(256) k_mv8(W8 W, const float* x, const float* nw, float* y, int acc_, int act) {
    extern __shared__ float xs[];
    stage_in(xs, x, nw, W.K);
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * kMvRows + (threadIdx.x >> 5) * kMvRpw;
    float a[kMvRpw] = {};
    q8_rows<kMvRpw>(W, r0, xs, lane, a);
#pragma unroll
    for (int r = 0; r < kMvRpw; ++r) {
        float v = warp_sum(a[r]);
        if (act == 1) v = relu2c(v);
        if (lane == 0) y[r0 + r] = acc_ ? y[r0 + r] + v : v;
    }
}
// y = W . x for bf16 W (rows, K); a warp a row, 8 rows a block
__global__ void __launch_bounds__(256) k_mvb(const uint16_t* W, const float* x, int rows, int K, float* y) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float acc = 0;
    for (int i = lane * 2; i < K; i += 64) {
        const uint32_t w = *(const uint32_t*) (W + size_t(r) * K + i);
        acc += __uint_as_float(w << 16) * x[i] + __uint_as_float(w & 0xffff0000u) * x[i + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void k_embed(const uint16_t* table, const int* state, float* S) {   // a bf16 row into all three streams
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kD) return;
    const float v = __uint_as_float(uint32_t(table[size_t(state[1]) * kD + i]) << 16);
    S[i] = v; S[kD + i] = v; S[2 * kD + i] = v;
}
// out = rmsnorm(sum_i f[i] S_i) * nw (and a second read when f2); one block of 1024 threads
// (grid T: row t of S [T][3][kD] into row t of out)
__global__ void __launch_bounds__(1024) k_read(const float* S, const float* f, const float* nw, float* out,
                                               const float* f2, const float* nw2, float* out2) {
    __shared__ float red[32];
    S += size_t(blockIdx.x) * 3 * kD;
    out += size_t(blockIdx.x) * kD;
    if (out2) out2 += size_t(blockIdx.x) * kD;
    for (int pass = 0; pass < 2; ++pass) {
        const float* ff = pass ? f2 : f;
        if (!ff) break;
        const float* w = pass ? nw2 : nw;
        float* o = pass ? out2 : out;
        float x[3], ss = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = threadIdx.x + j * 1024;
            x[j] = ff[0] * S[i] + ff[1] * S[kD + i] + ff[2] * S[2 * kD + i];
            ss += x[j] * x[j];
        }
        const float r = rsqrtf(block_sum(ss, red) / kD + kEps);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = threadIdx.x + j * 1024;
            o[i] = x[j] * r * w[i];
        }
    }
}
// S_i = S_i * ret[i] + wr[i] * (u + u2); grid (kD / 256, T)
__global__ void k_write(float* S, const float* u, const float* u2, const float* wr, const float* ret) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kD) return;
    S += size_t(blockIdx.y) * 3 * kD;
    u += size_t(blockIdx.y) * kD;
    if (u2) u2 += size_t(blockIdx.y) * kD;
    const float v = u[i] + (u2 ? u2[i] : 0.f);
#pragma unroll
    for (int s = 0; s < 3; ++s) S[s * kD + i] = S[s * kD + i] * ret[s] + wr[s] * v;
}

// The gated delta product for the writing step: block h takes head h. proj: q | k | v | z (kProj values), db: decay
// (24) | beta logits (24 x 3). Conv state: the last 3 inputs of each of the kConvC channels, oldest first. State:
// [head][v 64][k 128] fp32; thread t holds row t / 4, k values (t % 4) * 32 .. + 32. y: the gated, normed output.
__global__ void __launch_bounds__(256) k_gdp_dec(const float* proj, const float* db, const float* convw, float* convs,
                                                 const float* A_log, const float* dt_bias, float* state, const float* onorm, float* y) {
    const int h = blockIdx.x, t = threadIdx.x;
    __shared__ float qs[kDk], ks[kHh][kDk], vs[kHh][kDv], os[kDv], red[8];
    // conv + silu over the head's channels: q h*128.., k 3072 + h*384.., v 12288 + h*192..
    for (int i = t; i < kDk + kHh * kDk + kHh * kDv; i += 256) {
        int c;
        float* dst;
        if (i < kDk) { c = h * kDk + i; dst = &qs[i]; }
        else if (i < kDk + kHh * kDk) { const int j = i - kDk; c = kQd + h * kHh * kDk + j; dst = &ks[j / kDk][j % kDk]; }
        else { const int j = i - kDk - kHh * kDk; c = kQd + kKd + h * kHh * kDv + j; dst = &vs[j / kDv][j % kDv]; }
        const float xn = proj[c];
        float* cs = convs + size_t(c) * 3;
        const float* w = convw + size_t(c) * 4;
        const float s0 = cs[0], s1 = cs[1], s2 = cs[2];
        const float o = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * xn;
        cs[0] = s1; cs[1] = s2; cs[2] = xn;
        *dst = o / (1.f + expf(-o));
    }
    __syncthreads();
    // l2 norms: q (times 128^-0.5) and the three k
    {
        float a = t < kDk ? qs[t] * qs[t] : 0.f;
        const float nq = block_sum(a, red);
        float nk[kHh];
        for (int j = 0; j < kHh; ++j) { a = t < kDk ? ks[j][t] * ks[j][t] : 0.f; nk[j] = block_sum(a, red); }
        __syncthreads();
        if (t < kDk) {
            qs[t] *= rsqrtf(nq + 1e-6f) * rsqrtf(float(kDk));
            for (int j = 0; j < kHh; ++j) ks[j][t] *= rsqrtf(nk[j] + 1e-6f);
        }
        __syncthreads();
    }
    const float dd = db[h] + dt_bias[h];
    const float sp = dd > 20.f ? dd : log1pf(expf(dd));
    const float eg = expf(-expf(A_log[h]) * sp);
    const int v = t >> 2, k0 = (t & 3) * 32;
    float* st = state + (size_t(h) * kDv + v) * kDk + k0;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; i += 4) { const float4 f = *(const float4*) (st + i); S[i] = f.x * eg; S[i + 1] = f.y * eg; S[i + 2] = f.z * eg; S[i + 3] = f.w * eg; }
    for (int j = 0; j < kHh; ++j) {
        float p = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) p += S[i] * ks[j][k0 + i];
        p += __shfl_xor(p, 1, 32);
        p += __shfl_xor(p, 2, 32);
        const float d = sigm(db[kNh + h * kHh + j]) * (vs[j][v] - p);
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] += d * ks[j][k0 + i];
    }
    float o = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) o += S[i] * qs[k0 + i];
    o += __shfl_xor(o, 1, 32);
    o += __shfl_xor(o, 2, 32);
#pragma unroll
    for (int i = 0; i < 32; i += 4) *(float4*) (st + i) = make_float4(S[i], S[i + 1], S[i + 2], S[i + 3]);
    if ((t & 3) == 0) os[v] = o;
    __syncthreads();
    float yv = 0;
    if (t < kDv) {
        const float z = proj[kConvC + h * kDv + t];
        yv = os[t] * z / (1.f + expf(-z));
    }
    const float r = rsqrtf(block_sum(t < kDv ? yv * yv : 0.f, red) / kDv + kEps);
    if (t < kDv) y[h * kDv + t] = yv * r * onorm[h * kDv + t];
}

// Attention for the writing step: block c takes a chunk of positions; warp w query heads 2w, 2w + 1; lane l dims
// 8l .. 8l + 7. The position's k / v go to the cache (chunk 0, warp 0) and are used from registers, rounded as stored.
constexpr int kAttnChunks = 16, kMinChunk = 64, kAPart = kHd + 4;
// With the indexer (nsel and *nsel > 0) the positions read are list[0 .. *nsel - 1] instead of 0 .. pos.
__global__ void __launch_bounds__(256) k_att_dec(const float* qkv, __half* K, __half* V, float* part, const int* state,
                                                 const int* list, const int* nsel) {
    const int c = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, h0 = 2 * w;
    const int pos = state[0], ns = nsel ? *nsel : 0, n = ns ? ns : pos + 1;
    const int per = max(kMinChunk, (n + kAttnChunks - 1) / kAttnChunks), a = c * per, b = min(n, a + per);
    const float sc = rsqrtf(float(kHd));
    float q0[8], q1[8];
    __half hk[8], hv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q0[j] = qkv[h0 * kHd + l * 8 + j] * sc;
        q1[j] = qkv[(h0 + 1) * kHd + l * 8 + j] * sc;
        hk[j] = __float2half(qkv[kAq + l * 8 + j]);
        hv[j] = __float2half(qkv[kAq + kHd + l * 8 + j]);
    }
    if (c == 0 && w == 0) {
        *(uint4*) (K + size_t(pos) * kHd + l * 8) = *(const uint4*) hk;
        *(uint4*) (V + size_t(pos) * kHd + l * 8) = *(const uint4*) hv;
    }
    float m0 = -INFINITY, m1 = -INFINITY, s0 = 0, s1 = 0, o0[8] = {}, o1[8] = {};
    for (int i = a; i < b; ++i) {
        const int p = ns ? list[i] : i;
        __half kk[8], vv[8];
        if (p == pos) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { kk[j] = hk[j]; vv[j] = hv[j]; }
        } else {
            *(uint4*) kk = *(const uint4*) (K + size_t(p) * kHd + l * 8);
            *(uint4*) vv = *(const uint4*) (V + size_t(p) * kHd + l * 8);
        }
        float d0 = 0, d1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float kf = __half2float(kk[j]); d0 += q0[j] * kf; d1 += q1[j] * kf; }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        const float n0 = fmaxf(m0, d0), c0 = expf(m0 - n0), e0 = expf(d0 - n0);
        const float n1 = fmaxf(m1, d1), c1 = expf(m1 - n1), e1 = expf(d1 - n1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float vf = __half2float(vv[j]);
            o0[j] = o0[j] * c0 + e0 * vf;
            o1[j] = o1[j] * c1 + e1 * vf;
        }
        s0 = s0 * c0 + e0; m0 = n0;
        s1 = s1 * c1 + e1; m1 = n1;
    }
    float* P0 = part + (size_t(h0) * kAttnChunks + c) * kAPart;
    float* P1 = part + (size_t(h0 + 1) * kAttnChunks + c) * kAPart;
    if (l == 0) { P0[0] = m0; P0[1] = s0; P1[0] = m1; P1[1] = s1; }
#pragma unroll
    for (int j = 0; j < 8; ++j) { P0[4 + l * 8 + j] = o0[j]; P1[4 + l * 8 + j] = o1[j]; }
}
__global__ void k_att_merge(const float* part, float* out) {   // kHd threads a head
    const int h = blockIdx.x, t = threadIdx.x;
    const float* P = part + size_t(h) * kAttnChunks * kAPart;
    float M = -INFINITY;
    for (int c = 0; c < kAttnChunks; ++c) M = fmaxf(M, P[c * kAPart]);
    float L = 0, O = 0;
    for (int c = 0; c < kAttnChunks; ++c) {
        const float mc = P[c * kAPart];
        if (mc == -INFINITY) continue;
        const float f = expf(mc - M);
        L += P[c * kAPart + 1] * f;
        O += P[c * kAPart + 4 + t] * f;
    }
    out[h * kHd + t] = O / L;
}

// ---- the indexer: past kTopKeys earlier tokens an attention layer reads only the kTopKeys whose score
// sum_h relu(q_h . k_j) * w_h is largest (q = wq_b . LayerNorm(x), k = LayerNorm(wk . x), w = weights_proj . x scaled)
constexpr int kIxH = 4, kIxD = 128, kTopKeys = 2048;
constexpr float kIxEps = 1e-6f;
// LayerNorm with bias over the K values of row blockIdx.x; 256 threads
__global__ void __launch_bounds__(256) k_ln(const float* x, const float* w, const float* b, int K, float* out) {
    __shared__ float red[8];
    x += size_t(blockIdx.x) * K;
    out += size_t(blockIdx.x) * K;
    float s = 0;
    for (int i = threadIdx.x; i < K; i += 256) s += x[i];
    const float mean = block_sum(s, red) / K;
    float v = 0;
    for (int i = threadIdx.x; i < K; i += 256) { const float d = x[i] - mean; v += d * d; }
    const float rs = rsqrtf(block_sum(v, red) / K + kIxEps);
    for (int i = threadIdx.x; i < K; i += 256) out[i] = (x[i] - mean) * rs * w[i] + b[i];
}
// the indexer key of row t (LayerNorm of kIxD raw values) into the cache at position (state ? state[0] : p0) + t; 128 threads
__global__ void __launch_bounds__(128) k_ix_key(const float* kraw, const float* w, const float* b, __half* KI, const int* state, int p0) {
    __shared__ float red[4];
    const int t = blockIdx.x, i = threadIdx.x, pos = (state ? state[0] : p0) + t;
    const float v = kraw[size_t(t) * kIxD + i];
    const float mean = block_sum(v, red) / kIxD;
    const float d = v - mean;
    const float rs = rsqrtf(block_sum(d * d, red) / kIxD + kIxEps);
    KI[size_t(pos) * kIxD + i] = __float2half(d * rs * w[i] + b[i]);
}
// scores of query row q = blockIdx.y over its keys 0 .. n - 1 (n = (state ? state[0] : p0 + q) + 1); nothing when
// n <= kTopKeys (every key is read). qi rows of kIxH * kIxD, wi rows of kIxH (unscaled).
__global__ void __launch_bounds__(256) k_ix_score(const float* qi, const float* wi, const __half* KI, const int* state, int p0,
                                                  float* sc, int ld) {
    __shared__ float qs[kIxH * kIxD], ws[kIxH];
    const int q = blockIdx.y, n = (state ? state[0] : p0 + q) + 1;
    if (n <= kTopKeys || blockIdx.x * 256 >= n) return;
    for (int i = threadIdx.x; i < kIxH * kIxD; i += 256) qs[i] = qi[size_t(q) * kIxH * kIxD + i];
    if (threadIdx.x < kIxH) ws[threadIdx.x] = wi[q * kIxH + threadIdx.x] * rsqrtf(float(kIxD)) * rsqrtf(float(kIxH));
    __syncthreads();
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    float d[kIxH] = {};
    const uint4* kr = (const uint4*) (KI + size_t(j) * kIxD);
    for (int c = 0; c < kIxD / 8; ++c) {
        const uint4 u = kr[c];
        const __half* hk = (const __half*) &u;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float kf = __half2float(hk[e]);
#pragma unroll
            for (int h = 0; h < kIxH; ++h) d[h] += qs[h * kIxD + c * 8 + e] * kf;
        }
    }
    float s = 0;
#pragma unroll
    for (int h = 0; h < kIxH; ++h) s += fmaxf(d[h], 0.f) * ws[h];
    sc[size_t(q) * ld + j] = s;
}
__device__ __forceinline__ unsigned ix_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// the kTopKeys largest scores of row q = blockIdx.x (radix select a byte a pass, ties to any) into list + q * kTopKeys;
// nsel[q] = kTopKeys, or 0 when n <= kTopKeys (every key); 1024 threads
__global__ void __launch_bounds__(1024) k_ix_topk(const float* sc, int ld, const int* state, int p0, int* list, int* nsel) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_pre, s_mask, s_want;
    __shared__ int c_gt, c_eq;
    const int q = blockIdx.x, n = (state ? state[0] : p0 + q) + 1, tid = threadIdx.x;
    if (n <= kTopKeys) { if (tid == 0) nsel[q] = 0; return; }
    const float* r = sc + size_t(q) * ld;
    int* L = list + size_t(q) * kTopKeys;
    if (tid == 0) { s_pre = 0; s_mask = 0; s_want = kTopKeys; c_gt = 0; c_eq = 0; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned pre = s_pre, mask = s_mask;
        for (int j = tid; j < n; j += 1024) {
            const unsigned u = ix_key(r[j]);
            if ((u & mask) == pre) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0, want = s_want;
            for (int bin = 255; bin >= 0; --bin) {
                if (cum + hist[bin] >= want) { s_want = want - cum; s_pre = pre | (unsigned(bin) << shift); break; }
                cum += hist[bin];
            }
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const unsigned key = s_pre, take_eq = s_want;
    for (int j = tid; j < n; j += 1024) {
        const unsigned u = ix_key(r[j]);
        if (u > key) L[atomicAdd(&c_gt, 1)] = j;
        else if (u == key) { const int e = atomicAdd(&c_eq, 1); if (unsigned(e) < take_eq) L[kTopKeys - take_eq + e] = j; }
    }
    if (tid == 0) nsel[q] = kTopKeys;
}

// hybrid: the card and the CPU meet in mapped host memory: the router posts the layer's latent input and choice and
// raises in_seq; the CPU computes the experts the card does not hold into y and raises out_seq; k_moe_combine waits.
struct HyShared {
    float x[kLat];
    float y[kLat];
    int idx[kTop];
    float w[kTop];
    alignas(128) uint32_t in_seq;
    alignas(128) uint32_t out_seq;
    uint32_t has;
};

// router: logits = R . xs (R bf16, 512 rows), one warp a row, 4 rows a block. The last block to finish picks the top
// 10 of sigmoid(logit) + bias (ties to the lower index), the weights (the chosen sigmoids normalized, times 3.16),
// each one's card slot (-1: the CPU's), and posts the latent input and the choice for the CPU.
__global__ void __launch_bounds__(128) k_router(const float* xsc, const uint16_t* R, const float* rb, const float* lat,
                                                float* logits, int* idx, float* wts, const int* slot, int* ridx,
                                                unsigned* done, HyShared* S, uint32_t* ctr) {
    __shared__ float xs[kD];
    __shared__ bool last;
    for (int i = threadIdx.x; i < kD; i += 128) xs[i] = xsc[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    float acc = 0;
    for (int i = lane * 2; i < kD; i += 64) {
        const uint32_t w = *(const uint32_t*) (R + size_t(r) * kD + i);
        acc += __uint_as_float(w << 16) * xs[i] + __uint_as_float(w & 0xffff0000u) * xs[i + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[r] = acc;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float key[kE], sg[kE], bv[4], picked[kTop];
    __shared__ int bi[4];
    for (int i = threadIdx.x; i < kE; i += 128) {
        sg[i] = sigm(((volatile float*) logits)[i]);
        key[i] = sg[i] + rb[i];
    }
    __syncthreads();
    for (int k = 0; k < kTop; ++k) {
        float v = -INFINITY;
        int i = 0;
        for (int j = threadIdx.x; j < kE; j += 128) if (key[j] > v) { v = key[j]; i = j; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32);
            const int oi = __shfl_xor(i, o, 32);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = i; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = bv[0];
            int j = bi[0];
            for (int w = 1; w < 4; ++w) if (bv[w] > b || (bv[w] == b && bi[w] < j)) { b = bv[w]; j = bi[w]; }
            idx[k] = j;
            picked[k] = sg[j];
            key[j] = -INFINITY;
        }
        __syncthreads();
    }
    if (S) for (int i = threadIdx.x; i < kLat; i += 128) S->x[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int k = 0; k < kTop; ++k) t += picked[k];
        for (int k = 0; k < kTop; ++k) {
            wts[k] = picked[k] / t * kRScale;
            ridx[k] = slot[idx[k]];
            if (S) { S->idx[k] = idx[k]; S->w[k] = wts[k]; }
        }
        *done = 0;
        if (S) {
            __threadfence_system();
            const uint32_t s = *ctr + 1;
            *ctr = s;
            *(volatile uint32_t*) &S->in_seq = s;
            __threadfence_system();
        }
    }
}
// the chosen experts the card holds: act[k][r] = relu2c(up_k . lat); grid kTop * kFfE / 32
__global__ void __launch_bounds__(256) k_moe_up(const float* lat, const uint8_t* slots, const int* ridx, float* act) {
    const int row = blockIdx.x * kMvRows, k = row / kFfE, sl = ridx[k];
    if (sl < 0) return;
    __shared__ float xs[kLat];
    stage_in(xs, lat, nullptr, kLat);
    const int lane = threadIdx.x & 31, r0 = row % kFfE + (threadIdx.x >> 5) * kMvRpw;
    float a[kMvRpw] = {};
    mx_rows<kMvRpw>(up_of(slots + size_t(sl) * kSlotBytes), kLat, r0, xs, lane, a);
#pragma unroll
    for (int r = 0; r < kMvRpw; ++r) {
        const float v = warp_sum(a[r]);
        if (lane == 0) act[k * kFfE + r0 + r] = relu2c(v);
    }
}
// y[k][r] = down_k . act_k; grid (kLat / 32, kTop)
__global__ void __launch_bounds__(256) k_moe_down(const float* act, const uint8_t* slots, const int* ridx, float* y) {
    const int k = blockIdx.y, sl = ridx[k];
    if (sl < 0) return;
    __shared__ float xs[kFfE];
    stage_in(xs, act + k * kFfE, nullptr, kFfE);
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * kMvRows + (threadIdx.x >> 5) * kMvRpw;
    float a[kMvRpw] = {};
    mx_rows<kMvRpw>(down_of(slots + size_t(sl) * kSlotBytes), kFfE, r0, xs, lane, a);
#pragma unroll
    for (int r = 0; r < kMvRpw; ++r) {
        const float v = warp_sum(a[r]);
        if (lane == 0) y[k * kLat + r0 + r] = v;
    }
}
// out = sum over the card's chosen experts of w_k y_k, plus the CPU's share (after waiting for it, when S)
__global__ void __launch_bounds__(256) k_moe_combine(float* out, const float* y, const int* ridx, const float* wts,
                                                     HyShared* S, const uint32_t* ctr) {
    __shared__ uint32_t has;
    if (threadIdx.x == 0) {
        has = 0;
        if (S) {
            const uint32_t s = *ctr;
            while (*(volatile uint32_t*) &S->out_seq < s) __builtin_amdgcn_s_sleep(1);
            __threadfence_system();
            has = *(volatile uint32_t*) &S->has;
        }
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kLat) return;
    float t = 0;
#pragma unroll
    for (int k = 0; k < kTop; ++k) if (ridx[k] >= 0) t += wts[k] * y[k * kLat + i];
    if (has) t += ((volatile float*) S->y)[i];
    out[i] = t;
}

// the most likely next token into state[1], and the position moves on (state[0])
__global__ void __launch_bounds__(1024) k_argmax64(const float* lg, int n, int* state, float2* best, unsigned* done) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ bool last;
    const int per = (n + gridDim.x - 1) / gridDim.x, a = blockIdx.x * per, e = min(n, a + per);
    float v = -INFINITY;
    int i = 0;
    for (int j = a + threadIdx.x; j < e; j += 1024) if (lg[j] > v) { v = lg[j]; i = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 32);
        const int oi = __shfl_xor(i, o, 32);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (bv[w] > v || (bv[w] == v && bi[w] < i)) { v = bv[w]; i = bi[w]; }
        best[blockIdx.x] = make_float2(v, __int_as_float(i));
        __threadfence();
        last = atomicAdd(done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    __threadfence();
    float bvv = -INFINITY;
    int bii = 0;
    for (int b = 0; b < (int) gridDim.x; ++b) {
        const float cv = ((volatile float*) best)[2 * b];
        const int ci = __float_as_int(((volatile float*) best)[2 * b + 1]);
        if (cv > bvv || (cv == bvv && ci < bii)) { bvv = cv; bii = ci; }
    }
    state[1] = bii;
    state[0] += 1;
    *done = 0;
}

#include "m5_prefill.cuh"

// ---------------------------------------------------------------------------------------------------- the model
float bf2f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
float sigmoid_h(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Block {
    char mixer = 'M', ffn = 0;        // 'M' delta product, '*' attention; '-' dense, 'E' MoE, 0 none
    int sm = 0, sf = -1;              // the tensors' layers.N: the mixer's; the ffn's (an expert layer's are the mixer's N)
    int moe = -1;                     // index among the MoE blocks
    float* fac = nullptr;             // att read 0-2, att write 3-5, att retain 6-8, shortcut read 9-11, ffn read 12-14, write 15-17, retain 18-20
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr;
    // delta product
    W8 proj{}, gdp_out{};
    const uint16_t* db = nullptr;
    W16 db16{}, router16{}, ix_wk16{}, ix_wq16{}, ix_wp16{};   // the prompt path's copies
    float *convw = nullptr, *convs = nullptr, *ssm = nullptr;
    const float *A_log = nullptr, *dt_bias = nullptr, *onorm = nullptr;
    // attention
    W8 qkv{}, att_out{};
    __half *K = nullptr, *V = nullptr;
    const uint16_t *ix_wk = nullptr, *ix_wq = nullptr, *ix_wp = nullptr;   // the indexer (bf16)
    const float *ix_qn_w = nullptr, *ix_qn_b = nullptr, *ix_kn_w = nullptr, *ix_kn_b = nullptr;
    __half* KI = nullptr;             // its keys, [max_ctx][kIxD]
    // feed-forwards
    W8 up{}, down{};                  // dense or the shared expert
    const uint16_t* router = nullptr;
    const float *rbias = nullptr, *lat_norm = nullptr;
    W8 lat_down{}, lat_up{};
    uint8_t* slots = nullptr;
    int n_slots = 0;
    int* slot = nullptr;
    std::vector<int> slot_h;
};

struct Model {
    std::unique_ptr<m5st::Files> st;
    std::vector<Block> B;
    int n_moe = 0;
    const uint16_t* embed = nullptr;  // bf16 token table, pinned host memory the card reads a row of
    const float* out_norm = nullptr;
    float* readout = nullptr;         // the final read's factors
    W8 head{};
    int vocab = 0, max_ctx;
    size_t loaded = 0, kv_bytes = 0;
    hipStream_t sm;
    float *S, *x, *xsc, *proj, *db, *y, *upd, *upd2, *qkv, *att, *part, *hid, *logits, *rl, *wts, *lat, *laty, *act, *ye;
    int *idx, *ridx;
    bool ix_on = false;               // the context reaches past kTopKeys: the indexer runs
    float *ixk = nullptr, *ixx = nullptr, *ixq = nullptr, *ixw = nullptr, *ixs = nullptr;
    int *ixl = nullptr, *ixn = nullptr;
    float2* best;
    unsigned *done, *done2;
    int pos = 0;
    int* state;
    int* host_state;
    hipGraphExec_t graph = nullptr;
    uint8_t* arena = nullptr;         // every routed expert, host side, in the card's layout: [moe block][expert] slots
    size_t arena_bytes = 0;
    HyShared *hy_s = nullptr, *hy_s_dev = nullptr;
    uint32_t* hy_ctr = nullptr;
    uint32_t hy_seq = 0;
    size_t hy_cpu = 0, hy_card = 0;
    double hy_t_wait = 0, hy_t_cpu = 0;

    // ---- loading
    static std::vector<float> to_f32(const m5st::Tensor& t) {
        std::vector<float> v(t.elements());
        if (t.dtype == "BF16") { const uint16_t* p = (const uint16_t*) t.data; for (size_t i = 0; i < v.size(); ++i) v[i] = bf2f(p[i]); }
        else if (t.dtype == "F32") std::memcpy(v.data(), t.data, v.size() * 4);
        else { std::fprintf(stderr, "strata-mistral5: unexpected dtype %s\n", t.dtype.c_str()); std::exit(1); }
        return v;
    }
    float* up_f32(const std::string& name) {
        const std::vector<float> v = to_f32(st->need(name));
        void* d = nullptr;
        CK(hipMalloc(&d, v.size() * 4));
        CK(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        loaded += v.size() * 4;
        return (float*) d;
    }
    const uint16_t* up_bf16(const std::vector<std::string>& names, int K) {
        size_t rows = 0;
        for (const auto& n : names) {
            const auto& t = st->need(n);
            if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] != K) { std::fprintf(stderr, "strata-mistral5: %s is not bf16 rows of %d\n", n.c_str(), K); std::exit(1); }
            rows += t.shape[0];
        }
        uint16_t* d = nullptr;
        CK(hipMalloc(&d, rows * K * 2));
        size_t r0 = 0;
        for (const auto& n : names) {
            const auto& t = st->need(n);
            CK(hipMemcpy(d + r0 * K, t.data, t.bytes, hipMemcpyHostToDevice));
            r0 += t.shape[0];
        }
        loaded += rows * K * 2;
        return d;
    }
    // bf16 matrices (rows of K) one after another as fp16 (bf16's 8 mantissa bits fit; values this small stay normal)
    W16 up_f16(const std::vector<std::string>& names, int K) {
        std::vector<__half> h;
        for (const auto& n : names) {
            const auto& t = st->need(n);
            if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] != K) { std::fprintf(stderr, "strata-mistral5: %s is not bf16 rows of %d\n", n.c_str(), K); std::exit(1); }
            const uint16_t* p = (const uint16_t*) t.data;
            for (size_t i = 0; i < t.elements(); ++i) h.push_back(__float2half(bf2f(p[i])));
        }
        __half* d = nullptr;
        CK(hipMalloc(&d, h.size() * 2));
        CK(hipMemcpy(d, h.data(), h.size() * 2, hipMemcpyHostToDevice));
        loaded += h.size() * 2;
        return W16{d, int(h.size() / K), K};
    }
    // bf16 matrices (rows of K) one after another, quantized to Q8_0 (per 32: d = max|x| / 127)
    W8 up_q8(const std::vector<std::string>& names, int K) {
        size_t rows = 0;
        for (const auto& n : names) {
            const auto& t = st->need(n);
            if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] != K) { std::fprintf(stderr, "strata-mistral5: %s is not bf16 rows of %d\n", n.c_str(), K); std::exit(1); }
            rows += t.shape[0];
        }
        std::vector<int8_t> hq(rows * K);
        std::vector<__half> hd(rows * (K / 32));
        size_t r0 = 0;
        const int nth = std::max(1u, std::thread::hardware_concurrency());
        for (const auto& n : names) {
            const auto& t = st->need(n);
            const uint16_t* src = (const uint16_t*) t.data;
            const size_t nr = t.shape[0];
            std::vector<std::thread> th;
            for (int tt = 0; tt < nth; ++tt)
                th.emplace_back([&, tt] {
                    for (size_t r = tt; r < nr; r += nth)
                        for (int b = 0; b < K / 32; ++b) {
                            float v[32], mx = 0;
                            for (int i = 0; i < 32; ++i) { v[i] = bf2f(src[r * K + b * 32 + i]); mx = std::max(mx, std::fabs(v[i])); }
                            const float d = mx / 127.f, id = d > 0 ? 1.f / d : 0.f;
                            hd[(r0 + r) * (K / 32) + b] = __float2half(d);
                            for (int i = 0; i < 32; ++i) hq[(r0 + r) * K + b * 32 + i] = int8_t(std::lrint(v[i] * id));
                        }
                });
            for (auto& x : th) x.join();
            r0 += nr;
        }
        int8_t* q = nullptr;
        __half* d = nullptr;
        CK(hipMalloc(&q, hq.size()));
        CK(hipMalloc(&d, hd.size() * 2));
        CK(hipMemcpy(q, hq.data(), hq.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(d, hd.data(), hd.size() * 2, hipMemcpyHostToDevice));
        loaded += hq.size() + hd.size() * 2;
        return W8{q, d, int(rows), K};
    }
    float read_logit(const std::string& n, int i) { return to_f32(st->need(n))[i]; }

    Model(const std::string& dir, int ctx, const std::string& prof_in = "", const std::string& prof_out = "") : max_ctx(ctx) {
        profile_in = prof_in;
        profile_out = prof_out;
        st = std::make_unique<m5st::Files>(dir);
        std::string pattern;
        {
            std::ifstream f(dir + "/params.json");
            const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const size_t p = s.find("\"hybrid_layer_pattern\"");
            if (p == std::string::npos) { std::fprintf(stderr, "strata-mistral5: params.json has no hybrid_layer_pattern\n"); std::exit(1); }
            const size_t a = s.find('"', s.find(':', p) + 1), b = s.find('"', a + 1);
            pattern = s.substr(a + 1, b - a - 1);
        }
        for (int i = 0; i < int(pattern.size()); ++i) {
            const char c = pattern[i];
            if (c == 'M' || c == '*') { Block b; b.mixer = c; b.sm = i; B.push_back(b); }
            else if ((c == '-' || c == 'E') && !B.empty() && !B.back().ffn) { B.back().ffn = c; B.back().sf = c == 'E' ? B.back().sm : i; if (c == 'E') B.back().moe = n_moe++; }
            else { std::fprintf(stderr, "strata-mistral5: unexpected %c at %d of the layer pattern\n", c, i); std::exit(1); }
        }
        vocab = int(st->need("output.weight").shape[0]);
        CK(hipStreamCreate(&sm));
        m5_cpu::init(std::getenv("M5_CPU_THREADS") ? std::atoi(std::getenv("M5_CPU_THREADS")) : 0);
        for (Block& b : B) {
            const std::string m = "layers." + std::to_string(b.sm) + ".", f = "layers." + std::to_string(b.sf) + ".";
            std::vector<float> fac(21, 0.f);
            for (int i = 0; i < 3; ++i) {
                fac[i] = sigmoid_h(read_logit(m + "attention_connection.reader.read_logit", i));
                fac[3 + i] = 2 * sigmoid_h(read_logit(m + "attention_connection.writer.write_logit", i));
                fac[6 + i] = 1 - kForget * sigmoid_h(-read_logit(m + "attention_connection.writer.discount.retention_logit", i));
                if (b.ffn == 'E') fac[9 + i] = sigmoid_h(read_logit(f + "shortcut_moe_reader.read_logit", i));
                if (b.ffn) {
                    fac[12 + i] = sigmoid_h(read_logit(f + "ffn_connection.reader.read_logit", i));
                    fac[15 + i] = 2 * sigmoid_h(read_logit(f + "ffn_connection.writer.write_logit", i));
                    fac[18 + i] = 1 - kForget * sigmoid_h(-read_logit(f + "ffn_connection.writer.discount.retention_logit", i));
                }
            }
            CK(hipMalloc(&b.fac, 21 * 4));
            CK(hipMemcpy(b.fac, fac.data(), 21 * 4, hipMemcpyHostToDevice));
            b.attn_norm = up_f32(m + "attention_norm.weight");
            if (b.mixer == 'M') {
                const std::string a = m + "attention.";
                b.proj = up_q8({a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "wo_gate.weight"}, kD);
                b.db = up_bf16({a + "w_decay.weight", a + "w_beta.weight"}, kD);
                b.db16 = up_f16({a + "w_decay.weight", a + "w_beta.weight"}, kD);
                b.gdp_out = up_q8({a + "wo.weight"}, kZd);
                std::vector<float> cw;
                for (const char* n : {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}) { auto v = to_f32(st->need(a + n)); cw.insert(cw.end(), v.begin(), v.end()); }
                if (cw.size() != size_t(kConvC) * 4) { std::fprintf(stderr, "strata-mistral5: %sconv weights have %zu values\n", a.c_str(), cw.size()); std::exit(1); }
                CK(hipMalloc(&b.convw, cw.size() * 4));
                CK(hipMemcpy(b.convw, cw.data(), cw.size() * 4, hipMemcpyHostToDevice));
                CK(hipMalloc(&b.convs, size_t(kConvC) * 3 * 4));
                CK(hipMalloc(&b.ssm, size_t(kNh) * kDv * kDk * 4));
                b.A_log = up_f32(a + "decay.A_log");
                b.dt_bias = up_f32(a + "decay.dt_bias");
                b.onorm = up_f32(a + "o_norm.weight");
            } else {
                const std::string a = m + "attention.";
                b.qkv = up_q8({a + "wq.weight", a + "wk.weight", a + "wv.weight"}, kD);
                b.att_out = up_q8({a + "wo.weight"}, kAq);
                CK(hipMalloc(&b.K, size_t(max_ctx) * kHd * 2));
                CK(hipMalloc(&b.V, size_t(max_ctx) * kHd * 2));
                kv_bytes += size_t(max_ctx) * kHd * 4;
                if (max_ctx > kTopKeys) {
                    const std::string ix = a + "indexer.";
                    b.ix_wk = up_bf16({ix + "wk.weight"}, kD);
                    b.ix_wq = up_bf16({ix + "wq_b.weight"}, kD);
                    b.ix_wp = up_bf16({ix + "weights_proj.weight"}, kD);
                    b.ix_wk16 = up_f16({ix + "wk.weight"}, kD);
                    b.ix_wq16 = up_f16({ix + "wq_b.weight"}, kD);
                    b.ix_wp16 = up_f16({ix + "weights_proj.weight"}, kD);
                    b.ix_qn_w = up_f32(ix + "q_input_norm.weight");
                    b.ix_qn_b = up_f32(ix + "q_input_norm.bias");
                    b.ix_kn_w = up_f32(ix + "k_norm.weight");
                    b.ix_kn_b = up_f32(ix + "k_norm.bias");
                    CK(hipMalloc(&b.KI, size_t(max_ctx) * kIxD * 2));
                    kv_bytes += size_t(max_ctx) * kIxD * 2;
                }
            }
            if (b.ffn) b.ffn_norm = up_f32(f + "ffn_norm.weight");
            if (b.ffn == '-') {
                b.up = up_q8({f + "ffn.ffn.w1.weight"}, kD);
                b.down = up_q8({f + "ffn.ffn.w2.weight"}, kFfDense);
            } else if (b.ffn == 'E') {
                b.sc_norm = up_f32(f + "shortcut_moe_pre_norm.weight");
                b.router = up_bf16({f + "gate.weight"}, kD);
                b.router16 = up_f16({f + "gate.weight"}, kD);
                b.rbias = up_f32(f + "router_biases");
                b.lat_down = up_q8({f + "routed_expert_down_proj.weight"}, kD);
                b.lat_norm = up_f32(f + "routed_expert_norm.weight");
                b.lat_up = up_q8({f + "routed_expert_up_proj.weight"}, kLat);
                b.up = up_q8({f + "shared_experts.w1.weight"}, kD);
                b.down = up_q8({f + "shared_experts.w2.weight"}, kFfSh);
            }
        }
        {   // the token table stays in pinned host memory (1.6 GB): one 6 KB row a token over the bus
            const auto& t = st->need("tok_embeddings.weight");
            void* hp = nullptr;
            CK(hipHostMalloc(&hp, t.bytes, hipHostMallocMapped));
            std::memcpy(hp, t.data, t.bytes);
            void* dp = nullptr;
            CK(hipHostGetDevicePointer(&dp, hp, 0));
            embed = (const uint16_t*) dp;
            st->forget(t);
        }
        out_norm = up_f32("norm.weight");
        {
            std::vector<float> r(3);
            for (int i = 0; i < 3; ++i) r[i] = sigmoid_h(read_logit("wide_residual_readout.read_logit", i));
            CK(hipMalloc(&readout, 12));
            CK(hipMemcpy(readout, r.data(), 12, hipMemcpyHostToDevice));
        }
        head = up_q8({"output.weight"}, kD);
        st->forget(st->need("output.weight"));
        auto f = [&](float*& p, size_t n) { CK(hipMalloc(&p, n * 4)); };
        f(S, 3 * kD); f(x, kD); f(xsc, kD); f(proj, kProj); f(db, kDB); f(y, kAq); f(upd, kD); f(upd2, kD); f(qkv, kQkv);
        f(att, kAq); f(part, size_t(kHq) * kAttnChunks * kAPart); f(hid, kFfDense); f(logits, vocab); f(rl, kE); f(wts, kTop);
        f(lat, kLat); f(laty, kLat); f(act, size_t(kTop) * kFfE); f(ye, size_t(kTop) * kLat);
        CK(hipMalloc(&idx, kTop * 4)); CK(hipMalloc(&ridx, kTop * 4));
        ix_on = max_ctx > kTopKeys;
        if (ix_on) {
            f(ixk, kIxD); f(ixx, kD); f(ixq, kIxH * kIxD); f(ixw, kIxH); f(ixs, max_ctx);
            CK(hipMalloc(&ixl, kTopKeys * 4)); CK(hipMalloc(&ixn, 4)); CK(hipMemset(ixn, 0, 4));
        }
        CK(hipMalloc(&best, 64 * sizeof(float2)));
        CK(hipMalloc(&done, 4)); CK(hipMemset(done, 0, 4));
        CK(hipMalloc(&done2, 4)); CK(hipMemset(done2, 0, 4));
        CK(hipMalloc(&state, 8)); CK(hipMemset(state, 0, 8));
        CK(hipHostMalloc(&host_state, 8, 0));
        pf_alloc(chunk());
        load_experts();
        reset();
    }

    // every routed expert into the host arena (the card's layout), then each MoE block's first ones onto the card.
    // Stored: w1 [4096][384] / w2 [768][2048] nibble bytes (byte j of a 32-value block: values 2j low, 2j + 1 high) and
    // [rows][K / 32] E8M0 scales. The arena: low nibbles values 0-15 of a block, high 16-31; scales as stored.
    void load_experts() {
        const auto t0 = std::chrono::steady_clock::now();
        arena_bytes = size_t(n_moe) * kE * kSlotBytes;
        void* a = mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (a == MAP_FAILED) { std::fprintf(stderr, "strata-mistral5: no room for the %.1f GB expert arena\n", arena_bytes / 1e9); std::exit(1); }
        madvise(a, arena_bytes, MADV_HUGEPAGE);
        arena = (uint8_t*) a;
        const int nth = std::max(1u, std::thread::hardware_concurrency());
        auto repack = [](const uint8_t* src, int rows, int K, uint8_t* dst) {
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < K / 32; ++b) {
                    const uint8_t* s = src + size_t(r) * (K / 2) + b * 16;
                    uint8_t* d = dst + size_t(r) * (K / 2) + b * 16;
                    for (int j = 0; j < 16; ++j) {
                        const int lo = (s[j / 2] >> (4 * (j & 1))) & 15, hi = (s[(j + 16) / 2] >> (4 * (j & 1))) & 15;
                        d[j] = uint8_t(lo | (hi << 4));
                    }
                }
        };
        for (const Block& b : B) {
            if (b.ffn != 'E') continue;
            const std::string f = "layers." + std::to_string(b.sf) + ".experts.";
            std::vector<std::thread> th;
            for (int tt = 0; tt < nth; ++tt)
                th.emplace_back([&, tt] {
                    for (int e = tt; e < kE; e += nth) {
                        uint8_t* dst = arena + (size_t(b.moe) * kE + e) * kSlotBytes;
                        const std::string p = f + std::to_string(e);
                        const auto &w1 = st->need(p + ".w1.weight"), &s1 = st->need(p + ".w1.weight_scale");
                        const auto &w2 = st->need(p + ".w2.weight"), &s2 = st->need(p + ".w2.weight_scale");
                        if (w1.bytes != kUpQ || s1.bytes != kUpE || w2.bytes != kDnQ || s2.bytes != kDnE) { std::fprintf(stderr, "strata-mistral5: %s has an unexpected shape\n", p.c_str()); std::exit(1); }
                        repack(w1.data, kFfE, kLat, dst);
                        std::memcpy(dst + kUpQ, s1.data, kUpE);
                        repack(w2.data, kLat, kFfE, dst + kUpQ + kUpE);
                        std::memcpy(dst + kUpQ + kUpE + kDnQ, s2.data, kDnE);
                        for (const auto* t : {&w1, &s1, &w2, &s2}) st->forget(*t);
                    }
                });
            for (auto& t : th) t.join();
        }
        std::fprintf(stderr, "strata-mistral5: experts repacked into a %.1f GB host arena in %.1f s\n", arena_bytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (hipHostRegister(arena, arena_bytes, 0) != hipSuccess) {
            (void) hipGetLastError();
            std::fprintf(stderr, "strata-mistral5: could not pin the expert arena\n");
        }
        int n = std::getenv("M5_SLOTS") ? std::atoi(std::getenv("M5_SLOTS")) : -1;
        if (n < 0) {
            size_t fr = 0, tot = 0;
            CK(hipMemGetInfo(&fr, &tot));
            const double reserve = (std::getenv("M5_RESERVE_GB") ? std::atof(std::getenv("M5_RESERVE_GB")) : 3.0) * 1e9;
            n = int(std::max(0.0, (double(fr) - reserve) / (double(kSlotBytes) * n_moe)));
        }
        n = std::min(n, kE);
        size_t on_card = 0;
        heat.assign(n_moe, std::vector<float>(kE, 0.f));
        if (!profile_in.empty()) {   // a saved usage profile: each layer starts with its most used experts on the card
            FILE* pf = std::fopen(profile_in.c_str(), "rb");
            std::vector<float> h(size_t(n_moe) * kE);
            if (pf && std::fread(h.data(), 4, h.size(), pf) == h.size()) {
                for (int l = 0; l < n_moe; ++l) for (int e = 0; e < kE; ++e) heat[l][e] = h[size_t(l) * kE + e];
                std::fprintf(stderr, "strata-mistral5: expert usage profile %s\n", profile_in.c_str());
            } else std::fprintf(stderr, "strata-mistral5: could not read the expert profile %s (skipped)\n", profile_in.c_str());
            if (pf) std::fclose(pf);
        }
        for (Block& b : B) {
            if (b.ffn != 'E') continue;
            b.n_slots = n;
            b.slot_h.assign(kE, -1);
            std::vector<int> order(kE);
            for (int e = 0; e < kE; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return heat[b.moe][x] > heat[b.moe][y]; });
            if (n) {
                CK(hipMalloc(&b.slots, size_t(n) * kSlotBytes));
                for (int j = 0; j < n; ++j) {
                    const int e = order[j];
                    b.slot_h[e] = j;
                    CK(hipMemcpy(b.slots + size_t(j) * kSlotBytes, arena + (size_t(b.moe) * kE + e) * kSlotBytes, kSlotBytes, hipMemcpyHostToDevice));
                }
            }
            on_card += n;
            loaded += size_t(n) * kSlotBytes;
            CK(hipMalloc(&b.slot, kE * 4));
            CK(hipMemcpy(b.slot, b.slot_h.data(), kE * 4, hipMemcpyHostToDevice));
        }
        CK(hipHostMalloc((void**) &hy_s, sizeof(HyShared), hipHostMallocMapped));
        std::memset((void*) hy_s, 0, sizeof(HyShared));
        CK(hipHostGetDevicePointer((void**) &hy_s_dev, hy_s, 0));
        CK(hipMalloc(&hy_ctr, 4));
        CK(hipMemset(hy_ctr, 0, 4));
        std::fprintf(stderr, "strata-mistral5: %zu of %d experts on the card (%.1f GB), the rest on the CPU\n", on_card, n_moe * kE,
                     on_card * double(kSlotBytes) / 1e9);
    }

    void reset() {
        for (Block& b : B)
            if (b.mixer == 'M') {
                CK(hipMemset(b.convs, 0, size_t(kConvC) * 3 * 4));
                CK(hipMemset(b.ssm, 0, size_t(kNh) * kDv * kDk * 4));
            }
        pos = 0;
        CK(hipMemset(state, 0, 4));
        CK(hipDeviceSynchronize());
    }

    void mv(const W8& W, const float* in, const float* nw, float* out, int acc = 0, int act = 0) {
        k_mv8<<<W.rows / kMvRows, 256, W.K * 4, sm>>>(W, in, nw, out, acc, act);
    }
    // block i of a writing step (kernels only)
    void record_block(const Block& b) {
        const bool moe = b.ffn == 'E';
        k_read<<<1, 1024, 0, sm>>>(S, b.fac, b.attn_norm, x, moe ? b.fac + 9 : nullptr, b.sc_norm, xsc);
        if (moe) {
            mv(b.lat_down, xsc, nullptr, lat);
            k_router<<<kE / 4, 128, 0, sm>>>(xsc, b.router, b.rbias, lat, rl, idx, wts, b.slot, ridx, done, hy_s_dev, hy_ctr);
        }
        if (b.mixer == 'M') {
            mv(b.proj, x, nullptr, proj);
            k_mvb<<<kDB / 8, 256, 0, sm>>>(b.db, x, kDB, kD, db);
            k_gdp_dec<<<kNh, 256, 0, sm>>>(proj, db, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, b.onorm, y);
            mv(b.gdp_out, y, nullptr, upd);
        } else {
            mv(b.qkv, x, nullptr, qkv);
            if (ix_on) {
                k_mvb<<<kIxD / 8, 256, 0, sm>>>(b.ix_wk, x, kIxD, kD, ixk);
                k_ix_key<<<1, kIxD, 0, sm>>>(ixk, b.ix_kn_w, b.ix_kn_b, b.KI, state, 0);
                k_ln<<<1, 256, 0, sm>>>(x, b.ix_qn_w, b.ix_qn_b, kD, ixx);
                k_mvb<<<kIxH * kIxD / 8, 256, 0, sm>>>(b.ix_wq, ixx, kIxH * kIxD, kD, ixq);
                k_mvb<<<1, 256, 0, sm>>>(b.ix_wp, x, kIxH, kD, ixw);
                k_ix_score<<<dim3((max_ctx + 255) / 256, 1), 256, 0, sm>>>(ixq, ixw, b.KI, state, 0, ixs, max_ctx);
                k_ix_topk<<<1, 1024, 0, sm>>>(ixs, max_ctx, state, 0, ixl, ixn);
            }
            k_att_dec<<<kAttnChunks, 256, 0, sm>>>(qkv, b.K, b.V, part, state, ix_on ? ixl : nullptr, ix_on ? ixn : nullptr);
            k_att_merge<<<kHq, kHd, 0, sm>>>(part, att);
            mv(b.att_out, att, nullptr, upd);
        }
        k_write<<<kD / 256, 256, 0, sm>>>(S, upd, nullptr, b.fac + 3, b.fac + 6);
        if (!b.ffn) return;
        k_read<<<1, 1024, 0, sm>>>(S, b.fac + 12, b.ffn_norm, x, nullptr, nullptr, nullptr);
        mv(b.up, x, nullptr, hid, 0, 1);
        mv(b.down, hid, nullptr, upd);
        if (moe) {
            k_moe_up<<<kTop * kFfE / kMvRows, 256, 0, sm>>>(lat, b.slots, ridx, act);
            k_moe_down<<<dim3(kLat / kMvRows, kTop), 256, 0, sm>>>(act, b.slots, ridx, ye);
            k_moe_combine<<<(kLat + 255) / 256, 256, 0, sm>>>(laty, ye, ridx, wts, hy_s_dev, hy_ctr);
            mv(b.lat_up, laty, b.lat_norm, upd, 1);
        }
        k_write<<<kD / 256, 256, 0, sm>>>(S, upd, nullptr, b.fac + 15, b.fac + 18);
    }
    void record_head() {
        k_read<<<1, 1024, 0, sm>>>(S, readout, out_norm, x, nullptr, nullptr, nullptr);
        mv(head, x, nullptr, logits);
        k_argmax64<<<64, 1024, 0, sm>>>(logits, vocab, state, best, done2);
    }
    // the CPU's half of MoE block b: wait for the card's post, compute the experts it does not hold, hand the sum back
    // ---- the adaptive tier (strata-gptoss's): the card's expert slots follow the routing. Each MoE block keeps its
    // number of slots; an expert the CPU computed that is now hotter than the block's coldest resident one takes that
    // one's slot. Heat decays (the increment grows 0.2% a token: a half-life of about 350 tokens). Writing: up to
    // M5_SWAPS (2) swaps after a token, copied from the arena; the prompt path: up to M5_SWAPS_PROMPT (32) a block a
    // chunk, copied from the staging slots on the card. M5_ADAPT=0 keeps the placement fixed.
    std::vector<std::vector<float>> heat;    // [moe block][expert]
    std::string profile_in, profile_out;
    float heat_inc = 1.f;
    std::vector<std::pair<int, int>> missed;   // this token's CPU experts (block index, expert)
    size_t n_swaps = 0;
    static bool adapt_on() { static const bool on = !(std::getenv("M5_ADAPT") && std::atoi(std::getenv("M5_ADAPT")) == 0); return on; }
    void heat_tick(int tokens) {
        heat_inc *= std::pow(1.002f, float(tokens));
        if (heat_inc > 1e20f) {
            for (auto& l : heat) for (auto& v : l) v /= heat_inc;
            heat_inc = 1.f;
        }
    }
    int coldest(const Block& b) const {
        int c = -1;
        for (int e = 0; e < kE; ++e) if (b.slot_h[e] >= 0 && (c < 0 || heat[b.moe][e] < heat[b.moe][c])) c = e;
        return c;
    }
    bool worth(const Block& b, int e_in, int e_out) const { return heat[b.moe][e_in] > 1.25f * heat[b.moe][e_out] + 2.f * heat_inc; }
    void push_slots(Block& b) {
        CK(hipMemcpyAsync(b.slot, b.slot_h.data(), kE * 4, hipMemcpyHostToDevice, sm));
        CK(hipStreamSynchronize(sm));   // (slot_h may change again before a pageable copy is done)
    }
    void adapt_after_step() {
        heat_tick(1);
        if (!adapt_on() || missed.empty()) { missed.clear(); return; }
        static const int budget = std::getenv("M5_SWAPS") ? std::atoi(std::getenv("M5_SWAPS")) : 2;
        std::sort(missed.begin(), missed.end(), [&](const auto& a, const auto& c) { return heat[B[a.first].moe][a.second] > heat[B[c.first].moe][c.second]; });
        int done = 0;
        for (const auto& mm : missed) {
            if (done >= budget) break;
            Block& b = B[mm.first];
            if (b.slot_h[mm.second] >= 0 || !b.n_slots) continue;
            const int c = coldest(b);
            if (c < 0 || !worth(b, mm.second, c)) continue;
            const int sl = b.slot_h[c];
            CK(hipMemcpyAsync(b.slots + size_t(sl) * kSlotBytes, arena + (size_t(b.moe) * kE + mm.second) * kSlotBytes, kSlotBytes, hipMemcpyHostToDevice, sm));
            b.slot_h[mm.second] = sl;
            b.slot_h[c] = -1;
            push_slots(b);
            ++n_swaps;
            ++done;
        }
        missed.clear();
    }
    void save_profile() const {
        if (profile_out.empty()) return;
        std::vector<float> h(size_t(n_moe) * kE);
        for (int l = 0; l < n_moe; ++l) for (int e = 0; e < kE; ++e) h[size_t(l) * kE + e] = heat[l][e] / heat_inc;
        const std::string tmp = profile_out + ".tmp";
        FILE* pf = std::fopen(tmp.c_str(), "wb");
        if (!pf) return;
        const bool ok = std::fwrite(h.data(), 4, h.size(), pf) == h.size();
        std::fclose(pf);
        if (ok) std::rename(tmp.c_str(), profile_out.c_str());
    }
    void hy_serve(const Block& b) {
        volatile HyShared* H = hy_s;
        const uint32_t sq = ++hy_seq;
        const auto w0 = std::chrono::steady_clock::now();
        for (long spin = 0; H->in_seq < sq; ++spin) {
            __builtin_ia32_pause();
            if ((spin & 0xfffff) == 0xfffff && std::chrono::steady_clock::now() - w0 > std::chrono::seconds(30)) {
                std::fprintf(stderr, "strata-mistral5: the card never posted MoE block %d (%s)\n", b.moe, hipGetErrorString(hipStreamQuery(sm)));
                std::exit(1);
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto w1 = std::chrono::steady_clock::now();
        hy_t_wait += std::chrono::duration<double>(w1 - w0).count();
        m5_cpu::Expert ex[kTop];
        float w[kTop];
        int n = 0;
        const int bi = int(&b - B.data());
        for (int k = 0; k < kTop; ++k) {
            const int e = H->idx[k];
            heat[b.moe][e] += heat_inc;
            if (b.slot_h[e] >= 0) { ++hy_card; continue; }
            missed.emplace_back(bi, e);
            const uint8_t* s = arena + (size_t(b.moe) * kE + e) * kSlotBytes;
            ex[n] = {{s, s + kUpQ}, {s + kUpQ + kUpE, s + kUpQ + kUpE + kDnQ}};
            w[n++] = H->w[k];
        }
        hy_cpu += n;
        if (n) m5_cpu::moe((const float*) H->x, kLat, kFfE, n, ex, w, kClamp, (float*) H->y);
        H->has = n > 0;
        hy_t_cpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - w1).count();
        std::atomic_thread_fence(std::memory_order_release);
        H->out_seq = sq;
    }
    void step() {
        if (pos >= max_ctx) { std::fprintf(stderr, "strata-mistral5: context full (%d)\n", max_ctx); std::exit(1); }
        static const bool no_graph = std::getenv("M5_NO_GRAPH") != nullptr;
        m5_cpu::set_active(true);
        if (no_graph) {
            k_embed<<<kD / 256, 256, 0, sm>>>(embed, state, S);
            for (const Block& b : B) {
                record_block(b);
                if (b.ffn == 'E') hy_serve(b);
            }
            record_head();
        } else {
            if (!graph) {
                hipGraph_t gr;
                CK(hipStreamBeginCapture(sm, hipStreamCaptureModeThreadLocal));
                k_embed<<<kD / 256, 256, 0, sm>>>(embed, state, S);
                for (const Block& b : B) record_block(b);
                record_head();
                CK(hipStreamEndCapture(sm, &gr));
                CK(hipGraphInstantiate(&graph, gr, nullptr, nullptr, 0));
                CK(hipGraphDestroy(gr));
            }
            CK(hipGraphLaunch(graph, sm));
            for (const Block& b : B) if (b.ffn == 'E') hy_serve(b);
        }
        m5_cpu::set_active(false);
        ++pos;
        adapt_after_step();
    }
    int next_token() {
        CK(hipMemcpyAsync(host_state, state, 8, hipMemcpyDeviceToHost, sm));
        CK(hipStreamSynchronize(sm));
        return host_state[1];
    }
    // ---- the prompt path (m5_prefill.cuh): chunks of up to TC tokens
    int TC = 0, n_stage = 0, max_passes = 0, max_tiles = 0;
    hipStream_t sc, sc2;                       // the prompt path's copy streams (staged experts)
    hipEvent_t ev_copied2[2][2];               // [half][stream]
    hipEvent_t ev_copied[2], ev_free[2];       // the two staging halves: filled / free again
    bool half_used[2] = {false, false};
    size_t n_staged_passes = 0;
    float *pS, *px, *pxsc, *pproj, *pdb, *py, *pupd, *pupd2, *pqkv, *patt, *phid, *plat, *platy, *prl, *pwts, *pYu = nullptr, *pYd, *pxs, *pxs2;
    float* plog_all = nullptr;
    uint16_t *pxh, *pxl, *pxh2, *pxl2 = nullptr;
    int *pids, *pidx, *pslot, *psrc, *ptiles;
    float *pixk = nullptr, *pixx = nullptr, *pixq = nullptr, *pixw = nullptr, *pixs = nullptr;
    int *pixl = nullptr, *pixn = nullptr, ix_group = 0;
    const uint8_t** pWp;
    uint8_t* stage = nullptr;
    int *hidx, *hslot, *hsrc, *htiles, *hpos;
    const uint8_t** hWp;
    static int chunk() { static const int n = std::getenv("M5_CHUNK") ? std::max(16, std::atoi(std::getenv("M5_CHUNK"))) : 4096; return n; }
    void pf_alloc(int tc) {
        TC = tc;
        n_stage = std::getenv("M5_STAGE") ? std::max(8, std::atoi(std::getenv("M5_STAGE"))) : 64;
        const size_t R = size_t(TC) * kTop;
        max_passes = 1 + (kE + n_stage - 1) / n_stage;
        max_tiles = 3 * int(R / 64 + kE + 1);
        CK(hipStreamCreateWithFlags(&sc, hipStreamNonBlocking));
        CK(hipStreamCreateWithFlags(&sc2, hipStreamNonBlocking));
        for (int h = 0; h < 2; ++h) for (int q = 0; q < 2; ++q) CK(hipEventCreateWithFlags(&ev_copied2[h][q], hipEventDisableTiming));
        for (int h = 0; h < 2; ++h) { CK(hipEventCreateWithFlags(&ev_copied[h], hipEventDisableTiming)); CK(hipEventCreateWithFlags(&ev_free[h], hipEventDisableTiming)); }
        auto f = [&](float*& p, size_t n) { CK(hipMalloc(&p, n * 4)); };
        auto h = [&](uint16_t*& p, size_t n) { CK(hipMalloc(&p, n * 2)); };
        auto i = [&](int*& p, size_t n) { CK(hipMalloc(&p, n * 4)); };
        f(pS, size_t(TC) * 3 * kD); f(px, size_t(TC) * kD); f(pxsc, size_t(TC) * kD); f(pproj, size_t(TC) * kProj); f(pdb, size_t(TC) * kDB);
        f(py, size_t(TC) * kAq); f(pupd, size_t(TC) * kD); f(pupd2, size_t(TC) * kD); f(pqkv, size_t(TC) * kQkv); f(patt, size_t(TC) * kAq);
        f(phid, size_t(TC) * kFfDense); f(plat, size_t(TC) * kLat); f(platy, size_t(TC) * kLat); f(prl, size_t(TC) * kE); f(pwts, R);
        // (without M5_PF_LO only the router's product reads a lo half: K = kD; the experts' fp32 up result is not kept)
        const bool lo = pf_lo();
        if (lo) f(pYu, R * kFfE);
        f(pYd, R * kLat); f(pxs, TC); f(pxs2, R);
        h(pxh, size_t(TC) * kFfDense); h(pxl, size_t(TC) * (lo ? kFfDense : kD)); h(pxh2, R * kFfE);
        if (lo) h(pxl2, R * kFfE);
        i(pids, TC); i(pidx, R); i(pslot, R); i(psrc, R); i(ptiles, size_t(max_passes) * max_tiles);
        CK(hipMalloc(&pWp, size_t(max_passes) * kE * sizeof(void*)));
        if (max_ctx > kTopKeys) {   // (scores for ix_group queries at a time: about 256 MB)
            ix_group = int(std::clamp<size_t>((size_t(256) << 20) / (size_t(max_ctx) * 4), 1, size_t(TC)));
            f(pixk, size_t(TC) * kIxD); f(pixx, size_t(TC) * kD); f(pixq, size_t(TC) * kIxH * kIxD); f(pixw, size_t(TC) * kIxH);
            f(pixs, size_t(ix_group) * max_ctx);
            i(pixl, size_t(TC) * kTopKeys); i(pixn, TC);
        }
        CK(hipMalloc(&stage, size_t(2) * n_stage * kSlotBytes));
        CK(hipHostMalloc(&hidx, R * 4, 0)); CK(hipHostMalloc(&hslot, R * 4, 0)); CK(hipHostMalloc(&hsrc, R * 4, 0));
        CK(hipHostMalloc(&htiles, size_t(max_passes) * max_tiles * 4, 0)); CK(hipHostMalloc(&hpos, 8, 0));
        CK(hipHostMalloc(&hWp, size_t(max_passes) * kE * sizeof(void*), 0));
    }
    // M5_PF_LO=1: every prompt-path product with the inputs' second fp16 half (near fp32); by default only the router's
    static bool pf_lo() { static const bool on = std::getenv("M5_PF_LO") && std::atoi(std::getenv("M5_PF_LO")); return on; }
    template <class WT>
    void gemm(const WT& W, const float* in, const float* nw, int T, float* out, int ldy, int add = 0, int act = 0, bool lo = pf_lo()) {
        k_split16<<<T, 256, 0, sm>>>(in, nw, W.K, pxh, lo ? pxl : nullptr, pxs);
        const dim3 grid((W.rows + 255) / 256, (T + 63) / 64);
        if (lo) k_gemm8<WT, true><<<grid, 256, 0, sm>>>(W, pxh, pxl, pxs, T, out, ldy, add, act);
        else k_gemm8<WT, false><<<grid, 256, 0, sm>>>(W, pxh, pxl, pxs, T, out, ldy, add, act);
    }
    size_t pf_card = 0, pf_staged = 0;
    // the chunk's routed experts (the router reads the shortcut pxsc): the latent sum per token into platy, then the
    // normed, up-projected result into pupd2
    void pf_moe(Block& b, int T) {
        gemm(b.lat_down, pxsc, nullptr, T, plat, kLat);
        gemm(b.router16, pxsc, nullptr, T, prl, kE, 0, 0, true);   // (the choice of experts: near fp32 always)
        k_pf_topk<<<(T + 7) / 8, 256, 0, sm>>>(prl, b.rbias, T, pidx, pwts);
        CK(hipMemcpyAsync(hidx, pidx, size_t(T) * kTop * 4, hipMemcpyDeviceToHost, sm));
        k_split16<<<T, 256, 0, sm>>>(plat, nullptr, kLat, pxh, pf_lo() ? pxl : nullptr, pxs);
        CK(hipStreamSynchronize(sm));
        mark("moe route");
        // the experts used, card ones first, then the others in batches of n_stage: one pass each
        std::vector<int> cnt(kE, 0);
        for (int r = 0; r < T * kTop; ++r) {
            if (unsigned(hidx[r]) >= unsigned(kE)) { std::fprintf(stderr, "strata-mistral5: expert %d chosen at row %d (the numbers before the router are broken)\n", hidx[r], r); std::exit(1); }
            ++cnt[hidx[r]];
        }
        for (int e = 0; e < kE; ++e) heat[b.moe][e] += float(cnt[e]) * heat_inc;
        static const int promote_budget = std::getenv("M5_SWAPS_PROMPT") ? std::atoi(std::getenv("M5_SWAPS_PROMPT")) : 32;
        int promoted = 0;
        std::vector<std::vector<int>> passes(1);
        int staged = n_stage;   // (the first staged expert opens pass 1: pass 0 holds only the card's)
        for (int e = 0; e < kE; ++e) if (cnt[e] && b.slot_h[e] >= 0) passes[0].push_back(e);
        for (int e = 0; e < kE; ++e)
            if (cnt[e] && b.slot_h[e] < 0) {
                if (staged == n_stage) { passes.emplace_back(); staged = 0; }
                passes.back().push_back(e);
                ++staged;
            }
        // grouped rows in pass order
        std::vector<int> start(kE, 0), fill(kE, 0), pass_r0, pass_r1;
        int r = 0;
        for (const auto& p : passes) {
            pass_r0.push_back(r);
            for (int e : p) { start[e] = r; r += cnt[e]; }
            pass_r1.push_back(r);
        }
        for (int i = 0; i < T * kTop; ++i) {
            const int e = hidx[i], g = start[e] + fill[e]++;
            hsrc[g] = i / kTop;
            hslot[i] = g;
        }
        CK(hipMemcpyAsync(psrc, hsrc, size_t(T) * kTop * 4, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(pslot, hslot, size_t(T) * kTop * 4, hipMemcpyHostToDevice, sm));
        // each pass's tables (its own, so nothing waits for a pass to finish before the next is queued)
        if (int(passes.size()) > max_passes) { std::fprintf(stderr, "strata-mistral5: %zu expert passes (room for %d)\n", passes.size(), max_passes); std::exit(1); }
        std::vector<int> n_tiles(passes.size(), 0);
        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const uint8_t** W = hWp + pi * kE;
            int* tl = htiles + pi * max_tiles;
            const int half = pi == 0 ? 0 : int((n_staged_passes + pi - 1) & 1);
            int j = 0, nt = 0;
            for (int e : passes[pi]) {
                if (b.slot_h[e] >= 0) { W[e] = b.slots + size_t(b.slot_h[e]) * kSlotBytes; ++pf_card; }
                else { W[e] = stage + (size_t(half) * n_stage + j++) * kSlotBytes; ++pf_staged; }
                for (int o = 0; o < cnt[e]; o += 64) { tl[3 * nt] = e; tl[3 * nt + 1] = start[e] + o; tl[3 * nt + 2] = std::min(64, cnt[e] - o); ++nt; }
            }
            n_tiles[pi] = nt;
        }
        CK(hipMemcpyAsync(pWp, hWp, passes.size() * kE * sizeof(void*), hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(ptiles, htiles, passes.size() * max_tiles * 4, hipMemcpyHostToDevice, sm));
        bool moved = false;
        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const auto& p = passes[pi];
            if (p.empty()) continue;
            const uint8_t** W = hWp + pi * kE;
            int half = -1;
            static const bool one_stream = std::getenv("M5_PF_ONESTREAM") != nullptr;   // (a check: copies on the main stream)
            hipStream_t cs = one_stream ? sm : sc;
            if (pi > 0) {   // the copy stream fills this pass's staging half (once the pass that used it last is done)
                half = int(n_staged_passes++ & 1);
                // (M5_COPY_STREAMS, default 2: the copies split over that many streams, each on its own copy engine)
                static const int ncs = one_stream ? 1 : std::clamp(std::getenv("M5_COPY_STREAMS") ? std::atoi(std::getenv("M5_COPY_STREAMS")) : 2, 1, 2);
                hipStream_t css[2] = {cs, ncs > 1 ? sc2 : cs};
                for (int q = 0; q < ncs; ++q) if (half_used[half]) CK(hipStreamWaitEvent(css[q], ev_free[half], 0));
                int qi = 0;
                for (int e : p)
                    CK(hipMemcpyAsync((void*) W[e], arena + (size_t(b.moe) * kE + e) * kSlotBytes, kSlotBytes, hipMemcpyHostToDevice, css[qi++ % ncs]));
                for (int q = 0; q < ncs; ++q) {
                    CK(hipEventRecord(ev_copied2[half][q], css[q]));
                    CK(hipStreamWaitEvent(sm, ev_copied2[half][q], 0));
                }
            }
            const int nt = n_tiles[pi];
            if (pf_lo()) {
                k_gemm_mx_grp<true, true><<<dim3(kFfE / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh, pxl, pxs, psrc, ptiles + pi * max_tiles, pYu);
                const int r0 = pass_r0[pi], rn = pass_r1[pi] - r0;
                k_split16<<<rn, 256, 0, sm>>>(pYu + size_t(r0) * kFfE, nullptr, kFfE, pxh2 + size_t(r0) * kFfE, pxl2 + size_t(r0) * kFfE, pxs2 + r0);
                k_gemm_mx_grp<false, true><<<dim3(kLat / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh2, pxl2, pxs2, nullptr, ptiles + pi * max_tiles, pYd);
            } else {   // (the up product writes fp16 straight into pxh2: no fp32 copy, no split)
                k_gemm_mx_grp<true, false><<<dim3(kFfE / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh, nullptr, pxs, psrc, ptiles + pi * max_tiles, pxh2);
                k_gemm_mx_grp<false, false><<<dim3(kLat / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh2, nullptr, nullptr, nullptr, ptiles + pi * max_tiles, pYd);
            }
            // the hottest of this pass's staged experts move into the coldest card slots (after the products that read them)
            if (half >= 0 && adapt_on() && b.n_slots) {
                std::vector<int> st_e(p.begin(), p.end());
                std::sort(st_e.begin(), st_e.end(), [&](int x, int y) { return heat[b.moe][x] > heat[b.moe][y]; });
                for (int e : st_e) {
                    if (promoted >= promote_budget) break;
                    const int c = coldest(b);
                    if (c < 0 || !worth(b, e, c)) break;
                    const int sl = b.slot_h[c];
                    CK(hipMemcpyAsync(b.slots + size_t(sl) * kSlotBytes, W[e], kSlotBytes, hipMemcpyDeviceToDevice, sm));
                    b.slot_h[e] = sl;
                    b.slot_h[c] = -1;
                    ++promoted; ++n_swaps; moved = true;
                }
            }
            if (half >= 0) { CK(hipEventRecord(ev_free[half], sm)); half_used[half] = true; }
        }
        if (moved) push_slots(b);
        mark("moe experts");
        k_pf_combine<<<T, 256, 0, sm>>>(platy, pYd, pslot, pwts);
        gemm(b.lat_up, platy, b.lat_norm, T, pupd2, kD);
        mark("moe latent up");
    }
    // M5_PF_PROF=1: the prompt path's time by kind of work (the stream waited on after each: slower, for finding where it goes)
    std::map<std::string, double> pft;
    std::chrono::steady_clock::time_point pf_last;
    static bool pf_prof() { static const bool on = std::getenv("M5_PF_PROF") != nullptr; return on; }
    void mark(const char* what) {
        if (!pf_prof()) return;
        CK(hipStreamSynchronize(sm));
        const auto now = std::chrono::steady_clock::now();
        pft[what] += std::chrono::duration<double>(now - pf_last).count();
        pf_last = now;
    }
    void pf_block(Block& b, int T, int p0) {
        const bool moe = b.ffn == 'E';
        mark("other");
        k_read<<<T, 1024, 0, sm>>>(pS, b.fac, b.attn_norm, px, moe ? b.fac + 9 : nullptr, b.sc_norm, pxsc);
        mark("read/write");
        if (moe) pf_moe(b, T);
        if (b.mixer == 'M') {
            gemm(b.proj, px, nullptr, T, pproj, kProj);
            gemm(b.db16, px, nullptr, T, pdb, kDB);
            mark("gdp in");
            static const bool gdp_old = std::getenv("M5_GDP_OLD") != nullptr;   // (a check: the token-by-token kernel)
            if (gdp_old) k_gdp_pf<<<dim3(kNh, kGdpG), 256, 0, sm>>>(pproj, pdb, T, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, py);
            else gdp_two_part(sm, pproj, pdb, T, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, py, phid,
                              int(size_t(TC) * kFfDense / (size_t(kNh) * kPrF)));   // (phid is free until the FFN)
            k_gdp_norm<<<T, 256, 0, sm>>>(py, b.onorm);
            mark("gdp scan");
            gemm(b.gdp_out, py, nullptr, T, pupd, kD);
            mark("gdp out");
        } else {
            gemm(b.qkv, px, nullptr, T, pqkv, kQkv);
            k_pf_kv<<<T, kHd, 0, sm>>>(pqkv, b.K, b.V, p0);
            mark("att in");
            const bool sparse = b.KI && p0 + T > kTopKeys;
            if (b.KI) {
                gemm(b.ix_wk16, px, nullptr, T, pixk, kIxD);
                k_ix_key<<<T, kIxD, 0, sm>>>(pixk, b.ix_kn_w, b.ix_kn_b, b.KI, nullptr, p0);
            }
            if (sparse) {
                k_ln<<<T, 256, 0, sm>>>(px, b.ix_qn_w, b.ix_qn_b, kD, pixx);
                gemm(b.ix_wq16, pixx, nullptr, T, pixq, kIxH * kIxD);
                gemm(b.ix_wp16, px, nullptr, T, pixw, kIxH);
                for (int t0 = 0; t0 < T; t0 += ix_group) {
                    const int g = std::min(ix_group, T - t0), nmax = p0 + t0 + g;
                    k_ix_score<<<dim3((nmax + 255) / 256, g), 256, 0, sm>>>(pixq + size_t(t0) * kIxH * kIxD, pixw + t0 * kIxH, b.KI, nullptr,
                                                                            p0 + t0, pixs, max_ctx);
                    k_ix_topk<<<g, 1024, 0, sm>>>(pixs, max_ctx, nullptr, p0 + t0, pixl + size_t(t0) * kTopKeys, pixn + t0);
                }
            }
            mark("att index");
            static const bool att_old = std::getenv("M5_PF_ATT_OLD") != nullptr;   // (a check: the earlier one-key-at-a-time kernel)
            if (att_old) k_pf_att<<<T, 256, 0, sm>>>(pqkv, b.K, b.V, p0, patt, sparse ? pixl : nullptr, sparse ? pixn : nullptr);
            else k_pf_att_mma<<<T, 64, 0, sm>>>(pqkv, b.K, b.V, p0, patt, sparse ? pixl : nullptr, sparse ? pixn : nullptr);
            mark("att core");
            gemm(b.att_out, patt, nullptr, T, pupd, kD);
            mark("att out");
        }
        k_write<<<dim3(kD / 256, T), 256, 0, sm>>>(pS, pupd, nullptr, b.fac + 3, b.fac + 6);
        if (!b.ffn) return;
        k_read<<<T, 1024, 0, sm>>>(pS, b.fac + 12, b.ffn_norm, px, nullptr, nullptr, nullptr);
        mark("read/write");
        gemm(b.up, px, nullptr, T, phid, b.up.rows, 0, 1);
        gemm(b.down, phid, nullptr, T, pupd, kD);
        mark(moe ? "shared expert" : "dense ffn");
        k_write<<<dim3(kD / 256, T), 256, 0, sm>>>(pS, pupd, moe ? pupd2 : nullptr, b.fac + 15, b.fac + 18);
        mark("read/write");
    }
    // T tokens at positions pos .. pos + T - 1; the last one's logits and next token as a writing step leaves them.
    // row_logits(t): every row's logits (one at a time in logits) when given.
    void prefill_chunk(const int* toks, int T, const std::function<void(int)>& row_logits = nullptr) {
        if (pos + T > max_ctx) { std::fprintf(stderr, "strata-mistral5: context full (%d)\n", max_ctx); std::exit(1); }
        CK(hipMemcpyAsync(pids, toks, size_t(T) * 4, hipMemcpyHostToDevice, sm));
        k_pf_embed<<<T, 256, 0, sm>>>(embed, pids, pS);
        if (pf_prof() && pft.empty()) pf_last = std::chrono::steady_clock::now();
        mark("other");
        for (Block& b : B) pf_block(b, T, pos);
        mark("other");
        heat_tick(T);
        k_read<<<T, 1024, 0, sm>>>(pS, readout, out_norm, px, nullptr, nullptr, nullptr);
        if (row_logits) {
            constexpr int G = 256;   // (every row's logits, a group of rows at a time)
            if (!plog_all) CK(hipMalloc(&plog_all, size_t(G) * vocab * 4));
            for (int t0 = 0; t0 < T; t0 += G) {
                const int g = std::min(G, T - t0);
                gemm(head, px + size_t(t0) * kD, nullptr, g, plog_all, vocab);
                for (int t = 0; t < g; ++t) {
                    CK(hipMemcpyAsync(logits, plog_all + size_t(t) * vocab, size_t(vocab) * 4, hipMemcpyDeviceToDevice, sm));
                    CK(hipStreamSynchronize(sm));
                    row_logits(t0 + t);
                }
            }
        } else mv(head, px + size_t(T - 1) * kD, nullptr, logits);
        hpos[0] = pos + T - 1;
        CK(hipMemcpyAsync(state, hpos, 4, hipMemcpyHostToDevice, sm));
        k_argmax64<<<64, 1024, 0, sm>>>(logits, vocab, state, best, done2);
        CK(hipStreamSynchronize(sm));
        pos += T;
    }
    void prefill(const std::vector<int>& ids, const std::function<void(int)>& row_logits = nullptr) {
        for (size_t i = 0; i < ids.size(); i += TC) {
            const int T = int(std::min<size_t>(TC, ids.size() - i));
            prefill_chunk(ids.data() + i, T, row_logits);
        }
    }
    // the prompt's tokens one writing step each
    void feed(const std::vector<int>& toks, const std::function<void()>& after_each = nullptr) {
        int* pin = nullptr;
        CK(hipHostMalloc(&pin, std::max<size_t>(toks.size(), 1) * 4, 0));
        std::memcpy(pin, toks.data(), toks.size() * 4);
        for (size_t i = 0; i < toks.size(); ++i) {
            CK(hipMemcpyAsync(state + 1, pin + i, 4, hipMemcpyHostToDevice, sm));
            step();
            if (after_each) after_each();
        }
        CK(hipStreamSynchronize(sm));
        CK(hipHostFree(pin));
    }
    // the serving path's restart point: 0 starts the conversation again; any other position must be where the cache
    // already is (the delta-product states cannot be rewound)
    void set_pos(int p) {
        if (p == 0) reset();
        else if (p != pos) { std::fprintf(stderr, "strata-mistral5: cannot move from position %d to %d\n", pos, p); std::exit(1); }
    }
};

#include "m5_serve.cuh"

}  // namespace

int main(int argc, char** argv) {
    setenv("GPU_MAX_HW_QUEUES", "2", 0);
    std::string path, ids_s, top_path, logits_path, prof_in, prof_out;
    int n_new = 0, ctx = 4096;
    bool serve_mode = false;
    std::vector<int> eos_ids = {2};   // </s>
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--model") path = next();
        else if (a == "--ids") {
            ids_s = next();
            if (!ids_s.empty() && ids_s[0] == '@') {
                std::ifstream f(ids_s.substr(1));
                ids_s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
        } else if (a == "--new") n_new = std::stoi(next());
        else if (a == "--top") top_path = next();
        else if (a == "--logits") logits_path = next();
        else if (a == "--max-ctx" || a == "--max-context") ctx = std::stoi(next());
        else if (a == "--serve") serve_mode = true;
        else if (a == "--expert-profile") prof_in = next();
        else if (a == "--expert-profile-save") prof_out = next();
        else if (a == "--eos-ids") {
            eos_ids.clear();
            std::stringstream es(next());
            for (std::string v; std::getline(es, v, ',');) eos_ids.push_back(std::stoi(v));
        } else if (a == "--vision") {}
        else if (a == "--vram-reserve-mib") next();
        else { std::fprintf(stderr, "usage: strata-mistral5 --model DIR --ids 1,2,3|@FILE [--new N] [--top FILE] [--logits FILE] [--max-ctx N] [--expert-profile FILE] [--expert-profile-save FILE] [--serve]\n"); return 2; }
    }
    if (path.empty() || (ids_s.empty() && !serve_mode)) { std::fprintf(stderr, "strata-mistral5: --model and --ids are needed\n"); return 2; }
    std::vector<int> ids;
    {
        for (char& c : ids_s) if (c == ' ' || c == '\n' || c == '\r' || c == '\t') c = ',';
        std::stringstream ss(ids_s);
        for (std::string v; std::getline(ss, v, ',');) if (!v.empty()) ids.push_back(std::stoi(v));
    }
    const auto t0 = std::chrono::steady_clock::now();
    Model m(path, ctx, prof_in, prof_out);
    {
        size_t fr = 0, tot = 0;
        CK(hipMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-mistral5: %.1f GB on the card in %.1f s, %.2f GB free; K/V for %d positions %.2f GB\n", m.loaded / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), fr / 1e9, ctx, m.kv_bytes / 1e9);
    }
    if (serve_mode) return serve(m, eos_ids, m.TC);
    std::vector<float> lg(m.vocab);
    FILE* lf = logits_path.empty() ? nullptr : std::fopen(logits_path.c_str(), "wb");
    FILE* top = top_path.empty() ? nullptr : std::fopen(top_path.c_str(), "w");
    auto write_top = [&]() {
        CK(hipMemcpy(lg.data(), m.logits, lg.size() * 4, hipMemcpyDeviceToHost));
        if (lf) std::fwrite(lg.data(), 4, lg.size(), lf);
        if (!top) return;
        double mx = *std::max_element(lg.begin(), lg.end()), s = 0;
        for (float v : lg) s += std::exp(double(v) - mx);
        const double lse = mx + std::log(s);
        std::vector<int> o(lg.size());
        for (size_t i = 0; i < o.size(); ++i) o[i] = int(i);
        std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        for (int j = 0; j < 5; ++j) std::fprintf(top, "%d:%.5f%s", o[j], lg[o[j]] - lse, j < 4 ? " " : "\n");
    };
    const auto t1 = std::chrono::steady_clock::now();
    if (std::getenv("M5_TOKWISE")) m.feed(ids, [&]() { if (lf || top) write_top(); });
    else if (lf || top) m.prefill(ids, [&](int) { write_top(); });
    else m.prefill(ids);
    if (!m.pft.empty()) {
        double tot = 0;
        for (const auto& [k, v] : m.pft) tot += v;
        for (const auto& [k, v] : m.pft) std::fprintf(stderr, "strata-mistral5: prompt %-14s %7.3f s %5.1f%%\n", k.c_str(), v, 100 * v / tot);
    }
    if (m.pf_card + m.pf_staged)
        std::fprintf(stderr, "strata-mistral5: prompt experts %zu from the card, %zu copied in\n", m.pf_card, m.pf_staged);
    const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    const auto t2 = std::chrono::steady_clock::now();
    m.hy_t_wait = m.hy_t_cpu = 0;
    m.hy_cpu = m.hy_card = 0;
    for (int n = 0; n < n_new; ++n) {
        const int nxt = m.next_token();
        std::printf("%d%s", nxt, n + 1 < n_new ? "," : "\n");
        std::fflush(stdout);
        m.step();
        if (lf || top) write_top();
    }
    CK(hipStreamSynchronize(m.sm));
    const double write_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    if (lf) std::fclose(lf);
    if (top) std::fclose(top);
    std::fprintf(stderr, "strata-mistral5: read %zu in %.2f s (%.1f per second), wrote %d in %.2f s (%.2f per second)\n", ids.size(), read_s,
                 ids.size() / read_s, n_new, write_s, n_new / std::max(write_s, 1e-9));
    if (n_new > 0)
        std::fprintf(stderr, "strata-mistral5: %.0f%% of the chosen experts on the card; a token: %.2f ms waiting for the card's post, %.2f ms on the CPU\n",
                     100.0 * m.hy_card / std::max<size_t>(1, m.hy_card + m.hy_cpu), m.hy_t_wait * 1e3 / n_new, m.hy_t_cpu * 1e3 / n_new);
    std::fprintf(stderr, "strata-mistral5: %zu expert swaps\n", m.n_swaps);
    m.save_profile();
    return 0;
}
