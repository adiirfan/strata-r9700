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
#include "m5_image.hpp"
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
constexpr int kNT = 4;   // a checking step's most rows (the word and up to three guesses)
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
// the same with x straight from memory (cached) and every load of a lane's rows issued before the sums: a warp RPW
// rows, NCL 16-byte chunks a lane (K up to 512 NCL); no norm
template <int RPW, int NCL>
__device__ __forceinline__ void mv8x_dev(int bid, W8 W, const float* __restrict__ x, const float* __restrict__ nw, float* y, int acc_, int act) {
    const int lane = threadIdx.x & 31, r0 = (bid * 8 + (threadIdx.x >> 5)) * RPW, K = W.K, nc = K / 16;
    if (r0 >= W.rows) return;
    float rn = 1.f;   // (x = rmsnorm(x) * nw when nw: each warp sums the squares itself)
    if (nw) {
        float ss = 0;
        for (int i = lane * 4; i < K; i += 128) { const float4 v = *(const float4*) (x + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
        rn = rsqrtf(warp_sum(ss) / K + kEps);
    }
    uint4 w[RPW][NCL];
    __half d[RPW][NCL];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int i = 0; i < NCL; ++i) {
            const int c = lane + 32 * i;
            const bool ok = c < nc && r0 + r < W.rows;
            w[r][i] = ok ? *(const uint4*) (W.q + size_t(r0 + r) * K + c * 16) : make_uint4(0, 0, 0, 0);
            d[r][i] = ok ? W.d[size_t(r0 + r) * (K / 32) + (c >> 1)] : __half(0.f);
        }
    float a[RPW] = {};
#pragma unroll
    for (int i = 0; i < NCL; ++i) {
        const int c = lane + 32 * i;
        float xv[16];
#pragma unroll
        for (int j = 0; j < 16; j += 4) *(float4*) (xv + j) = c < nc ? *(const float4*) (x + c * 16 + j) : make_float4(0, 0, 0, 0);
        if (nw && c < nc)
#pragma unroll
            for (int j = 0; j < 16; ++j) xv[j] *= rn * nw[c * 16 + j];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint32_t ww[4] = {w[r][i].x, w[r][i].y, w[r][i].z, w[r][i].w};
            float t = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int b = 0; b < 4; ++b) t += float(int8_t(ww[j] >> (8 * b))) * xv[j * 4 + b];
            a[r] += __half2float(d[r][i]) * t;
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = warp_sum(a[r]);
        if (act == 1) v = relu2c(v);
        if (lane == 0 && r0 + r < W.rows) y[r0 + r] = acc_ ? y[r0 + r] + v : v;
    }
}
template <int RPW, int NCL>
__global__ void __launch_bounds__(256) k_mv8x(W8 W, const float* __restrict__ x, const float* __restrict__ nw, float* y, int acc_, int act) {
    mv8x_dev<RPW, NCL>(blockIdx.x, W, x, nw, y, acc_, act);
}
// y = W . x for bf16 W (rows, K, K a multiple of 256); a warp a row, 8 rows a block; 16 bytes a lane a load, four at once
__device__ __forceinline__ void mvb_dev(int bid, const uint16_t* W, const float* x, int rows, int K, float* y) {
    const int r = bid * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float acc = 0;
#pragma unroll 4
    for (int i = lane * 8; i < K; i += 256) {
        const uint4 w = *(const uint4*) (W + size_t(r) * K + i);
        const float4 x0 = *(const float4*) (x + i), x1 = *(const float4*) (x + i + 4);
        acc += __uint_as_float(w.x << 16) * x0.x + __uint_as_float(w.x & 0xffff0000u) * x0.y + __uint_as_float(w.y << 16) * x0.z +
               __uint_as_float(w.y & 0xffff0000u) * x0.w + __uint_as_float(w.z << 16) * x1.x + __uint_as_float(w.z & 0xffff0000u) * x1.y +
               __uint_as_float(w.w << 16) * x1.z + __uint_as_float(w.w & 0xffff0000u) * x1.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}
__global__ void __launch_bounds__(256) k_mvb(const uint16_t* W, const float* x, int rows, int K, float* y) { mvb_dev(blockIdx.x, W, x, rows, K, y); }
// the checking step's products: NT rows of x (stride ldx) through W read once, into NT rows of y (stride ldy); a warp
// 4 rows, x rows from memory (cached); x = rmsnorm(x) * nw per row when nw; act 1: the clamped squared ReLU
template <int NT>
__global__ void __launch_bounds__(256) k_mv8n(W8 W, const float* __restrict__ x, int ldx, const float* __restrict__ nw, float* y, int ldy,
                                              int acc_, int act) {
    constexpr int RPW = 4;
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * RPW, K = W.K, nc = K / 16;
    if (r0 >= W.rows) return;
    float rn[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        rn[t] = 1.f;
        if (nw) {
            float ss = 0;
            for (int i = lane * 4; i < K; i += 128) { const float4 v = *(const float4*) (x + size_t(t) * ldx + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
            rn[t] = rsqrtf(warp_sum(ss) / K + kEps);
        }
    }
    float a[NT][RPW] = {};
#pragma unroll 2
    for (int c = lane; c < nc; c += 32) {
        uint4 w[RPW];
        float d[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const bool ok = r0 + r < W.rows;
            w[r] = ok ? *(const uint4*) (W.q + size_t(r0 + r) * K + c * 16) : make_uint4(0, 0, 0, 0);
            d[r] = ok ? __half2float(W.d[size_t(r0 + r) * (K / 32) + (c >> 1)]) : 0.f;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float xv[16];
#pragma unroll
            for (int j = 0; j < 16; j += 4) *(float4*) (xv + j) = *(const float4*) (x + size_t(t) * ldx + c * 16 + j);
            if (nw)
#pragma unroll
                for (int j = 0; j < 16; ++j) xv[j] *= rn[t] * nw[c * 16 + j];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t ww[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
                float tt = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int b = 0; b < 4; ++b) tt += float(int8_t(ww[j] >> (8 * b))) * xv[j * 4 + b];
                a[t][r] += d[r] * tt;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            float v = warp_sum(a[t][r]);
            if (act == 1) v = relu2c(v);
            if (lane == 0 && r0 + r < W.rows) {
                float* o = y + size_t(t) * ldy + r0 + r;
                *o = acc_ ? *o + v : v;
            }
        }
}
// bf16 rows, NT rows of x: a warp a row, 8 rows a block
template <int NT>
__global__ void __launch_bounds__(256) k_mvbn(const uint16_t* W, const float* x, int ldx, int rows, int K, float* y, int ldy) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float acc[NT] = {};
    for (int i = lane * 8; i < K; i += 256) {
        const uint4 w = *(const uint4*) (W + size_t(r) * K + i);
        const float wf[8] = {__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u),
                             __uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u), __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u)};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 x0 = *(const float4*) (x + size_t(t) * ldx + i), x1 = *(const float4*) (x + size_t(t) * ldx + i + 4);
            acc[t] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[size_t(t) * ldy + r] = v;
    }
}

__global__ void k_embed(const uint16_t* table, const int* state, float* S) {   // a bf16 row into all three streams
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kD) return;
    const float v = __uint_as_float(uint32_t(table[size_t(state[1]) * kD + i]) << 16);
    S[i] = v; S[kD + i] = v; S[2 * kD + i] = v;
}
// the checking step's rows: token toks[t] into the three streams of row t; grid (kD / 256, n)
__global__ void k_embed_n(const uint16_t* table, const int* toks, float* S) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= kD) return;
    const float v = __uint_as_float(uint32_t(table[size_t(toks[t]) * kD + i]) << 16);
    float* r = S + size_t(t) * 3 * kD;
    r[i] = v; r[kD + i] = v; r[2 * kD + i] = v;
}
// row t's position for the per-row kernels: vst[2 t] = state[0] + t
__global__ void k_vstate(const int* state, int* vst, int n) {
    if (threadIdx.x < n) { vst[2 * threadIdx.x] = state[0] + threadIdx.x; vst[2 * threadIdx.x + 1] = 0; }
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
// the writing step's k_write and the next k_read in one block of 1024: each thread writes its 3 values of the streams,
// then reads them for the next part
__global__ void __launch_bounds__(1024) k_write_read(float* S, const float* u, const float* wr, const float* ret, const float* f,
                                                     const float* nw, float* out, const float* f2, const float* nw2, float* out2) {
    __shared__ float red[32];
    S += size_t(blockIdx.x) * 3 * kD;   // (grid n: row blockIdx.x)
    u += size_t(blockIdx.x) * kD;
    out += size_t(blockIdx.x) * kD;
    if (out2) out2 += size_t(blockIdx.x) * kD;
    float s0[3], s1[3], s2[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        const float v = u[i];
        s0[j] = S[i] * ret[0] + wr[0] * v;
        s1[j] = S[kD + i] * ret[1] + wr[1] * v;
        s2[j] = S[2 * kD + i] * ret[2] + wr[2] * v;
        S[i] = s0[j]; S[kD + i] = s1[j]; S[2 * kD + i] = s2[j];
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const float* ff = pass ? f2 : f;
        if (!ff) break;
        const float* w = pass ? nw2 : nw;
        float* o = pass ? out2 : out;
        float x[3], ss = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            x[j] = ff[0] * s0[j] + ff[1] * s1[j] + ff[2] * s2[j];
            ss += x[j] * x[j];
        }
        const float r = rsqrtf(block_sum(ss, red) / kD + kEps);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = threadIdx.x + j * 1024;
            o[i] = x[j] * r * w[i];
        }
        __syncthreads();   // (red is used again)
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
struct HyShared {   // (kNT rows: a checking step posts its rows at once; rows says how many)
    float x[kNT][kLat];
    float y[kNT][kLat];
    int idx[kNT][kTop];
    float w[kNT][kTop];
    uint32_t rows, has_row[kNT];
    alignas(128) uint32_t in_seq;
    alignas(128) uint32_t out_seq;
};

// router: logits = R . xs (R bf16, 512 rows), one warp a row, 4 rows a block. The last block to finish picks the top
// 10 of sigmoid(logit) + bias (ties to the lower index), the weights (the chosen sigmoids normalized, times 3.16),
// each one's card slot (-1: the CPU's), and posts the latent input and the choice for the CPU.
__global__ void __launch_bounds__(128) k_router(const float* xsc, const uint16_t* R, const float* rb, const float* lat,
                                                float* logits, int* idx, float* wts, const int* slot, int* ridx,
                                                unsigned* done, HyShared* S, uint32_t* ctr, int row = 0, int post = 1) {
    __shared__ float xs[kD];
    __shared__ bool last;
    for (int i = threadIdx.x; i < kD; i += 128) xs[i] = xsc[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    float acc = 0;
    constexpr int NL = kD / 256;   // (16 bytes a lane a load, all of a row's loads first)
    uint4 wl[NL];
#pragma unroll
    for (int j = 0; j < NL; ++j) wl[j] = *(const uint4*) (R + size_t(r) * kD + lane * 8 + j * 256);
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int i = lane * 8 + j * 256;
        const uint4 w = wl[j];
        acc += __uint_as_float(w.x << 16) * xs[i] + __uint_as_float(w.x & 0xffff0000u) * xs[i + 1] + __uint_as_float(w.y << 16) * xs[i + 2] +
               __uint_as_float(w.y & 0xffff0000u) * xs[i + 3] + __uint_as_float(w.z << 16) * xs[i + 4] + __uint_as_float(w.z & 0xffff0000u) * xs[i + 5] +
               __uint_as_float(w.w << 16) * xs[i + 6] + __uint_as_float(w.w & 0xffff0000u) * xs[i + 7];
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[r] = acc;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float key[kE], sg[kE], picked[kTop];
    __shared__ int sidx[kTop];
    for (int i = threadIdx.x; i < kE; i += 128) {
        sg[i] = sigm(((volatile float*) logits)[i]);
        key[i] = sg[i] + rb[i];
    }
    __syncthreads();
    // the top kTop by one warp, the keys in registers (lane l: experts l, l + 32, ...): the best kTop times, ties to the
    // lower number; no block-wide waits
    if (threadIdx.x < 32) {
        constexpr int M = kE / 32;
        float kv[M];
#pragma unroll
        for (int m = 0; m < M; ++m) kv[m] = key[lane + 32 * m];
        for (int k = 0; k < kTop; ++k) {
            float v = -INFINITY;
            int i = kE;
#pragma unroll
            for (int m = 0; m < M; ++m) if (kv[m] > v) { v = kv[m]; i = lane + 32 * m; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(v, o, 32);
                const int oi = __shfl_xor(i, o, 32);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) if (lane + 32 * m == i) kv[m] = -INFINITY;
            if (lane == 0) { sidx[k] = i; picked[k] = sg[i]; }
        }
    }
    __syncthreads();
    // (the 10 choices finished by 10 threads at once: their slot lookups in parallel)
    if (threadIdx.x < kTop) {
        const int k = threadIdx.x, e = sidx[k];
        float t = 0;
#pragma unroll
        for (int j = 0; j < kTop; ++j) t += picked[j];
        const float w = picked[k] / t * kRScale;
        idx[k] = e;
        wts[k] = w;
        ridx[k] = slot[e];
        if (S) { S->idx[row][k] = e; S->w[row][k] = w; }
    }
    if (S) for (int i = threadIdx.x; i < kLat; i += 128) S->x[row][i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        *done = 0;
        if (S && post) {   // (the last row posts them all)
            S->rows = row + 1;
            __threadfence_system();
            const uint32_t s = *ctr + 1;
            *ctr = s;
            *(volatile uint32_t*) &S->in_seq = s;
            __threadfence_system();
        }
    }
}
// the chosen experts the card holds: act[k][r] = relu2c(up_k . lat); grid kTop * kFfE / 32
__device__ __forceinline__ const uint8_t* slot_at(const uint8_t* slots, const uint8_t* slots2, int n1, int sl) {
    return sl < n1 ? slots + size_t(sl) * kSlotBytes : slots2 + size_t(sl - n1) * kSlotBytes;
}
__global__ void __launch_bounds__(256) k_moe_up(const float* lat, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* act) {
    const int row = blockIdx.x * kMvRows, k = row / kFfE, sl = ridx[k];
    if (sl < 0) return;
    __shared__ float xs[kLat];
    stage_in(xs, lat, nullptr, kLat);
    const int lane = threadIdx.x & 31, r0 = row % kFfE + (threadIdx.x >> 5) * kMvRpw;
    float a[kMvRpw] = {};
    mx_rows<kMvRpw>(up_of(slot_at(slots, slots2, n1, sl)), kLat, r0, xs, lane, a);
#pragma unroll
    for (int r = 0; r < kMvRpw; ++r) {
        const float v = warp_sum(a[r]);
        if (lane == 0) act[k * kFfE + r0 + r] = relu2c(v);
    }
}
// x into shared memory with 4 floats of padding after every 32 (a 4-bit block's values): lanes reading different
// blocks then hit different banks
__device__ __forceinline__ void stage_pad(float* xs, const float* x, int n) {
    for (int i = threadIdx.x; i < n; i += 256) xs[i + (i >> 5) * 4] = x[i];
    __syncthreads();
}
// the card's chosen experts' up products, 8 rows a warp in two groups of 4: 8 lanes a row, 3 blocks a lane (a row is
// 24 blocks); grid kTop * kFfE / 64
constexpr int kUpRw = 8, kDnRw = 4;
__device__ __forceinline__ void moe_up_dev(int bid, const float* lat, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* act) {
    const int row = bid * (8 * kUpRw), k = row / kFfE, sl = ridx[k];
    if (sl < 0) return;
    constexpr int nb = kLat / 32;
    static_assert(nb == 24, "the up rows are 24 blocks");
    __shared__ float xs[nb * 36];
    const int lane = threadIdx.x & 31, r0 = row % kFfE + (threadIdx.x >> 5) * kUpRw, rr = lane >> 3, b0 = (lane & 7) * 3;
    const M4 W = up_of(slot_at(slots, slots2, n1, sl));
    uint4 q[2][3];
    uint32_t e[2][3];
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int r = r0 + g * 4 + rr;
            q[g][i] = *(const uint4*) (W.q + size_t(r) * (kLat / 2) + (b0 + i) * 16);
            e[g][i] = W.e[size_t(r) * nb + b0 + i];
        }
    stage_pad(xs, lat, kLat);   // (after the weight loads are on their way)
    float a0 = 0, a1 = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        a0 += mx_block(q[0][i], e[0][i], xs + (b0 + i) * 36);
        a1 += mx_block(q[1][i], e[1][i], xs + (b0 + i) * 36);
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) { a0 += __shfl_xor(a0, o, 32); a1 += __shfl_xor(a1, o, 32); }
    if ((lane & 7) == 0) {
        act[k * kFfE + r0 + rr] = relu2c(a0);
        act[k * kFfE + r0 + 4 + rr] = relu2c(a1);
    }
}
__global__ void __launch_bounds__(256) k_moe_up2(const float* lat, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* act) {
    moe_up_dev(blockIdx.x, lat, slots, slots2, n1, ridx, act);
}
// the checking step's rows (grid y)
__global__ void __launch_bounds__(256) k_moe_up2n(const float* lat, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* act) {
    const int t = blockIdx.y;
    moe_up_dev(blockIdx.x, lat + t * kLat, slots, slots2, n1, ridx + t * kTop, act + size_t(t) * kTop * kFfE);
}
// y[k][r] = down_k . act_k: a warp 4 rows, two at a time, lane blocks lane + 32 i (a row is 128 blocks), the padded x;
// grid (kLat / 32, kTop)
__device__ __forceinline__ void moe_down_dev(int bx, int by, const float* act, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* y) {
    const int k = by, sl = ridx[k];
    if (sl < 0) return;
    constexpr int nb = kFfE / 32;
    __shared__ float xs[nb * 36];
    const int lane = threadIdx.x & 31, r0 = bx * (8 * kDnRw) + (threadIdx.x >> 5) * kDnRw;
    const M4 W = down_of(slot_at(slots, slots2, n1, sl));
    // a lane's blocks lane, lane + 32, ...: the first block's 4 rows loaded before the staging, the next one's while
    // summing the current one
    uint4 q[kDnRw], qn[kDnRw];
    uint32_t e[kDnRw], en[kDnRw];
#pragma unroll
    for (int g = 0; g < kDnRw; ++g) {
        q[g] = *(const uint4*) (W.q + size_t(r0 + g) * (kFfE / 2) + lane * 16);
        e[g] = W.e[size_t(r0 + g) * nb + lane];
    }
    stage_pad(xs, act + k * kFfE, kFfE);
    float a[kDnRw] = {};
    for (int b = lane; b < nb; b += 32) {
        const int bn = b + 32 < nb ? b + 32 : b;   // (the last round loads its own block again: no branch)
#pragma unroll
        for (int g = 0; g < kDnRw; ++g) {
            qn[g] = *(const uint4*) (W.q + size_t(r0 + g) * (kFfE / 2) + bn * 16);
            en[g] = W.e[size_t(r0 + g) * nb + bn];
        }
#pragma unroll
        for (int g = 0; g < kDnRw; ++g) a[g] += mx_block(q[g], e[g], xs + b * 36);
#pragma unroll
        for (int g = 0; g < kDnRw; ++g) { q[g] = qn[g]; e[g] = en[g]; }
    }
#pragma unroll
    for (int g = 0; g < kDnRw; ++g) {
        const float v = warp_sum(a[g]);
        if (lane == 0) y[k * kLat + r0 + g] = v;
    }
}
__global__ void __launch_bounds__(256) k_moe_down2(const float* act, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* y) {
    moe_down_dev(blockIdx.x, blockIdx.y, act, slots, slots2, n1, ridx, y);
}
__global__ void __launch_bounds__(256) k_moe_down2n(const float* act, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* y) {
    const int t = blockIdx.z;
    moe_down_dev(blockIdx.x, blockIdx.y, act + size_t(t) * kTop * kFfE, slots, slots2, n1, ridx + t * kTop, y + size_t(t) * kTop * kLat);
}
// ---- independent products in one launch (each launch costs the card a few microseconds of idle time): the first
// nblk blocks do one product, the rest the other
template <int RPW, int NCL>   // the delta product's proj (Q8) and its decay / beta rows (bf16), both from x
__global__ void __launch_bounds__(256) k_proj_db(W8 W, const float* x, float* y, int nblk, const uint16_t* Wb, int rowsb, float* yb) {
    if (int(blockIdx.x) < nblk) mv8x_dev<RPW, NCL>(blockIdx.x, W, x, nullptr, y, 0, 0);
    else mvb_dev(blockIdx.x - nblk, Wb, x, rowsb, kD, yb);
}
template <int RPW, int NCL>   // the shared expert's up product (relu2c) and the card's chosen experts' up products
__global__ void __launch_bounds__(256) k_up_both(W8 W, const float* x, float* hid, int nblk, const float* lat, const uint8_t* slots,
                                                 const uint8_t* slots2, int n1, const int* ridx, float* act) {
    if (int(blockIdx.x) < nblk) mv8x_dev<RPW, NCL>(blockIdx.x, W, x, nullptr, hid, 0, 1);
    else moe_up_dev(blockIdx.x - nblk, lat, slots, slots2, n1, ridx, act);
}
template <int RPW, int NCL>   // the shared expert's down product and the chosen experts' down products
__global__ void __launch_bounds__(256) k_down_both(W8 W, const float* hid, float* upd, int nblk, const float* act, const uint8_t* slots,
                                                   const uint8_t* slots2, int n1, const int* ridx, float* ye) {
    if (int(blockIdx.x) < nblk) { mv8x_dev<RPW, NCL>(blockIdx.x, W, hid, nullptr, upd, 0, 0); return; }
    constexpr int nx = kLat / (8 * kDnRw);
    const int id = blockIdx.x - nblk;
    moe_down_dev(id % nx, id / nx, act, slots, slots2, n1, ridx, ye);
}
// y[k][r] = down_k . act_k; grid (kLat / 32, kTop)
__global__ void __launch_bounds__(256) k_moe_down(const float* act, const uint8_t* slots, const uint8_t* slots2, int n1, const int* ridx, float* y) {
    const int k = blockIdx.y, sl = ridx[k];
    if (sl < 0) return;
    __shared__ float xs[kFfE];
    stage_in(xs, act + k * kFfE, nullptr, kFfE);
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * kMvRows + (threadIdx.x >> 5) * kMvRpw;
    float a[kMvRpw] = {};
    mx_rows<kMvRpw>(down_of(slot_at(slots, slots2, n1, sl)), kFfE, r0, xs, lane, a);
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
    const int row = blockIdx.y;   // (grid y: the checking step's rows)
    out += size_t(row) * kLat;
    y += size_t(row) * kTop * kLat;
    ridx += row * kTop;
    wts += row * kTop;
    if (threadIdx.x == 0) {
        has = 0;
        if (S) {
            const uint32_t s = *ctr;
            while (*(volatile uint32_t*) &S->out_seq < s) __builtin_amdgcn_s_sleep(1);
            __threadfence_system();
            has = *(volatile uint32_t*) &S->has_row[row];
        }
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kLat) return;
    float t = 0;
#pragma unroll
    for (int k = 0; k < kTop; ++k) if (ridx[k] >= 0) t += wts[k] * y[k * kLat + i];
    if (has) t += ((volatile float*) S->y[row])[i];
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

// the draft head's input: [rmsnorm(embed(word)) * ne, rmsnorm(x) * nh]; the word is the next one (state[1]) unless
// force[0] (reading a prompt word by word: the prompt's own next word); its position is the step's (state[0] - 1)
__global__ void __launch_bounds__(1024) k_mtp_in(const uint16_t* table, const int* state, const int* force, const float* x,
                                                 const float* ne, const float* nh, float* cat, int* mstate) {
    __shared__ float red[32];
    const int tok = force[0] ? force[1] : state[1];
    float e[3], h[3], se = 0, sh = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        e[j] = __uint_as_float(uint32_t(table[size_t(tok) * kD + i]) << 16);
        h[j] = x[i];
        se += e[j] * e[j];
        sh += h[j] * h[j];
    }
    const float re = rsqrtf(block_sum(se, red) / kD + kEps);
    __syncthreads();
    const float rh = rsqrtf(block_sum(sh, red) / kD + kEps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        cat[i] = e[j] * re * ne[i];
        cat[kD + i] = h[j] * rh * nh[i];
    }
    if (threadIdx.x == 0) { mstate[0] = state[0] - 1; mstate[1] = tok; }
}

// the draft head's input for rows: row j = [rmsnorm(embed(toks[j])) * ne, rmsnorm(hid row j) * nh]; its first position
// posp[0] + off into mstate[0], toks[0] into mstate[1]; grid rows, 1024 threads
__global__ void __launch_bounds__(1024) k_mtp_in_n(const uint16_t* table, const int* toks, const float* hid, const float* ne, const float* nh,
                                                   float* cat, const int* posp, int off, int* mstate) {
    __shared__ float red[32];
    const int r = blockIdx.x, tok = toks[r];
    hid += size_t(r) * kD;
    cat += size_t(r) * 2 * kD;
    float e[3], h[3], se = 0, sh = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        e[j] = __uint_as_float(uint32_t(table[size_t(tok) * kD + i]) << 16);
        h[j] = hid[i];
        se += e[j] * e[j];
        sh += h[j] * h[j];
    }
    const float re = rsqrtf(block_sum(se, red) / kD + kEps);
    __syncthreads();
    const float rh = rsqrtf(block_sum(sh, red) / kD + kEps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        cat[i] = e[j] * re * ne[i];
        cat[kD + i] = h[j] * rh * nh[i];
    }
    if (r == 0 && threadIdx.x == 0) { mstate[0] = posp[0] + off; mstate[1] = tok; }
}

#include "m5_prefill.cuh"
#include "m5_vision.cuh"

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
    uint8_t* slots2 = nullptr;        // n_lend more slots in the prompt buffers, used while writing (slot numbers n_slots and up)
    int n_lend = 0;
    int* slot = nullptr;
    std::vector<int> slot_h;
    std::string pre_e;                // its experts' tensor names: <pre_e><e>.w1.weight ...
    float* snap = nullptr;            // the checking step: the delta-product state after each row but the last (to go back)
};

struct Model {
    std::unique_ptr<m5st::Files> st;
    std::vector<Block> B;
    int n_moe = 0;
    // the draft head (M5_MTP=1): one more block at the end of B (B[nmain]), one stream, its own K/V; it guesses the word
    // after the next from the next word and the last hidden state (x before the head)
    int nmain = 0;
    Block* mtp = nullptr;
    W8 mtp_lin{};
    const float *mtp_ne = nullptr, *mtp_nh = nullptr, *mtp_norm = nullptr;
    float *mS = nullptr, *mcat = nullptr, *mlogits = nullptr;
    int *mstate = nullptr, *mforce = nullptr, *host_mstate = nullptr;
    float* xh = nullptr;   // the hidden rows the draft head reads (copied from x)
    int *vst = nullptr, *vout = nullptr, *vtok = nullptr, *mtok = nullptr, *mctl = nullptr, *hv = nullptr;
    static constexpr size_t kSnapN = size_t(kNh) * kDv * kDk + size_t(kConvC) * 3;   // a delta-product block's state + conv state
    static bool mtp_on() { static const bool on = std::getenv("M5_MTP") && std::atoi(std::getenv("M5_MTP")) > 0; return on; }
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
    int *ixl = nullptr, *ixn = nullptr, *ixcj = nullptr;
    unsigned* ixcu = nullptr;
    IxWork* ixw2 = nullptr;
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
    size_t hy_cpu = 0, hy_card = 0, hy_cpu_unique = 0;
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
        nmain = int(B.size());
        if (mtp_on()) {
            Block b;
            b.mixer = '*';
            b.ffn = 'E';
            b.moe = n_moe++;
            B.push_back(b);
        }
        vocab = int(st->need("output.weight").shape[0]);
        CK(hipStreamCreate(&sm));
        m5_cpu::init(std::getenv("M5_CPU_THREADS") ? std::atoi(std::getenv("M5_CPU_THREADS")) : 0);
        for (Block& b : B) {
            const bool is_mtp = &b - B.data() >= nmain;
            const std::string m = is_mtp ? "mtp_layers.0." : "layers." + std::to_string(b.sm) + ".", f = is_mtp ? m : "layers." + std::to_string(b.sf) + ".";
            b.pre_e = f + "experts.";
            std::vector<float> fac(21, 0.f);
            if (is_mtp) for (int i = 0; i < 21; i += 3) fac[i] = 1.f;   // (one stream: read it, add to it, keep it)
            else for (int i = 0; i < 3; ++i) {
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
        if (mtp_on()) {
            mtp = &B[nmain];
            mtp_lin = up_q8({"mtp_linear.weight"}, 2 * kD);
            mtp_ne = up_f32("mtp_norm_e.weight");
            mtp_nh = up_f32("mtp_norm_h.weight");
            mtp_norm = up_f32("mtp_norm.weight");
            CK(hipMalloc(&mS, kNT * 3 * kD * 4)); CK(hipMemset(mS, 0, kNT * 3 * kD * 4));
            CK(hipMalloc(&mcat, kNT * 2 * kD * 4));
            CK(hipMalloc(&xh, kNT * kD * 4));
            CK(hipMalloc(&vst, 2 * kNT * 4)); CK(hipMalloc(&vout, 2 * kNT * 4)); CK(hipMalloc(&vtok, kNT * 4)); CK(hipMalloc(&mtok, kNT * 4)); CK(hipMalloc(&mctl, 8));
            CK(hipMemset(vtok, 0, kNT * 4));
            CK(hipHostMalloc(&hv, 64 * 4, 0));
            for (Block& b : B)
                if (b.mixer == 'M') { CK(hipMalloc(&b.snap, size_t(kNT - 1) * kSnapN * 4)); kv_bytes += size_t(kNT - 1) * kSnapN * 4; }
            CK(hipMalloc(&mstate, 8)); CK(hipMemset(mstate, 0, 8));
            CK(hipMalloc(&mforce, 8)); CK(hipMemset(mforce, 0, 8));
            CK(hipHostMalloc(&host_mstate, 8, 0));
        }
        head = up_q8({"output.weight"}, kD);
        st->forget(st->need("output.weight"));
        auto f = [&](float*& p, size_t n) { CK(hipMalloc(&p, n * 4)); };
        const int R = mtp ? kNT : 1;   // (rows: a checking step's)
        f(S, R * 3 * kD); f(x, R * kD); f(xsc, R * kD); f(proj, R * kProj); f(db, R * kDB); f(y, R * kAq); f(upd, R * kD); f(upd2, kD); f(qkv, R * kQkv);
        f(att, R * kAq); f(part, size_t(kHq) * kAttnChunks * kAPart); f(hid, R * kFfDense); f(logits, size_t(R) * vocab); if (mtp) f(mlogits, vocab); f(rl, kE); f(wts, R * kTop);
        f(lat, R * kLat); f(laty, R * kLat); f(act, size_t(R) * kTop * kFfE); f(ye, size_t(R) * kTop * kLat);
        CK(hipMalloc(&idx, R * kTop * 4)); CK(hipMalloc(&ridx, R * kTop * 4));
        ix_on = max_ctx > kTopKeys;
        if (ix_on) {
            f(ixk, R * kIxD); f(ixx, R * kD); f(ixq, R * kIxH * kIxD); f(ixw, R * kIxH); f(ixs, max_ctx);
            CK(hipMalloc(&ixl, size_t(R) * kTopKeys * 4)); CK(hipMalloc(&ixn, R * 4)); CK(hipMemset(ixn, 0, R * 4));
            CK(hipMalloc(&ixw2, sizeof(IxWork))); CK(hipMemset(ixw2, 0, sizeof(IxWork)));
            CK(hipMalloc(&ixcu, size_t(max_ctx) * 4)); CK(hipMalloc(&ixcj, size_t(max_ctx) * 4));
        }
        CK(hipMalloc(&best, 64 * sizeof(float2)));
        CK(hipMalloc(&done, 4)); CK(hipMemset(done, 0, 4));
        CK(hipMalloc(&done2, 4)); CK(hipMemset(done2, 0, 4));
        CK(hipMalloc(&state, 8)); CK(hipMemset(state, 0, 8));
        CK(hipHostMalloc(&host_state, 8, 0));
        pf_alloc(chunk());
        load_experts();
        lend_setup();
        ring_setup();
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
            const std::string f = b.pre_e;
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
            size_t got = pf ? std::fread(h.data(), 4, h.size(), pf) : 0;
            if (mtp && got == size_t(n_moe - 1) * kE) { std::fill(h.begin() + got, h.end(), 0.f); got = h.size(); }   // (saved without the draft head)
            if (got == h.size()) {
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
        // (k_mv8x where it fits: no norm, K <= 4096; two rows a warp for the narrow or long matrices)
        static const bool old_mv = std::getenv("M5_MV_OLD") != nullptr;
        const int ncl = (W.K + 511) / 512;
        if (old_mv || W.K % 16 || W.K % 128 || ncl > 8) { k_mv8<<<W.rows / kMvRows, 256, W.K * 4, sm>>>(W, in, nw, out, acc, act); return; }
        const bool two = W.K >= 4096 || W.rows <= 3072;
        const int blocks = (W.rows / (two ? 2 : 1) + 7) / 8;
#define M5_MVX(n) case n: if (two) k_mv8x<2, n><<<blocks, 256, 0, sm>>>(W, in, nw, out, acc, act); else k_mv8x<1, n><<<blocks, 256, 0, sm>>>(W, in, nw, out, acc, act); break;
        switch (ncl) { M5_MVX(1) M5_MVX(2) M5_MVX(3) M5_MVX(4) M5_MVX(5) M5_MVX(6) M5_MVX(7) M5_MVX(8) }
#undef M5_MVX
    }
    // block i of a writing step (kernels only)
    // (each part's write also does the next part's read: M5_SPLIT_RW=1 keeps them apart)
    static bool merge_on() { static const bool on = !std::getenv("M5_NO_MERGE"); return on; }   // (M5_NO_MERGE=1: one launch a product)
    static bool split_rw() { static const bool on = std::getenv("M5_SPLIT_RW") != nullptr; return on; }
    void write_then(const float* wr, const float* ret, const float* f, const float* nw, float* o, const float* f2, const float* nw2, float* o2) {
        if (split_rw()) {
            k_write<<<kD / 256, 256, 0, sm>>>(S, upd, nullptr, wr, ret);
            k_read<<<1, 1024, 0, sm>>>(S, f, nw, o, f2, nw2, o2);
        } else k_write_read<<<1, 1024, 0, sm>>>(S, upd, wr, ret, f, nw, o, f2, nw2, o2);
    }
    // the write at the end of block b, with the read for what comes next (the next block's start or the head)
    void write_next(const Block& b, const float* wr, const float* ret) {
        const size_t bi = size_t(&b - B.data());
        if (&b == mtp) write_then(wr, ret, b.fac, mtp_norm, x, nullptr, nullptr, nullptr);   // (the draft head's output)
        else if (bi + 1 < size_t(nmain)) {
            const Block& n = B[bi + 1];
            const bool nm = n.ffn == 'E';
            write_then(wr, ret, n.fac, n.attn_norm, x, nm ? n.fac + 9 : nullptr, n.sc_norm, xsc);
        } else write_then(wr, ret, readout, out_norm, x, nullptr, nullptr, nullptr);
    }
    void record_block(const Block& b) {
        const bool moe = b.ffn == 'E';
        if (&b == B.data()) k_read<<<1, 1024, 0, sm>>>(S, b.fac, b.attn_norm, x, moe ? b.fac + 9 : nullptr, b.sc_norm, xsc);
        if (moe) {
            mv(b.lat_down, xsc, nullptr, lat);
            k_router<<<kE / 4, 128, 0, sm>>>(xsc, b.router, b.rbias, lat, rl, idx, wts, b.slot, ridx, done, hy_s_dev, hy_ctr);
        }
        if (b.mixer == 'M') {
            if (merge_on() && b.proj.rows == kProj && b.proj.K == kD) {
                const int nb = kProj / 8;
                k_proj_db<1, kD / 512><<<nb + kDB / 8, 256, 0, sm>>>(b.proj, x, proj, nb, b.db, kDB, db);
            } else {
                mv(b.proj, x, nullptr, proj);
                k_mvb<<<kDB / 8, 256, 0, sm>>>(b.db, x, kDB, kD, db);
            }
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
                if (ixd_old()) {
                    k_ix_score<<<dim3((max_ctx + 255) / 256, 1), 256, 0, sm>>>(ixq, ixw, b.KI, state, 0, ixs, max_ctx);
                    k_ix_topk<<<1, 1024, 0, sm>>>(ixs, max_ctx, state, 0, ixl, ixn);
                } else {   // (the whole card: scores and a histogram, the line's bin, a gather, the bin's keys)
                    k_ixd_score<<<(max_ctx + 2047) / 2048, 256, 0, sm>>>(ixq, ixw, b.KI, state, ixs, ixw2);
                    k_ixd_bin<<<1, 1024, 0, sm>>>(state, ixw2);
                    k_ixd_gather<<<(max_ctx + 4095) / 4096, 256, 0, sm>>>(ixs, state, ixw2, ixl, ixcu, ixcj);
                    k_ixd_finish<<<1, 1024, 0, sm>>>(state, ixw2, ixcu, ixcj, ixl, ixn);
                }
            }
            k_att_dec<<<kAttnChunks, 256, 0, sm>>>(qkv, b.K, b.V, part, state, ix_on ? ixl : nullptr, ix_on ? ixn : nullptr);
            k_att_merge<<<kHq, kHd, 0, sm>>>(part, att);
            mv(b.att_out, att, nullptr, upd);
        }
        if (!b.ffn) { write_next(b, b.fac + 3, b.fac + 6); return; }
        write_then(b.fac + 3, b.fac + 6, b.fac + 12, b.ffn_norm, x, nullptr, nullptr, nullptr);
        static const bool moe_old = std::getenv("M5_MOE_OLD") != nullptr;
        if (moe && !moe_old && merge_on() && b.up.rows == kFfSh && b.up.K == kD && b.down.rows == kD && b.down.K == kFfSh) {
            const int nu = kFfSh / 8, nd = kD / 8;   // (one row a warp in the down launch: fewer registers, so the experts' blocks keep more waves)
            k_up_both<1, kD / 512><<<nu + kTop * kFfE / (8 * kUpRw), 256, 0, sm>>>(b.up, x, hid, nu, lat, b.slots, b.slots2, b.n_slots, ridx, act);
            k_down_both<1, kFfSh / 512><<<nd + kTop * kLat / (8 * kDnRw), 256, 0, sm>>>(b.down, hid, upd, nd, act, b.slots, b.slots2, b.n_slots, ridx, ye);
            k_moe_combine<<<(kLat + 255) / 256, 256, 0, sm>>>(laty, ye, ridx, wts, hy_s_dev, hy_ctr);
            mv(b.lat_up, laty, b.lat_norm, upd, 1);
            write_next(b, b.fac + 15, b.fac + 18);
            return;
        }
        mv(b.up, x, nullptr, hid, 0, 1);
        mv(b.down, hid, nullptr, upd);
        if (moe) {
            if (moe_old) {
                k_moe_up<<<kTop * kFfE / kMvRows, 256, 0, sm>>>(lat, b.slots, b.slots2, b.n_slots, ridx, act);
                k_moe_down<<<dim3(kLat / kMvRows, kTop), 256, 0, sm>>>(act, b.slots, b.slots2, b.n_slots, ridx, ye);
            } else {
                k_moe_up2<<<kTop * kFfE / (8 * kUpRw), 256, 0, sm>>>(lat, b.slots, b.slots2, b.n_slots, ridx, act);
                k_moe_down2<<<dim3(kLat / (8 * kDnRw), kTop), 256, 0, sm>>>(act, b.slots, b.slots2, b.n_slots, ridx, ye);
            }
            k_moe_combine<<<(kLat + 255) / 256, 256, 0, sm>>>(laty, ye, ridx, wts, hy_s_dev, hy_ctr);
            mv(b.lat_up, laty, b.lat_norm, upd, 1);
        }
        write_next(b, b.fac + 15, b.fac + 18);
    }
    void record_head() {   // (x was read by the last block's write)
        mv(head, x, nullptr, logits);
        k_argmax64<<<64, 1024, 0, sm>>>(logits, vocab, state, best, done2);
    }
    // the draft head after the head: in = [norm_e(embed(next word)), norm_h(x)] through mtp_linear into its one stream,
    // then the block as any other (its own S and position), norm, the shared head; the guess into mstate[1]
    void record_mtp() {
        k_mtp_in<<<1, 1024, 0, sm>>>(embed, state, mforce, x, mtp_ne, mtp_nh, mcat, mstate);
        mv(mtp_lin, mcat, nullptr, mS);
        float* S0 = S;
        int* st0 = state;
        S = mS;
        state = mstate;
        k_read<<<1, 1024, 0, sm>>>(S, mtp->fac, mtp->attn_norm, x, mtp->fac + 9, mtp->sc_norm, xsc);
        record_block(*mtp);
        mv(head, x, nullptr, mlogits);
        k_argmax64<<<64, 1024, 0, sm>>>(mlogits, vocab, mstate, best, done2);
        S = S0;
        state = st0;
    }
    // ---- the checking step: n rows (the word and the guesses) at positions state[0] .. + n - 1 through every block;
    // the big products read their weights once for all rows, the rest goes row by row
    void mvn(const W8& W, const float* in, int ldx, const float* nw, float* out, int ldy, int n, int acc = 0, int act = 0) {
        const int blocks = (W.rows + 31) / 32;
        switch (n) {
            case 1: k_mv8n<1><<<blocks, 256, 0, sm>>>(W, in, ldx, nw, out, ldy, acc, act); break;
            case 2: k_mv8n<2><<<blocks, 256, 0, sm>>>(W, in, ldx, nw, out, ldy, acc, act); break;
            case 3: k_mv8n<3><<<blocks, 256, 0, sm>>>(W, in, ldx, nw, out, ldy, acc, act); break;
            default: k_mv8n<4><<<blocks, 256, 0, sm>>>(W, in, ldx, nw, out, ldy, acc, act); break;
        }
    }
    void mvbn(const uint16_t* W, int rows, int K, const float* in, int ldx, float* out, int ldy, int n) {
        const int blocks = (rows + 7) / 8;
        switch (n) {
            case 1: k_mvbn<1><<<blocks, 256, 0, sm>>>(W, in, ldx, rows, K, out, ldy); break;
            case 2: k_mvbn<2><<<blocks, 256, 0, sm>>>(W, in, ldx, rows, K, out, ldy); break;
            case 3: k_mvbn<3><<<blocks, 256, 0, sm>>>(W, in, ldx, rows, K, out, ldy); break;
            default: k_mvbn<4><<<blocks, 256, 0, sm>>>(W, in, ldx, rows, K, out, ldy); break;
        }
    }
    void write_then_n(const float* wr, const float* ret, const float* f, const float* nw, float* o, const float* f2, const float* nw2, float* o2, int n) {
        k_write_read<<<n, 1024, 0, sm>>>(S, upd, wr, ret, f, nw, o, f2, nw2, o2);
    }
    void write_next_n(const Block& b, const float* wr, const float* ret, int n) {
        const size_t bi = size_t(&b - B.data());
        if (&b == mtp) write_then_n(wr, ret, b.fac, mtp_norm, x, nullptr, nullptr, nullptr, n);
        else if (bi + 1 < size_t(nmain)) {
            const Block& nb = B[bi + 1];
            const bool nm = nb.ffn == 'E';
            write_then_n(wr, ret, nb.fac, nb.attn_norm, x, nm ? nb.fac + 9 : nullptr, nb.sc_norm, xsc, n);
        } else write_then_n(wr, ret, readout, out_norm, x, nullptr, nullptr, nullptr, n);
    }
    // (positions from vst: k_vstate first)
    void record_block_n(const Block& b, int n) {
        const bool moe = b.ffn == 'E';
        if (&b == B.data()) k_read<<<n, 1024, 0, sm>>>(S, b.fac, b.attn_norm, x, moe ? b.fac + 9 : nullptr, b.sc_norm, xsc);
        if (moe) {   // (the routers first: the CPU works on its experts for all rows meanwhile)
            mvn(b.lat_down, xsc, kD, nullptr, lat, kLat, n);
            for (int t = 0; t < n; ++t)
                k_router<<<kE / 4, 128, 0, sm>>>(xsc + t * kD, b.router, b.rbias, lat + t * kLat, rl, idx + t * kTop, wts + t * kTop, b.slot, ridx + t * kTop,
                                                 done, hy_s_dev, hy_ctr, t, t == n - 1);
        }
        if (b.mixer == 'M') {
            mvn(b.proj, x, kD, nullptr, proj, kProj, n);
            mvbn(b.db, kDB, kD, x, kD, db, kDB, n);
            for (int t = 0; t < n; ++t) {
                k_gdp_dec<<<kNh, 256, 0, sm>>>(proj + t * kProj, db + t * kDB, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, b.onorm, y + t * kZd);
                if (t + 1 < n) {
                    float* sn = b.snap + size_t(t) * kSnapN;
                    CK(hipMemcpyAsync(sn, b.ssm, size_t(kNh) * kDv * kDk * 4, hipMemcpyDeviceToDevice, sm));
                    CK(hipMemcpyAsync(sn + size_t(kNh) * kDv * kDk, b.convs, size_t(kConvC) * 3 * 4, hipMemcpyDeviceToDevice, sm));
                }
            }
            mvn(b.gdp_out, y, kZd, nullptr, upd, kD, n);
        } else {
            mvn(b.qkv, x, kD, nullptr, qkv, kQkv, n);
            if (ix_on) {
                mvbn(b.ix_wk, kIxD, kD, x, kD, ixk, kIxD, n);
                k_ix_key<<<n, kIxD, 0, sm>>>(ixk, b.ix_kn_w, b.ix_kn_b, b.KI, state, 0);
                k_ln<<<n, 256, 0, sm>>>(x, b.ix_qn_w, b.ix_qn_b, kD, ixx);
                mvbn(b.ix_wq, kIxH * kIxD, kD, ixx, kD, ixq, kIxH * kIxD, n);
                mvbn(b.ix_wp, kIxH, kD, x, kD, ixw, kIxH, n);
                for (int t = 0; t < n; ++t) {
                    const int* vs = vst + 2 * t;
                    int* L = ixl + t * kTopKeys;
                    k_ixd_score<<<(max_ctx + 2047) / 2048, 256, 0, sm>>>(ixq + t * kIxH * kIxD, ixw + t * kIxH, b.KI, vs, ixs, ixw2);
                    k_ixd_bin<<<1, 1024, 0, sm>>>(vs, ixw2);
                    k_ixd_gather<<<(max_ctx + 4095) / 4096, 256, 0, sm>>>(ixs, vs, ixw2, L, ixcu, ixcj);
                    k_ixd_finish<<<1, 1024, 0, sm>>>(vs, ixw2, ixcu, ixcj, L, ixn + t);
                }
            }
            for (int t = 0; t < n; ++t) {   // (row t's k / v go to the cache in its own launch: the later rows see them)
                k_att_dec<<<kAttnChunks, 256, 0, sm>>>(qkv + t * kQkv, b.K, b.V, part, vst + 2 * t, ix_on ? ixl + t * kTopKeys : nullptr, ix_on ? ixn + t : nullptr);
                k_att_merge<<<kHq, kHd, 0, sm>>>(part, att + t * kAq);
            }
            mvn(b.att_out, att, kAq, nullptr, upd, kD, n);
        }
        if (!b.ffn) { write_next_n(b, b.fac + 3, b.fac + 6, n); return; }
        write_then_n(b.fac + 3, b.fac + 6, b.fac + 12, b.ffn_norm, x, nullptr, nullptr, nullptr, n);
        mvn(b.up, x, kD, nullptr, hid, b.up.rows, n, 0, 1);
        mvn(b.down, hid, b.up.rows, nullptr, upd, kD, n);
        if (moe) {
            k_moe_up2n<<<dim3(kTop * kFfE / (8 * kUpRw), n), 256, 0, sm>>>(lat, b.slots, b.slots2, b.n_slots, ridx, act);
            k_moe_down2n<<<dim3(kLat / (8 * kDnRw), kTop, n), 256, 0, sm>>>(act, b.slots, b.slots2, b.n_slots, ridx, ye);
            k_moe_combine<<<dim3((kLat + 255) / 256, n), 256, 0, sm>>>(laty, ye, ridx, wts, hy_s_dev, hy_ctr);
            mvn(b.lat_up, laty, kLat, b.lat_norm, upd, kD, n, 1);
        }
        write_next_n(b, b.fac + 15, b.fac + 18, n);
    }
    std::map<int, hipGraphExec_t> vgraph;              // the checking step's, by rows
    std::map<std::pair<int, int>, hipGraphExec_t> mgraph;   // the draft head's, by (rows, guesses)
    void capture(hipGraphExec_t& g, const std::function<void()>& rec) {
        hipGraph_t gr;
        CK(hipStreamBeginCapture(sm, hipStreamCaptureModeThreadLocal));
        rec();
        CK(hipStreamEndCapture(sm, &gr));
        CK(hipGraphInstantiate(&g, gr, nullptr, nullptr, 0));
        CK(hipGraphDestroy(gr));
    }
    // rows vtok[0 .. n - 1] at state[0] ..: each row's next word into vout[2 t + 1], the hidden rows into xh
    void record_check(int n) {
        k_vstate<<<1, 32, 0, sm>>>(state, vst, n);
        k_embed_n<<<dim3(kD / 256, n), 256, 0, sm>>>(embed, vtok, S);
        for (int bi = 0; bi < nmain; ++bi) record_block_n(B[bi], n);
        mvn(head, x, kD, nullptr, logits, vocab, n);
        for (int t = 0; t < n; ++t) k_argmax64<<<64, 1024, 0, sm>>>(logits + size_t(t) * vocab, vocab, vout + 2 * t, best, done2);
        CK(hipMemcpyAsync(xh, x, size_t(n) * kD * 4, hipMemcpyDeviceToDevice, sm));
    }
    // the draft head over m rows (words mtok[j] after hidden rows xh[j], positions mctl[0] + j: the checked rows it has
    // not seen), then k - 1 more guesses from its own output (positions mctl[1] ..); the guesses into vtok[1 .. k]
    void record_draft(int m, int k) {
        float* S0 = S;
        int* st0 = state;
        S = mS;
        state = mstate;
        k_mtp_in_n<<<m, 1024, 0, sm>>>(embed, mtok, xh, mtp_ne, mtp_nh, mcat, mctl, 0, mstate);
        mvn(mtp_lin, mcat, 2 * kD, nullptr, mS, 3 * kD, m);
        k_vstate<<<1, 32, 0, sm>>>(mstate, vst, m);
        k_read<<<m, 1024, 0, sm>>>(mS, mtp->fac, mtp->attn_norm, x, mtp->fac + 9, mtp->sc_norm, xsc);
        record_block_n(*mtp, m);
        mv(dhead(), x + size_t(m - 1) * kD, nullptr, mlogits);
        k_argmax64<<<64, 1024, 0, sm>>>(mlogits, dhead().rows, mstate, best, done2);
        CK(hipMemcpyAsync(vtok + 1, mstate + 1, 4, hipMemcpyDeviceToDevice, sm));
        for (int d = 1; d < k; ++d) {
            k_mtp_in_n<<<1, 1024, 0, sm>>>(embed, vtok + d, d == 1 ? x + size_t(m - 1) * kD : x, mtp_ne, mtp_nh, mcat, mctl + 1, d - 1, mstate);
            mv(mtp_lin, mcat, nullptr, mS);
            k_read<<<1, 1024, 0, sm>>>(mS, mtp->fac, mtp->attn_norm, x, mtp->fac + 9, mtp->sc_norm, xsc);
            record_block(*mtp);
            mv(dhead(), x, nullptr, mlogits);
            k_argmax64<<<64, 1024, 0, sm>>>(mlogits, dhead().rows, mstate, best, done2);
            CK(hipMemcpyAsync(vtok + 1 + d, mstate + 1, 4, hipMemcpyDeviceToDevice, sm));
        }
        S = S0;
        state = st0;
    }
    // the draft head's guesses come from the first M5_MTP_VOCAB words of the table (default all): the head's first rows
    W8 dhead() const {
        static const int nv = std::getenv("M5_MTP_VOCAB") ? std::atoi(std::getenv("M5_MTP_VOCAB")) : 0;
        W8 h = head;
        if (nv > 0 && nv < h.rows) h.rows = nv / 32 * 32;
        return h;
    }
    void run_draft(int m, int k) {
        auto& g = mgraph[{m, k}];
        if (!g) capture(g, [&] { record_draft(m, k); });
        CK(hipGraphLaunch(g, sm));
        for (int d = 0; d < k; ++d) hy_serve(*mtp);
    }
    // after the prompt: guesses from the last hidden state (xh) and the next word (state[1]) at position state[0] - 1
    int spec_k = 0;
    void spec_start(int k) {
        spec_k = k;
        CK(hipMemcpyAsync(hv, state, 8, hipMemcpyDeviceToHost, sm));
        CK(hipStreamSynchronize(sm));
        const int p = hv[0], c = hv[1];
        hv[8] = c; hv[9] = p - 1; hv[10] = p;
        CK(hipMemcpyAsync(mtok, hv + 8, 4, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(vtok, hv + 8, 4, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(mctl, hv + 9, 8, hipMemcpyHostToDevice, sm));
        m5_cpu::set_active(true);
        run_draft(1, k);
        m5_cpu::set_active(false);
    }
    // one checking step: the words it settles (1 .. k + 1) appended to out; state[1] the last of them
    size_t spec_steps = 0, spec_words = 0;
    double spec_t_check = 0, spec_t_draft = 0;
    void spec_step(std::vector<int>& out) {
        const int k = spec_k, n = k + 1;
        if (pos + n + 1 > max_ctx) { std::fprintf(stderr, "strata-mistral5: context full (%d)\n", max_ctx); std::exit(1); }
        lend_start();
        m5_cpu::set_active(true);
        auto& g = vgraph[n];
        if (!g) capture(g, [&] { record_check(n); });
        CK(hipGraphLaunch(g, sm));
        const auto c0 = std::chrono::steady_clock::now();
        for (int bi = 0; bi < nmain; ++bi) if (B[bi].ffn == 'E') hy_serve(B[bi]);
        CK(hipMemcpyAsync(hv, vout, 2 * kNT * 4, hipMemcpyDeviceToHost, sm));
        CK(hipMemcpyAsync(hv + 16, vtok, kNT * 4, hipMemcpyDeviceToHost, sm));
        CK(hipStreamSynchronize(sm));
        const auto c1 = std::chrono::steady_clock::now();
        spec_t_check += std::chrono::duration<double>(c1 - c0).count();
        int a = 0;
        while (a < k && hv[16 + a + 1] == hv[2 * a + 1]) ++a;
        for (int t = 0; t <= a; ++t) out.push_back(hv[2 * t + 1]);
        if (a < k)   // (back to the state after row a)
            for (int bi = 0; bi < nmain; ++bi) {
                const Block& b = B[bi];
                if (b.mixer != 'M') continue;
                const float* sn = b.snap + size_t(a) * kSnapN;
                CK(hipMemcpyAsync(b.ssm, sn, size_t(kNh) * kDv * kDk * 4, hipMemcpyDeviceToDevice, sm));
                CK(hipMemcpyAsync(b.convs, sn + size_t(kNh) * kDv * kDk, size_t(kConvC) * 3 * 4, hipMemcpyDeviceToDevice, sm));
            }
        const int p0 = pos;
        pos += a + 1;
        spec_steps++;
        spec_words += a + 1;
        for (int t = 0; t <= a; ++t) hv[24 + t] = hv[2 * t + 1];   // (the draft head's words: the settled ones)
        hv[32] = pos; hv[33] = hv[2 * a + 1]; hv[34] = p0; hv[35] = pos;
        CK(hipMemcpyAsync(state, hv + 32, 8, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(mtok, hv + 24, (a + 1) * 4, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(vtok, hv + 33, 4, hipMemcpyHostToDevice, sm));
        CK(hipMemcpyAsync(mctl, hv + 34, 8, hipMemcpyHostToDevice, sm));
        run_draft(a + 1, k);
        if (std::getenv("M5_SPEC_PROF")) { CK(hipStreamSynchronize(sm)); spec_t_draft += std::chrono::duration<double>(std::chrono::steady_clock::now() - c1).count(); }
        m5_cpu::set_active(false);
        heat_tick(a);   // (adapt_after_step ticks one more)
        adapt_after_step();
        lend_poll();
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
    static uint8_t* slot_ptr(const Block& b, int sl) {
        return sl < b.n_slots ? b.slots + size_t(sl) * kSlotBytes : b.slots2 + size_t(sl - b.n_slots) * kSlotBytes;
    }
    void push_slots(Block& b) {
        CK(hipMemcpyAsync(b.slot, b.slot_h.data(), kE * 4, hipMemcpyHostToDevice, sm));
        CK(hipStreamSynchronize(sm));   // (slot_h may change again before a pageable copy is done)
    }
    // the writing step's swaps: the cold expert leaves the card's table at once (the CPU takes it), the hot one is copied
    // in on the copy stream and enters the table once the copy is done (no wait for the copy)
    hipEvent_t ev_swap = nullptr;
    std::vector<std::array<int, 3>> swap_q;   // block, expert, slot
    void swap_poll(bool wait) {
        if (swap_q.empty()) return;
        if (wait) CK(hipEventSynchronize(ev_swap));
        else if (hipEventQuery(ev_swap) != hipSuccess) { (void) hipGetLastError(); return; }
        std::vector<char> touched(B.size(), 0);
        for (const auto& q : swap_q) {
            Block& b = B[q[0]];
            if (b.slot_h[q[1]] >= 0) continue;   // (on the card another way meanwhile: the slot stays free)
            b.slot_h[q[1]] = q[2];
            touched[q[0]] = 1;
        }
        for (size_t bi = 0; bi < B.size(); ++bi) if (touched[bi]) push_slots(B[bi]);
        swap_q.clear();
    }
    void adapt_after_step() {
        heat_tick(1);
        swap_poll(false);
        if (!adapt_on() || missed.empty() || !swap_q.empty()) { missed.clear(); return; }
        static const int budget = std::getenv("M5_SWAPS") ? std::atoi(std::getenv("M5_SWAPS")) : 2;
        std::sort(missed.begin(), missed.end(), [&](const auto& a, const auto& c) { return heat[B[a.first].moe][a.second] > heat[B[c.first].moe][c.second]; });
        std::vector<char> touched(B.size(), 0);
        for (const auto& mm : missed) {
            if (int(swap_q.size()) >= budget) break;
            Block& b = B[mm.first];
            if (b.slot_h[mm.second] >= 0 || !b.n_slots) continue;
            bool queued = false;
            for (const auto& q : swap_q) queued |= q[0] == mm.first && q[1] == mm.second;
            if (queued) continue;
            const int c = coldest(b);
            if (c < 0 || !worth(b, mm.second, c)) continue;
            swap_q.push_back({mm.first, mm.second, b.slot_h[c]});
            b.slot_h[c] = -1;
            touched[mm.first] = 1;
            ++n_swaps;
        }
        missed.clear();
        if (swap_q.empty()) return;
        for (size_t bi = 0; bi < B.size(); ++bi) if (touched[bi]) push_slots(B[bi]);   // (syncs sm: no step reads the slots now)
        for (const auto& q : swap_q) {
            const Block& b = B[q[0]];
            CK(hipMemcpyAsync(slot_ptr(b, q[2]), arena + (size_t(b.moe) * kE + q[1]) * kSlotBytes, kSlotBytes, hipMemcpyHostToDevice, sc));
        }
        if (!ev_swap) CK(hipEventCreateWithFlags(&ev_swap, hipEventDisableTiming));
        CK(hipEventRecord(ev_swap, sc));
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
        const int bi = int(&b - B.data()), rows = std::max(1, std::min<int>(kNT, H->rows));
        static const bool hy_skip = std::getenv("M5_HY_SKIP") != nullptr;   // (timing only: the CPU computes nothing, wrong output)
        if (hy_skip) {
            for (int r = 0; r < rows; ++r) H->has_row[r] = 0;
            std::atomic_thread_fence(std::memory_order_release);
            H->out_seq = sq;
            return;
        }
        static const bool rows_old = std::getenv("M5_CPU_ROWS_OLD") != nullptr;   // (a check: each row on its own)
        if (rows > 1 && !rows_old) {   // (each missed expert read once for the rows that chose it)
            m5_cpu::Expert ex[kNT * kTop];
            float w[kNT * kTop * kNT] = {};
            int ue[kNT * kTop], nu = 0;
            for (int r = 0; r < rows; ++r) {
                H->has_row[r] = 0;
                for (int k = 0; k < kTop; ++k) {
                    const int e = H->idx[r][k];
                    heat[b.moe][e] += heat_inc;
                    if (b.slot_h[e] >= 0) { ++hy_card; continue; }
                    int u = 0;
                    while (u < nu && ue[u] != e) ++u;
                    if (u == nu) {
                        ue[nu++] = e;
                        missed.emplace_back(bi, e);
                        const uint8_t* s = arena + (size_t(b.moe) * kE + e) * kSlotBytes;
                        ex[u] = {{s, s + kUpQ}, {s + kUpQ + kUpE, s + kUpQ + kUpE + kDnQ}};
                    }
                    w[u * rows + r] = H->w[r][k];
                    H->has_row[r] = 1;
                    ++hy_cpu;
                }
            }
            hy_cpu_unique += nu;
            if (nu) {
                const float* xs[kNT];
                float* ys[kNT];
                for (int r = 0; r < rows; ++r) { xs[r] = (const float*) H->x[r]; ys[r] = (float*) H->y[r]; }
                m5_cpu::moe_rows(rows, xs, kLat, kFfE, nu, ex, w, kClamp, ys);
            }
        } else for (int r = 0; r < rows; ++r) {
            m5_cpu::Expert ex[kTop];
            float w[kTop];
            int n = 0;
            for (int k = 0; k < kTop; ++k) {
                const int e = H->idx[r][k];
                heat[b.moe][e] += heat_inc;
                if (b.slot_h[e] >= 0) { ++hy_card; continue; }
                missed.emplace_back(bi, e);
                const uint8_t* s = arena + (size_t(b.moe) * kE + e) * kSlotBytes;
                ex[n] = {{s, s + kUpQ}, {s + kUpQ + kUpE, s + kUpQ + kUpE + kDnQ}};
                w[n++] = H->w[r][k];
            }
            hy_cpu += n;
            if (n) m5_cpu::moe((const float*) H->x[r], kLat, kFfE, n, ex, w, kClamp, (float*) H->y[r]);
            H->has_row[r] = n > 0;
        }
        hy_t_cpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - w1).count();
        std::atomic_thread_fence(std::memory_order_release);
        H->out_seq = sq;
    }
    void step() {
        if (pos >= max_ctx) { std::fprintf(stderr, "strata-mistral5: context full (%d)\n", max_ctx); std::exit(1); }
        static const bool no_graph = std::getenv("M5_NO_GRAPH") != nullptr;
        lend_start();
        m5_cpu::set_active(true);
        if (no_graph) {
            k_embed<<<kD / 256, 256, 0, sm>>>(embed, state, S);
            for (int bi = 0; bi < nmain; ++bi) {
                record_block(B[bi]);
                if (B[bi].ffn == 'E') hy_serve(B[bi]);
            }
            record_head();
            if (mtp) { CK(hipMemcpyAsync(xh, x, kD * 4, hipMemcpyDeviceToDevice, sm)); record_mtp(); hy_serve(*mtp); }
        } else {
            if (!graph) {
                hipGraph_t gr;
                CK(hipStreamBeginCapture(sm, hipStreamCaptureModeThreadLocal));
                k_embed<<<kD / 256, 256, 0, sm>>>(embed, state, S);
                for (int bi = 0; bi < nmain; ++bi) record_block(B[bi]);
                record_head();
                if (mtp) { CK(hipMemcpyAsync(xh, x, kD * 4, hipMemcpyDeviceToDevice, sm)); record_mtp(); }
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
        lend_poll();
    }
    size_t mtp_hits = 0, mtp_tries = 0;
    int draft = -1;   // the draft head's guess for the word after the one next_token returns
    int next_token() {
        if (mtp) CK(hipMemcpyAsync(host_mstate, mstate, 8, hipMemcpyDeviceToHost, sm));
        CK(hipMemcpyAsync(host_state, state, 8, hipMemcpyDeviceToHost, sm));
        CK(hipStreamSynchronize(sm));
        if (mtp) draft = host_mstate[1];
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
    uint32_t *pmask = nullptr, *psteps = nullptr;
    const uint8_t** pWp;
    uint8_t* stage = nullptr;
    int *hidx, *hslot, *hsrc, *htiles, *hpos;
    const uint8_t** hWp;
    // phid: the FFN's hidden rows, and before that the scan's per-chunk work (room for one chunk at least: with small
    // pieces the FFN's rows are fewer than one chunk's work, and the scan then made no progress)
    size_t phid_n() const { return std::max(size_t(TC) * kFfDense, size_t(kNh) * kPrF); }
    static int chunk() { static const int n = std::getenv("M5_CHUNK") ? std::max(16, std::atoi(std::getenv("M5_CHUNK"))) : 8192; return n; }
    // ---- the prompt buffers lent to experts while writing: filled at the first writing step after a prompt (on the copy
    // stream, the slots used once the copies are done), handed back at the next prompt piece. M5_NO_LEND=1: off
    uint8_t* lend_base = nullptr;
    size_t lend_bytes = 0;
    hipEvent_t ev_lend;
    int lend_st = 0;                                  // 0 idle, 1 copying, 2 in use
    std::vector<std::array<int, 3>> lend_q;           // block, expert, slot
    void lend_setup() {
        if (std::getenv("M5_NO_LEND") || !n_moe) return;
        int m = int(lend_bytes / (size_t(kSlotBytes) * n_moe)), used = 0;
        for (Block& b : B) {
            if (b.ffn != 'E' || !b.n_slots) continue;
            b.n_lend = std::min(m, kE - b.n_slots);
            b.slots2 = lend_base + size_t(b.moe) * m * kSlotBytes;
            used += b.n_lend;
        }
        if (used) std::fprintf(stderr, "strata-mistral5: %d more expert slots in the prompt buffers while writing\n", used);
    }
    void lend_start() {
        if (lend_st) return;
        lend_q.clear();
        for (int bi = 0; bi < int(B.size()); ++bi) {
            Block& b = B[bi];
            if (!b.n_lend) continue;
            std::vector<int> off;
            for (int e = 0; e < kE; ++e) if (b.slot_h[e] < 0) off.push_back(e);
            const int k = std::min<int>(b.n_lend, int(off.size()));
            std::partial_sort(off.begin(), off.begin() + k, off.end(), [&](int x, int y) { return heat[b.moe][x] > heat[b.moe][y]; });
            for (int j = 0; j < k; ++j) {
                CK(hipMemcpyAsync(slot_ptr(b, b.n_slots + j), arena + (size_t(b.moe) * kE + off[j]) * kSlotBytes, kSlotBytes, hipMemcpyHostToDevice, sc));
                lend_q.push_back({bi, off[j], b.n_slots + j});
            }
        }
        if (lend_q.empty()) return;
        CK(hipEventRecord(ev_lend, sc));
        lend_st = 1;
    }
    void lend_poll() {
        if (lend_st != 1) return;
        if (hipEventQuery(ev_lend) != hipSuccess) { (void) hipGetLastError(); return; }
        std::vector<char> touched(B.size(), 0);
        for (const auto& q : lend_q) {
            Block& b = B[q[0]];
            if (b.slot_h[q[1]] >= 0) continue;   // (moved to the card another way meanwhile)
            b.slot_h[q[1]] = q[2];
            touched[q[0]] = 1;
        }
        for (size_t bi = 0; bi < B.size(); ++bi) if (touched[bi]) push_slots(B[bi]);
        lend_st = 2;
    }
    void reclaim() {
        swap_poll(true);
        if (!lend_st) return;
        CK(hipStreamSynchronize(sc));
        CK(hipStreamSynchronize(sm));
        for (Block& b : B) {
            if (!b.n_lend) continue;
            bool ch = false;
            for (int e = 0; e < kE; ++e) if (b.slot_h[e] >= b.n_slots) { b.slot_h[e] = -1; ch = true; }
            if (ch) push_slots(b);
        }
        lend_st = 0;
    }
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
        // the biggest scratch buffers share one area (only a prompt piece uses them: lent to experts while writing)
        std::vector<std::pair<void**, size_t>> lendable;
        auto L = [&](auto*& p, size_t bytes) { lendable.emplace_back((void**) &p, (bytes + 255) & ~size_t(255)); };
        L(pS, size_t(TC) * 3 * kD * 4); L(pproj, size_t(TC) * kProj * 4); L(pdb, size_t(TC) * kDB * 4); L(py, size_t(TC) * kAq * 4);
        L(pqkv, size_t(TC) * kQkv * 4); L(patt, size_t(TC) * kAq * 4); L(phid, phid_n() * 4); L(pYd, R * kLat * 4);
        L(pxh, size_t(TC) * kFfDense * 2); L(pxh2, R * kFfE * 2); L(stage, size_t(2) * n_stage * kSlotBytes);
        lend_bytes = 0;
        for (const auto& l : lendable) lend_bytes += l.second;
        CK(hipMalloc(&lend_base, lend_bytes));
        for (size_t off = 0; const auto& l : lendable) { *l.first = lend_base + off; off += l.second; }
        CK(hipEventCreateWithFlags(&ev_lend, hipEventDisableTiming));
        f(px, size_t(TC) * kD); f(pxsc, size_t(TC) * kD); f(pupd, size_t(TC) * kD); f(pupd2, size_t(TC) * kD);
        f(plat, size_t(TC) * kLat); f(platy, size_t(TC) * kLat); f(prl, size_t(TC) * kE); f(pwts, R);
        // (without M5_PF_LO only the router's product reads a lo half: K = kD; the experts' fp32 up result is not kept)
        const bool lo = pf_lo();
        if (lo) f(pYu, R * kFfE);
        f(pxs, TC); f(pxs2, R);
        h(pxl, size_t(TC) * (lo ? kFfDense : kD));
        if (lo) h(pxl2, R * kFfE);
        i(pids, TC); i(pidx, R); i(pslot, R); i(psrc, R); i(ptiles, size_t(max_passes) * max_tiles);
        CK(hipMalloc(&pWp, size_t(max_passes) * kE * sizeof(void*)));
        if (max_ctx > kTopKeys) {   // (scores for ix_group queries at a time: about 256 MB)
            ix_group = int(std::clamp<size_t>((size_t(256) << 20) / (size_t(max_ctx) * 4), 1, size_t(TC)));
            f(pixk, size_t(TC) * kIxD); f(pixx, size_t(TC) * kD); f(pixq, size_t(TC) * kIxH * kIxD); f(pixw, size_t(TC) * kIxH);
            f(pixs, size_t(ix_group) * max_ctx);
            i(pixl, size_t(TC) * kTopKeys); i(pixn, TC);
            CK(hipMalloc(&pmask, size_t(TC) * ((max_ctx + 31) / 32) * 4));   // (the choices as bits, for k_pf_att_blk)
            CK(hipMalloc(&psteps, size_t((TC + 7) / 8) * ((max_ctx + 511) / 512) * 4));   // (and the used key steps)
        }
        CK(hipHostMalloc(&hidx, R * 4, 0)); CK(hipHostMalloc(&hslot, R * 4, 0)); CK(hipHostMalloc(&hsrc, R * 4, 0));
        CK(hipHostMalloc(&htiles, size_t(max_passes) * max_tiles * 4, 0)); CK(hipHostMalloc(&hpos, 8, 0));
        CK(hipHostMalloc(&hWp, size_t(max_passes) * kE * sizeof(void*), 0));
    }
    // M5_PF_LO=1: every prompt-path product with the inputs' second fp16 half (near fp32); by default only the router's
    // pxh (and pxl when split_lo) hold the split of split_in (K split_K values a row), so a product of the same input skips it
    const float* split_in = nullptr;
    int split_K = 0;
    bool split_lo = false;
    // the stream update still to make (u null: none): made by the next pf_read, in the same kernel
    struct { const float *u = nullptr, *u2 = nullptr, *wr = nullptr, *ret = nullptr; } pw;
    // the pending update, then a read (and a second one when f2) into out / out2; split 1 / 2: pxh and pxs made for out / out2
    // on the way. M5_PF_SPLIT_RW=1: the separate kernels.
    void pf_read(int T, const float* f, const float* nw, float* out, const float* f2, const float* nw2, float* out2, int split) {
        static const bool apart = std::getenv("M5_PF_SPLIT_RW") != nullptr;
        if (apart) {
            if (pw.u) k_write<<<dim3(kD / 256, T), 256, 0, sm>>>(pS, pw.u, pw.u2, pw.wr, pw.ret);
            k_read<<<T, 1024, 0, sm>>>(pS, f, nw, out, f2, nw2, out2);
            split_in = nullptr;
        } else {
            k_write_read_pf<<<T, 1024, 0, sm>>>(pS, pw.u, pw.u2, pw.wr, pw.ret, f, nw, out, f2, nw2, out2, split, pxh, pxs);
            split_in = split == 1 ? out : split == 2 ? out2 : nullptr; split_K = kD; split_lo = false;
        }
        pw.u = nullptr;
    }
    static bool pf_lo() { static const bool on = std::getenv("M5_PF_LO") && std::atoi(std::getenv("M5_PF_LO")); return on; }
    template <class WT>
    void gemm(const WT& W, const float* in, const float* nw, int T, float* out, int ldy, int add = 0, int act = 0, bool lo = pf_lo()) {
        if (!(in == split_in && !nw && W.K == split_K && (split_lo || !lo))) {
            k_split16<<<T, 256, 0, sm>>>(in, nw, W.K, pxh, lo ? pxl : nullptr, pxs);
            split_in = nw ? nullptr : in; split_K = W.K; split_lo = lo;
        }
        // (Q8_0 weights, no lo half, more than 64 tokens: 128 tokens a block, the cheaper unpacking and the weights loaded a
        // step ahead; M5_GEMM_OLD=1: off)
        static const bool g_old = std::getenv("M5_GEMM_OLD") != nullptr;
        if constexpr (std::is_same_v<WT, W8>)
            if (!lo && !g_old && T > 64 && W.K % 64 == 0) {
                k_gemm8p<8><<<dim3((W.rows + 255) / 256, (T + 127) / 128), 256, 0, sm>>>(W, pxh, pxs, T, out, ldy, add, act);
                return;
            }
        const dim3 grid((W.rows + 255) / 256, (T + 63) / 64);
        if (lo) k_gemm8<WT, true><<<grid, 256, 0, sm>>>(W, pxh, pxl, pxs, T, out, ldy, add, act);
        else k_gemm8<WT, false><<<grid, 256, 0, sm>>>(W, pxh, pxl, pxs, T, out, ldy, add, act);
    }
    size_t pf_card = 0, pf_staged = 0;
    // the chunk's routed experts (the router reads the shortcut pxsc): the latent sum per token into platy, then the
    // normed, up-projected result into pupd2
    // ---- the prompt path's ring (pieces of M5_RING_MIN tokens or more, default 1024): every off-card expert of every MoE
    // layer is copied, in layer order, into a ring of M5_RING slots (default 320) on the copy streams, as far ahead of the
    // maths as the ring allows; a pass waits only for its own copies and frees its slots when done. (A big piece uses
    // nearly every expert, so copying them all costs little, and the copies run behind all the other work.) M5_RING=0: off
    uint8_t* ring = nullptr;
    int ring_n = 0;
    bool ring_chunk = false;                          // this piece uses the ring
    std::vector<std::array<int, 2>> rq;               // the piece's copy order: (moe block, expert)
    std::vector<int> rl0, rl1;                        // each MoE block's items [rl0, rl1)
    long long r_issued = 0, r_freed_upto = 0, r_waited_upto = 0;
    struct REv { long long upto; hipEvent_t ev[2]; };
    std::vector<REv> r_copied, r_free;                // copies done up to; passes done (slots free) up to
    size_t r_copied_used = 0, r_free_used = 0;
    std::vector<hipEvent_t> r_pool;
    size_t r_pool_next = 0;
    hipEvent_t r_event() {
        if (r_pool_next == r_pool.size()) { hipEvent_t e; CK(hipEventCreateWithFlags(&e, hipEventDisableTiming)); r_pool.push_back(e); }
        return r_pool[r_pool_next++];
    }
    static int ring_streams() { static const int n = std::clamp(std::getenv("M5_COPY_STREAMS") ? std::atoi(std::getenv("M5_COPY_STREAMS")) : 2, 1, 2); return n; }
    void ring_setup() {
        int want = std::getenv("M5_RING") ? std::atoi(std::getenv("M5_RING")) : 320;
        if (want <= 0) return;
        size_t fr = 0, tot = 0;
        CK(hipMemGetInfo(&fr, &tot));
        const double keep = 1.2e9;   // (left free after the ring)
        want = std::min<int>(want, int(std::max(0.0, (double(fr) - keep) / double(kSlotBytes))));
        if (want < 2 * n_stage) { std::fprintf(stderr, "strata-mistral5: no room for the prompt ring\n"); return; }
        CK(hipMalloc(&ring, size_t(want) * kSlotBytes));
        ring_n = want;
        std::fprintf(stderr, "strata-mistral5: prompt ring of %d expert slots (%.2f GB)\n", ring_n, ring_n * double(kSlotBytes) / 1e9);
    }
    void ring_begin(int T) {
        static const int rmin = std::getenv("M5_RING_MIN") ? std::atoi(std::getenv("M5_RING_MIN")) : 1024;
        ring_chunk = ring_n > 0 && T >= rmin;
        if (!ring_chunk) return;
        rq.clear(); rl0.assign(n_moe, 0); rl1.assign(n_moe, 0);
        for (const Block& b : B) {
            if (b.ffn != 'E' || &b == mtp) continue;
            rl0[b.moe] = int(rq.size());
            for (int e = 0; e < kE; ++e) if (b.slot_h[e] < 0) rq.push_back({b.moe, e});
            rl1[b.moe] = int(rq.size());
        }
        r_issued = r_freed_upto = r_waited_upto = 0;
        r_copied.clear(); r_free.clear(); r_copied_used = r_free_used = 0; r_pool_next = 0;
        ring_issue();
    }
    // queue the copies the ring has room for: item g goes to slot g % ring_n once the pass that read item g - ring_n is done
    void ring_issue() {
        const int ncs = ring_streams();
        hipStream_t css[2] = {sc, sc2};
        const long long n = (long long) rq.size();
        long long g = r_issued;
        while (g < n && g - ring_n < r_freed_upto) {
            if (g >= ring_n && g - ring_n >= r_waited_upto) {   // (wait for the pass that frees this slot)
                while (r_free_used < r_free.size() && r_free[r_free_used].upto <= g - ring_n) ++r_free_used;
                const REv& f = r_free[r_free_used];
                for (int q = 0; q < ncs; ++q) CK(hipStreamWaitEvent(css[q], f.ev[0], 0));
                r_waited_upto = f.upto;
            }
            const auto& it = rq[size_t(g)];
            CK(hipMemcpyAsync(ring + size_t(g % ring_n) * kSlotBytes, arena + (size_t(it[0]) * kE + it[1]) * kSlotBytes, kSlotBytes,
                              hipMemcpyHostToDevice, css[g % ncs]));
            ++g;
            const bool layer_end = g == n || rq[size_t(g)][0] != it[0];
            if (g % 16 == 0 || layer_end) {   // (a mark every 16 copies and at each layer's end)
                REv c{g, {nullptr, nullptr}};
                for (int q = 0; q < ncs; ++q) { c.ev[q] = r_event(); CK(hipEventRecord(c.ev[q], css[q])); }
                r_copied.push_back(c);
            }
        }
        if (g > r_issued && (r_copied.empty() || r_copied.back().upto < g)) {   // (and where the queueing stops)
            REv c{g, {nullptr, nullptr}};
            for (int q = 0; q < ncs; ++q) { c.ev[q] = r_event(); CK(hipEventRecord(c.ev[q], css[q])); }
            r_copied.push_back(c);
        }
        r_issued = g;
    }
    // the main stream waits for the copies of items before g
    void ring_wait_copied(long long g) {
        while (r_copied_used < r_copied.size() && r_copied[r_copied_used].upto < g) ++r_copied_used;
        if (r_copied_used == r_copied.size()) { std::fprintf(stderr, "strata-mistral5: ring item %lld was never copied\n", g); std::exit(1); }
        const REv& c = r_copied[r_copied_used];
        for (int q = 0; q < ring_streams(); ++q) CK(hipStreamWaitEvent(sm, c.ev[q], 0));
    }
    // the passes reading items before g are queued: their slots are free once the main stream gets past this point
    void ring_free(long long g) {
        REv f{g, {r_event(), nullptr}};
        CK(hipEventRecord(f.ev[0], sm));
        r_free.push_back(f);
        r_freed_upto = g;
        ring_issue();
    }
    void pf_moe(Block& b, int T) {
        gemm(b.lat_down, pxsc, nullptr, T, plat, kLat);
        gemm(b.router16, pxsc, nullptr, T, prl, kE, 0, 0, true);   // (the choice of experts: near fp32 always)
        k_pf_topk<<<(T + 7) / 8, 256, 0, sm>>>(prl, b.rbias, T, pidx, pwts);
        CK(hipMemcpyAsync(hidx, pidx, size_t(T) * kTop * 4, hipMemcpyDeviceToHost, sm));
        k_split16<<<T, 256, 0, sm>>>(plat, nullptr, kLat, pxh, pf_lo() ? pxl : nullptr, pxs);
        split_in = nullptr;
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
        std::vector<long long> pass_g1(1, 0);   // (with the ring: the items a pass reads end here)
        std::vector<long long> ring_g(ring_chunk ? kE : 0, -1);
        int staged = n_stage;   // (the first staged expert opens pass 1: pass 0 holds only the card's)
        for (int e = 0; e < kE; ++e) if (cnt[e] && b.slot_h[e] >= 0) passes[0].push_back(e);
        if (ring_chunk) {   // the ring's items of this layer in batches of n_stage (unused experts copied but skipped)
            for (long long g = rl0[b.moe]; g < rl1[b.moe]; g += n_stage) {
                passes.emplace_back();
                const long long g1 = std::min<long long>(rl1[b.moe], g + n_stage);
                for (long long h = g; h < g1; ++h) {
                    const int e = rq[size_t(h)][1];
                    if (b.slot_h[e] >= 0) { std::fprintf(stderr, "strata-mistral5: ring expert %d is on the card\n", e); std::exit(1); }
                    ring_g[e] = h;
                    if (cnt[e]) passes.back().push_back(e);
                }
                pass_g1.push_back(g1);
            }
            for (int e = 0; e < kE; ++e)
                if (cnt[e] && b.slot_h[e] < 0 && ring_g[e] < 0) { std::fprintf(stderr, "strata-mistral5: expert %d is off the card and not in the ring\n", e); std::exit(1); }
        } else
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
                if (b.slot_h[e] >= 0) { W[e] = slot_ptr(b, b.slot_h[e]); ++pf_card; }
                else if (ring_chunk) { W[e] = ring + size_t(ring_g[e] % ring_n) * kSlotBytes; ++pf_staged; }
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
            if (ring_chunk && pi > 0) {   // (a pass of ring items: wait for their copies; free their slots after)
                if (!p.empty()) ring_wait_copied(pass_g1[pi]);
            }
            if (p.empty()) { if (ring_chunk && pi > 0) ring_free(pass_g1[pi]); continue; }
            const uint8_t** W = hWp + pi * kE;
            int half = -1;
            static const bool one_stream = std::getenv("M5_PF_ONESTREAM") != nullptr;   // (a check: copies on the main stream)
            hipStream_t cs = one_stream ? sm : sc;
            if (pi > 0 && !ring_chunk) {   // the copy stream fills this pass's staging half (once the pass that used it last is done)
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
                // (the up half with the weights loaded a step ahead; M5_MX_OLD=1: the plain kernel)
                static const bool mx_old = std::getenv("M5_MX_OLD") != nullptr;
                if (mx_old) k_gemm_mx_grp<true, false><<<dim3(kFfE / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh, nullptr, pxs, psrc, ptiles + pi * max_tiles, pxh2);
                else k_gemm_mx_grp_p<true, 4><<<dim3(kFfE / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh, pxs, psrc, ptiles + pi * max_tiles, pxh2);
                k_gemm_mx_grp<false, false><<<dim3(kLat / 256, nt), 256, 0, sm>>>(pWp + pi * kE, pxh2, nullptr, nullptr, nullptr, ptiles + pi * max_tiles, pYd);
            }
            // the hottest of this pass's staged experts move into the coldest card slots (after the products that read them)
            if ((half >= 0 || (ring_chunk && pi > 0)) && adapt_on() && b.n_slots) {
                std::vector<int> st_e(p.begin(), p.end());
                std::sort(st_e.begin(), st_e.end(), [&](int x, int y) { return heat[b.moe][x] > heat[b.moe][y]; });
                for (int e : st_e) {
                    if (promoted >= promote_budget) break;
                    const int c = coldest(b);
                    if (c < 0 || !worth(b, e, c)) break;
                    const int sl = b.slot_h[c];
                    CK(hipMemcpyAsync(slot_ptr(b, sl), W[e], kSlotBytes, hipMemcpyDeviceToDevice, sm));
                    b.slot_h[e] = sl;
                    b.slot_h[c] = -1;
                    ++promoted; ++n_swaps; moved = true;
                }
            }
            if (half >= 0) { CK(hipEventRecord(ev_free[half], sm)); half_used[half] = true; }
            if (ring_chunk && pi > 0) ring_free(pass_g1[pi]);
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
        pf_read(T, b.fac, b.attn_norm, px, moe ? b.fac + 9 : nullptr, b.sc_norm, pxsc, moe ? 2 : 1);
        mark("read/write");
        if (moe) pf_moe(b, T);
        if (b.mixer == 'M') {
            gemm(b.proj, px, nullptr, T, pproj, kProj);
            gemm(b.db16, px, nullptr, T, pdb, kDB);
            mark("gdp in");
            static const bool gdp_old = std::getenv("M5_GDP_OLD") != nullptr;   // (a check: the token-by-token kernel)
            if (gdp_old) k_gdp_pf<<<dim3(kNh, kGdpG), 256, 0, sm>>>(pproj, pdb, T, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, py);
            else gdp_two_part(sm, pproj, pdb, T, b.convw, b.convs, b.A_log, b.dt_bias, b.ssm, py, phid,
                              int(phid_n() / (size_t(kNh) * kPrF)));   // (phid is free until the FFN)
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
                gemm(b.ix_wp16, px, nullptr, T, pixw, kIxH);   // (before the other input's split)
                k_ln<<<T, 256, 0, sm>>>(px, b.ix_qn_w, b.ix_qn_b, kD, pixx);
                gemm(b.ix_wq16, pixx, nullptr, T, pixq, kIxH * kIxD);
                for (int t0 = 0; t0 < T; t0 += ix_group) {
                    const int g = std::min(ix_group, T - t0), nmax = p0 + t0 + g;
                    if (ix_mma() == 2)
                        k_ix_score_mma<true><<<dim3((nmax + 511) / 512, (g + 15) / 16), 256, 0, sm>>>(pixq + size_t(t0) * kIxH * kIxD, pixw + t0 * kIxH,
                                                                                                   b.KI, p0 + t0, g, pixs, max_ctx);
                    else if (ix_mma() == 1)
                        k_ix_score_mma<false><<<dim3((nmax + 511) / 512, (g + 15) / 16), 256, 0, sm>>>(pixq + size_t(t0) * kIxH * kIxD, pixw + t0 * kIxH,
                                                                                                    b.KI, p0 + t0, g, pixs, max_ctx);
                    else
                        k_ix_score<<<dim3((nmax + 255) / 256, g), 256, 0, sm>>>(pixq + size_t(t0) * kIxH * kIxD, pixw + t0 * kIxH, b.KI, nullptr,
                                                                                p0 + t0, pixs, max_ctx);
                    if (ix_topk_old()) k_ix_topk<<<g, 1024, 0, sm>>>(pixs, max_ctx, nullptr, p0 + t0, pixl + size_t(t0) * kTopKeys, pixn + t0);
                    else k_ix_topk2<<<g, 1024, 0, sm>>>(pixs, max_ctx, p0 + t0, pixl + size_t(t0) * kTopKeys, pixn + t0);
                }
            }
            mark("att index");
            static const bool att_old = std::getenv("M5_PF_ATT_OLD") != nullptr;   // (a check: the earlier one-key-at-a-time kernel)
            // (up to M5_ATT_BLK_MAX positions, default 16384 (past that the choices spread over most steps and one query a block
            // wins): 8 queries a block over the keys in order, the choices as bits,
            // only the 16-key steps the block uses; M5_ATT_BLK_MAX=0: one query a block over its chosen keys)
            static const int blk_max = std::getenv("M5_ATT_BLK_MAX") ? std::atoi(std::getenv("M5_ATT_BLK_MAX")) : 16384;
            if (att_old) k_pf_att<<<T, 256, 0, sm>>>(pqkv, b.K, b.V, p0, patt, sparse ? pixl : nullptr, sparse ? pixn : nullptr);
            else if (p0 + T <= blk_max && (!sparse || pmask)) {
                const int mw = (p0 + T + 31) / 32, sw = (p0 + T + 511) / 512;
                if (sparse) {
                    k_att_mask<<<T, 256, mw * 4, sm>>>(pixl, pixn, mw, pmask);
                    k_att_steps<8><<<(T + 7) / 8, 256, 0, sm>>>(pmask, mw, p0, T, psteps, sw);
                }
                k_pf_att_blk<8><<<(T + 7) / 8, 256, 0, sm>>>(pqkv, b.K, b.V, p0, T, patt, sparse ? pmask : nullptr, mw,
                                                             sparse ? psteps : nullptr, sw);
            } else k_pf_att_mma<<<T, 64, 0, sm>>>(pqkv, b.K, b.V, p0, patt, sparse ? pixl : nullptr, sparse ? pixn : nullptr);
            mark("att core");
            gemm(b.att_out, patt, nullptr, T, pupd, kD);
            mark("att out");
        }
        pw = {pupd, nullptr, b.fac + 3, b.fac + 6};
        if (!b.ffn) return;
        pf_read(T, b.fac + 12, b.ffn_norm, px, nullptr, nullptr, nullptr, 1);
        mark("read/write");
        gemm(b.up, px, nullptr, T, phid, b.up.rows, 0, 1);
        gemm(b.down, phid, nullptr, T, pupd, kD);
        mark(moe ? "shared expert" : "dense ffn");
        pw = {pupd, moe ? pupd2 : nullptr, b.fac + 15, b.fac + 18};
        mark("read/write");
    }
    // T tokens at positions pos .. pos + T - 1; the last one's logits and next token as a writing step leaves them.
    // row_logits(t): every row's logits (one at a time in logits) when given.
    void prefill_chunk(const int* toks, int T, const std::function<void(int)>& row_logits = nullptr) {
        if (pos + T > max_ctx) { std::fprintf(stderr, "strata-mistral5: context full (%d)\n", max_ctx); std::exit(1); }
        reclaim();
        ring_begin(T);
        split_in = nullptr; pw.u = nullptr;
        CK(hipMemcpyAsync(pids, toks, size_t(T) * 4, hipMemcpyHostToDevice, sm));
        k_pf_embed<<<T, 256, 0, sm>>>(embed, pids, pS);
        if (img_rows && pos - img_base < int(img_map.size()) && pos + T > img_base) {   // (the prompt's picture rows over their tokens')
            std::vector<int> mp(T, -1);
            for (int t = 0; t < T; ++t) { const int i = pos + t - img_base; if (i >= 0 && i < int(img_map.size())) mp[t] = img_map[i]; }
            CK(hipMemcpyAsync(img_map_dev, mp.data(), size_t(T) * 4, hipMemcpyHostToDevice, sm));
            k_pf_rows<<<T, 256, 0, sm>>>(pS, img_map_dev, img_rows);
            CK(hipStreamSynchronize(sm));   // (mp is on this stack)
        }
        if (pf_prof() && pft.empty()) pf_last = std::chrono::steady_clock::now();
        mark("other");
        for (int bi = 0; bi < nmain; ++bi) pf_block(B[bi], T, pos);
        mark("other");
        heat_tick(T);
        pf_read(T, readout, out_norm, px, nullptr, nullptr, nullptr, 0);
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
        if (mtp) CK(hipMemcpyAsync(xh, px + size_t(T - 1) * kD, kD * 4, hipMemcpyDeviceToDevice, sm));   // (the draft head's first hidden row)
        k_argmax64<<<64, 1024, 0, sm>>>(logits, vocab, state, best, done2);
        CK(hipStreamSynchronize(sm));
        if (ring_chunk && r_freed_upto != (long long) rq.size()) { std::fprintf(stderr, "strata-mistral5: the ring was not used up (%lld of %zu)\n", r_freed_upto, rq.size()); std::exit(1); }
        ring_chunk = false;
        pos += T;
    }
    // pictures: rows (n x kD floats) for the prompt positions base + i with map[i] >= 0 (row map[i]); set_images({}, {})
    // ends them
    float* img_rows = nullptr;
    int* img_map_dev = nullptr;
    std::vector<int> img_map;
    int img_base = 0;
    void set_images(const std::vector<float>& rows, const std::vector<int>& map, int base = 0) {
        if (img_rows) { CK(hipFree(img_rows)); img_rows = nullptr; }
        img_map.clear();
        if (rows.empty()) return;
        CK(hipMalloc(&img_rows, rows.size() * 4));
        CK(hipMemcpy(img_rows, rows.data(), rows.size() * 4, hipMemcpyHostToDevice));
        if (!img_map_dev) CK(hipMalloc(&img_map_dev, size_t(TC) * 4));
        img_map = map;
        img_base = base;
    }
    bool has_image(int p0, int n) const {
        for (int p = std::max(p0, img_base); p < p0 + n && p - img_base < int(img_map.size()); ++p) if (img_map[p - img_base] >= 0) return true;
        return false;
    }
    void prefill(const std::vector<int>& ids, const std::function<void(int)>& row_logits = nullptr) {
        for (size_t i = 0; i < ids.size(); i += TC) {
            const int T = int(std::min<size_t>(TC, ids.size() - i));
            prefill_chunk(ids.data() + i, T, row_logits);
        }
    }

    // ---- pictures (--vision): the tower's weights as fp16 in pinned host memory, stage by stage (0: the patch projection;
    // 1 .. kVL: the layers; kVL + 1: merger and adapter), streamed to the card through two buffers in the prompt path's
    // area while the stage before runs. A layer: wq | wk | wv (one product), wo, w1 | w3 (one product), w2.
    static constexpr size_t kVLayer = size_t(3 * kVD) * kVD + size_t(kVD) * kVD + size_t(2 * kVF) * kVD + size_t(kVD) * kVF;
    bool vision = false;
    __half* vh = nullptr;
    size_t voff[kVL + 3] = {};
    float* vnorm = nullptr;                           // ln_pre, per layer attention / ffn norm, pre_mm_projector_norm
    hipStream_t vs = nullptr;
    hipEvent_t ev_vcopy[2], ev_vdone[2];
    void vision_load() {
        const auto t0 = std::chrono::steady_clock::now();
        voff[0] = 0;
        voff[1] = size_t(kVD) * m5img::kPatchKPad;
        for (int l = 0; l < kVL; ++l) voff[l + 2] = voff[l + 1] + kVLayer;
        voff[kVL + 2] = voff[kVL + 1] + size_t(kVD) * 4 * kVD + size_t(kVOut) * kVD + size_t(kVOut) * kVOut;
        CK(hipHostMalloc(&vh, voff[kVL + 2] * 2, 0));
        // bf16 -> fp16 (rows of K into rows of Kpad, the rest zero), on all cores
        auto conv = [&](const std::string& name, __half* dst, int Kpad) {
            const auto& t = st->need(name);
            if (t.dtype != "BF16") { std::fprintf(stderr, "strata-mistral5: %s is %s, not BF16\n", name.c_str(), t.dtype.c_str()); std::exit(1); }
            const int rows = int(t.shape[0]), K = int(t.elements() / rows);
            const uint16_t* p = (const uint16_t*) t.data;
            const int nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int k = 0; k < nt; ++k)
                th.emplace_back([&, k]() {
                    for (int r = k; r < rows; r += nt)
                        for (int i = 0; i < Kpad; ++i) dst[size_t(r) * Kpad + i] = __float2half(i < K ? bf2f(p[size_t(r) * K + i]) : 0.f);
                });
            for (auto& x : th) x.join();
            st->forget(t);
            return size_t(rows) * Kpad;
        };
        const std::string ve = "vision_encoder.";
        conv(ve + "patch_conv.weight", vh, m5img::kPatchKPad);
        std::vector<float> norms;
        auto norm = [&](const std::string& n) { auto v = to_f32(st->need(n)); norms.insert(norms.end(), v.begin(), v.end()); };
        norm(ve + "ln_pre.weight");
        for (int l = 0; l < kVL; ++l) {
            const std::string a = ve + "transformer.layers." + std::to_string(l) + ".";
            __half* d = vh + voff[l + 1];
            for (const char* n : {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                                  "feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight"})
                d += conv(a + n, d, std::string(n) == "feed_forward.w2.weight" ? kVF : kVD);
            norm(a + "attention_norm.weight");
            norm(a + "ffn_norm.weight");
        }
        norm("pre_mm_projector_norm.weight");
        __half* d = vh + voff[kVL + 1];
        d += conv("patch_merger.merging_layer.weight", d, 4 * kVD);
        d += conv("vision_language_adapter.w_in.weight", d, kVD);
        conv("vision_language_adapter.w_out.weight", d, kVOut);
        CK(hipMalloc(&vnorm, norms.size() * 4));
        CK(hipMemcpy(vnorm, norms.data(), norms.size() * 4, hipMemcpyHostToDevice));
        CK(hipStreamCreateWithFlags(&vs, hipStreamNonBlocking));
        for (int i = 0; i < 2; ++i) { CK(hipEventCreateWithFlags(&ev_vcopy[i], hipEventDisableTiming)); CK(hipEventCreateWithFlags(&ev_vdone[i], hipEventDisableTiming)); }
        vision = true;
        std::fprintf(stderr, "strata-mistral5: picture reader ready (%.2f GB in host memory, %.1f s)\n", voff[kVL + 2] * 2 / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    static inline const bool vlo = !std::getenv("M5_VISION_LO") || std::atoi(std::getenv("M5_VISION_LO"));   // (the inputs' lo half where pxl holds it)
    void vgemm(const W16& W, const float* in, const float* nw, int n, float* out, int ldy, int add) {
        for (int r = 0; r < n; r += TC) {
            const int T = std::min(TC, n - r);
            split_in = nullptr;
            gemm(W, in + size_t(r) * W.K, nw, T, out + size_t(r) * ldy, ldy, add, 0, vlo && (pf_lo() || W.K <= kD));
        }
        split_in = nullptr;
    }
    // one picture's rows (P.nx * P.ny of them, kD wide) into out; the work buffers come from the prompt path's area
    // (outside pxh, which the products use)
    bool vision_encode(const m5img::Prepared& P, std::vector<float>& out, std::string& err) {
        if (!vision) { err = "the picture reader is not loaded (start with --vision)"; return false; }
        reclaim();
        const int px = P.W / m5img::kPatch, py = P.H / m5img::kPatch, n = px * py, n4 = n / 4, RC = TC;
        uint8_t *a0 = lend_base, *a0e = (uint8_t*) pxh;
        uint8_t *a1 = (uint8_t*) pxh + ((size_t(TC) * kFfDense * 2 + 255) & ~size_t(255)), *a1e = lend_base + lend_bytes;
        bool fit = true;
        auto take = [&](size_t bytes) -> void* {
            bytes = (bytes + 255) & ~size_t(255);
            if (a0 + bytes <= a0e) { void* p = a0; a0 += bytes; return p; }
            if (a1 + bytes <= a1e) { void* p = a1; a1 += bytes; return p; }
            fit = false;
            return nullptr;
        };
        float* x = (float*) take(size_t(n) * kVD * 4);
        float* qkv = (float*) take(size_t(n) * 3 * kVD * 4);
        __half* q16 = (__half*) take(size_t(n) * kVD * 2);
        __half* k16 = (__half*) take(size_t(n) * kVD * 2);
        __half* v16 = (__half*) take(size_t(n) * kVD * 2);
        float* att = (float*) take(size_t(n) * kVD * 4);
        float* tmp = (float*) take(size_t(RC) * 2 * kVF * 4);
        float* hb = (float*) take(size_t(RC) * kVF * 4);
        float* pt = (float*) take(size_t(n) * m5img::kPatchKPad * 4);
        __half* wb[2] = {(__half*) take(kVLayer * 2), (__half*) take(kVLayer * 2)};
        if (!fit) { err = "the picture (" + std::to_string(n) + " patches) does not fit the prompt path's work area"; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        split_in = nullptr;
        CK(hipMemcpyAsync(pt, P.patches.data(), P.patches.size() * 4, hipMemcpyHostToDevice, sm));
        auto copy = [&](int s) {
            CK(hipMemcpyAsync(wb[s % 2], vh + voff[s], (voff[s + 1] - voff[s]) * 2, hipMemcpyHostToDevice, vs));
            CK(hipEventRecord(ev_vcopy[s % 2], vs));
        };
        copy(0);
        for (int s = 0; s <= kVL + 1; ++s) {
            if (s + 1 <= kVL + 1) {
                if (s >= 1) CK(hipStreamWaitEvent(vs, ev_vdone[(s + 1) % 2], 0));   // (stage s - 1 has read that buffer)
                copy(s + 1);
            }
            CK(hipStreamWaitEvent(sm, ev_vcopy[s % 2], 0));
            const __half* w = wb[s % 2];
            if (s == 0) {
                vgemm(W16{w, kVD, m5img::kPatchKPad}, pt, nullptr, n, x, kVD, 0);
                k_v_rms<<<n, 256, 0, sm>>>(x, vnorm);
            } else if (s <= kVL) {
                const int l = s - 1;
                const __half *wqkv = w, *wo = wqkv + size_t(3 * kVD) * kVD, *w13 = wo + size_t(kVD) * kVD, *w2 = w13 + size_t(2 * kVF) * kVD;
                vgemm(W16{wqkv, 3 * kVD, kVD}, x, vnorm + size_t(kVD) * (1 + 2 * l), n, qkv, 3 * kVD, 0);
                k_v_rope<<<n, 256, 0, sm>>>(qkv, px, 10000.f, q16, k16, v16);
                k_v_att<<<dim3((n + 63) / 64, kVH), 128, 0, sm>>>(q16, k16, v16, n, att);
                vgemm(W16{wo, kVD, kVD}, att, nullptr, n, x, kVD, 1);
                for (int r = 0; r < n; r += RC) {
                    const int T = std::min(RC, n - r);
                    vgemm(W16{w13, 2 * kVF, kVD}, x + size_t(r) * kVD, vnorm + size_t(kVD) * (2 + 2 * l), T, tmp, 2 * kVF, 0);
                    k_v_silu_mul<<<T, 256, 0, sm>>>(tmp, hb);
                    vgemm(W16{w2, kVD, kVF}, hb, nullptr, T, x + size_t(r) * kVD, kVD, 1);
                }
            } else {
                k_v_rms<<<n, 256, 0, sm>>>(x, vnorm + size_t(kVD) * (1 + 2 * kVL));
                float *mi = qkv, *mo = att, *a = x, *rows = qkv;
                k_v_merge<<<n4, 256, 0, sm>>>(x, px, mi);
                vgemm(W16{w, kVD, 4 * kVD}, mi, nullptr, n4, mo, kVD, 0);
                vgemm(W16{w + size_t(kVD) * 4 * kVD, kVOut, kVD}, mo, nullptr, n4, a, kVOut, 0);
                k_v_gelu<<<unsigned((size_t(n4) * kVOut + 255) / 256), 256, 0, sm>>>(a, size_t(n4) * kVOut);
                vgemm(W16{w + size_t(kVD) * 4 * kVD + size_t(kVOut) * kVD, kVOut, kVOut}, a, nullptr, n4, rows, kVOut, 0);
                out.resize(size_t(n4) * kVOut);
                CK(hipMemcpyAsync(out.data(), rows, out.size() * 4, hipMemcpyDeviceToHost, sm));
            }
            CK(hipEventRecord(ev_vdone[s % 2], sm));
        }
        CK(hipStreamSynchronize(sm));
        std::fprintf(stderr, "strata-mistral5: picture %dx%d (%d patches, %d rows) read in %.0f ms\n", P.W, P.H, n, n4,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }
    // the prompt's tokens one writing step each
    void feed(const std::vector<int>& toks, const std::function<void()>& after_each = nullptr) {
        int* pin = nullptr;
        CK(hipHostMalloc(&pin, std::max<size_t>(toks.size(), 1) * 4, 0));
        std::memcpy(pin, toks.data(), toks.size() * 4);
        int* force = nullptr;   // (the draft head reads the prompt's own next word)
        CK(hipHostMalloc(&force, std::max<size_t>(toks.size(), 1) * 8, 0));
        for (size_t i = 0; i < toks.size(); ++i) { force[2 * i] = i + 1 < toks.size(); force[2 * i + 1] = i + 1 < toks.size() ? toks[i + 1] : 0; }
        for (size_t i = 0; i < toks.size(); ++i) {
            CK(hipMemcpyAsync(state + 1, pin + i, 4, hipMemcpyHostToDevice, sm));
            if (mtp) CK(hipMemcpyAsync(mforce, force + 2 * i, 8, hipMemcpyHostToDevice, sm));
            step();
            if (mtp && i + 2 < toks.size()) {   // (its guess against the prompt's word after the next)
                next_token();
                mtp_tries++;
                mtp_hits += draft == toks[i + 2];
            }
            if (after_each) after_each();
        }
        CK(hipStreamSynchronize(sm));
        CK(hipHostFree(pin));
        CK(hipHostFree(force));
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
    std::string path, ids_s, top_path, logits_path, prof_in, prof_out, rows_path, image_path, dump_rows;
    bool vision_on = false;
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
        else if (a == "--rows") rows_path = next();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--expert-profile") prof_in = next();
        else if (a == "--expert-profile-save") prof_out = next();
        else if (a == "--eos-ids") {
            eos_ids.clear();
            std::stringstream es(next());
            for (std::string v; std::getline(es, v, ',');) eos_ids.push_back(std::stoi(v));
        } else if (a == "--vision") { vision_on = true; if (i + 1 < argc && argv[i + 1][0] != '-') ++i; }
        else if (a == "--image") image_path = next();
        else if (a == "--dump-rows") dump_rows = next();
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
    if (vision_on || !image_path.empty()) m.vision_load();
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
    if (!image_path.empty()) {   // (a check: one picture read by the engine for the prompt's [IMG] tokens)
        m5img::Prepared P;
        std::string err;
        std::vector<float> rv;
        if (!m5img::prepare_file(image_path, P, err) || !m.vision_encode(P, rv, err)) { std::fprintf(stderr, "strata-mistral5: %s\n", err.c_str()); return 1; }
        if (!dump_rows.empty()) { FILE* f = std::fopen(dump_rows.c_str(), "wb"); std::fwrite(rv.data(), 4, rv.size(), f); std::fclose(f); }
        std::vector<int> map(ids.size(), -1);
        int r = 0;
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == 10) map[i] = r++;
        if (size_t(r) * kD != rv.size()) { std::fprintf(stderr, "strata-mistral5: %d picture tokens, %zu rows\n", r, rv.size() / kD); return 1; }
        m.set_images(rv, map);
    }
    if (!rows_path.empty()) {   // (a check: picture rows from a file for the prompt's [IMG] tokens, in order)
        std::vector<float> rv;
        {
            std::ifstream g(rows_path, std::ios::binary | std::ios::ate);
            const size_t n = size_t(g.tellg()) / 4;
            g.seekg(0);
            rv.resize(n);
            g.read((char*) rv.data(), n * 4);
        }
        std::vector<int> map(ids.size(), -1);
        int r = 0;
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == 10) map[i] = r++;
        if (size_t(r) * 3072 != rv.size()) { std::fprintf(stderr, "strata-mistral5: %d picture tokens, %zu rows in %s\n", r, rv.size() / 3072, rows_path.c_str()); return 1; }
        m.set_images(rv, map);
        std::fprintf(stderr, "strata-mistral5: %d picture rows from %s\n", r, rows_path.c_str());
    }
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
    if (m.mtp) {
        if (m.mtp_tries) std::fprintf(stderr, "strata-mistral5: draft head on the prompt: %zu of %zu right (%.1f%%)\n", m.mtp_hits, m.mtp_tries, 100.0 * m.mtp_hits / m.mtp_tries);
        m.mtp_hits = m.mtp_tries = 0;
    }
    int prev_draft = -1;
    const int spec = m.mtp && std::getenv("M5_MTP_DEPTH") ? std::max(1, std::min(kNT - 1, std::atoi(std::getenv("M5_MTP_DEPTH")))) : 0;
    if (spec && n_new > 0) {   // guess and check: the draft head's spec guesses, checked in one pass
        std::vector<int> outw = {m.next_token()};
        m.spec_start(spec);
        while (int(outw.size()) < n_new) m.spec_step(outw);
        outw.resize(n_new);
        for (int n = 0; n < n_new; ++n) std::printf("%d%s", outw[n], n + 1 < n_new ? "," : "\n");
        std::fflush(stdout);
        std::fprintf(stderr, "strata-mistral5: %zu checking steps settled %zu words (%.2f a step, %d guesses each)\n", m.spec_steps, m.spec_words,
                     double(m.spec_words) / std::max<size_t>(1, m.spec_steps), spec);
        if (m.hy_cpu_unique) std::fprintf(stderr, "strata-mistral5: the CPU's experts in checking steps: %zu row choices, %zu experts read\n", m.hy_cpu, m.hy_cpu_unique);
        std::fprintf(stderr, "strata-mistral5: a checking step %.2f ms, the draft head after it %.2f ms (M5_SPEC_PROF)\n", m.spec_t_check * 1e3 / std::max<size_t>(1, m.spec_steps),
                     m.spec_t_draft * 1e3 / std::max<size_t>(1, m.spec_steps));
    }
    for (int n = 0; n < (spec ? 0 : n_new); ++n) {
        const int nxt = m.next_token();
        if (prev_draft >= 0) { m.mtp_tries++; m.mtp_hits += prev_draft == nxt; }
        prev_draft = m.mtp ? m.draft : -1;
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
    if (m.mtp && m.mtp_tries) std::fprintf(stderr, "strata-mistral5: draft head while writing: %zu of %zu right (%.1f%%)\n", m.mtp_hits, m.mtp_tries, 100.0 * m.mtp_hits / m.mtp_tries);
    m.save_profile();
    return 0;
}
