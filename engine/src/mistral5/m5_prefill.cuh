// src/mistral5/m5_prefill.cuh - strata-mistral5's prompt path: chunks of many tokens. Matrix products on the matrix
// units (gfx12 WMMA 16x16x16, fp16 in, fp32 sums; strata-gptoss's kernels): inputs as two fp16 numbers a value (hi + lo,
// a row scaled by a power of two: near fp32), Q8_0 weights as d * q rounded once to fp16, MXFP4 weights exactly. The
// delta product steps through the chunk's tokens inside one block a head; attention reads the cache. The routed experts
// run grouped by expert; the ones the card does not hold are copied to staging slots for the chunk. Included by
// m5_main.cu.
#pragma once

typedef _Float16 pf_v8h __attribute__((ext_vector_type(8)));
typedef float pf_v8f __attribute__((ext_vector_type(8)));
typedef _Float16 pf_v2h __attribute__((ext_vector_type(2)));
__device__ __forceinline__ pf_v8f pf_wmma(const pf_v8h& a, const pf_v8h& b, const pf_v8f& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ void pf_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

// rows of x (T x K fp32; rmsnorm * nw first when nw) to hi / lo fp16 and the row's scale (a power of two)
__global__ void __launch_bounds__(256) k_split16(const float* x, const float* nw, int K, uint16_t* xh, uint16_t* xl, float* xs) {
    const int t = blockIdx.x;
    const float* r = x + size_t(t) * K;
    __shared__ float red[8], redm[8];
    float ss = 0, mx = 0;
    for (int i = threadIdx.x; i < K; i += 256) {
        const float v = r[i];
        ss += v * v;
        mx = fmaxf(mx, fabsf(nw ? v * nw[i] : v));
    }
    ss = warp_sum(ss);
    mx = warp_max(mx);
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = ss; redm[threadIdx.x >> 5] = mx; }
    __syncthreads();
    float tot = 0, m = 0;
    for (int i = 0; i < 8; ++i) { tot += red[i]; m = fmaxf(m, redm[i]); }
    const float rn = nw ? rsqrtf(tot / K + kEps) : 1.f;
    m *= rn;
    const int e = m > 0.f ? ilogbf(m) : 0;
    const float up = ldexpf(1.f, 14 - e);
    for (int i = threadIdx.x; i < K; i += 256) {
        float v = r[i];
        if (nw) v = v * rn * nw[i];
        const float a = v * up;
        const __half hi = __float2half(a);
        const __half lo = __float2half(a - __half2float(hi));
        xh[size_t(t) * K + i] = __half_as_ushort(hi);
        if (xl) xl[size_t(t) * K + i] = __half_as_ushort(lo);
    }
    if (threadIdx.x == 0) xs[t] = ldexpf(1.f, e - 14);
}

// the prompt path's k_write and the next k_read in one block of 1024 per token (u null: the read alone), with k_split16's
// hi half of the read's output made on the way (out when split is 1, out2 when 2; none when 0): the same numbers as the
// three kernels, one trip through S
__global__ void __launch_bounds__(1024) k_write_read_pf(float* S, const float* u, const float* u2, const float* wr, const float* ret,
                                                        const float* f, const float* nw, float* out, const float* f2,
                                                        const float* nw2, float* out2, int split, uint16_t* xh, float* xs) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    S += t * 3 * kD;
    float s0[3], s1[3], s2[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        float a = S[i], b = S[kD + i], c = S[2 * kD + i];
        if (u) {
            const float v = u[t * kD + i] + (u2 ? u2[t * kD + i] : 0.f);
            a = a * ret[0] + wr[0] * v;
            b = b * ret[1] + wr[1] * v;
            c = c * ret[2] + wr[2] * v;
            S[i] = a; S[kD + i] = b; S[2 * kD + i] = c;
        }
        s0[j] = a; s1[j] = b; s2[j] = c;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const float* ff = pass ? f2 : f;
        if (!ff) break;
        const float* w = pass ? nw2 : nw;
        float* o = (pass ? out2 : out) + t * kD;
        float x[3], ss = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            x[j] = ff[0] * s0[j] + ff[1] * s1[j] + ff[2] * s2[j];
            ss += x[j] * x[j];
        }
        const float r = rsqrtf(block_sum(ss, red) / kD + kEps);
        float mx = 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = threadIdx.x + j * 1024;
            x[j] = x[j] * r * w[i];
            o[i] = x[j];
            mx = fmaxf(mx, fabsf(x[j]));
        }
        __syncthreads();   // (red is used again)
        if (split == pass + 1) {
            mx = warp_max(mx);
            if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
            __syncthreads();
            float m = 0;
            for (int k = 0; k < 32; ++k) m = fmaxf(m, red[k]);
            const int e = m > 0.f ? ilogbf(m) : 0;
            const float up = ldexpf(1.f, 14 - e);
#pragma unroll
            for (int j = 0; j < 3; ++j) xh[t * kD + threadIdx.x + j * 1024] = __half_as_ushort(__float2half(x[j] * up));
            if (threadIdx.x == 0) xs[t] = ldexpf(1.f, e - 14);
            __syncthreads();
        }
    }
}

__device__ __forceinline__ pf_v8h q8_a8(W8 W, int row, int k) {
    const int K = W.K;
    const uint2 q = *(const uint2*) (W.q + size_t(row) * K + k);
    const _Float16 d = __builtin_bit_cast(_Float16, W.d[size_t(row) * (K / 32) + (k >> 5)]);
    pf_v8h r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i] = (_Float16) float(int8_t(q.x >> (8 * i))) * d;
        r[4 + i] = (_Float16) float(int8_t(q.y >> (8 * i))) * d;
    }
    return r;
}
__device__ __forceinline__ void fp4h4(uint32_t u, _Float16 s, _Float16* o) {
    const uint32_t mag = perm(0x0C080604u, 0x03020100u, u & 0x07070707u);
    const uint32_t sg = (u & 0x08080808u) << 4;
    const uint32_t c = 0x64646464u;
    const uint32_t h0 = perm(c, mag, 0x07010700u), h1 = perm(c, mag, 0x07030702u);
    const pf_v2h off = {(_Float16) -1024.f, (_Float16) -1024.f};
    const pf_v2h a = __builtin_bit_cast(pf_v2h, h0) + off, b = __builtin_bit_cast(pf_v2h, h1) + off;
    const _Float16 v[4] = {a[0], a[1], b[0], b[1]};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t bits = __builtin_bit_cast(uint16_t, v[i]) | uint16_t(((sg >> (8 * i + 7)) & 1u) << 15);
        o[i] = __builtin_bit_cast(_Float16, bits) * s;
    }
}
// values k .. k + 7 of row `row` of an MXFP4 matrix (q rows of K / 2 bytes, e rows of K / 32)
__device__ __forceinline__ pf_v8h mx_a8(M4 M, int K, int row, int k) {
    const int b = k >> 5, j0 = k & 31;
    const uint2 q = *(const uint2*) (M.q + size_t(row) * (K / 2) + b * 16 + (j0 & 15));
    const _Float16 s = (_Float16) e8_half(M.e[size_t(row) * (K / 32) + b]);
    const int sh = j0 >= 16 ? 4 : 0;
    _Float16 o[8];
    fp4h4((q.x >> sh) & 0x0F0F0F0Fu, s, o);
    fp4h4((q.y >> sh) & 0x0F0F0F0Fu, s, o + 4);
    pf_v8h r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = o[i];
    return r;
}

__device__ __forceinline__ pf_v8h w_a8(const W8& W, int row, int k) { return q8_a8(W, row, k); }
__device__ __forceinline__ pf_v8h w_a8(const W16& W, int row, int k) { return *(const pf_v8h*) (W.w + size_t(row) * W.K + k); }
// Y[t][o] (= or +=) act(sum_k W[o][k] x[t][k]) for T tokens, W Q8_0 or fp16 (N x K, K a multiple of 64): a block 8 warps
// side by side over 256 outputs, 64 tokens, k 64 a step; inputs through LDS (double-buffered), hi and lo both
template <class WT, bool LO>
__global__ void __launch_bounds__(256) k_gemm8(WT W, const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl,
                                               const float* __restrict__ xs, int T, float* __restrict__ Y, int ldy, int add, int act) {
    constexpr int TA = 2, TB = 4, BN = TB * 16, BK = 64, LD = BK + 8;
    __shared__ __align__(16) uint16_t sx[2][2][BN][LD];
    const int N = W.rows, K = W.K;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, l16 = lane & 15, g = lane >> 4;
    const int o0 = blockIdx.x * 256 + warp * TA * 16, t0 = blockIdx.y * BN;
    int wrow[TA];
#pragma unroll
    for (int a = 0; a < TA; ++a) wrow[a] = min(o0 + a * 16 + l16, N - 1);
    auto fetch = [&](int k0, uint4* r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 256, hl = i >> 9, t = (i >> 3) & 63, c = (i & 7) * 8;
            const uint16_t* src = hl ? xl : xh;
            r[j] = t0 + t < T && (LO || !hl) ? *(const uint4*) (src + size_t(t0 + t) * K + k0 + c) : make_uint4(0, 0, 0, 0);
        }
    };
    auto put = [&](const uint4* r, int buf) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 256, hl = i >> 9, t = (i >> 3) & 63, c = (i & 7) * 8;
            *(uint4*) &sx[buf][hl][t][c] = r[j];
        }
    };
    pf_v8f acc[TA][TB];
#pragma unroll
    for (int a = 0; a < TA; ++a)
#pragma unroll
        for (int b = 0; b < TB; ++b) acc[a][b] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 rb[4];
    fetch(0, rb);
    put(rb, 0);
    pf_sync();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K) fetch(k0 + BK, rb);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            pf_v8h fa[TA];
#pragma unroll
            for (int a = 0; a < TA; ++a) fa[a] = w_a8(W, wrow[a], k0 + kk * 16 + g * 8);
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                const pf_v8h bh = *(const pf_v8h*) &sx[buf][0][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[a], bh, acc[a][b]);
                if constexpr (LO) {
                    const pf_v8h bl = *(const pf_v8h*) &sx[buf][1][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                    for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[a], bl, acc[a][b]);
                }
            }
        }
        if (k0 + BK < K) put(rb, buf ^ 1);
        pf_sync();
        buf ^= 1;
    }
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int t = t0 + b * 16 + l16;
        if (t >= T) continue;
        const float sc = xs[t];
#pragma unroll
        for (int a = 0; a < TA; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int o = o0 + a * 16 + g * 8 + i;
                if (o >= N) break;
                float* y = Y + size_t(t) * ldy + o;
                float v = acc[a][b][i] * sc;
                if (act == 1) v = relu2c(v);
                *y = add ? *y + v : v;
            }
    }
}

// (the unpacking: u = q ^ 0x80 (q + 128) under an fp16 exponent is 1024 + u exactly; minus 1152 is q exactly; then
// times the block's scale, two values an instruction)
// k_gemm8 for Q8_0 weights without the lo half: TB 16-token tiles a warp (8: 128 tokens a block, so each weight
// fragment serves twice as many products), the weights unpacked with byte tricks, and the next 64 k's weights loaded
// (raw bytes and scales, into registers) while this step computes
template <int TB>
__global__ void __launch_bounds__(256) k_gemm8p(W8 W, const uint16_t* __restrict__ xh, const float* __restrict__ xs, int T,
                                                float* __restrict__ Y, int ldy, int add, int act) {
    constexpr int TA = 2, BN = TB * 16, BK = 64, LD = BK + 8, NF = BN * BK / 8 / 256, NKK = BK / 16;
    __shared__ __align__(16) uint16_t sx[2][BN][LD];
    const int N = W.rows, K = W.K;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, l16 = lane & 15, g = lane >> 4;
    const int o0 = blockIdx.x * 256 + warp * TA * 16, t0 = blockIdx.y * BN;
    int wrow[TA];
#pragma unroll
    for (int a = 0; a < TA; ++a) wrow[a] = min(o0 + a * 16 + l16, N - 1);
    uint4 rb[NF];
    uint2 wq[NKK][TA];
    uint16_t wd[NKK][TA];
#define M5_G8P_FETCH(k0)                                                                                \
    _Pragma("unroll") for (int j = 0; j < NF; ++j) {                                                   \
        const int i = tid + j * 256, t = i >> 3, c = (i & 7) * 8;                                      \
        rb[j] = t0 + t < T ? *(const uint4*) (xh + size_t(t0 + t) * K + (k0) + c) : make_uint4(0, 0, 0, 0); \
    }
#define M5_G8P_PUT(bf)                                                                                  \
    _Pragma("unroll") for (int j = 0; j < NF; ++j) {                                                   \
        const int i = tid + j * 256, t = i >> 3, c = (i & 7) * 8;                                      \
        *(uint4*) &sx[bf][t][c] = rb[j];                                                               \
    }
#define M5_G8P_WLOAD(k0)                                                                                \
    _Pragma("unroll") for (int kk = 0; kk < NKK; ++kk)                                                 \
    _Pragma("unroll") for (int a = 0; a < TA; ++a) {                                                   \
        const int k = (k0) + kk * 16 + g * 8;                                                          \
        wq[kk][a] = *(const uint2*) (W.q + size_t(wrow[a]) * K + k);                                   \
        wd[kk][a] = ((const uint16_t*) W.d)[size_t(wrow[a]) * (K / 32) + (k >> 5)];                    \
    }
    pf_v8f acc[TA][TB];
#pragma unroll
    for (int a = 0; a < TA; ++a)
#pragma unroll
        for (int b = 0; b < TB; ++b) acc[a][b] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    M5_G8P_FETCH(0)
    M5_G8P_PUT(0)
    M5_G8P_WLOAD(0)
    pf_sync();
    int buf = 0;
    const pf_v2h off = {(_Float16) -1152.f, (_Float16) -1152.f};
    const uint32_t c64 = 0x64646464u;
    for (int k0 = 0; k0 < K; k0 += BK) {
        pf_v8h fa[NKK][TA];   // (this step's weights unpacked, then the next step's loads go out)
#pragma unroll
        for (int kk = 0; kk < NKK; ++kk)
#pragma unroll
            for (int a = 0; a < TA; ++a) {
                const _Float16 d = __builtin_bit_cast(_Float16, wd[kk][a]);
                const pf_v2h dd = {d, d};
                const uint32_t u0 = wq[kk][a].x ^ 0x80808080u, u1 = wq[kk][a].y ^ 0x80808080u;
                const pf_v2h a0 = (__builtin_bit_cast(pf_v2h, perm(c64, u0, 0x07010700u)) + off) * dd;
                const pf_v2h a1 = (__builtin_bit_cast(pf_v2h, perm(c64, u0, 0x07030702u)) + off) * dd;
                const pf_v2h a2 = (__builtin_bit_cast(pf_v2h, perm(c64, u1, 0x07010700u)) + off) * dd;
                const pf_v2h a3 = (__builtin_bit_cast(pf_v2h, perm(c64, u1, 0x07030702u)) + off) * dd;
                fa[kk][a] = pf_v8h{a0[0], a0[1], a1[0], a1[1], a2[0], a2[1], a3[0], a3[1]};
            }
        if (k0 + BK < K) { M5_G8P_FETCH(k0 + BK) M5_G8P_WLOAD(k0 + BK) }
#pragma unroll
        for (int kk = 0; kk < NKK; ++kk)
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                const pf_v8h bh = *(const pf_v8h*) &sx[buf][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[kk][a], bh, acc[a][b]);
            }
        if (k0 + BK < K) { M5_G8P_PUT(buf ^ 1) }
        pf_sync();
        buf ^= 1;
    }
#undef M5_G8P_FETCH
#undef M5_G8P_PUT
#undef M5_G8P_WLOAD
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int t = t0 + b * 16 + l16;
        if (t >= T) continue;
        const float sc = xs[t];
#pragma unroll
        for (int a = 0; a < TA; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int o = o0 + a * 16 + g * 8 + i;
                if (o >= N) break;
                float* y = Y + size_t(t) * ldy + o;
                float v = acc[a][b][i] * sc;
                if (act == 1) v = relu2c(v);
                *y = add ? *y + v : v;
            }
    }
}

// the routed experts on rows grouped by expert: tiles[3 * i] = (expert, first grouped row, rows <= 64); grouped row r
// reads input row src[r]. Wp[e]: expert e's slot (on the card or staging). UP: Y = relu2c(up . x), N 4096, K 768;
// otherwise Y = down . x, N 768, K 4096.
template <bool UP, bool LO>
__global__ void __launch_bounds__(256) k_gemm_mx_grp(const uint8_t* const* __restrict__ Wp, const uint16_t* __restrict__ xh,
                                                     const uint16_t* __restrict__ xl, const float* __restrict__ xs,
                                                     const int* __restrict__ src, const int* __restrict__ tiles, void* __restrict__ Yv) {
    constexpr int TA = 2, TB = 4, BN = TB * 16, BK = 64, LD = BK + 8, N = UP ? kFfE : kLat, K = UP ? kLat : kFfE;
    __shared__ __align__(16) uint16_t sx[2][2][BN][LD];
    __shared__ int srow[BN];
    const int tile = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, l16 = lane & 15, g = lane >> 4;
    const int e = tiles[3 * tile], r0 = tiles[3 * tile + 1], rn = tiles[3 * tile + 2];
    const int o0 = blockIdx.x * 256 + warp * TA * 16;
    if (tid < BN) srow[tid] = tid < rn ? (src ? src[r0 + tid] : r0 + tid) : -1;
    pf_sync();
    const M4 M = UP ? up_of(Wp[e]) : down_of(Wp[e]);
    int wrow[TA];
#pragma unroll
    for (int a = 0; a < TA; ++a) wrow[a] = min(o0 + a * 16 + l16, N - 1);
    auto fetch = [&](int k0, uint4* r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 256, hl = i >> 9, t = (i >> 3) & 63, c = (i & 7) * 8;
            const uint16_t* sp = hl ? xl : xh;
            const int row = srow[t];
            r[j] = row >= 0 && (LO || !hl) ? *(const uint4*) (sp + size_t(row) * K + k0 + c) : make_uint4(0, 0, 0, 0);
        }
    };
    auto put = [&](const uint4* r, int buf) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * 256, hl = i >> 9, t = (i >> 3) & 63, c = (i & 7) * 8;
            *(uint4*) &sx[buf][hl][t][c] = r[j];
        }
    };
    pf_v8f acc[TA][TB];
#pragma unroll
    for (int a = 0; a < TA; ++a)
#pragma unroll
        for (int b = 0; b < TB; ++b) acc[a][b] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 rb[4];
    fetch(0, rb);
    put(rb, 0);
    pf_sync();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K) fetch(k0 + BK, rb);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            pf_v8h fa[TA];
#pragma unroll
            for (int a = 0; a < TA; ++a) fa[a] = mx_a8(M, K, wrow[a], k0 + kk * 16 + g * 8);
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                const pf_v8h bh = *(const pf_v8h*) &sx[buf][0][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[a], bh, acc[a][b]);
                if constexpr (LO) {
                    const pf_v8h bl = *(const pf_v8h*) &sx[buf][1][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                    for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[a], bl, acc[a][b]);
                }
            }
        }
        if (k0 + BK < K) put(rb, buf ^ 1);
        pf_sync();
        buf ^= 1;
    }
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int t = b * 16 + l16;
        if (t >= rn) continue;
        const float sc = xs ? xs[srow[t]] : 1.f;
#pragma unroll
        for (int a = 0; a < TA; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int o = o0 + a * 16 + g * 8 + i;
                const float v = acc[a][b][i] * sc;
                // (UP without the lo half: relu2c is 0 .. 256, so the result goes straight out as one fp16 number)
                if constexpr (UP && !LO) ((_Float16*) Yv)[size_t(r0 + t) * N + o] = (_Float16) relu2c(v);
                else ((float*) Yv)[size_t(r0 + t) * N + o] = UP ? relu2c(v) : v;
            }
    }
}

// k_gemm_mx_grp without the lo half, TB 16-row tiles a warp (tiles of up to 16 TB rows), the weights' raw bytes for
// the next 64 k loaded while this step computes (a 32-value block's 16 bytes serve two 16-k steps: low nibbles, then high)
template <bool UP, int TB>
__global__ void __launch_bounds__(256) k_gemm_mx_grp_p(const uint8_t* const* __restrict__ Wp, const uint16_t* __restrict__ xh,
                                                       const float* __restrict__ xs, const int* __restrict__ src,
                                                       const int* __restrict__ tiles, void* __restrict__ Yv) {
    constexpr int TA = 2, BN = TB * 16, BK = 64, LD = BK + 8, NF = BN * BK / 8 / 256, N = UP ? kFfE : kLat, K = UP ? kLat : kFfE;
    __shared__ __align__(16) uint16_t sx[2][BN][LD];
    __shared__ int srow[BN];
    const int tile = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, l16 = lane & 15, g = lane >> 4;
    const int e = tiles[3 * tile], r0 = tiles[3 * tile + 1], rn = tiles[3 * tile + 2];
    const int o0 = blockIdx.x * 256 + warp * TA * 16;
    if (tid < BN) srow[tid] = tid < rn ? (src ? src[r0 + tid] : r0 + tid) : -1;
    pf_sync();
    const M4 M = UP ? up_of(Wp[e]) : down_of(Wp[e]);
    int wrow[TA];
#pragma unroll
    for (int a = 0; a < TA; ++a) wrow[a] = min(o0 + a * 16 + l16, N - 1);
    uint4 rb[NF];
    uint2 wq[2][TA];
    uint32_t we[2][TA];
#define M5_MXP_FETCH(k0)                                                                                \
    _Pragma("unroll") for (int j = 0; j < NF; ++j) {                                                   \
        const int i = tid + j * 256, t = i >> 3, c = (i & 7) * 8, row = srow[t];                       \
        rb[j] = row >= 0 ? *(const uint4*) (xh + size_t(row) * K + (k0) + c) : make_uint4(0, 0, 0, 0); \
    }
#define M5_MXP_PUT(bf)                                                                                  \
    _Pragma("unroll") for (int j = 0; j < NF; ++j) {                                                   \
        const int i = tid + j * 256, t = i >> 3, c = (i & 7) * 8;                                      \
        *(uint4*) &sx[bf][t][c] = rb[j];                                                               \
    }
#define M5_MXP_WLOAD(k0)                                                                                \
    _Pragma("unroll") for (int h = 0; h < 2; ++h)                                                      \
    _Pragma("unroll") for (int a = 0; a < TA; ++a) {                                                   \
        const int b = ((k0) >> 5) + h;                                                                 \
        wq[h][a] = *(const uint2*) (M.q + size_t(wrow[a]) * (K / 2) + b * 16 + g * 8);                \
        we[h][a] = M.e[size_t(wrow[a]) * (K / 32) + b];                                                \
    }
    pf_v8f acc[TA][TB];
#pragma unroll
    for (int a = 0; a < TA; ++a)
#pragma unroll
        for (int b = 0; b < TB; ++b) acc[a][b] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    M5_MXP_FETCH(0)
    M5_MXP_PUT(0)
    M5_MXP_WLOAD(0)
    pf_sync();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        pf_v8h fa[4][TA];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int a = 0; a < TA; ++a) {
                const uint2 q = wq[kk >> 1][a];
                const int sh = (kk & 1) * 4;
                const _Float16 sc = (_Float16) e8_half(we[kk >> 1][a]);
                _Float16 o[8];
                fp4h4((q.x >> sh) & 0x0F0F0F0Fu, sc, o);
                fp4h4((q.y >> sh) & 0x0F0F0F0Fu, sc, o + 4);
                fa[kk][a] = pf_v8h{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]};
            }
        if (k0 + BK < K) { M5_MXP_FETCH(k0 + BK) M5_MXP_WLOAD(k0 + BK) }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                const pf_v8h bh = *(const pf_v8h*) &sx[buf][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) acc[a][b] = pf_wmma(fa[kk][a], bh, acc[a][b]);
            }
        if (k0 + BK < K) { M5_MXP_PUT(buf ^ 1) }
        pf_sync();
        buf ^= 1;
    }
#undef M5_MXP_FETCH
#undef M5_MXP_PUT
#undef M5_MXP_WLOAD
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int t = b * 16 + l16;
        if (t >= rn) continue;
        const float sc = xs ? xs[srow[t]] : 1.f;
#pragma unroll
        for (int a = 0; a < TA; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int o = o0 + a * 16 + g * 8 + i;
                const float v = acc[a][b][i] * sc;
                if constexpr (UP) ((_Float16*) Yv)[size_t(r0 + t) * N + o] = (_Float16) relu2c(v);
                else ((float*) Yv)[size_t(r0 + t) * N + o] = v;
            }
    }
}

__global__ void k_pf_embed(const uint16_t* table, const int* ids, float* S) {   // grid T
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < kD; i += 256) {
        const float v = __uint_as_float(uint32_t(table[size_t(ids[t]) * kD + i]) << 16);
        float* s = S + size_t(t) * 3 * kD;
        s[i] = v; s[kD + i] = v; s[2 * kD + i] = v;
    }
}
// picture rows in place of their tokens' rows: row map[t] (when >= 0) of rows into all three streams of S row t; grid T
__global__ void k_pf_rows(float* S, const int* map, const float* rows) {
    const int t = blockIdx.x, r = map[t];
    if (r < 0) return;
    float* s = S + size_t(t) * 3 * kD;
    const float* src = rows + size_t(r) * kD;
    for (int i = threadIdx.x; i < kD; i += 256) { const float v = src[i]; s[i] = v; s[kD + i] = v; s[2 * kD + i] = v; }
}
// y[t][r] = W[r] . x[t] for bf16 W (rows, K); a warp a row, grid (rows / 8, T)
__global__ void __launch_bounds__(256) k_pf_mvb(const uint16_t* W, const float* x, int rows, int K, float* y) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (r >= rows) return;
    const float* xr = x + size_t(t) * K;
    float acc = 0;
    for (int i = lane * 2; i < K; i += 64) {
        const uint32_t w = *(const uint32_t*) (W + size_t(r) * K + i);
        acc += __uint_as_float(w << 16) * xr[i] + __uint_as_float(w & 0xffff0000u) * xr[i + 1];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * rows + r] = acc;
}
// top 10 per token of sigmoid(logit) + bias (one warp a token, 16 experts a lane, ties to the lower index); weights the
// chosen sigmoids normalized times 3.16
__global__ void k_pf_topk(const float* logits, const float* rb, int T, int* idx, float* wts) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    constexpr int P = kE / 32;
    float key[P], sg[P];
    for (int j = 0; j < P; ++j) {
        const int e = lane * P + j;
        sg[j] = sigm(logits[size_t(t) * kE + e]);
        key[j] = sg[j] + rb[e];
    }
    float picked[kTop];
    int pi[kTop];
    for (int k = 0; k < kTop; ++k) {
        float v = -INFINITY, s = 0;
        int i = 0x7fffffff;
        for (int j = 0; j < P; ++j) if (key[j] > v) { v = key[j]; i = lane * P + j; s = sg[j]; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32), os = __shfl_xor(s, o, 32);
            const int oi = __shfl_xor(i, o, 32);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; s = os; }
        }
        if (lane == i / P) key[i % P] = -INFINITY;
        picked[k] = s; pi[k] = i;
    }
    float tot = 0;
    for (int k = 0; k < kTop; ++k) tot += picked[k];
    if (lane < kTop) {
        idx[t * kTop + lane] = pi[lane];
        wts[t * kTop + lane] = picked[lane] / tot * kRScale;
    }
}
// out[t] = sum_k w[t][k] * Y[slot[t][k]] (kLat values)
__global__ void k_pf_combine(float* out, const float* Y, const int* slot, const float* wts) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < kLat; i += 256) {
        float s = 0;
        for (int k = 0; k < kTop; ++k) s += wts[t * kTop + k] * Y[size_t(slot[t * kTop + k]) * kLat + i];
        out[size_t(t) * kLat + i] = s;
    }
}

// the delta product over the chunk: block (h, g) takes head h's state rows 8g .. 8g + 7 (warp w row 8g + w, lane l
// keys 4l .. 4l + 3, in registers) and steps through the T tokens. Each block makes the head's q and three k (and its
// rows of the three v) from the conv itself; shared values double-buffered by token, two waits a token. Writes
// o * silu(z) unnormed (k_gdp_norm after).
constexpr int kGdpG = 8, kGdpR = kDv / kGdpG;
__global__ void __launch_bounds__(256) k_gdp_pf(const float* proj, const float* db, int T, const float* convw, float* convs,
                                                const float* A_log, const float* dt_bias, float* state, float* y) {
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31, v = g * kGdpR + w;
    constexpr int NC = kDk + kHh * kDk + kHh * kGdpR;   // 536
    __shared__ float qs[2][kDk], ks[2][kHh][kDk], vs[2][kHh][kGdpR], nrm[2][4];
    int ch[3], slot[3];   // slot: where the conv output goes (index into the buffer's q | k | v)
    float cw[3][4], cs[3][3], xn[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int i = t + u * 256;
        ch[u] = -1;
        if (i >= NC) continue;
        if (i < kDk) { ch[u] = h * kDk + i; slot[u] = i; }
        else if (i < kDk + kHh * kDk) { const int j = i - kDk; ch[u] = kQd + h * kHh * kDk + j; slot[u] = i; }
        else { const int j = i - kDk - kHh * kDk, jj = j / kGdpR, r = j % kGdpR; ch[u] = kQd + kKd + h * kHh * kDv + jj * kDv + g * kGdpR + r; slot[u] = kDk + kHh * kDk + j; }
        for (int q = 0; q < 4; ++q) cw[u][q] = convw[size_t(ch[u]) * 4 + q];
        for (int q = 0; q < 3; ++q) cs[u][q] = convs[size_t(ch[u]) * 3 + q];
        xn[u] = T > 0 ? proj[ch[u]] : 0.f;
    }
    const float A = -expf(A_log[h]), dtb = dt_bias[h];
    float* st = state + (size_t(h) * kDv + v) * kDk + l * 4;
    float S[4];
    { const float4 f = *(const float4*) st; S[0] = f.x; S[1] = f.y; S[2] = f.z; S[3] = f.w; }
    for (int tok = 0; tok < T; ++tok) {
        const int bf = tok & 1;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            if (ch[u] < 0) continue;
            const float o = cw[u][0] * cs[u][0] + cw[u][1] * cs[u][1] + cw[u][2] * cs[u][2] + cw[u][3] * xn[u];
            cs[u][0] = cs[u][1]; cs[u][1] = cs[u][2]; cs[u][2] = xn[u];
            const float sv = o / (1.f + expf(-o));
            const int sl = slot[u];
            if (sl < kDk) qs[bf][sl] = sv;
            else if (sl < kDk + kHh * kDk) ks[bf][(sl - kDk) / kDk][(sl - kDk) % kDk] = sv;
            else { const int j = sl - kDk - kHh * kDk; vs[bf][j / kGdpR][j % kGdpR] = sv; }
            if (tok + 1 < T) xn[u] = proj[size_t(tok + 1) * kProj + ch[u]];   // (the next token's input, early)
        }
        const float* D = db + size_t(tok) * kDB;
        const float dd = D[h] + dtb, b0 = D[kNh + h * kHh], b1 = D[kNh + h * kHh + 1], b2 = D[kNh + h * kHh + 2];
        const float z = proj[size_t(tok) * kProj + kConvC + h * kDv + v];
        __syncthreads();
        if (w < 4) {   // the four norms: q, k0, k1, k2
            const float* src = w == 0 ? qs[bf] : ks[bf][w - 1];
            float a = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float x = src[l * 4 + i]; a += x * x; }
            a = warp_sum(a);
            if (l == 0) nrm[bf][w] = rsqrtf(a + 1e-6f);
        }
        __syncthreads();
        float qv[4], kv[kHh][4];
        const float rq = nrm[bf][0] * rsqrtf(float(kDk));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = qs[bf][l * 4 + i] * rq;
#pragma unroll
            for (int j = 0; j < kHh; ++j) kv[j][i] = ks[bf][j][l * 4 + i] * nrm[bf][1 + j];
        }
        const float eg = expf(A * (dd > 20.f ? dd : log1pf(expf(dd))));
#pragma unroll
        for (int i = 0; i < 4; ++i) S[i] *= eg;
        const float bt[3] = {b0, b1, b2};
#pragma unroll
        for (int j = 0; j < kHh; ++j) {
            float p = S[0] * kv[j][0] + S[1] * kv[j][1] + S[2] * kv[j][2] + S[3] * kv[j][3];
            p = warp_sum(p);
            const float d = sigm(bt[j]) * (vs[bf][j][w] - p);
#pragma unroll
            for (int i = 0; i < 4; ++i) S[i] += d * kv[j][i];
        }
        float o = S[0] * qv[0] + S[1] * qv[1] + S[2] * qv[2] + S[3] * qv[3];
        o = warp_sum(o);
        if (l == 0) y[size_t(tok) * kZd + h * kDv + v] = o * z / (1.f + expf(-z));
    }
    *(float4*) st = make_float4(S[0], S[1], S[2], S[3]);
    // the conv states: block 0 of the head writes q and k (every block computed the same), each block its own v rows
#pragma unroll
    for (int u = 0; u < 3; ++u)
        if (ch[u] >= 0 && (g == 0 || slot[u] >= kDk + kHh * kDk)) for (int q = 0; q < 3; ++q) convs[size_t(ch[u]) * 3 + q] = cs[u][q];
}
// the delta product by chunks of kCt tokens (the same sums as k_gdp_pf, regrouped): kCs sub-steps a chunk (a token's
// three (k, v) pairs; the decay on the first), the state rows split over kGc blocks a head
constexpr int kCt = 8, kCs = 3 * kCt, kGc = 4, kRc = kDv / kGc, kPadK = kDk + 4;
// the conv states after a chunk of T tokens: the last three inputs of each channel (oldest first), old ones if T < 3
__global__ void k_gdp_conv_state(const float* proj, int T, float* convs) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kConvC) return;
    float h[3 + 3];
    for (int q = 0; q < 3; ++q) h[q] = convs[size_t(c) * 3 + q];
    const int n = min(T, 3);
    for (int q = 0; q < n; ++q) h[3 + q] = proj[size_t(T - n + q) * kProj + c];
    for (int q = 0; q < 3; ++q) convs[size_t(c) * 3 + q] = h[n + q];
}
// The delta product in two parts. k_gdp_prep (every chunk of kCt tokens and head at once) does all that does not need
// the state before the chunk: the conv, the norms, T = (I + A)^-1 diag(beta) (by blocks of 8), and stores per chunk and
// head W = T diag(G) K, K~ = (G_last / G_r) k_r, Q~ = G_s q, U~ = T V, P = (G_s / G_r) q . k_r (r <= s) and G_last.
// k_gdp_seq then walks the chunks with the state: u = U~ - W S0^T, o = Q~ S0^T + P u, S = G_last S0 + u^T K~.
constexpr int kPrW = 0, kPrK = kPrW + kCs * kDk, kPrQ = kPrK + kCs * kDk, kPrU = kPrQ + kCt * kDk, kPrP = kPrU + kCs * kDv,
              kPrG = kPrP + kCt * kCs, kPrF = (kPrG + 1 + 63) / 64 * 64;
__global__ void __launch_bounds__(256) k_gdp_prep(const float* proj, const float* db, int tb, int T, const float* convw,
                                                  const float* convs, const float* A_log, const float* dt_bias, float* out) {
    const int c = blockIdx.x, h = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int t0 = tb + c * kCt, n = min(kCt, T - t0);
    constexpr int kPadV = kDv + 4;
    __shared__ float Ks[kCs][kPadK], Qs[kCt][kPadK], Vs[kCs][kPadV];
    __shared__ float As[kCs][kCs + 1], Tm[kCs][kCs + 1], Ps[kCt][kCs], Nb[3][8][9], Mb[3][8][9];
    __shared__ float lg[kCs], bt[kCs], Lc[kCs], gam[kCs], wr[kCs];
    // the conv (history: the state before the prompt chunk, or the three raw inputs before t0)
    for (int i = t; i < kDk + kHh * kDk + kHh * kDv; i += 256) {
        int ch;
        if (i < kDk) ch = h * kDk + i;
        else if (i < kDk + kHh * kDk) ch = kQd + h * kHh * kDk + (i - kDk);
        else ch = kQd + kKd + h * kHh * kDv + (i - kDk - kHh * kDk);
        float cw[4], hs[3];
        for (int q = 0; q < 4; ++q) cw[q] = convw[size_t(ch) * 4 + q];
        for (int q = 0; q < 3; ++q) hs[q] = t0 == 0 ? convs[size_t(ch) * 3 + q] : proj[size_t(t0 - 3 + q) * kProj + ch];
#pragma unroll
        for (int tt = 0; tt < kCt; ++tt) {
            float sv = 0.f;
            if (tt < n) {
                const float x = proj[size_t(t0 + tt) * kProj + ch];
                const float o = cw[0] * hs[0] + cw[1] * hs[1] + cw[2] * hs[2] + cw[3] * x;
                hs[0] = hs[1]; hs[1] = hs[2]; hs[2] = x;
                sv = __fdividef(o, 1.f + __expf(-o));
            }
            if (i < kDk) Qs[tt][i] = sv;
            else if (i < kDk + kHh * kDk) { const int j = i - kDk; Ks[3 * tt + j / kDk][j % kDk] = sv; }
            else { const int j = i - kDk - kHh * kDk; Vs[3 * tt + j / kDv][j % kDv] = sv; }
        }
    }
    if (t < kCs) {
        const int tt = t / 3, j = t % 3;
        float a = 0.f, b = 0.f;
        if (tt < n) {
            const float* D = db + size_t(t0 + tt) * kDB;
            const float dd = D[h] + dt_bias[h];
            a = j == 0 ? -expf(A_log[h]) * (dd > 20.f ? dd : log1pf(expf(dd))) : 0.f;
            b = sigm(D[kNh + h * kHh + j]);
        }
        lg[t] = a; bt[t] = b;
    }
    __syncthreads();
    for (int vi = w; vi < kCt + kCs; vi += 8) {
        float* r = vi < kCt ? Qs[vi] : Ks[vi - kCt];
        float a = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) a += r[l * 4 + i] * r[l * 4 + i];
        const float sc = rsqrtf(warp_sum(a) + 1e-6f) * (vi < kCt ? rsqrtf(float(kDk)) : 1.f);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[l * 4 + i] *= sc;
    }
    if (t < kCs) {
        float cc = 0, last = 0;
        for (int i = 0; i < kCs; ++i) { last += lg[i]; if (i == t) cc = last; }
        Lc[t] = cc; gam[t] = expf(cc); wr[t] = expf(last - cc);
    }
    __syncthreads();
    // A (m < r) and P (r <= s): rows [K; Q] by columns K, a thread 2 rows x 3 columns
    if (t < 128) {
        const int i0 = (t >> 3) * 2, c0 = (t & 7) * 3;
        const float* L0 = i0 < kCs ? Ks[i0] : Qs[i0 - kCs];
        const float* L1 = i0 + 1 < kCs ? Ks[i0 + 1] : Qs[i0 + 1 - kCs];
        float d[2][3] = {};
#pragma unroll 4
        for (int k = 0; k < kDk; k += 4) {
            const float4 a0 = *(const float4*) (L0 + k), a1 = *(const float4*) (L1 + k);
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const float4 b = *(const float4*) (Ks[c0 + q] + k);
                d[0][q] += a0.x * b.x + a0.y * b.y + a0.z * b.z + a0.w * b.w;
                d[1][q] += a1.x * b.x + a1.y * b.y + a1.z * b.z + a1.w * b.w;
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const int i = i0 + p, cc = c0 + q;
                if (i < kCs) { if (cc < i) As[i][cc] = bt[i] * expf(Lc[i] - Lc[cc]) * d[p][q]; }
                else { const int ii = i - kCs, sq = 3 * ii + 2; Ps[ii][cc] = cc <= sq ? expf(Lc[sq] - Lc[cc]) * d[p][q] : 0.f; }
            }
    }
    __syncthreads();
    // N = (I + A)^-1 by blocks of 8: the diagonal blocks (a column a thread), then N21, N32, N31
    if (t < kCs) {
        const int bk = t / 8, j = t % 8;
        float x[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = r == j ? 1.f : 0.f;
#pragma unroll
            for (int m = 0; m < r; ++m) v -= As[8 * bk + r][8 * bk + m] * x[m];
            x[r] = v;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) { Nb[bk][r][j] = x[r]; Tm[8 * bk + r][8 * bk + j] = x[r]; }
    } else {
        for (int e = t - kCs; e < kCs * kCs; e += 256 - kCs) { const int r = e / kCs, cc = e % kCs; if (r / 8 < cc / 8) Tm[r][cc] = 0.f; }
    }
    __syncthreads();
    if (t < 192) {   // M21 = A21 N11, M32 = A32 N22, M31 = A31 N11
        const int wh = t / 64, r = (t % 64) / 8, cc = t % 8;
        const int ar = wh == 0 ? 8 : 16, ac = wh == 1 ? 8 : 0, nb = wh == 1 ? 1 : 0;
        float a = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) a += As[ar + r][ac + m] * Nb[nb][m][cc];
        Mb[wh][r][cc] = a;
    }
    __syncthreads();
    if (t < 128) {   // N21 = -N22 M21, N32 = -N33 M32
        const int wh = t / 64, r = (t % 64) / 8, cc = t % 8;
        float a = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) a += Nb[wh + 1][r][m] * Mb[wh][m][cc];
        if (wh == 0) Tm[8 + r][cc] = -a; else Tm[16 + r][8 + cc] = -a;
    }
    __syncthreads();
    if (t < 64) {   // M31 += A32 N21
        const int r = t / 8, cc = t % 8;
        float a = Mb[2][r][cc];
#pragma unroll
        for (int m = 0; m < 8; ++m) a += As[16 + r][8 + m] * Tm[8 + m][cc];
        Mb[2][r][cc] = a;
    }
    __syncthreads();
    if (t < 64) {   // N31 = -N33 M31
        const int r = t / 8, cc = t % 8;
        float a = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) a += Nb[2][r][m] * Mb[2][m][cc];
        Tm[16 + r][cc] = -a;
    }
    __syncthreads();
    float* o = out + (size_t(c) * kNh + h) * kPrF;
    {   // W[r][k] = sum_m N[r][m] beta_m G_m K[m][k]: a thread 4 columns, rows rg, rg + 8, rg + 16
        const int k = (t & 31) * 4, rg = t >> 5;
        float4 a[3] = {};
        for (int m = 0; m < kCs; ++m) {
            const float4 kv = *(const float4*) &Ks[m][k];
            const float bg = bt[m] * gam[m];
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const float cf = Tm[rg + 8 * q][m] * bg;
                a[q].x += cf * kv.x; a[q].y += cf * kv.y; a[q].z += cf * kv.z; a[q].w += cf * kv.w;
            }
        }
#pragma unroll
        for (int q = 0; q < 3; ++q) *(float4*) (o + kPrW + (rg + 8 * q) * kDk + k) = a[q];
    }
    {   // U~[r][c] = sum_m N[r][m] beta_m V[m][c]: a thread one column, rows rg + 4 q
        const int cc = t & 63, rg = t >> 6;
        float a[6] = {};
        for (int m = 0; m < kCs; ++m) {
            const float vv = Vs[m][cc] * bt[m];
#pragma unroll
            for (int q = 0; q < 6; ++q) a[q] += Tm[rg + 4 * q][m] * vv;
        }
#pragma unroll
        for (int q = 0; q < 6; ++q) o[kPrU + (rg + 4 * q) * kDv + cc] = a[q];
    }
    for (int e = t; e < kCs * kDk / 4; e += 256) {
        const int r = e / (kDk / 4), k = (e % (kDk / 4)) * 4;
        float4 kv = *(const float4*) &Ks[r][k];
        const float s0 = wr[r];
        kv.x *= s0; kv.y *= s0; kv.z *= s0; kv.w *= s0;
        *(float4*) (o + kPrK + r * kDk + k) = kv;
    }
    {
        const int i = t >> 5, k = (t & 31) * 4;
        float4 qv = *(const float4*) &Qs[i][k];
        const float s0 = gam[3 * i + 2];
        qv.x *= s0; qv.y *= s0; qv.z *= s0; qv.w *= s0;
        *(float4*) (o + kPrQ + i * kDk + k) = qv;
    }
    if (t < kCt * kCs) o[kPrP + t] = Ps[t / kCs][t % kCs];
    if (t == 0) o[kPrG] = gam[kCs - 1];
}
// a sum over the 16 lanes of a DPP row (every lane gets it)
__device__ __forceinline__ float rsum16(float x) {
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x161, 0xF, 0xF, false));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x162, 0xF, 0xF, false));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x164, 0xF, 0xF, false));
    x += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x168, 0xF, 0xF, false));
    return x;
}
// The writing step's indexer over the whole card (n = state[0] + 1 keys; nothing when n <= kTopKeys). The work area:
// a histogram of the scores' top 12 bits and counters, zero between uses (the last kernel clears what it used).
struct IxWork { unsigned hist[4096]; unsigned pre, want, c_gt, c_cand; };
// 1: scores (block: 2048 keys; half a warp a key, 8 dims a lane), into sc and the histogram
__global__ void __launch_bounds__(256) k_ixd_score(const float* qi, const float* wi, const __half* KI, const int* state, float* sc, IxWork* w) {
    __shared__ unsigned hist[4096];
    const int n = state[0] + 1, base = blockIdx.x * 2048;
    if (n <= kTopKeys || base >= n) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    for (int i = tid; i < 4096; i += 256) hist[i] = 0;
    float q[kIxH][8], ws[kIxH];
#pragma unroll
    for (int h = 0; h < kIxH; ++h) {
        ws[h] = wi[h] * rsqrtf(float(kIxD)) * rsqrtf(float(kIxH));
#pragma unroll
        for (int e = 0; e < 8; ++e) q[h][e] = qi[h * kIxD + l16 * 8 + e];
    }
    __syncthreads();
    for (int it = 0; it < 128; ++it) {
        const int key = base + warp * 256 + it * 2 + half;
        const bool ok = key < n;
        const uint4 u = ok ? *(const uint4*) (KI + size_t(key) * kIxD + l16 * 8) : make_uint4(0, 0, 0, 0);
        const __half* hk = (const __half*) &u;
        float d[kIxH];
#pragma unroll
        for (int h = 0; h < kIxH; ++h) {
            float a = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) a += q[h][e] * __half2float(hk[e]);
            d[h] = rsum16(a);
        }
        if (ok && l16 == 0) {
            float sv = 0;
#pragma unroll
            for (int h = 0; h < kIxH; ++h) sv += fmaxf(d[h], 0.f) * ws[h];
            sc[key] = sv;
            atomicAdd(&hist[ix_key(sv) >> 20], 1u);
        }
    }
    __syncthreads();
    for (int i = tid; i < 4096; i += 256) if (hist[i]) atomicAdd(&w->hist[i], hist[i]);
}
// 2: the bin holding the kTopKeys-th largest (one block of 1024; clears the histogram)
__global__ void __launch_bounds__(1024) k_ixd_bin(const int* state, IxWork* w) {
    const int n = state[0] + 1, tid = threadIdx.x;
    if (n <= kTopKeys) return;
    if (tid < 32) {
        unsigned part = 0;
        for (int b = 0; b < 128; ++b) part += w->hist[4095 - (tid * 128 + b)];
        unsigned incl = part;
        for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up(incl, o, 32); if (tid >= o) incl += v; }
        const unsigned excl = incl - part;
        if (excl < kTopKeys && incl >= kTopKeys) {
            unsigned cum = excl;
            for (int b = 0; b < 128; ++b) {
                const int bin = 4095 - (tid * 128 + b);
                if (cum + w->hist[bin] >= kTopKeys) { w->want = kTopKeys - cum; w->pre = unsigned(bin) << 20; break; }
                cum += w->hist[bin];
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < 4096; i += 1024) w->hist[i] = 0;
}
// 3: keys above the bin to the list, the bin's keys to cand (block: 4096 keys)
__global__ void __launch_bounds__(256) k_ixd_gather(const float* sc, const int* state, IxWork* w, int* list, unsigned* cu, int* cj) {
    const int n = state[0] + 1, base = blockIdx.x * 4096;
    if (n <= kTopKeys || base >= n) return;
    const unsigned bin = w->pre >> 20;
    for (int j = base + threadIdx.x; j < min(n, base + 4096); j += 256) {
        const unsigned u = ix_key(sc[j]);
        if ((u >> 20) > bin) list[atomicAdd(&w->c_gt, 1u)] = j;
        else if ((u >> 20) == bin) { const unsigned e = atomicAdd(&w->c_cand, 1u); cu[e] = u; cj[e] = j; }
    }
}
// 4: the rest of the list from cand (the last 20 bits, 8, 8, 4 a pass); nsel; clears the counters
__global__ void __launch_bounds__(1024) k_ixd_finish(const int* state, IxWork* w, const unsigned* cu, const int* cj, int* list, int* nsel) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_pre, s_want;
    __shared__ int c_gt, c_eq;
    const int n = state[0] + 1, tid = threadIdx.x;
    if (n <= kTopKeys) { if (tid == 0) nsel[0] = 0; return; }
    const int nc = int(w->c_cand);
    if (tid == 0) { s_pre = w->pre; s_want = w->want; c_gt = int(w->c_gt); c_eq = 0; }
    unsigned mask = 0xFFF00000u;
    __syncthreads();
    const int shifts[3] = {12, 4, 0}, widths[3] = {8, 8, 4};
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p], nb = 1 << widths[p];
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned pre = s_pre;
        for (int e = tid; e < nc; e += 1024) if ((cu[e] & mask) == pre) atomicAdd(&hist[(cu[e] >> shift) & unsigned(nb - 1)], 1u);
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0, want = s_want;
            for (int b = nb - 1; b >= 0; --b) {
                if (cum + hist[b] >= want) { s_want = want - cum; s_pre = pre | (unsigned(b) << shift); break; }
                cum += hist[b];
            }
        }
        mask |= unsigned(nb - 1) << shift;
        __syncthreads();
    }
    const unsigned key = s_pre, take_eq = s_want;
    for (int e = tid; e < nc; e += 1024) {
        const unsigned u = cu[e];
        if (u > key) list[atomicAdd(&c_gt, 1)] = cj[e];
        else if (u == key) { const int x = atomicAdd(&c_eq, 1); if (unsigned(x) < take_eq) list[kTopKeys - take_eq + x] = cj[e]; }
    }
    __syncthreads();
    if (tid == 0) { nsel[0] = kTopKeys; w->c_gt = 0; w->c_cand = 0; }
}
// (M5_IXD_OLD: the writing step's one-block indexer kernels)
inline bool ixd_old() { static const bool o = std::getenv("M5_IXD_OLD") != nullptr; return o; }
// block (h, g): state rows g R .. g R + R - 1, thread (v = t / 16, columns 8 (t % 16) ..) in registers; nc chunks from tb
__global__ void __launch_bounds__(256) k_gdp_seq(const float* prep, int nc, int tb, int T, const float* proj, float* state, float* y) {
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x, v = t >> 4, ln = t & 15, kk = ln * 8;
    constexpr int NWKQ = (kPrU - kPrW) / 4;   // float4s of W, K~, Q~ (contiguous)
    __shared__ __align__(16) float sWKQ[kPrU - kPrW];
    __shared__ float sU[kCs][kRc], sP[kCt * kCs], sG;
    float* st = state + (size_t(h) * kDv + g * kRc + v) * kDk + kk;
    float S[8];
    { const float4 a = *(const float4*) st, b = *(const float4*) (st + 4); S[0] = a.x; S[1] = a.y; S[2] = a.z; S[3] = a.w; S[4] = b.x; S[5] = b.y; S[6] = b.z; S[7] = b.w; }
    static_assert(NWKQ % 256 == 0, "W, K~, Q~ in whole float4 rounds");
    constexpr int NR = NWKQ / 256;
    static_assert(NR == 7, "the seven read-ahead registers");
    float4 pf0, pf1, pf2, pf3, pf4, pf5, pf6;
    float pu[2] = {0, 0}, pp = 0, pg = 0, zz = 0;
#define M5_SEQ_FETCH(cn) do { const int c_ = (cn); \
        const float* o = prep + (size_t(c_) * kNh + h) * kPrF; \
        pf0 = *(const float4*) (o + kPrW + 4 * t); pf1 = *(const float4*) (o + kPrW + 4 * (t + 256)); \
        pf2 = *(const float4*) (o + kPrW + 4 * (t + 512)); pf3 = *(const float4*) (o + kPrW + 4 * (t + 768)); \
        pf4 = *(const float4*) (o + kPrW + 4 * (t + 1024)); pf5 = *(const float4*) (o + kPrW + 4 * (t + 1280)); \
        pf6 = *(const float4*) (o + kPrW + 4 * (t + 1536)); \
_Pragma("unroll") \
        for (int q = 0; q < 2; ++q) { const int e = t + 256 * q; if (e < kCs * kRc) pu[q] = o[kPrU + (e / kRc) * kDv + g * kRc + e % kRc]; } \
        if (t < kCt * kCs) pp = o[kPrP + t]; \
        if (t == 0) pg = o[kPrG]; \
        const int tok = tb + c_ * kCt + ln; \
        if (ln < kCt && tok < T) zz = proj[size_t(tok) * kProj + kConvC + h * kDv + g * kRc + v]; \
    } while (0)
    M5_SEQ_FETCH(0);
    for (int c = 0; c < nc; ++c) {
        *(float4*) &sWKQ[4 * t] = pf0; *(float4*) &sWKQ[4 * (t + 256)] = pf1; *(float4*) &sWKQ[4 * (t + 512)] = pf2;
        *(float4*) &sWKQ[4 * (t + 768)] = pf3; *(float4*) &sWKQ[4 * (t + 1024)] = pf4; *(float4*) &sWKQ[4 * (t + 1280)] = pf5;
        *(float4*) &sWKQ[4 * (t + 1536)] = pf6;
#pragma unroll
        for (int q = 0; q < 2; ++q) { const int e = t + 256 * q; if (e < kCs * kRc) sU[e / kRc][e % kRc] = pu[q]; }
        if (t < kCt * kCs) sP[t] = pp;
        if (t == 0) sG = pg;
        const float zc = zz;
        pf_sync();
        if (c + 1 < nc) M5_SEQ_FETCH(c + 1);
        const float* W = sWKQ + (kPrW - kPrW);
        const float* K = sWKQ + (kPrK - kPrW);
        const float* Q = sWKQ + (kPrQ - kPrW);
        float u[kCs], oS[kCt];
#pragma unroll
        for (int r = 0; r < kCs; ++r) {
            const float4 a = *(const float4*) (W + r * kDk + kk), b = *(const float4*) (W + r * kDk + kk + 4);
            const float d = a.x * S[0] + a.y * S[1] + a.z * S[2] + a.w * S[3] + b.x * S[4] + b.y * S[5] + b.z * S[6] + b.w * S[7];
            u[r] = sU[r][v] - rsum16(d);
        }
#pragma unroll
        for (int i = 0; i < kCt; ++i) {
            const float4 a = *(const float4*) (Q + i * kDk + kk), b = *(const float4*) (Q + i * kDk + kk + 4);
            oS[i] = rsum16(a.x * S[0] + a.y * S[1] + a.z * S[2] + a.w * S[3] + b.x * S[4] + b.y * S[5] + b.z * S[6] + b.w * S[7]);
        }
        const int tok = tb + c * kCt + ln;
        if (ln < kCt && tok < T) {
            float o = 0;
#pragma unroll
            for (int i = 0; i < kCt; ++i) o += i == ln ? oS[i] : 0.f;
#pragma unroll
            for (int r = 0; r < kCs; ++r) o += sP[ln * kCs + r] * u[r];
            y[size_t(tok) * kZd + h * kDv + g * kRc + v] = __fdividef(o * zc, 1.f + __expf(-zc));
        }
        const float gl = sG;
#pragma unroll
        for (int q = 0; q < 8; ++q) S[q] *= gl;
#pragma unroll
        for (int r = 0; r < kCs; ++r) {
            const float4 a = *(const float4*) (K + r * kDk + kk), b = *(const float4*) (K + r * kDk + kk + 4);
            S[0] += u[r] * a.x; S[1] += u[r] * a.y; S[2] += u[r] * a.z; S[3] += u[r] * a.w;
            S[4] += u[r] * b.x; S[5] += u[r] * b.y; S[6] += u[r] * b.z; S[7] += u[r] * b.w;
        }
        pf_sync();
    }
    *(float4*) st = make_float4(S[0], S[1], S[2], S[3]);
    *(float4*) (st + 4) = make_float4(S[4], S[5], S[6], S[7]);
}
#undef M5_SEQ_FETCH
// k_gdp_seq with RPT state rows a thread (block (h, g): rows g 16 RPT ..), so each W / Q~ / K~ value read from LDS
// serves RPT rows: the same sums row by row, a fraction of the LDS reads (kDv / (16 RPT) blocks a head)
template <int RPT>
__global__ void __launch_bounds__(256) k_gdp_seq2(const float* prep, int nc, int tb, int T, const float* proj, float* state, float* y) {
    constexpr int RC = 16 * RPT, NPU = (kCs * RC + 255) / 256;
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x, rg = t >> 4, ln = t & 15, kk = ln * 8;
    const int row0 = g * RC + rg * RPT;   // (this thread's first row of the head's kDv)
    constexpr int NWKQ = (kPrU - kPrW) / 4;
    __shared__ __align__(16) float sWKQ[kPrU - kPrW];
    __shared__ float sU[kCs][RC], sP[kCt * kCs], sG;
    float S[RPT][8];
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
        const float* st = state + (size_t(h) * kDv + row0 + j) * kDk + kk;
        const float4 a = *(const float4*) st, b = *(const float4*) (st + 4);
        S[j][0] = a.x; S[j][1] = a.y; S[j][2] = a.z; S[j][3] = a.w; S[j][4] = b.x; S[j][5] = b.y; S[j][6] = b.z; S[j][7] = b.w;
    }
    static_assert(NWKQ == 7 * 256, "W, K~, Q~ in seven float4 rounds");
    float4 pf0, pf1, pf2, pf3, pf4, pf5, pf6;
    float pu[NPU], pp = 0, pg = 0, zz[RPT];
#pragma unroll
    for (int q = 0; q < NPU; ++q) pu[q] = 0;
#pragma unroll
    for (int j = 0; j < RPT; ++j) zz[j] = 0;
#define M5_SEQ2_FETCH(cn) do { const int c_ = (cn); \
        const float* o = prep + (size_t(c_) * kNh + h) * kPrF; \
        pf0 = *(const float4*) (o + kPrW + 4 * t); pf1 = *(const float4*) (o + kPrW + 4 * (t + 256)); \
        pf2 = *(const float4*) (o + kPrW + 4 * (t + 512)); pf3 = *(const float4*) (o + kPrW + 4 * (t + 768)); \
        pf4 = *(const float4*) (o + kPrW + 4 * (t + 1024)); pf5 = *(const float4*) (o + kPrW + 4 * (t + 1280)); \
        pf6 = *(const float4*) (o + kPrW + 4 * (t + 1536)); \
_Pragma("unroll") \
        for (int q = 0; q < NPU; ++q) { const int e = t + 256 * q; if (e < kCs * RC) pu[q] = o[kPrU + (e / RC) * kDv + g * RC + e % RC]; } \
        if (t < kCt * kCs) pp = o[kPrP + t]; \
        if (t == 0) pg = o[kPrG]; \
        const int tok = tb + c_ * kCt + ln; \
        if (ln < kCt && tok < T) { \
_Pragma("unroll") \
            for (int j = 0; j < RPT; ++j) zz[j] = proj[size_t(tok) * kProj + kConvC + h * kDv + row0 + j]; \
        } \
    } while (0)
    M5_SEQ2_FETCH(0);
    for (int c = 0; c < nc; ++c) {
        *(float4*) &sWKQ[4 * t] = pf0; *(float4*) &sWKQ[4 * (t + 256)] = pf1; *(float4*) &sWKQ[4 * (t + 512)] = pf2;
        *(float4*) &sWKQ[4 * (t + 768)] = pf3; *(float4*) &sWKQ[4 * (t + 1024)] = pf4; *(float4*) &sWKQ[4 * (t + 1280)] = pf5;
        *(float4*) &sWKQ[4 * (t + 1536)] = pf6;
#pragma unroll
        for (int q = 0; q < NPU; ++q) { const int e = t + 256 * q; if (e < kCs * RC) sU[e / RC][e % RC] = pu[q]; }
        if (t < kCt * kCs) sP[t] = pp;
        if (t == 0) sG = pg;
        float zc[RPT];
#pragma unroll
        for (int j = 0; j < RPT; ++j) zc[j] = zz[j];
        pf_sync();
        if (c + 1 < nc) M5_SEQ2_FETCH(c + 1);
        const float* W = sWKQ + (kPrW - kPrW);
        const float* K = sWKQ + (kPrK - kPrW);
        const float* Q = sWKQ + (kPrQ - kPrW);
        float u[RPT][kCs], oS[RPT][kCt];
#pragma unroll
        for (int r = 0; r < kCs; ++r) {
            const float4 a = *(const float4*) (W + r * kDk + kk), b = *(const float4*) (W + r * kDk + kk + 4);
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                const float* Sj = S[j];
                const float d = a.x * Sj[0] + a.y * Sj[1] + a.z * Sj[2] + a.w * Sj[3] + b.x * Sj[4] + b.y * Sj[5] + b.z * Sj[6] + b.w * Sj[7];
                u[j][r] = sU[r][rg * RPT + j] - rsum16(d);
            }
        }
#pragma unroll
        for (int i = 0; i < kCt; ++i) {
            const float4 a = *(const float4*) (Q + i * kDk + kk), b = *(const float4*) (Q + i * kDk + kk + 4);
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                const float* Sj = S[j];
                oS[j][i] = rsum16(a.x * Sj[0] + a.y * Sj[1] + a.z * Sj[2] + a.w * Sj[3] + b.x * Sj[4] + b.y * Sj[5] + b.z * Sj[6] + b.w * Sj[7]);
            }
        }
        const int tok = tb + c * kCt + ln;
        if (ln < kCt && tok < T) {
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                float o = 0;
#pragma unroll
                for (int i = 0; i < kCt; ++i) o += i == ln ? oS[j][i] : 0.f;
#pragma unroll
                for (int r = 0; r < kCs; ++r) o += sP[ln * kCs + r] * u[j][r];
                y[size_t(tok) * kZd + h * kDv + row0 + j] = __fdividef(o * zc[j], 1.f + __expf(-zc[j]));
            }
        }
        const float gl = sG;
#pragma unroll
        for (int j = 0; j < RPT; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) S[j][q] *= gl;
#pragma unroll
        for (int r = 0; r < kCs; ++r) {
            const float4 a = *(const float4*) (K + r * kDk + kk), b = *(const float4*) (K + r * kDk + kk + 4);
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                S[j][0] += u[j][r] * a.x; S[j][1] += u[j][r] * a.y; S[j][2] += u[j][r] * a.z; S[j][3] += u[j][r] * a.w;
                S[j][4] += u[j][r] * b.x; S[j][5] += u[j][r] * b.y; S[j][6] += u[j][r] * b.z; S[j][7] += u[j][r] * b.w;
            }
        }
        pf_sync();
    }
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
        float* st = state + (size_t(h) * kDv + row0 + j) * kDk + kk;
        *(float4*) st = make_float4(S[j][0], S[j][1], S[j][2], S[j][3]);
        *(float4*) (st + 4) = make_float4(S[j][4], S[j][5], S[j][6], S[j][7]);
    }
}
#undef M5_SEQ2_FETCH
// k_ix_score for prompt rows on the matrix units: block (x, y) scores queries q0 = 16 y .. of the group (g rows, first at
// position p0) against keys 512 x .. 512 x + 511; warp w its 16-key steps 4w .. 4w + 3. Per head the 16 x 16 dot products
// come from fp16 keys times the queries' fp16 hi half (and, LO, the lo half: near the fp32 sums), then relu, times the
// head's weight, summed over heads as k_ix_score does. Keys past a query's own count get scores nothing reads.
template <bool LO>
__global__ void __launch_bounds__(256) k_ix_score_mma(const float* qi, const float* wi, const __half* KI, int p0, int g, float* sc, int ld) {
    constexpr int QD = kIxH * kIxD;
    __shared__ __align__(16) _Float16 qh[16][QD + 8], ql[LO ? 16 : 1][QD + 8];
    __shared__ float ws[16][kIxH];
    const int q0 = blockIdx.y * 16, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, gg = lane >> 4;
    const int qn = min(16, g - q0), nmax = p0 + q0 + qn;   // (the block's last query reads keys 0 .. nmax - 1)
    const int kbase = blockIdx.x * 512;
    if (nmax <= kTopKeys || kbase >= nmax) return;
    for (int i = tid; i < 16 * QD; i += 256) {
        const int r = i / QD, c = i % QD;
        const float v = r < qn ? qi[size_t(q0 + r) * QD + c] : 0.f;
        const _Float16 hi = (_Float16) v;
        qh[r][c] = hi;
        if constexpr (LO) ql[r][c] = (_Float16) (v - (float) hi);
    }
    if (tid < 16 * kIxH) {
        const int r = tid / kIxH, h = tid % kIxH;
        ws[r][h] = r < qn ? wi[(q0 + r) * kIxH + h] * rsqrtf(float(kIxD)) * rsqrtf(float(kIxH)) : 0.f;
    }
    __syncthreads();
    for (int kt = 0; kt < 4; ++kt) {
        const int k0 = kbase + (w * 4 + kt) * 16;
        if (k0 >= nmax) break;
        const uint4* kr = (const uint4*) (KI + size_t(min(k0 + l16, nmax - 1)) * kIxD);
        pf_v8h kb[kIxD / 16];
#pragma unroll
        for (int st = 0; st < kIxD / 16; ++st) kb[st] = __builtin_bit_cast(pf_v8h, kr[st * 2 + gg]);
        float sv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < kIxH; ++h) {
            pf_v8f acc = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < kIxD / 16; ++st) {
                acc = pf_wmma(*(const pf_v8h*) &qh[l16][h * kIxD + st * 16 + gg * 8], kb[st], acc);
                if constexpr (LO) acc = pf_wmma(*(const pf_v8h*) &ql[l16][h * kIxD + st * 16 + gg * 8], kb[st], acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sv[i] += fmaxf(acc[i], 0.f) * ws[gg * 8 + i][h];
        }
        // (sv[i]: query gg * 8 + i, key k0 + l16)
        if (k0 + l16 < nmax)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (gg * 8 + i < qn) sc[size_t(q0 + gg * 8 + i) * ld + k0 + l16] = sv[i];
    }
}
// (M5_IX_MMA: the prompt's indexer scores on the matrix units, 2 with the queries' lo half (default), 1 without, 0 off)
inline int ix_mma() { static const int m = std::getenv("M5_IX_MMA") ? std::atoi(std::getenv("M5_IX_MMA")) : 2; return m; }
// k_ix_topk in fewer trips over the row: a histogram of the keys' top 12 bits finds the bin holding the kTopKeys-th
// largest; while that bin holds more than fits in LDS, one more trip narrows it by 8 bits. Then a trip sends keys above
// the bin to the list and gathers the bin's keys in LDS, where the remaining bits are selected. Same set as k_ix_topk
// (ties to any). 1024 threads
__global__ void __launch_bounds__(1024) k_ix_topk2(const float* sc, int ld, int p0, int* list, int* nsel) {
    constexpr int CAP = 3072;
    __shared__ unsigned hist[4096];
    __shared__ unsigned cu[CAP];
    __shared__ int cj[CAP];
    __shared__ unsigned s_pre, s_want, s_cnt;
    __shared__ int c_gt, c_eq, c_cand;
    const int q = blockIdx.x, n = p0 + q + 1, tid = threadIdx.x;
    if (n <= kTopKeys) { if (tid == 0) nsel[q] = 0; return; }
    const float* r = sc + size_t(q) * ld;
    int* L = list + size_t(q) * kTopKeys;
    // (the bin of a histogram of nb bins holding the want-th largest, from the top: one thread)
    auto pick = [&](int nb, unsigned want, unsigned pre, int shift) {
        unsigned cum = 0;
        for (int bin = nb - 1; bin >= 0; --bin) {
            if (cum + hist[bin] >= want) { s_want = want - cum; s_pre = pre | (unsigned(bin) << shift); s_cnt = hist[bin]; return; }
            cum += hist[bin];
        }
    };
    for (int i = tid; i < 4096; i += 1024) hist[i] = 0;
    if (tid == 0) { c_gt = 0; c_eq = 0; c_cand = 0; }
    __syncthreads();
    for (int j = tid; j < n; j += 1024) atomicAdd(&hist[ix_key(r[j]) >> 20], 1u);
    __syncthreads();
    if (tid < 32) {   // (warp 0: 128 bins a lane from the top, a scan of the lanes' sums, then the lane holding it)
        unsigned part = 0;
        for (int b = 0; b < 128; ++b) part += hist[4095 - (tid * 128 + b)];
        unsigned incl = part;
        for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up(incl, o, 32); if (tid >= o) incl += v; }
        const unsigned excl = incl - part;
        if (excl < kTopKeys && incl >= kTopKeys) {
            unsigned cum = excl;
            for (int b = 0; b < 128; ++b) {
                const int bin = 4095 - (tid * 128 + b);
                if (cum + hist[bin] >= kTopKeys) { s_want = kTopKeys - cum; s_pre = unsigned(bin) << 20; s_cnt = hist[bin]; break; }
                cum += hist[bin];
            }
        }
    }
    __syncthreads();
    int shift = 20;
    unsigned mask = 0xFFF00000u;
    while (s_cnt > CAP && shift > 0) {   // (the bin is too big for LDS: narrow it over the row)
        const int wb = shift >= 8 ? 8 : shift;
        shift -= wb;
        const unsigned pre = s_pre;
        for (int i = tid; i < (1 << wb); i += 1024) hist[i] = 0;
        __syncthreads();
        for (int j = tid; j < n; j += 1024) { const unsigned u = ix_key(r[j]); if ((u & mask) == pre) atomicAdd(&hist[(u >> shift) & ((1u << wb) - 1)], 1u); }
        __syncthreads();
        if (tid == 0) pick(1 << wb, s_want, pre, shift);
        mask |= ((1u << wb) - 1) << shift;
        __syncthreads();
    }
    const unsigned bpre = s_pre, cnt = s_cnt;
    const bool fits = cnt <= CAP;   // (false only when every bit is resolved: ties at the line)
    const unsigned take0 = s_want;
    for (int j = tid; j < n; j += 1024) {
        const unsigned u = ix_key(r[j]), m = u & mask;
        if (m > bpre) L[atomicAdd(&c_gt, 1)] = j;
        else if (m == bpre) {
            if (fits) { const int e = atomicAdd(&c_cand, 1); cu[e] = u; cj[e] = j; }
            else { const int e = atomicAdd(&c_eq, 1); if (unsigned(e) < take0) L[kTopKeys - take0 + e] = j; }
        }
    }
    if (!fits) { if (tid == 0) nsel[q] = kTopKeys; return; }
    __syncthreads();
    const int nc = c_cand;
    while (shift > 0) {   // (the rest in LDS, 8 bits a pass)
        const int wb = shift >= 8 ? 8 : shift;
        shift -= wb;
        const unsigned pre = s_pre;
        for (int i = tid; i < (1 << wb); i += 1024) hist[i] = 0;
        __syncthreads();
        for (int e = tid; e < nc; e += 1024) if ((cu[e] & mask) == pre) atomicAdd(&hist[(cu[e] >> shift) & ((1u << wb) - 1)], 1u);
        __syncthreads();
        if (tid == 0) pick(1 << wb, s_want, pre, shift);
        mask |= ((1u << wb) - 1) << shift;
        __syncthreads();
    }
    const unsigned key = s_pre, take_eq = s_want;
    for (int e = tid; e < nc; e += 1024) {
        const unsigned u = cu[e];
        if (u > key) L[atomicAdd(&c_gt, 1)] = cj[e];
        else if (u == key) { const int x = atomicAdd(&c_eq, 1); if (unsigned(x) < take_eq) L[kTopKeys - take_eq + x] = cj[e]; }
    }
    if (tid == 0) nsel[q] = kTopKeys;
}
// (M5_IX_TOPK_OLD: the four-trip selection)
inline bool ix_topk_old() { static const bool o = std::getenv("M5_IX_TOPK_OLD") != nullptr; return o; }
// (M5_GDP_RPT: state rows a thread in the walk, 1, 2 or 4; default 4. 1 is the first kernel)
inline int gdp_rpt() { static const int r = std::getenv("M5_GDP_RPT") ? std::atoi(std::getenv("M5_GDP_RPT")) : 4; return r; }
// the delta product of a chunk of T tokens: prep (pbuf: room for pmax chunk x head blocks of kPrF) and seq by groups
inline void gdp_two_part(hipStream_t sm, const float* proj, const float* db, int T, const float* convw, float* convs,
                         const float* A_log, const float* dt_bias, float* state, float* y, float* pbuf, int pmax_chunks) {
    const int nct = (T + kCt - 1) / kCt;
    for (int c0 = 0; c0 < nct; c0 += pmax_chunks) {
        const int nc = std::min(pmax_chunks, nct - c0), tb = c0 * kCt;
        k_gdp_prep<<<dim3(nc, kNh), 256, 0, sm>>>(proj, db, tb, T, convw, convs, A_log, dt_bias, pbuf);
        if (gdp_rpt() == 4) k_gdp_seq2<4><<<dim3(kNh, kDv / 64), 256, 0, sm>>>(pbuf, nc, tb, T, proj, state, y);
        else if (gdp_rpt() == 2) k_gdp_seq2<2><<<dim3(kNh, kDv / 32), 256, 0, sm>>>(pbuf, nc, tb, T, proj, state, y);
        else k_gdp_seq<<<dim3(kNh, kGc), 256, 0, sm>>>(pbuf, nc, tb, T, proj, state, y);
    }
    k_gdp_conv_state<<<(kConvC + 255) / 256, 256, 0, sm>>>(proj, T, convs);
}

// each head's 64 values of row t: rmsnorm * onorm (grid T; warp w heads w, w + 8, w + 16)
__global__ void __launch_bounds__(256) k_gdp_norm(float* y, const float* onorm) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int h = w; h < kNh; h += 8) {
        float* r = y + size_t(t) * kZd + h * kDv;
        const float a = r[l], b = r[l + 32];
        const float rs = rsqrtf(warp_sum(a * a + b * b) / kDv + kEps);
        r[l] = a * rs * onorm[h * kDv + l];
        r[l + 32] = b * rs * onorm[h * kDv + l + 32];
    }
}

// the chunk's k / v (fp16) into the cache at positions p0 + t; grid T, 256 threads
__global__ void k_pf_kv(const float* qkv, __half* K, __half* V, int p0) {
    const int t = blockIdx.x, i = threadIdx.x;
    K[size_t(p0 + t) * kHd + i] = __float2half(qkv[size_t(t) * kQkv + kAq + i]);
    V[size_t(p0 + t) * kHd + i] = __float2half(qkv[size_t(t) * kQkv + kAq + kHd + i]);
}
// prompt attention: block t takes query position p0 + t over the cache's keys 0 .. p0 + t; warp w heads 2w, 2w + 1
// (with the indexer, nsel[t] > 0: the positions read are lists[t][0 .. nsel[t] - 1])
__global__ void __launch_bounds__(256) k_pf_att(const float* qkv, const __half* K, const __half* V, int p0, float* out,
                                                const int* lists, const int* nsel) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, h0 = 2 * w;
    const int ns = nsel ? nsel[t] : 0, n = ns ? ns : p0 + t + 1;
    const int* list = ns ? lists + size_t(t) * kTopKeys : nullptr;
    const float sc = rsqrtf(float(kHd));
    const float* q = qkv + size_t(t) * kQkv;
    float q0[8], q1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { q0[j] = q[h0 * kHd + l * 8 + j] * sc; q1[j] = q[(h0 + 1) * kHd + l * 8 + j] * sc; }
    float m0 = -INFINITY, m1 = -INFINITY, s0 = 0, s1 = 0, o0[8] = {}, o1[8] = {};
    for (int i = 0; i < n; ++i) {
        const int p = list ? list[i] : i;
        __half kk[8], vv[8];
        *(uint4*) kk = *(const uint4*) (K + size_t(p) * kHd + l * 8);
        *(uint4*) vv = *(const uint4*) (V + size_t(p) * kHd + l * 8);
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
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[size_t(t) * kAq + h0 * kHd + l * 8 + j] = o0[j] / s0;
        out[size_t(t) * kAq + (h0 + 1) * kHd + l * 8 + j] = o1[j] / s1;
    }
}

// prompt attention on the matrix units: block t takes query position p0 + t. The 16 query heads are the matrix rows (one
// K / V head for all); keys 16 at a time through LDS (V stored transposed), an online softmax per head. Warp w keeps
// output dims 128w .. 128w + 127; both warps make the scores. The keys: 0 .. p0 + t, or lists[t][0 .. nsel[t] - 1].
__global__ void __launch_bounds__(64) k_pf_att_mma(const float* qkv, const __half* K, const __half* V, int p0, float* out,
                                                   const int* lists, const int* nsel) {
    const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, g = lane >> 4;
    const int ns = nsel ? nsel[t] : 0, n = ns ? ns : p0 + t + 1;
    const int* list = ns ? lists + size_t(t) * kTopKeys : nullptr;
    __shared__ __align__(16) _Float16 sk[16][kHd + 8];
    __shared__ __align__(16) _Float16 svt[kHd][16 + 8];
    __shared__ __align__(16) _Float16 sp[2][16][16 + 8];
    pf_v8h qf[kHd / 16];
    {
        const float* q = qkv + size_t(t) * kQkv + l16 * kHd;
        const float sc = rsqrtf(float(kHd));
#pragma unroll
        for (int s = 0; s < kHd / 16; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[s][i] = (_Float16) (q[s * 16 + g * 8 + i] * sc);
    }
    pf_v8f o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], ls[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; ls[i] = 0.f; }
    for (int k0 = 0; k0 < n; k0 += 16) {
        for (int j = tid; j < 16 * (kHd / 8); j += 64) {
            const int key = j / (kHd / 8), c = (j % (kHd / 8)) * 8, idx = k0 + key;
            const int p = idx < n ? (list ? list[idx] : idx) : -1;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (p >= 0) { kk = *(const uint4*) (K + size_t(p) * kHd + c); vv = *(const uint4*) (V + size_t(p) * kHd + c); }
            *(uint4*) &sk[key][c] = kk;
            const _Float16* hv = (const _Float16*) &vv;
#pragma unroll
            for (int e = 0; e < 8; ++e) svt[c + e][key] = hv[e];
        }
        __syncthreads();
        pf_v8f s = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < kHd / 16; ++st) s = pf_wmma(qf[st], *(const pf_v8h*) &sk[l16][st * 16 + g * 8], s);
        // s[i]: head g * 8 + i, key k0 + l16
        const bool valid = k0 + l16 < n;
        float corr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mx = valid ? s[i] : -INFINITY;
            for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 32));
            const float mn = fmaxf(m[i], mx);
            corr[i] = expf(m[i] - mn);
            const float p = valid ? expf(s[i] - mn) : 0.f;
            float ps = p;
            for (int x = 1; x < 16; x <<= 1) ps += __shfl_xor(ps, x, 32);
            ls[i] = ls[i] * corr[i] + ps;
            m[i] = mn;
            sp[w][g * 8 + i][l16] = (_Float16) p;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[j][i] *= corr[i];
        __syncthreads();
        const pf_v8h pa = *(const pf_v8h*) &sp[w][l16][g * 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = pf_wmma(pa, *(const pf_v8h*) &svt[w * 128 + j * 16 + l16][g * 8], o[j]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) out[size_t(t) * kAq + (g * 8 + i) * kHd + w * 128 + j * 16 + l16] = o[j][i] / ls[i];
}
// the indexer's choices as bits: row t of mask (mw words) has bit p set when lists[t] holds key p (every bit when
// nsel[t] is 0: no choice made); grid T, 256 threads
__global__ void __launch_bounds__(256) k_att_mask(const int* lists, const int* nsel, int mw, uint32_t* mask) {
    extern __shared__ uint32_t mrow[];
    const int t = blockIdx.x, ns = nsel[t];
    for (int i = threadIdx.x; i < mw; i += 256) mrow[i] = ns ? 0u : ~0u;   // (no list: every key, as k_pf_att_mma reads it)
    __syncthreads();
    for (int i = threadIdx.x; i < ns; i += 256) {
        const int p = lists[size_t(t) * kTopKeys + i];
        atomicOr(&mrow[p >> 5], 1u << (p & 31));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < mw; i += 256) mask[size_t(t) * mw + i] = mrow[i];
}
// for k_pf_att_blk: which 16-key steps any of block b's QB queries (positions p0 + QB b ..) takes, as bits: word i of
// row b covers steps 32 i .. 32 i + 31 (keys 512 i ..); a key counts when it is not after its query and its mask bit is
// set. grid (T + QB - 1) / QB, 256 threads; sw words a row
template <int QB>
__global__ void __launch_bounds__(256) k_att_steps(const uint32_t* mask, int mw, int p0, int T, uint32_t* steps, int sw) {
    const int b = blockIdx.x, t0 = b * QB, last = p0 + min(t0 + QB, T) - 1;
    for (int i = threadIdx.x; i < sw; i += 256) {
        uint32_t out = 0;
        if (i * 512 <= last)
            for (int q = 0; q < QB && t0 + q < T; ++q) {
                const int t = t0 + q, pos = p0 + t;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int w = i * 16 + j, k = w * 32;   // (mask word w: keys k .. k + 31)
                    if (k > pos) break;
                    uint32_t m = mask[size_t(t) * mw + w];
                    if (pos - k < 31) m &= (2u << (pos - k)) - 1u;
                    out |= (m & 0xFFFFu ? 1u : 0u) << (2 * j);
                    out |= (m >> 16 ? 1u : 0u) << (2 * j + 1);
                }
            }
        steps[size_t(b) * sw + i] = out;
    }
}
// prompt attention, QB query positions a block (warp w: position p0 + t0 + w, its 16 heads the matrix rows, all 256 output
// dims): the keys 0 .. the block's last position in order, 16 at a time through LDS (shared by the QB queries, V stored
// transposed); a key counts for a query when it is not after it and, with mask, its bit is set; a 16-key step no query
// of the block uses is skipped. The same sums as k_pf_att_mma over the same keys, in position order.
template <int QB>
__global__ void __launch_bounds__(QB * 32) k_pf_att_blk(const float* qkv, const __half* K, const __half* V, int p0, int T, float* out,
                                                        const uint32_t* mask, int mw, const uint32_t* steps = nullptr, int sw = 0) {
    const int t0 = blockIdx.x * QB, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, g = lane >> 4;
    const int t = t0 + w, live = t < T, pos = p0 + t, last = p0 + min(t0 + QB, T) - 1;
    __shared__ __align__(16) _Float16 sk[16][kHd + 8];
    __shared__ __align__(16) _Float16 svt[kHd][16 + 8];
    __shared__ __align__(16) _Float16 sp[QB][16][16 + 8];
    __shared__ uint32_t used;
    pf_v8h qf[kHd / 16];
    {
        const float* q = qkv + size_t(live ? t : t0) * kQkv + l16 * kHd;
        const float sc = rsqrtf(float(kHd));
#pragma unroll
        for (int s = 0; s < kHd / 16; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[s][i] = (_Float16) (q[s * 16 + g * 8 + i] * sc);
    }
    pf_v8f o[kHd / 16];
#pragma unroll
    for (int j = 0; j < kHd / 16; ++j) o[j] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], ls[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; ls[i] = 0.f; }
    // (with steps: only the 16-key steps some query of the block takes, from the bits, in order)
    const uint32_t* srow = steps ? steps + size_t(blockIdx.x) * sw : nullptr;
    int si = 0;
    uint32_t sword = srow ? srow[0] : 0;
    for (int k0 = 0; k0 <= last; k0 += 16) {
        if (srow) {
            while (!sword && ++si < sw && si * 512 <= last) sword = srow[si];
            if (!sword) break;
            const int bit = __builtin_ctz(sword);
            sword &= sword - 1u;
            k0 = (si * 32 + bit) * 16;
        }
        // this query's 16 keys as bits (causal, then the indexer's choice)
        uint32_t bits = 0;
        if (live && k0 <= pos) {
            bits = pos - k0 >= 15 ? 0xFFFFu : (1u << (pos - k0 + 1)) - 1u;
            if (mask) bits &= mask[size_t(t) * mw + (k0 >> 5)] >> (k0 & 16);
        }
        if (!srow) {
            if (tid == 0) used = 0;
            __syncthreads();
            if (lane == 0 && bits) atomicOr(&used, 1u);
            __syncthreads();
            if (!used) continue;   // (no query of the block takes any of these keys)
        }
        for (int j = tid; j < 16 * (kHd / 8); j += QB * 32) {
            const int key = j / (kHd / 8), c = (j % (kHd / 8)) * 8, p = k0 + key;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (p <= last) { kk = *(const uint4*) (K + size_t(p) * kHd + c); vv = *(const uint4*) (V + size_t(p) * kHd + c); }
            *(uint4*) &sk[key][c] = kk;
            const _Float16* hv = (const _Float16*) &vv;
#pragma unroll
            for (int e = 0; e < 8; ++e) svt[c + e][key] = hv[e];
        }
        __syncthreads();
        if (bits) {
            pf_v8f s = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < kHd / 16; ++st) s = pf_wmma(qf[st], *(const pf_v8h*) &sk[l16][st * 16 + g * 8], s);
            // s[i]: head g * 8 + i, key k0 + l16
            const bool valid = (bits >> l16) & 1u;
            float corr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float mx = valid ? s[i] : -INFINITY;
                for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 32));
                const float mn = fmaxf(m[i], mx);   // (finite: this step has a key)
                corr[i] = expf(m[i] - mn);
                const float pr = valid ? expf(s[i] - mn) : 0.f;
                float ps = pr;
                for (int x = 1; x < 16; x <<= 1) ps += __shfl_xor(ps, x, 32);
                ls[i] = ls[i] * corr[i] + ps;
                m[i] = mn;
                sp[w][g * 8 + i][l16] = (_Float16) pr;
            }
#pragma unroll
            for (int j = 0; j < kHd / 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[j][i] *= corr[i];
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            const pf_v8h pa = *(const pf_v8h*) &sp[w][l16][g * 8];   // (written and read by this warp only)
#pragma unroll
            for (int j = 0; j < kHd / 16; ++j) o[j] = pf_wmma(pa, *(const pf_v8h*) &svt[j * 16 + l16][g * 8], o[j]);
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int j = 0; j < kHd / 16; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) out[size_t(t) * kAq + (g * 8 + i) * kHd + j * 16 + l16] = o[j][i] / ls[i];
}
