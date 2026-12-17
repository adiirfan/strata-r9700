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
        xl[size_t(t) * K + i] = __half_as_ushort(lo);
    }
    if (threadIdx.x == 0) xs[t] = ldexpf(1.f, e - 14);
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

// Y[t][o] (= or +=) act(sum_k W[o][k] x[t][k]) for T tokens, W Q8_0 (N x K, K a multiple of 64): a block 8 warps side
// by side over 256 outputs, 64 tokens, k 64 a step; inputs through LDS (double-buffered), hi and lo both
__global__ void __launch_bounds__(256) k_gemm8(W8 W, const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl,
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
            r[j] = t0 + t < T ? *(const uint4*) (src + size_t(t0 + t) * K + k0 + c) : make_uint4(0, 0, 0, 0);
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
            for (int a = 0; a < TA; ++a) fa[a] = q8_a8(W, wrow[a], k0 + kk * 16 + g * 8);
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                const pf_v8h bh = *(const pf_v8h*) &sx[buf][0][b * 16 + l16][kk * 16 + g * 8];
                const pf_v8h bl = *(const pf_v8h*) &sx[buf][1][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) { acc[a][b] = pf_wmma(fa[a], bh, acc[a][b]); acc[a][b] = pf_wmma(fa[a], bl, acc[a][b]); }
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

// the routed experts on rows grouped by expert: tiles[3 * i] = (expert, first grouped row, rows <= 64); grouped row r
// reads input row src[r]. Wp[e]: expert e's slot (on the card or staging). UP: Y = relu2c(up . x), N 4096, K 768;
// otherwise Y = down . x, N 768, K 4096.
template <bool UP>
__global__ void __launch_bounds__(256) k_gemm_mx_grp(const uint8_t* const* __restrict__ Wp, const uint16_t* __restrict__ xh,
                                                     const uint16_t* __restrict__ xl, const float* __restrict__ xs,
                                                     const int* __restrict__ src, const int* __restrict__ tiles, float* __restrict__ Y) {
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
            r[j] = row >= 0 ? *(const uint4*) (sp + size_t(row) * K + k0 + c) : make_uint4(0, 0, 0, 0);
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
                const pf_v8h bl = *(const pf_v8h*) &sx[buf][1][b * 16 + l16][kk * 16 + g * 8];
#pragma unroll
                for (int a = 0; a < TA; ++a) { acc[a][b] = pf_wmma(fa[a], bh, acc[a][b]); acc[a][b] = pf_wmma(fa[a], bl, acc[a][b]); }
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
        const float sc = xs[srow[t]];
#pragma unroll
        for (int a = 0; a < TA; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int o = o0 + a * 16 + g * 8 + i;
                const float v = acc[a][b][i] * sc;
                Y[size_t(r0 + t) * N + o] = UP ? relu2c(v) : v;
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

// the delta product over the chunk: block h takes head h and steps through the T tokens (state in registers). Thread t
// keeps up to three of the head's 704 conv channels (weights and last inputs in registers).
__global__ void __launch_bounds__(256) k_gdp_pf(const float* proj, const float* db, int T, const float* convw, float* convs,
                                                const float* A_log, const float* dt_bias, float* state, const float* onorm, float* y) {
    const int h = blockIdx.x, t = threadIdx.x;
    constexpr int NC = kDk + kHh * kDk + kHh * kDv;   // 704
    __shared__ float qs[kDk], ks[kHh][kDk], vs[kHh][kDv], os[kDv], red[8];
    int ch[3];
    float* dst[3];
    float cw[3][4], cs[3][3];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int i = t + u * 256;
        ch[u] = -1;
        if (i >= NC) continue;
        if (i < kDk) { ch[u] = h * kDk + i; dst[u] = &qs[i]; }
        else if (i < kDk + kHh * kDk) { const int j = i - kDk; ch[u] = kQd + h * kHh * kDk + j; dst[u] = &ks[j / kDk][j % kDk]; }
        else { const int j = i - kDk - kHh * kDk; ch[u] = kQd + kKd + h * kHh * kDv + j; dst[u] = &vs[j / kDv][j % kDv]; }
        for (int q = 0; q < 4; ++q) cw[u][q] = convw[size_t(ch[u]) * 4 + q];
        for (int q = 0; q < 3; ++q) cs[u][q] = convs[size_t(ch[u]) * 3 + q];
    }
    const float A = -expf(A_log[h]), dtb = dt_bias[h];
    const int v = t >> 2, k0 = (t & 3) * 32;
    float* st = state + (size_t(h) * kDv + v) * kDk + k0;
    float S[32];
#pragma unroll
    for (int i = 0; i < 32; i += 4) { const float4 f = *(const float4*) (st + i); S[i] = f.x; S[i + 1] = f.y; S[i + 2] = f.z; S[i + 3] = f.w; }
    for (int tok = 0; tok < T; ++tok) {
        const float* P = proj + size_t(tok) * kProj;
        const float* D = db + size_t(tok) * kDB;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            if (ch[u] < 0) continue;
            const float xn = P[ch[u]];
            const float o = cw[u][0] * cs[u][0] + cw[u][1] * cs[u][1] + cw[u][2] * cs[u][2] + cw[u][3] * xn;
            cs[u][0] = cs[u][1]; cs[u][1] = cs[u][2]; cs[u][2] = xn;
            *dst[u] = o / (1.f + expf(-o));
        }
        __syncthreads();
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
        const float dd = D[h] + dtb;
        const float eg = expf(A * (dd > 20.f ? dd : log1pf(expf(dd))));
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= eg;
        for (int j = 0; j < kHh; ++j) {
            float p = 0;
#pragma unroll
            for (int i = 0; i < 32; ++i) p += S[i] * ks[j][k0 + i];
            p += __shfl_xor(p, 1, 32);
            p += __shfl_xor(p, 2, 32);
            const float d = sigm(D[kNh + h * kHh + j]) * (vs[j][v] - p);
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] += d * ks[j][k0 + i];
        }
        float o = 0;
#pragma unroll
        for (int i = 0; i < 32; ++i) o += S[i] * qs[k0 + i];
        o += __shfl_xor(o, 1, 32);
        o += __shfl_xor(o, 2, 32);
        if ((t & 3) == 0) os[v] = o;
        __syncthreads();
        float yv = 0;
        if (t < kDv) {
            const float z = P[kConvC + h * kDv + t];
            yv = os[t] * z / (1.f + expf(-z));
        }
        const float r = rsqrtf(block_sum(t < kDv ? yv * yv : 0.f, red) / kDv + kEps);
        if (t < kDv) y[size_t(tok) * kZd + h * kDv + t] = yv * r * onorm[h * kDv + t];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; i += 4) *(float4*) (st + i) = make_float4(S[i], S[i + 1], S[i + 2], S[i + 3]);
#pragma unroll
    for (int u = 0; u < 3; ++u)
        if (ch[u] >= 0) for (int q = 0; q < 3; ++q) convs[size_t(ch[u]) * 3 + q] = cs[u][q];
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
