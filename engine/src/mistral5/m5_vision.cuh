// src/mistral5/m5_vision.cuh - strata-mistral5's picture reader (the Pixtral-style tower of Mistral 5 Nano: 30 layers of
// width 2048, 16 heads of 128, 2-D rotary positions, SiLU-gated MLP; RMS norms; then the 2 x 2 patch merger and the
// adapter to the model's width). The matrix products are the prompt path's (Model::gemm with fp16 weights, streamed from
// host memory a layer at a time); the kernels here are the rest. Included by m5_main.cu.
#pragma once

constexpr int kVD = 2048, kVH = 16, kVHd = 128, kVF = 6144, kVL = 30, kVOut = 3072;

// x (rows of kVD) = rmsnorm(x) * w, in place; grid rows
__global__ void __launch_bounds__(256) k_v_rms(float* x, const float* w) {
    float* r = x + size_t(blockIdx.x) * kVD;
    __shared__ float red[8];
    float ss = 0;
    for (int i = threadIdx.x; i < kVD; i += 256) ss += r[i] * r[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0;
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float rn = rsqrtf(tot / kVD + 1e-5f);
    for (int i = threadIdx.x; i < kVD; i += 256) r[i] = r[i] * rn * w[i];
}
// qkv rows (q | k | v, kVD each) to fp16 q (times 1 / sqrt(kVHd)), k and v, q and k turned by the patch's place: pair p of
// a head (dims 2p, 2p + 1) by row * f(2p) for p < 32, by column * f(2 (p - 32) + 1) after, f(j) = theta^(-2j / kVHd);
// grid patches (row-major, px across)
__global__ void __launch_bounds__(256) k_v_rope(const float* qkv, int px, float theta, __half* q, __half* k, __half* v) {
    const int t = blockIdx.x, row = t / px, col = t % px;
    const float* s = qkv + size_t(t) * 3 * kVD;
    const float qs = rsqrtf(float(kVHd));
    for (int i = threadIdx.x; i < kVH * kVHd / 2; i += 256) {
        const int h = i / (kVHd / 2), p = i % (kVHd / 2);
        const int j = p < kVHd / 4 ? 2 * p : 2 * (p - kVHd / 4) + 1;
        const float ang = float(p < kVHd / 4 ? row : col) * powf(theta, -2.f * j / kVHd);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const int d = h * kVHd + 2 * p;
        const float q0 = s[d], q1 = s[d + 1], k0 = s[kVD + d], k1 = s[kVD + d + 1];
        q[size_t(t) * kVD + d] = __float2half((q0 * cs - q1 * sn) * qs);
        q[size_t(t) * kVD + d + 1] = __float2half((q0 * sn + q1 * cs) * qs);
        k[size_t(t) * kVD + d] = __float2half(k0 * cs - k1 * sn);
        k[size_t(t) * kVD + d + 1] = __float2half(k0 * sn + k1 * cs);
    }
    for (int i = threadIdx.x; i < kVD; i += 256) v[size_t(t) * kVD + i] = __float2half(s[2 * kVD + i]);
}
// attention over all n patches (no mask) on the matrix units: block (b, h) takes queries 64 b .. 64 b + 63 of head h,
// warp w 16 of them (the matrix rows) and all 128 output dims; keys 16 at a time through LDS (V stored transposed), an
// online softmax per query. grid ((n + 63) / 64, kVH), 128 threads
__global__ void __launch_bounds__(128) k_v_att(const __half* Q, const __half* K, const __half* V, int n, float* out) {
    const int h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, g = lane >> 4;
    const int q0 = blockIdx.x * 64 + w * 16;
    __shared__ __align__(16) _Float16 sk[16][kVHd + 8];
    __shared__ __align__(16) _Float16 svt[kVHd][16 + 8];
    __shared__ __align__(16) _Float16 sp[4][16][16 + 8];
    pf_v8h qf[kVHd / 16];
    {
        const int qi = q0 + l16;
#pragma unroll
        for (int s = 0; s < kVHd / 16; ++s) {
            if (qi < n) qf[s] = *(const pf_v8h*) (Q + size_t(qi) * kVD + h * kVHd + s * 16 + g * 8);
            else
#pragma unroll
                for (int i = 0; i < 8; ++i) qf[s][i] = (_Float16) 0.f;
        }
    }
    pf_v8f o[kVHd / 16];
#pragma unroll
    for (int j = 0; j < kVHd / 16; ++j) o[j] = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m[8], ls[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; ls[i] = 0.f; }
    for (int k0 = 0; k0 < n; k0 += 16) {
        for (int j = tid; j < 16 * (kVHd / 8); j += 128) {
            const int key = j / (kVHd / 8), c = (j % (kVHd / 8)) * 8, p = k0 + key;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (p < n) {
                kk = *(const uint4*) (K + size_t(p) * kVD + h * kVHd + c);
                vv = *(const uint4*) (V + size_t(p) * kVD + h * kVHd + c);
            }
            *(uint4*) &sk[key][c] = kk;
            const _Float16* hv = (const _Float16*) &vv;
#pragma unroll
            for (int e = 0; e < 8; ++e) svt[c + e][key] = hv[e];
        }
        __syncthreads();
        pf_v8f s = pf_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < kVHd / 16; ++st) s = pf_wmma(qf[st], *(const pf_v8h*) &sk[l16][st * 16 + g * 8], s);
        // s[i]: query q0 + g * 8 + i, key k0 + l16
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
        for (int j = 0; j < kVHd / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[j][i] *= corr[i];
        __syncthreads();
        const pf_v8h pa = *(const pf_v8h*) &sp[w][l16][g * 8];
#pragma unroll
        for (int j = 0; j < kVHd / 16; ++j) o[j] = pf_wmma(pa, *(const pf_v8h*) &svt[j * 16 + l16][g * 8], o[j]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = q0 + g * 8 + i;
        if (qi >= n) continue;
#pragma unroll
        for (int j = 0; j < kVHd / 16; ++j) out[size_t(qi) * kVD + h * kVHd + j * 16 + l16] = o[j][i] / ls[i];
    }
}
// h (rows of kVF) = silu(a) * b, a and b the two halves of the rows of t (2 kVF); grid rows
__global__ void __launch_bounds__(256) k_v_silu_mul(const float* t, float* h) {
    const float* r = t + size_t(blockIdx.x) * 2 * kVF;
    for (int i = threadIdx.x; i < kVF; i += 256) {
        const float a = r[i];
        h[size_t(blockIdx.x) * kVF + i] = a / (1.f + expf(-a)) * r[kVF + i];
    }
}
// the 2 x 2 merger's input: row (i, j) of mi (4 kVD) holds patch (2i + ki, 2j + kj)'s channel c at 4c + 2ki + kj
// (torch's unfold order); grid merged rows (row-major, px / 2 across)
__global__ void __launch_bounds__(256) k_v_merge(const float* x, int px, float* mi) {
    const int r = blockIdx.x, i = r / (px / 2), j = r % (px / 2);
    for (int e = threadIdx.x; e < 4 * kVD; e += 256) {
        const int c = e >> 2, ki = (e >> 1) & 1, kj = e & 1;
        mi[size_t(r) * 4 * kVD + e] = x[(size_t(2 * i + ki) * px + 2 * j + kj) * kVD + c];
    }
}
// tanh GELU in place
__global__ void k_v_gelu(float* a, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    const float x = a[i];
    a[i] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
