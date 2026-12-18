// src/mistral5/m5_serve.cuh - strata-mistral5 --serve (from strata-flint's): the Strata engine protocol (serve/server.py's StrataEngine) on
// stdin / stdout, with sampling and conversation reuse.
//
//   -> READY <max_context> stop
//   <- GEN <max_new> [key=value ...] <id,id,...>
//   -> RESUME <n>, PP <position> <prompt tokens> <ms> <tok/s> after each prompt chunk, T <id> per token,
//      DONE <generated> <prompt tokens> <prompt ms> <decode ms> <stop|length|cancel> 0 0 <reused> 0 0 0 0 0 <read> 0
//   <- STOP (ends the running request), QUIT
//
// Keys: temperature, top_p, top_k (0 = off), min_p, seed; absent temperature (or 0) is greedy. With --vision, image=<path>
// (a space as %20, a percent sign as %25) once per picture, in prompt order: the prompt holds one [IMG] per picture, which
// the engine replaces with the picture's layout (mistral_common's: rows of [IMG], [IMG_BREAK] after each, [IMG_END] last)
// and the rows its picture reader makes; INFO says images=1. Other keys are read and ignored. The delta-product layers' states cannot be rewound, so a request continues from the cache only when every
// token the cache holds starts its prompt (a conversation's next turn); otherwise it starts again from position 0.
#pragma once
#include <poll.h>
#include <unistd.h>

struct SampleParams {
    float inv_temp = 1.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    unsigned long long seed = 0;
};
__device__ __forceinline__ uint64_t sp_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float sp_uniform(uint64_t seed, uint64_t step, int what) {
    const uint64_t h = sp_mix(seed ^ sp_mix(step * 0x100000001b3ull + what));
    return float(h >> 40) * (1.f / 16777216.f);
}
constexpr int kVocabF = 262144, kSpChunk = (kVocabF + 1023) / 1024;
__device__ __forceinline__ float sp_bsum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = sh[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor(t, o, 32);
        if (threadIdx.x == 0) sh[32] = t;
    }
    __syncthreads();
    return sh[32];
}
__device__ __forceinline__ float sp_bmax(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = sh[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor(t, o, 32));
        if (threadIdx.x == 0) sh[32] = t;
    }
    __syncthreads();
    return sh[32];
}
// one token from the logits: temperature, then the tokens above one cut (the largest of: top-k's k-th value, the
// smallest set reaching top_p of the mass, min_p of the best), drawn by inverse CDF; into state[1]
__global__ void __launch_bounds__(1024) k_sample(const float* l, SampleParams sp, unsigned long long step, int* state) {
    __shared__ float sh[33];
    __shared__ float part[1024];
    __shared__ int pick;
    __shared__ float base;
    const int tid = threadIdx.x, j0 = tid * kSpChunk, j1 = min(kVocabF, j0 + kSpChunk);
    float mx = -INFINITY;
    for (int j = j0; j < j1; ++j) mx = fmaxf(mx, l[j] * sp.inv_temp);
    const float M = sp_bmax(mx, sh);
    auto mass = [&](float s, float& cnt) {
        float m = 0.f, c = 0.f;
        for (int j = j0; j < j1; ++j) { const float x = l[j] * sp.inv_temp - M; if (x >= s) { m += __expf(x); c += 1.f; } }
        const float tm = sp_bsum(m, sh);
        cnt = sp_bsum(c, sh);
        return tm;
    };
    float cnt = 0.f;
    const float Z = mass(-INFINITY, cnt);
    float s = sp.min_p > 0.f ? __logf(sp.min_p) : -INFINITY;
    if (sp.top_k > 0 && sp.top_k < kVocabF) {
        float lo = -90.f, hi = 0.f;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            mass(mid, cnt);
            if (cnt >= float(sp.top_k)) lo = mid; else hi = mid;
        }
        s = fmaxf(s, lo);
    }
    if (sp.top_p < 1.f) {
        float lo = -90.f, hi = 0.f;
        for (int it = 0; it < 26; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (mass(mid, cnt) >= sp.top_p * Z) lo = mid; else hi = mid;
        }
        s = fmaxf(s, lo);
    }
    const float K = mass(s, cnt);
    const float target = sp_uniform(sp.seed, step, 1) * K;
    float m = 0.f;
    for (int j = j0; j < j1; ++j) { const float x = l[j] * sp.inv_temp - M; if (x >= s) m += __expf(x); }
    part[tid] = m;
    __syncthreads();
    if (tid == 0) {
        float acc = 0.f, before = 0.f;
        int t = -1, lastnz = 0;
        for (int u = 0; u < 1024; ++u) {
            if (part[u] <= 0.f) continue;
            lastnz = u;
            if (t < 0 && acc + part[u] > target) { t = u; before = acc; }
            acc += part[u];
        }
        if (t < 0) { t = lastnz; before = acc - part[lastnz]; }
        base = before;
        pick = t;
    }
    __syncthreads();
    if (tid == pick) {
        float acc = base;
        int best = -1;
        for (int j = j0; j < j1; ++j) {
            const float x = l[j] * sp.inv_temp - M;
            if (x < s) continue;
            best = j;
            acc += __expf(x);
            if (acc > target) break;
        }
        state[1] = best;
    }
}

// The common case, top_k in 1..64: the k best logits are found once (each thread keeps its own best k, then k rounds
// of a block maximum over the threads' heads), and temperature, top_p and min_p act on those k only. The same cut and
// draw as k_sample, without its bisection passes over the whole vocabulary.
constexpr int kTopKMax = 64;
// the k best of a row into cv / ci (sorted, best first), the whole block of 1024
__device__ void sp_topk(const float* l, int k, float* cv, int* ci) {
    __shared__ float wv[32];
    __shared__ int wi[32], wt[32];
    const int tid = threadIdx.x, j0 = tid * kSpChunk, j1 = min(kVocabF, j0 + kSpChunk);
    // this thread's best k, sorted (k <= 64, kSpChunk values each)
    float bv[kTopKMax];
    int bi[kTopKMax];
    int nb = 0;
    for (int j = j0; j < j1; ++j) {
        const float v = l[j];
        if (nb == k && v <= bv[k - 1]) continue;
        int p = nb < k ? nb++ : k - 1;
        while (p > 0 && bv[p - 1] < v) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; --p; }
        bv[p] = v; bi[p] = j;
    }
    int head = 0;
    for (int r = 0; r < k; ++r) {
        float v = head < nb ? bv[head] : -INFINITY;
        int i = head < nb ? bi[head] : 0x7fffffff, t = tid;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32);
            const int oi = __shfl_xor(i, o, 32), ot = __shfl_xor(t, o, 32);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; t = ot; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = v; wi[tid >> 5] = i; wt[tid >> 5] = t; }
        __syncthreads();
        if (tid == 0) {
            float b = wv[0]; int bi_ = wi[0], bt = wt[0];
            for (int w = 1; w < 32; ++w) if (wv[w] > b || (wv[w] == b && wi[w] < bi_)) { b = wv[w]; bi_ = wi[w]; bt = wt[w]; }
            cv[r] = b; ci[r] = bi_; wt[0] = bt;
        }
        __syncthreads();
        if (tid == wt[0]) ++head;
        __syncthreads();
    }
}
// the kept tokens of a sorted top-k row: probabilities at the temperature, and how many survive top_p / min_p
__device__ inline int sp_keep(const float* cv, int k, const SampleParams& sp, float* p, float& kept) {
    float z = 0.f;
    for (int r = 0; r < k; ++r) { p[r] = cv[r] == -INFINITY ? 0.f : __expf((cv[r] - cv[0]) * sp.inv_temp); z += p[r]; }
    int keep = k;
    float acc = 0.f;
    for (int r = 0; r < k; ++r) {
        acc += p[r];
        if (sp.top_p < 1.f && acc >= sp.top_p * z) { keep = r + 1; break; }
    }
    if (sp.min_p > 0.f) for (int r = 1; r < keep; ++r) if (p[r] < sp.min_p * p[0]) { keep = r; break; }
    kept = 0.f;
    for (int r = 0; r < keep; ++r) kept += p[r];
    return keep;
}
__global__ void __launch_bounds__(1024) k_sample_topk(const float* l, SampleParams sp, unsigned long long step, int* state) {
    __shared__ float cv[kTopKMax];
    __shared__ int ci[kTopKMax];
    const int k = sp.top_k;
    sp_topk(l, k, cv, ci);
    if (threadIdx.x != 0) return;
    // cv is sorted, best first: softmax at the temperature, then the top_p and min_p cuts
    float p[kTopKMax], kept;
    const int keep = sp_keep(cv, k, sp, p, kept);
    const float target = sp_uniform(sp.seed, step, 1) * kept;
    float run = 0.f;
    int pick = ci[keep - 1];
    for (int r = 0; r < keep; ++r) { run += p[r]; if (run > target) { pick = ci[r]; break; } }
    state[1] = pick;
}

constexpr int kImgTok = 10, kImgBreak = 12, kImgEnd = 13;   // [IMG], [IMG_BREAK], [IMG_END] (params.json's vision_encoder)

struct LineReader {
    std::string buf;
    bool eof = false;
    bool fill(int timeout_ms) {
        pollfd p{0, POLLIN, 0};
        if (poll(&p, 1, timeout_ms) <= 0) return false;
        char tmp[65536];
        const ssize_t n = read(0, tmp, sizeof tmp);
        if (n <= 0) { eof = true; return false; }
        buf.append(tmp, size_t(n));
        return true;
    }
    bool take(std::string& line) {
        const size_t e = buf.find('\n');
        if (e == std::string::npos) return false;
        line = buf.substr(0, e);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        buf.erase(0, e + 1);
        return true;
    }
    bool get(std::string& line) {
        while (!take(line)) { if (eof) return false; fill(-1); if (eof && buf.find('\n') == std::string::npos) return false; }
        return true;
    }
    bool poll_line(std::string& line) { if (take(line)) return true; fill(0); return take(line); }
};

static int serve(Model& m, const std::vector<int>& eos_ids, int chunk) {
    LineReader in;
    std::vector<int> live;                                         // the tokens whose K/V the cache holds, in order
    std::vector<uint64_t> live_pic;                                // per token: its picture's hash (0: not a picture's)
    unsigned long long step_no = 0;
    std::printf("INFO engine=strata-mistral5%s\n", m.vision ? " images=1" : "");
    std::printf("READY %d stop\n", m.max_ctx);
    std::fflush(stdout);
    auto is_eos = [&](int t) { return std::find(eos_ids.begin(), eos_ids.end(), t) != eos_ids.end(); };
    std::string line;
    while (in.get(line)) {
        if (line == "QUIT") break;
        if (line == "STOP" || line.empty()) continue;
        if (line.rfind("GEN ", 0) != 0) { std::printf("ERR expected: GEN <max_new> <id,id,...>\n"); std::fflush(stdout); continue; }
        std::vector<std::string> f;
        { std::stringstream ss(line); for (std::string w; ss >> w;) f.push_back(w); }
        if (f.size() < 3) { std::printf("ERR a request needs max_new and ids\n"); std::fflush(stdout); continue; }
        const int max_new = std::max(1, std::atoi(f[1].c_str()));
        float temperature = 0.f;
        SampleParams sp;
        bool seeded = false;
        std::vector<std::string> images;
        size_t w = 2;
        for (; w + 1 < f.size(); ++w) {
            const size_t eq = f[w].find('=');
            if (eq == std::string::npos) break;
            const std::string k = f[w].substr(0, eq), v = f[w].substr(eq + 1);
            if (k == "temperature") temperature = std::strtof(v.c_str(), nullptr);
            else if (k == "top_p") sp.top_p = std::strtof(v.c_str(), nullptr);
            else if (k == "top_k") sp.top_k = std::atoi(v.c_str());
            else if (k == "min_p") sp.min_p = std::strtof(v.c_str(), nullptr);
            else if (k == "seed") { sp.seed = std::strtoull(v.c_str(), nullptr, 10); seeded = true; }
            else if (k == "image") {
                std::string d;
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v.compare(i, 3, "%20") == 0) { d += ' '; i += 2; }
                    else if (v.compare(i, 3, "%25") == 0) { d += '%'; i += 2; }
                    else d += v[i];
                }
                images.push_back(d);
            }
        }
        std::vector<int> ids;
        { std::stringstream ss(f.back()); for (std::string v; std::getline(ss, v, ',');) if (!v.empty()) ids.push_back(std::atoi(v.c_str())); }
        if (ids.empty() || w + 1 != f.size()) { std::printf("ERR the ids are missing\n"); std::fflush(stdout); continue; }
        bool bad = false;
        for (int t : ids) bad |= t < 0 || t >= m.vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); continue; }
        // pictures: each [IMG] placeholder becomes its picture's layout; pic[i] marks the picture tokens (for reuse)
        std::vector<uint64_t> pic(ids.size(), 0);
        std::vector<m5img::Prepared> pics(images.size());
        std::vector<int> pic_at;                                    // each picture's first position
        if (!images.empty()) {
            std::string err;
            int holders = 0;
            for (int t : ids) holders += t == kImgTok;
            if (!m.vision) err = "this engine was started without --vision, so it cannot read pictures";
            else if (size_t(holders) != images.size()) err = std::to_string(images.size()) + " pictures for " + std::to_string(holders) + " [IMG] placeholders";
            for (size_t k = 0; err.empty() && k < images.size(); ++k) m5img::prepare_file(images[k], pics[k], err);
            if (!err.empty()) { std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); continue; }
            std::vector<int> x;
            std::vector<uint64_t> xp;
            size_t k = 0;
            for (int t : ids) {
                if (t != kImgTok) { x.push_back(t); xp.push_back(0); continue; }
                pic_at.push_back(int(x.size()));
                m5img::layout(pics[k].nx, pics[k].ny, kImgTok, kImgBreak, kImgEnd, x);
                xp.resize(x.size(), pics[k].hash);
                ++k;
            }
            ids.swap(x);
            pic.swap(xp);
        }
        if (int(ids.size()) + 2 > m.max_ctx) { std::printf("ERR the prompt (%zu tokens) does not fit the context (%d)\n", ids.size(), m.max_ctx); std::fflush(stdout); continue; }
        const bool sample = temperature > 0.f;
        sp.inv_temp = sample ? 1.f / temperature : 1.f;
        if (!seeded) sp.seed = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
        step_no = 0;
        const auto t0 = std::chrono::steady_clock::now();
        // the shared prefix (at least one token is read again: its logits are the first token's); the sliding layers'
        // ring must still hold the window before it
        size_t reuse = 0;
        while (reuse < live.size() && reuse < ids.size() && live[reuse] == ids[reuse] && live_pic[reuse] == pic[reuse]) ++reuse;
        if (!live.empty() && reuse < live.size() && std::getenv("M5_REUSE_LOG")) {   // (why a conversation's next turn starts again)
            std::string a, b;
            for (size_t k = reuse > 4 ? reuse - 4 : 0; k < std::min(live.size(), reuse + 6); ++k) a += " " + std::to_string(live[k]);
            for (size_t k = reuse > 4 ? reuse - 4 : 0; k < std::min(ids.size(), reuse + 6); ++k) b += " " + std::to_string(ids[k]);
            std::fprintf(stderr, "strata-mistral5: the cache holds %zu tokens; the prompt differs at %zu: cache%s | prompt%s\n", live.size(), reuse, a.c_str(), b.c_str());
        }
        if (reuse != live.size() || reuse + 1 > ids.size()) reuse = 0;
        m.set_pos(int(reuse));
        live.resize(reuse);
        live_pic.resize(reuse);
        if (!pics.empty()) {   // the pictures after the reused part, read now (rows in prompt order, placed from position reuse)
            std::vector<float> rows, one;
            std::vector<int> map(ids.size() - reuse, -1);
            std::string err;
            int r = 0;
            for (size_t k = 0; k < pics.size() && err.empty(); ++k) {
                if (pic_at[k] < int(reuse)) continue;
                if (!m.vision_encode(pics[k], one, err)) break;
                rows.insert(rows.end(), one.begin(), one.end());
                const size_t e = pic_at[k] + size_t(pics[k].ny) * (pics[k].nx + 1);
                for (size_t p = pic_at[k]; p < e; ++p) if (ids[p] == kImgTok) map[p - reuse] = r++;
            }
            if (!err.empty()) { m.set_pos(0); live.clear(); live_pic.clear(); std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); continue; }
            m.set_images(rows, map, int(reuse));
        }
        std::printf("RESUME %zu\n", reuse);
        std::fflush(stdout);
        bool cancelled = false;
        int read_n = 0;
        for (size_t i = reuse; i < ids.size();) {
            const size_t e = std::min(ids.size(), i + size_t(chunk));
            const std::vector<int> c(ids.begin() + i, ids.begin() + e);
            // (a prompt piece copies every layer's experts to the card, so short pieces go through the writing path)
            static const size_t feed_max = size_t(std::getenv("M5_FEED") ? std::atoi(std::getenv("M5_FEED")) : 64);
            if (c.size() > feed_max || m.has_image(int(i), int(c.size()))) m.prefill_chunk(c.data(), int(c.size()));   // (picture rows: the prompt path)
            else m.feed(c);
            live.insert(live.end(), c.begin(), c.end());
            live_pic.insert(live_pic.end(), pic.begin() + i, pic.begin() + e);
            read_n += int(c.size());
            i = e;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("PP %d %zu %.1f %.1f\n", m.pos, ids.size(), ms, read_n / std::max(ms, 1e-3) * 1e3);
            std::fflush(stdout);
            std::string l2;
            if (i < ids.size() && in.poll_line(l2) && l2 == "STOP") { cancelled = true; break; }
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        m.set_images({}, {});
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0 %d 0\n", ids.size(), prompt_ms, reuse, read_n);
            std::fflush(stdout);
            continue;
        }
        const auto t1 = std::chrono::steady_clock::now();
        int produced = 0;
        const char* finish = nullptr;
        auto pick = [&]() {
            if (sample && sp.top_k > 0 && sp.top_k <= kTopKMax) k_sample_topk<<<1, 1024, 0, m.sm>>>(m.logits, sp, step_no++, m.state);
            else if (sample) k_sample<<<1, 1024, 0, m.sm>>>(m.logits, sp, step_no++, m.state);
            return m.next_token();
        };
        int tok = pick();
        auto emit = [&](int t) {
            std::printf("T %d\n", t);
            ++produced;
            if (is_eos(t)) finish = "stop";
            else if (produced >= max_new || m.pos + 2 > m.max_ctx) finish = "length";
        };
        for (;;) {
            emit(tok);
            std::fflush(stdout);
            if (finish) break;
            std::string l2;
            if (in.poll_line(l2) && l2 == "STOP") { finish = "cancel"; break; }
            m.step();                                          // (state[1] is tok: the step reads it on the card)
            live.push_back(tok);
            live_pic.push_back(0);
            tok = pick();
        }
        const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::printf("DONE %d %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0 %d 0\n", produced, ids.size(), prompt_ms, decode_ms, finish,
                    reuse, read_n);
        std::fflush(stdout);
        m.save_profile();
    }
    return 0;
}
