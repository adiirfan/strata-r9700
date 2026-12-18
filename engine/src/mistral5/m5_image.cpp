// src/mistral5/m5_image.cpp - see m5_image.hpp. The resize follows OpenCV's cv::resize(INTER_AREA) for 3-channel float
// pictures: shrinking on both sides averages the covered source pixels by area (computeResizeAreaTab); otherwise each side
// takes two neighbours with INTER_AREA's weights.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../../third_party/stb/stb_image.h"

#include "m5_image.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>

namespace m5img {

namespace {

struct Tap { int d, s; float a; };

// OpenCV's computeResizeAreaTab: the source pixels each destination pixel covers, with their share
std::vector<Tap> area_tab(int ssize, int dsize, double scale) {
    std::vector<Tap> tab;
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale, cell = std::min(scale, ssize - fsx1);
        int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, float((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) tab.push_back({dx, sx, float(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3) tab.push_back({dx, sx2, float(std::min(std::min(fsx2 - sx2, 1.), cell) / cell)});
    }
    return tab;
}

// INTER_AREA's two neighbours when a side grows (or the other side does)
void two_tab(int ssize, int dsize, double scale, double inv, std::vector<int>& s0, std::vector<float>& f) {
    s0.resize(dsize);
    f.resize(dsize);
    for (int dx = 0; dx < dsize; ++dx) {
        int sx = int(std::floor(dx * scale));
        float fx = float((dx + 1) - (sx + 1) * inv);
        fx = fx <= 0 ? 0.f : fx - std::floor(fx);
        if (sx < 0) { fx = 0; sx = 0; }
        if (sx >= ssize - 1) { fx = 0; sx = ssize - 1; }
        s0[dx] = sx;
        f[dx] = fx;
    }
}

// src: h x w x 3 floats; out: H x W x 3
void resize_area(const std::vector<float>& src, int w, int h, int W, int H, std::vector<float>& out) {
    out.assign(size_t(W) * H * 3, 0.f);
    const double isx = double(W) / w, isy = double(H) / h;
    const double sx = 1.0 / isx, sy = 1.0 / isy;   // (as OpenCV rounds them)
    if (W == w && H == h) { out = src; return; }
    if (1.0 / isx >= 1 && 1.0 / isy >= 1) {
        const auto tx = area_tab(w, W, 1.0 / isx), ty = area_tab(h, H, 1.0 / isy);
        std::vector<float> row(size_t(W) * 3);
        for (const Tap& y : ty) {
            std::fill(row.begin(), row.end(), 0.f);
            const float* s = src.data() + size_t(y.s) * w * 3;
            for (const Tap& x : tx)
                for (int c = 0; c < 3; ++c) row[size_t(x.d) * 3 + c] += s[size_t(x.s) * 3 + c] * x.a;
            float* o = out.data() + size_t(y.d) * W * 3;
            for (size_t i = 0; i < row.size(); ++i) o[i] += row[i] * y.a;
        }
        return;
    }
    std::vector<int> xs, ys;
    std::vector<float> fx, fy;
    two_tab(w, W, sx, isx, xs, fx);
    two_tab(h, H, sy, isy, ys, fy);
    for (int Y = 0; Y < H; ++Y) {
        const int y0 = ys[Y], y1 = std::min(y0 + 1, h - 1);
        const float b = fy[Y];
        for (int X = 0; X < W; ++X) {
            const int x0 = xs[X], x1 = std::min(x0 + 1, w - 1);
            const float a = fx[X];
            for (int c = 0; c < 3; ++c) {
                const float t0 = src[(size_t(y0) * w + x0) * 3 + c] * (1 - a) + src[(size_t(y0) * w + x1) * 3 + c] * a;
                const float t1 = src[(size_t(y1) * w + x0) * 3 + c] * (1 - a) + src[(size_t(y1) * w + x1) * 3 + c] * a;
                out[(size_t(Y) * W + X) * 3 + c] = t0 * (1 - b) + t1 * b;
            }
        }
    }
}

uint64_t fnv(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h ? h : 1;
}

}  // namespace

void layout(int nx, int ny, int img, int brk, int end, std::vector<int>& out) {
    for (int y = 0; y < ny; ++y) {
        out.insert(out.end(), size_t(nx), img);
        out.push_back(y + 1 == ny ? end : brk);
    }
}

void prepare_rgb(const uint8_t* rgb, int w, int h, Prepared& out) {
    // mistral_common's _image_to_num_tokens (Python's round: halves to even, as nearbyint does)
    double fw = w, fh = h;
    const double ratio = std::max(fh / kMaxSide, fw / kMaxSide);
    int rw = w, rh = h;
    if (ratio > 1) { rw = std::max(int(std::nearbyint(fw / ratio)), 1); rh = std::max(int(std::nearbyint(fh / ratio)), 1); }
    const int step = kPatch * kMerge;
    out.nx = (rw - 1) / step + 1;
    out.ny = (rh - 1) / step + 1;
    out.W = out.nx * step;
    out.H = out.ny * step;
    std::vector<float> src(size_t(w) * h * 3), img;
    for (size_t i = 0; i < src.size(); ++i) src[i] = rgb[i];
    resize_area(src, w, h, out.W, out.H, img);
    static const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, sd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    const int px = out.W / kPatch, py = out.H / kPatch;
    out.patches.assign(size_t(px) * py * kPatchKPad, 0.f);
    for (int y = 0; y < out.H; ++y)
        for (int x = 0; x < out.W; ++x) {
            float* row = out.patches.data() + (size_t(y / kPatch) * px + x / kPatch) * kPatchKPad;
            for (int c = 0; c < 3; ++c) {
                const float v = (img[(size_t(y) * out.W + x) * 3 + c] / 255.f - mean[c]) / sd[c];
                row[c * kPatch * kPatch + (y % kPatch) * kPatch + x % kPatch] = v;
            }
        }
}

bool prepare_file(const std::string& path, Prepared& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int w = 0, h = 0, comp = 0;
    uint8_t* px = stbi_load_from_memory(buf.data(), int(buf.size()), &w, &h, &comp, 4);
    if (!px) { err = "cannot decode " + path + ": " + stbi_failure_reason(); return false; }
    // transparent parts over white, as PIL's paste with the alpha as mask (its rounding)
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        const int a = px[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const int v = px[i * 4 + c];
            if (a == 255) { rgb[i * 3 + c] = uint8_t(v); continue; }
            const int t = v * a + 255 * (255 - a) + 128;
            rgb[i * 3 + c] = uint8_t((t + (t >> 8)) >> 8);
        }
    }
    stbi_image_free(px);
    prepare_rgb(rgb.data(), w, h, out);
    out.hash = fnv(buf.data(), buf.size());
    return true;
}

}  // namespace m5img
