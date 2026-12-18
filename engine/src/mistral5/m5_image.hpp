// src/mistral5/m5_image.hpp - a picture for strata-mistral5's picture reader, prepared the way mistral_common's ImageEncoder
// prepares it: transparent parts over white, the longer side fitted into max_side, each side rounded up to a whole number of
// merged patches (patch * merge pixels), resized with OpenCV's INTER_AREA rules, scaled by the dataset mean and spread, and
// cut into patch rows.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace m5img {

constexpr int kPatch = 14, kMerge = 2, kMaxSide = 1540, kPatchK = 3 * kPatch * kPatch, kPatchKPad = 640;

struct Prepared {
    int W = 0, H = 0;              // the resized picture
    int nx = 0, ny = 0;            // merged patches across and down (one [IMG] token each)
    uint64_t hash = 0;             // of the file's bytes: the same picture again is the same hash
    std::vector<float> patches;    // (H / kPatch) * (W / kPatch) rows of kPatchKPad (channel, y, x; the rest zero)
};

// the layout mistral_common writes for a picture: per merged row nx [IMG] then [IMG_BREAK]; the last [IMG_BREAK] is [IMG_END]
void layout(int nx, int ny, int img, int brk, int end, std::vector<int>& out);
bool prepare_file(const std::string& path, Prepared& out, std::string& err);
// (for the test: an RGB picture already in memory, 8 bits a channel)
void prepare_rgb(const uint8_t* rgb, int w, int h, Prepared& out);

}  // namespace m5img
