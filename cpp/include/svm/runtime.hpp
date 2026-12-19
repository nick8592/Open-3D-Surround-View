// Fixed-point surround-view composition: C++17 reference runtime.
//
// Implements the integer specification in svm/lut_fixed.py bit for bit and
// reads the .svmlut container written by svm/artifacts.py. No dependencies
// beyond the standard library, so it builds for any embedded Linux target.
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace svm {

constexpr int kFracBits = 5;
constexpr int kFracOne = 1 << kFracBits;
constexpr int16_t kInvalid = -32768;
constexpr int kGainQ = 8;
constexpr uint32_t kFormatVersion = 1;

struct LutError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CameraLut {
    std::string name;
    uint32_t image_width = 0;
    uint32_t image_height = 0;
    std::array<uint16_t, 3> gain_q88{256, 256, 256};  // B, G, R
    std::vector<int16_t> xi, yi;
    std::vector<uint8_t> fx, fy, w;
};

struct Package {
    uint32_t height = 0;
    uint32_t width = 0;
    std::vector<CameraLut> cameras;
};

// CRC-32 with the zlib/IEEE polynomial (matches Python zlib.crc32).
uint32_t crc32(const uint8_t* data, size_t len, uint32_t crc = 0);

// Parse and verify a .svmlut file. Throws LutError on any mismatch.
Package load_svmlut(const std::string& path);

struct ComposeOptions {
    std::array<uint8_t, 3> fill_bgr{0, 0, 0};
    int threads = 1;  // row-parallel workers; 1 = single-threaded
};

// Compose one output frame.
//   frames[i]  BGR8 image for package.cameras[i] (image_width x image_height,
//              tightly packed) or nullptr to disable that camera (fault).
//   gains      optional per-camera Q8.8 gain override (nullptr = LUT gains).
//   out        height*width*3 bytes, blind: height*width bytes (1 = no
//              enabled camera covers the pixel) or nullptr.
void compose(const Package& package, const std::vector<const uint8_t*>& frames,
             const std::vector<std::array<uint16_t, 3>>* gains, uint8_t* out, uint8_t* blind,
             const ComposeOptions& options = {});

}  // namespace svm
