#include "svm/runtime.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>

namespace svm {
namespace {

static_assert(sizeof(int16_t) == 2, "int16_t must be 16 bits");

bool host_is_little_endian() {
    const uint16_t probe = 1;
    uint8_t first;
    std::memcpy(&first, &probe, 1);
    return first == 1;
}

class Reader {
public:
    Reader(const std::vector<uint8_t>& buf, size_t end) : buf_(buf), end_(end) {}

    template <typename T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, buf_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    void bytes(void* dst, size_t n) {
        need(n);
        std::memcpy(dst, buf_.data() + pos_, n);
        pos_ += n;
    }

    size_t pos() const { return pos_; }

private:
    void need(size_t n) const {
        if (pos_ + n > end_) throw LutError("svmlut: truncated payload");
    }
    const std::vector<uint8_t>& buf_;
    size_t end_;
    size_t pos_ = 0;
};

void compose_rows(const Package& pkg, const std::vector<const uint8_t*>& frames,
                  const std::vector<std::array<uint16_t, 3>>& gains, uint8_t* out, uint8_t* blind,
                  const ComposeOptions& opt, uint32_t row_begin, uint32_t row_end) {
    const uint32_t W = pkg.width;
    const size_t n = pkg.cameras.size();
    for (uint32_t y = row_begin; y < row_end; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            uint32_t acc[3] = {0, 0, 0};
            uint32_t s = 0;
            for (size_t c = 0; c < n; ++c) {
                const uint8_t* img = frames[c];
                if (img == nullptr) continue;
                const CameraLut& cam = pkg.cameras[c];
                const uint32_t wc = cam.w[idx];
                if (wc == 0) continue;
                s += wc;
                const int16_t xi = cam.xi[idx];
                if (xi == kInvalid) continue;  // weight without a sample contributes black
                const int32_t x0 = xi;
                const int32_t y0 = cam.yi[idx];
                const int32_t iw = static_cast<int32_t>(cam.image_width);
                const int32_t ih = static_cast<int32_t>(cam.image_height);
                const int32_t x1 = std::min(x0 + 1, iw - 1);
                const int32_t y1 = std::min(y0 + 1, ih - 1);
                const uint32_t a = cam.fx[idx];
                const uint32_t b = cam.fy[idx];
                const uint32_t w00 = (kFracOne - a) * (kFracOne - b);
                const uint32_t w01 = a * (kFracOne - b);
                const uint32_t w10 = (kFracOne - a) * b;
                const uint32_t w11 = a * b;
                const uint8_t* p00 = img + (static_cast<size_t>(y0) * iw + x0) * 3;
                const uint8_t* p01 = img + (static_cast<size_t>(y0) * iw + x1) * 3;
                const uint8_t* p10 = img + (static_cast<size_t>(y1) * iw + x0) * 3;
                const uint8_t* p11 = img + (static_cast<size_t>(y1) * iw + x1) * 3;
                const std::array<uint16_t, 3>& g = gains[c];
                for (int ch = 0; ch < 3; ++ch) {
                    const uint32_t p = (w00 * p00[ch] + w01 * p01[ch] + w10 * p10[ch] + w11 * p11[ch] +
                                        (1u << (2 * kFracBits - 1))) >>
                                       (2 * kFracBits);
                    const uint32_t pg = std::min<uint32_t>(255u, (p * g[ch] + (1u << (kGainQ - 1))) >> kGainQ);
                    acc[ch] += wc * pg;
                }
            }
            uint8_t* o = out + idx * 3;
            if (s == 0) {
                o[0] = opt.fill_bgr[0];
                o[1] = opt.fill_bgr[1];
                o[2] = opt.fill_bgr[2];
            } else {
                for (int ch = 0; ch < 3; ++ch) o[ch] = static_cast<uint8_t>((acc[ch] + s / 2) / s);
            }
            if (blind != nullptr) blind[idx] = s == 0 ? 1 : 0;
        }
    }
}

}  // namespace

uint32_t crc32(const uint8_t* data, size_t len, uint32_t crc) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

Package load_svmlut(const std::string& path) {
    if (!host_is_little_endian()) throw LutError("svmlut: big-endian hosts are not supported");
    std::ifstream f(path, std::ios::binary);
    if (!f) throw LutError("svmlut: cannot open " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() < 28 + 4) throw LutError("svmlut: file too short");

    const size_t body = buf.size() - 4;
    uint32_t stored_crc;
    std::memcpy(&stored_crc, buf.data() + body, 4);
    if (crc32(buf.data(), body) != stored_crc) throw LutError("svmlut: CRC32 mismatch (file corrupted)");

    Reader r(buf, body);
    char magic[8];
    r.bytes(magic, 8);
    if (std::memcmp(magic, "SVMLUT01", 8) != 0) throw LutError("svmlut: bad magic");
    const uint32_t version = r.get<uint32_t>();
    if (version != kFormatVersion) throw LutError("svmlut: unsupported format version " + std::to_string(version));

    Package pkg;
    pkg.height = r.get<uint32_t>();
    pkg.width = r.get<uint32_t>();
    const uint32_t n = r.get<uint32_t>();
    const uint32_t frac = r.get<uint32_t>();
    if (frac != static_cast<uint32_t>(kFracBits)) throw LutError("svmlut: unexpected frac_bits");
    if (n == 0 || n > 16) throw LutError("svmlut: unreasonable camera count");

    pkg.cameras.resize(n);
    for (auto& cam : pkg.cameras) {
        char name[16];
        r.bytes(name, 16);
        cam.name.assign(name, strnlen(name, 16));
        cam.image_width = r.get<uint32_t>();
        cam.image_height = r.get<uint32_t>();
        for (auto& g : cam.gain_q88) g = r.get<uint16_t>();
        (void)r.get<uint16_t>();  // padding
    }

    const size_t px = static_cast<size_t>(pkg.height) * pkg.width;
    if (r.pos() + n * px * 7 != body) throw LutError("svmlut: payload size does not match the header");
    for (auto& cam : pkg.cameras) {
        cam.xi.resize(px);
        cam.yi.resize(px);
        cam.fx.resize(px);
        cam.fy.resize(px);
        cam.w.resize(px);
        r.bytes(cam.xi.data(), px * 2);
        r.bytes(cam.yi.data(), px * 2);
        r.bytes(cam.fx.data(), px);
        r.bytes(cam.fy.data(), px);
        r.bytes(cam.w.data(), px);
        // Reject coordinates that would read outside the source image
        for (size_t i = 0; i < px; ++i) {
            if (cam.xi[i] == kInvalid) continue;
            if (cam.xi[i] < 0 || cam.yi[i] < 0 || static_cast<uint32_t>(cam.xi[i]) >= cam.image_width ||
                static_cast<uint32_t>(cam.yi[i]) >= cam.image_height || cam.fx[i] >= kFracOne ||
                cam.fy[i] >= kFracOne)
                throw LutError("svmlut: " + cam.name + " has an out-of-range source coordinate");
        }
    }
    return pkg;
}

void compose(const Package& package, const std::vector<const uint8_t*>& frames,
             const std::vector<std::array<uint16_t, 3>>* gains, uint8_t* out, uint8_t* blind,
             const ComposeOptions& options) {
    if (frames.size() != package.cameras.size()) throw std::invalid_argument("compose: one frame slot per camera");
    std::vector<std::array<uint16_t, 3>> g;
    if (gains != nullptr) {
        if (gains->size() != package.cameras.size()) throw std::invalid_argument("compose: one gain per camera");
        g = *gains;
    } else {
        for (const auto& cam : package.cameras) g.push_back(cam.gain_q88);
    }

    const uint32_t H = package.height;
    const int threads = std::max(1, std::min<int>(options.threads, static_cast<int>(H)));
    if (threads == 1) {
        compose_rows(package, frames, g, out, blind, options, 0, H);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) {
        const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(H) * t / threads);
        const uint32_t r1 = static_cast<uint32_t>(static_cast<uint64_t>(H) * (t + 1) / threads);
        pool.emplace_back(compose_rows, std::cref(package), std::cref(frames), std::cref(g), out, blind,
                          std::cref(options), r0, r1);
    }
    for (auto& th : pool) th.join();
}

}  // namespace svm
