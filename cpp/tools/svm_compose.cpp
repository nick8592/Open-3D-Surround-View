// svm_compose: run the fixed-point composition on raw BGR frames.
//
//   svm_compose --lut lut.svmlut --in front.bgr --in left.bgr ... --out out.bgr
//               [--blind blind.u8] [--disable Cam_Left] [--threads N] [--bench N]
//
// Inputs are tightly packed BGR8 buffers in the camera order stored in the
// LUT. --disable drops a camera (simulated fault); the remaining weights are
// renormalised exactly as in svm.lut_fixed.compose_fixed_reference.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "svm/runtime.hpp"

namespace {

std::vector<uint8_t> read_file(const std::string& path, size_t expected) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() != expected)
        throw std::runtime_error(path + ": " + std::to_string(buf.size()) + " bytes, expected " +
                                 std::to_string(expected));
    return buf;
}

void write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

int usage() {
    std::cerr << "usage: svm_compose --lut FILE --in FILE [--in FILE ...] --out FILE [--blind FILE]\n"
                 "                   [--disable CAM] [--threads N] [--bench N]\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string lut_path, out_path, blind_path;
    std::vector<std::string> inputs;
    std::set<std::string> disabled;
    int threads = 1, bench = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--lut") lut_path = next();
            else if (a == "--in") inputs.push_back(next());
            else if (a == "--out") out_path = next();
            else if (a == "--blind") blind_path = next();
            else if (a == "--disable") disabled.insert(next());
            else if (a == "--threads") threads = std::atoi(next().c_str());
            else if (a == "--bench") bench = std::atoi(next().c_str());
            else return usage();
        } catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            return usage();
        }
    }
    if (lut_path.empty() || out_path.empty()) return usage();

    try {
        const svm::Package pkg = svm::load_svmlut(lut_path);
        if (inputs.size() != pkg.cameras.size()) {
            std::cerr << "expected " << pkg.cameras.size() << " --in files (one per camera, in LUT order)\n";
            return 2;
        }
        std::vector<std::vector<uint8_t>> images;
        std::vector<const uint8_t*> frames;
        for (size_t c = 0; c < pkg.cameras.size(); ++c) {
            const auto& cam = pkg.cameras[c];
            images.push_back(read_file(inputs[c], static_cast<size_t>(cam.image_width) * cam.image_height * 3));
        }
        for (size_t c = 0; c < pkg.cameras.size(); ++c)
            frames.push_back(disabled.count(pkg.cameras[c].name) ? nullptr : images[c].data());

        const size_t px = static_cast<size_t>(pkg.height) * pkg.width;
        std::vector<uint8_t> out(px * 3), blind(px);
        svm::ComposeOptions opt;
        opt.threads = threads;
        svm::compose(pkg, frames, nullptr, out.data(), blind.data(), opt);

        if (bench > 0) {
            std::vector<double> ms;
            for (int k = 0; k < bench; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                svm::compose(pkg, frames, nullptr, out.data(), blind.data(), opt);
                const auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            const auto pct = [&](double q) { return ms[static_cast<size_t>(q * (ms.size() - 1))]; };
            std::printf("{\"threads\": %d, \"runs\": %d, \"p50_ms\": %.3f, \"p99_ms\": %.3f, \"max_ms\": %.3f}\n",
                        threads, bench, pct(0.5), pct(0.99), ms.back());
        }
        write_file(out_path, out);
        if (!blind_path.empty()) write_file(blind_path, blind);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
