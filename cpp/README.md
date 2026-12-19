# C++17 surround-view runtime

A dependency-free (standard library only) implementation of the fixed-point
composition specified in [`svm/lut_fixed.py`](../svm/lut_fixed.py) and
[`docs/07_production_runtime.md`](../docs/07_production_runtime.md). It reads
the `lut.svmlut` file written by `pipeline/runtime/build_runtime_package.py`
and is tested to be **bit-exact** with the NumPy reference
(`tests/test_v05_runtime.py`).

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

# Frames are raw, tightly packed BGR8 buffers in the LUT's camera order
./cpp/build/svm_compose --lut demo/workspace/runtime/bowl/lut.svmlut \
    --in front.bgr --in left.bgr --in back.bgr --in right.bgr \
    --out out.bgr --blind blind.u8 --disable Cam_Left --threads 4 --bench 100
```

Library API (`include/svm/runtime.hpp`):

```cpp
svm::Package pkg = svm::load_svmlut("lut.svmlut");   // verifies magic, version, CRC32, bounds
std::vector<const uint8_t*> frames = {front, left, back, right};  // nullptr = camera disabled
svm::compose(pkg, frames, /*gains=*/nullptr, out_bgr, blind_mask, {/*fill*/ {0, 0, 0}, /*threads*/ 4});
```

The code is plain scalar C++ so that it reads like the specification. It is a
reference to port to a target, for example with NEON intrinsics, a DSP
kernel, or a GPU compute shader, and to keep that port honest via the
bit-exact tests. It is not a tuned implementation.
