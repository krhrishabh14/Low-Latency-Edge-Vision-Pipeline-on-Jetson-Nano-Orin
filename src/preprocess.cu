// GPU version of preprocess_cpu. Keep the arithmetic in the two files identical.
#include <cuda_runtime.h>

#include "gpu_preprocess.hpp"

namespace edge {
namespace {

__device__ inline float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

__global__ void letterbox_kernel(const unsigned char* src, int src_w, int src_h, Letterbox box,
                                 int dst_w, int dst_h, float* dst) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= dst_w || oy >= dst_h) return;

    const size_t plane = static_cast<size_t>(dst_w) * dst_h;
    const size_t out = static_cast<size_t>(oy) * dst_w + ox;
    const int x = ox - box.pad_x;
    const int y = oy - box.pad_y;
    if (x < 0 || y < 0 || x >= box.new_w || y >= box.new_h) {
        for (int c = 0; c < 3; ++c) dst[c * plane + out] = 114.0f / 255.0f;
        return;
    }

    const float sx = clampf((x + 0.5f) * (static_cast<float>(src_w) / box.new_w) - 0.5f, 0.0f, src_w - 1.0f);
    const float sy = clampf((y + 0.5f) * (static_cast<float>(src_h) / box.new_h) - 0.5f, 0.0f, src_h - 1.0f);
    const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    const int x1 = min(x0 + 1, src_w - 1), y1 = min(y0 + 1, src_h - 1);
    const float fx = sx - x0, fy = sy - y0;

    for (int c = 0; c < 3; ++c) {
        const float p00 = src[(static_cast<size_t>(y0) * src_w + x0) * 3 + c];
        const float p10 = src[(static_cast<size_t>(y0) * src_w + x1) * 3 + c];
        const float p01 = src[(static_cast<size_t>(y1) * src_w + x0) * 3 + c];
        const float p11 = src[(static_cast<size_t>(y1) * src_w + x1) * 3 + c];
        const float top = p00 + (p10 - p00) * fx;
        const float bottom = p01 + (p11 - p01) * fx;
        dst[(2 - c) * plane + out] = (top + (bottom - top) * fy) / 255.0f;
    }
}

}  // namespace

void preprocess_gpu(const unsigned char* src, int src_w, int src_h, const Letterbox& box, int dst_w,
                    int dst_h, float* dst, cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
    letterbox_kernel<<<grid, block, 0, stream>>>(src, src_w, src_h, box, dst_w, dst_h, dst);
}

}  // namespace edge
