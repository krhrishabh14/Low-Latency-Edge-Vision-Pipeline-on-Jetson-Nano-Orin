#include "edge/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace edge {

Letterbox make_letterbox(int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
        throw std::invalid_argument("image sizes must be positive");
    Letterbox box{};
    box.scale = std::min(static_cast<float>(dst_w) / src_w, static_cast<float>(dst_h) / src_h);
    box.new_w = std::clamp(static_cast<int>(std::lround(src_w * box.scale)), 1, dst_w);
    box.new_h = std::clamp(static_cast<int>(std::lround(src_h * box.scale)), 1, dst_h);
    box.pad_x = (dst_w - box.new_w) / 2;
    box.pad_y = (dst_h - box.new_h) / 2;
    return box;
}

// Keep the sampling arithmetic identical to preprocess.cu: a test compares them.
void preprocess_cpu(const Image& src, const Letterbox& box, int dst_w, int dst_h, float* dst) {
    const std::size_t plane = static_cast<std::size_t>(dst_w) * dst_h;
    std::fill(dst, dst + 3 * plane, 114.0f / 255.0f);

    const float step_x = static_cast<float>(src.width) / box.new_w;
    const float step_y = static_cast<float>(src.height) / box.new_h;

    for (int y = 0; y < box.new_h; ++y) {
        const float sy = std::clamp((y + 0.5f) * step_y - 0.5f, 0.0f, src.height - 1.0f);
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float fy = sy - y0;
        for (int x = 0; x < box.new_w; ++x) {
            const float sx = std::clamp((x + 0.5f) * step_x - 0.5f, 0.0f, src.width - 1.0f);
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float fx = sx - x0;
            const std::size_t out = static_cast<std::size_t>(y + box.pad_y) * dst_w + x + box.pad_x;
            for (int c = 0; c < 3; ++c) {
                auto at = [&](int px, int py) {
                    return static_cast<float>(
                        src.data[(static_cast<std::size_t>(py) * src.width + px) * 3 + c]);
                };
                const float top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
                const float bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
                dst[(2 - c) * plane + out] = (top + (bottom - top) * fy) / 255.0f;
            }
        }
    }
}

}  // namespace edge
