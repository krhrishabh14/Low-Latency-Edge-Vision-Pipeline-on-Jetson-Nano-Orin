#pragma once
#include "edge/types.hpp"

namespace edge {

// Scale that fits a frame inside the network input with its shape unchanged.
Letterbox make_letterbox(int src_w, int src_h, int dst_w, int dst_h);

// Resize with bilinear filtering, pad with grey, turn BGR into RGB and scale
// to 0..1. Writes planar float data: 3 * dst_h * dst_w values.
void preprocess_cpu(const Image& src, const Letterbox& box, int dst_w, int dst_h, float* dst);

}  // namespace edge
