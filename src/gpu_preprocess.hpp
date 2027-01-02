#pragma once
#include <cuda_runtime.h>

#include "edge/types.hpp"

namespace edge {

// Queue the letterbox kernel on `stream`. Both pointers are device memory.
void preprocess_gpu(const unsigned char* src, int src_w, int src_h, const Letterbox& box, int dst_w,
                    int dst_h, float* dst, cudaStream_t stream);

}  // namespace edge
