// The CUDA kernel must give the same result as the CPU reference.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>

#include "../src/gpu_preprocess.hpp"
#include "check.hpp"
#include "edge/preprocess.hpp"

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("no CUDA device, skipped");
        return 77;
    }
    std::mt19937 rng(1);
    for (auto [w, h] : {std::pair{1280, 720}, {480, 853}, {64, 64}, {1921, 3}}) {
        edge::Image image(w, h);
        for (auto& v : image.data) v = static_cast<std::uint8_t>(rng());
        const int dst_w = 640, dst_h = 480, count = 3 * dst_w * dst_h;
        const auto box = edge::make_letterbox(w, h, dst_w, dst_h);
        std::vector<float> cpu(count), gpu(count);
        edge::preprocess_cpu(image, box, dst_w, dst_h, cpu.data());

        unsigned char* src = nullptr;
        float* dst = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&src), image.data.size()) == cudaSuccess);
        CHECK(cudaMalloc(reinterpret_cast<void**>(&dst), count * sizeof(float)) == cudaSuccess);
        cudaMemcpy(src, image.data.data(), image.data.size(), cudaMemcpyHostToDevice);
        edge::preprocess_gpu(src, w, h, box, dst_w, dst_h, dst, nullptr);
        CHECK(cudaMemcpy(gpu.data(), dst, count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaFree(src);
        cudaFree(dst);

        float worst = 0;
        for (int i = 0; i < count; ++i) worst = std::max(worst, std::fabs(cpu[i] - gpu[i]));
        std::printf("%dx%d: largest difference %.6f\n", w, h, worst);
        CHECK(worst < 1.0f / 255.0f);
    }
    return g_failures != 0;
}
