#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "edge/detector.hpp"
#include "edge/latency.hpp"
#include "edge/postprocess.hpp"
#include "edge/preprocess.hpp"
#include "gpu_preprocess.hpp"

namespace edge {
namespace {

class Logger final : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
    }
};

Logger& logger() {
    static Logger instance;
    return instance;
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template <typename T>
std::unique_ptr<T> require(T* pointer, const char* what) {
    if (!pointer) throw std::runtime_error(std::string("TensorRT failed: ") + what);
    return std::unique_ptr<T>(pointer);
}

struct FreeDevice { void operator()(void* p) const { cudaFree(p); } };
struct FreePinned { void operator()(void* p) const { cudaFreeHost(p); } };
template <typename T> using DevicePtr = std::unique_ptr<T, FreeDevice>;
template <typename T> using PinnedPtr = std::unique_ptr<T, FreePinned>;

template <typename T>
DevicePtr<T> device_alloc(std::size_t count) {
    void* p = nullptr;
    check(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    return DevicePtr<T>(static_cast<T*>(p));
}

template <typename T>
PinnedPtr<T> pinned_alloc(std::size_t count) {
    void* p = nullptr;
    check(cudaMallocHost(&p, count * sizeof(T)), "cudaMallocHost");
    return PinnedPtr<T>(static_cast<T*>(p));
}

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreate(&handle), "cudaStreamCreate"); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

class TensorRtDetector final : public Detector {
public:
    TensorRtDetector(const std::string& path, const DetectorOptions& options) : options_(options) {
        std::ifstream in(path, std::ios::binary);
        const std::vector<char> blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (blob.empty()) throw std::runtime_error("cannot read engine file " + path);

        runtime_ = require(nvinfer1::createInferRuntime(logger()), "create runtime");
        engine_ = require(runtime_->deserializeCudaEngine(blob.data(), blob.size()),
                          "load engine (it only works with the GPU and TensorRT version it was built for)");
        context_ = require(engine_->createExecutionContext(), "create context");

        if (engine_->getNbIOTensors() != 2)
            throw std::runtime_error("expected a model with one input and one output");
        const char* input = nullptr;
        const char* output = nullptr;
        for (int i = 0; i < 2; ++i) {
            const char* name = engine_->getIOTensorName(i);
            (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input : output) = name;
        }
        if (!input || !output) throw std::runtime_error("expected a model with one input and one output");

        const nvinfer1::Dims in_dims = engine_->getTensorShape(input);
        const nvinfer1::Dims out_dims = engine_->getTensorShape(output);
        if (in_dims.nbDims != 4 || in_dims.d[0] != 1 || in_dims.d[1] != 3 || in_dims.d[2] <= 0 || in_dims.d[3] <= 0)
            throw std::runtime_error("expected an input of shape [1, 3, height, width]");
        if (out_dims.nbDims != 3 || out_dims.d[0] != 1 || out_dims.d[1] < 5 || out_dims.d[2] <= 0)
            throw std::runtime_error("expected an output of shape [1, 4 + classes, anchors]");
        for (const char* name : {input, output})
            if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
                throw std::runtime_error("expected 32-bit float input and output");

        height_ = static_cast<int>(in_dims.d[2]);
        width_ = static_cast<int>(in_dims.d[3]);
        classes_ = static_cast<int>(out_dims.d[1]) - 4;
        anchors_ = static_cast<int>(out_dims.d[2]);

        const std::size_t out_count = static_cast<std::size_t>(out_dims.d[1]) * anchors_;
        input_ = device_alloc<float>(static_cast<std::size_t>(3) * height_ * width_);
        output_ = device_alloc<float>(out_count);
        host_output_ = pinned_alloc<float>(out_count);
        output_bytes_ = out_count * sizeof(float);
        if (!context_->setTensorAddress(input, input_.get()) || !context_->setTensorAddress(output, output_.get()))
            throw std::runtime_error("TensorRT rejected the tensor buffers");
    }

    std::vector<Detection> detect(const Image& frame, StageTimes& times) override {
        const auto t0 = Clock::now();
        reserve_frame(frame.data.size());
        const Letterbox box = make_letterbox(frame.width, frame.height, width_, height_);
        std::memcpy(host_frame_.get(), frame.data.data(), frame.data.size());
        check(cudaMemcpyAsync(device_frame_.get(), host_frame_.get(), frame.data.size(),
                              cudaMemcpyHostToDevice, stream_.handle), "upload frame");
        preprocess_gpu(device_frame_.get(), frame.width, frame.height, box, width_, height_, input_.get(),
                       stream_.handle);
        check(cudaGetLastError(), "start preprocessing");
        // Waiting here costs a little speed but makes the stage times true.
        check(cudaStreamSynchronize(stream_.handle), "preprocess");

        const auto t1 = Clock::now();
        if (!context_->enqueueV3(stream_.handle)) throw std::runtime_error("TensorRT inference failed");
        check(cudaMemcpyAsync(host_output_.get(), output_.get(), output_bytes_, cudaMemcpyDeviceToHost,
                              stream_.handle), "download output");
        check(cudaStreamSynchronize(stream_.handle), "inference");

        const auto t2 = Clock::now();
        auto found = decode_yolo(host_output_.get(), classes_, anchors_, box, frame.width, frame.height,
                                 options_.confidence, options_.iou);
        times = {elapsed_ms(t0, t1), elapsed_ms(t1, t2), elapsed_ms(t2, Clock::now())};
        return found;
    }

private:
    void reserve_frame(std::size_t bytes) {
        if (bytes <= frame_capacity_) return;
        frame_capacity_ = 0;
        host_frame_ = pinned_alloc<unsigned char>(bytes);
        device_frame_ = device_alloc<unsigned char>(bytes);
        frame_capacity_ = bytes;
    }

    DetectorOptions options_;
    int width_ = 0, height_ = 0, classes_ = 0, anchors_ = 0;
    std::size_t output_bytes_ = 0, frame_capacity_ = 0;

    // Destroyed in reverse order: the context before the engine and runtime.
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    Stream stream_;
    PinnedPtr<unsigned char> host_frame_;
    DevicePtr<unsigned char> device_frame_;
    DevicePtr<float> input_, output_;
    PinnedPtr<float> host_output_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

}  // namespace

std::unique_ptr<Detector> make_tensorrt_detector(const std::string& path, const DetectorOptions& options) {
    return std::make_unique<TensorRtDetector>(path, options);
}

void build_engine(const std::string& onnx_path, const std::string& engine_path, bool fp16) {
    auto builder = require(nvinfer1::createInferBuilder(logger()), "create builder");
    auto network = require(builder->createNetworkV2(0), "create network");
    auto parser = require(nvonnxparser::createParser(*network, logger()), "create ONNX parser");
    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
        throw std::runtime_error("cannot parse " + onnx_path);
    auto config = require(builder->createBuilderConfig(), "create builder config");
    if (fp16) config->setFlag(nvinfer1::BuilderFlag::kFP16);
    auto blob = require(builder->buildSerializedNetwork(*network, *config), "build engine");
    std::ofstream out(engine_path, std::ios::binary);
    out.write(static_cast<const char*>(blob->data()), static_cast<std::streamsize>(blob->size()));
    if (!out) throw std::runtime_error("cannot write " + engine_path);
}

}  // namespace edge
