#pragma once
#include <memory>
#include <string>
#include <vector>

#include "edge/types.hpp"

namespace edge {

struct DetectorOptions {
    float confidence = 0.25f;
    float iou = 0.45f;
};

struct StageTimes {
    double preprocess_ms = 0;
    double inference_ms = 0;
    double postprocess_ms = 0;
};

class Detector {
public:
    virtual ~Detector() = default;
    virtual std::vector<Detection> detect(const Image& frame, StageTimes& times) = 0;
};

// Load a TensorRT engine for a YOLOv8 or YOLO11 model.
std::unique_ptr<Detector> make_tensorrt_detector(const std::string& engine_path,
                                                 const DetectorOptions& options);

// Compile an ONNX model for the GPU in this machine and save the engine.
void build_engine(const std::string& onnx_path, const std::string& engine_path, bool fp16);

}  // namespace edge
