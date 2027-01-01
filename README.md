# Edge Vision Pipeline for Jetson Nano and Orin

A C++ starting point for an object detection pipeline on NVIDIA Jetson.

> **Status: early skeleton.** The program runs the pipeline loop with a placeholder that returns one fixed detection. It does not use a camera, CUDA or TensorRT yet, so the latency it prints is not a real measurement.

## What's here

- `src/inference_pipeline.cpp`: the pipeline class, detection type and frame loop
- `CMakeLists.txt`: a C++17 build

## Build and run

You need CMake 3.16 or newer and a C++17 compiler.

```bash
cmake -B build
cmake --build build
./build/edge_vision_pipeline
```

## Planned pipeline

1. Capture frames from a MIPI-CSI camera with GStreamer
2. Convert and normalize them on the GPU with CUDA
3. Run a YOLO model with TensorRT
4. Filter the detections with non-maximum suppression

## Next steps

- [ ] Replace the placeholder with TensorRT inference on one image
- [ ] Add camera capture and CUDA preprocessing
- [ ] Measure latency on a real Jetson

## Author

**Hrishabh Kumar** · [GitHub](https://github.com/krhrishabh14) · [LinkedIn](https://www.linkedin.com/in/hrishabh-kumar-01b941282)
