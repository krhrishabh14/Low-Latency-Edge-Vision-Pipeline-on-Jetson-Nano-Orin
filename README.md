# Edge Vision Pipeline for Jetson

A C++17 object detection pipeline: camera capture with GStreamer, preprocessing with CUDA, YOLO inference with TensorRT, and non-maximum suppression.

> **Not yet run on a Jetson.** Everything except the CSI camera was tested on a PC with an NVIDIA GPU, using TensorRT 10.3, the version in JetPack 6.

## How it works

1. A capture thread reads frames and keeps only the newest one, so latency cannot build up
2. A CUDA kernel resizes and pads the frame, and converts it to RGB floats
3. TensorRT runs the model
4. The CPU decodes the output, maps boxes back to the frame and removes overlaps

It was tested with YOLOv8n. Other detection models should work if they are exported to ONNX with a fixed input size and the same output layout, such as YOLO11.

## Build

The full build is for Linux only. You need CMake 3.18, CUDA, TensorRT 10 and the GStreamer development packages. On Jetson, that means an Orin with JetPack 6. The original Jetson Nano is not supported, because its last JetPack has an older TensorRT without the API used here.

```bash
cmake -B build
cmake --build build -j4
ctest --test-dir build
```

Without a GPU or camera libraries, you can still build and test the image resizing, box filtering and timing code. This does not build the detection program. It also works on Windows with Visual Studio:

```bash
cmake -B build -DEDGE_WITH_TENSORRT=OFF -DEDGE_WITH_GSTREAMER=OFF
cmake --build build --config Release -j4
ctest --test-dir build -C Release
```

## Run

Build the engine on the machine that will use it. This can take several minutes.

```bash
./build/edge_vision_pipeline build yolov8n.onnx yolov8n.engine
./build/edge_vision_pipeline run yolov8n.engine --image photo.ppm --frames 1 --warmup 0
./build/edge_vision_pipeline run yolov8n.engine --csi 0 --frames 0
```

`--gst "PIPELINE"` accepts any GStreamer pipeline that ends in an appsink named `sink` and produces BGR. Run the program without arguments to see every option.

## Measured latency

YOLOv8n at 640×640 with FP16, on an 810×1080 image, after 100 warm-up frames. **This is a laptop RTX 2050 under WSL 2, not a Jetson.**

| Stage (ms) | Mean | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| Preprocess | 0.85 | 0.83 | 1.00 | 1.13 |
| Inference | 4.16 | 3.67 | 5.85 | 6.12 |
| Postprocess | 0.62 | 0.59 | 0.78 | 0.89 |
| Total | 5.63 | 5.12 | 7.41 | 7.71 |

Times run from having the frame in memory to having the boxes. Camera delay is not included.

On that image, the detections matched ONNX Runtime: the same five objects, with boxes within 1 pixel.

## Next steps

- [ ] Run it on a Jetson Orin with a CSI camera and measure latency there

## Author

**Hrishabh Kumar** · [GitHub](https://github.com/krhrishabh14) · [LinkedIn](https://www.linkedin.com/in/hrishabh-kumar-01b941282)
