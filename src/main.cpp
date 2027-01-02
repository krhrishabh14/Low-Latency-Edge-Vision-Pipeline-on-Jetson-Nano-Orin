#include <atomic>
#include <csignal>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include "edge/detector.hpp"
#include "edge/frame_source.hpp"
#include "edge/latency.hpp"
#include "edge/latest_slot.hpp"

namespace {

const char* kUsage = R"(usage:
  edge_vision_pipeline build MODEL.onnx MODEL.engine [--fp32]
  edge_vision_pipeline run MODEL.engine SOURCE [options]

sources:
  --image FILE.ppm       one picture, processed --frames times
  --csi SENSOR           Jetson CSI camera, 1280x720 at 30 fps
  --gst "PIPELINE"       any GStreamer pipeline with an appsink named "sink"

options:
  --frames N             stop after N frames (default 100, 0 = no limit for cameras)
  --warmup N             frames left out of the timings (default 10)
  --conf X               lowest confidence to report (default 0.25)
  --iou X                overlap at which boxes are merged (default 0.45)
  --quiet                print only the summary
)";

std::atomic<bool> g_stop{false};

struct Frame {
    edge::Image image;
    edge::Clock::time_point captured;
};

struct Args {
    std::string engine, image, gst;
    int csi = -1, frames = 100, warmup = 10;
    bool quiet = false;
    edge::DetectorOptions detector;
};

Args parse(int argc, char** argv) {
    Args args;
    args.engine = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string name = argv[i];
        if (name == "--quiet") {
            args.quiet = true;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + name);
        const std::string value = argv[++i];
        if (name == "--image") args.image = value;
        else if (name == "--gst") args.gst = value;
        else if (name == "--csi") args.csi = std::stoi(value);
        else if (name == "--frames") args.frames = std::stoi(value);
        else if (name == "--warmup") args.warmup = std::stoi(value);
        else if (name == "--conf") args.detector.confidence = std::stof(value);
        else if (name == "--iou") args.detector.iou = std::stof(value);
        else throw std::invalid_argument("unknown option " + name);
    }
    if (!args.image.empty() + !args.gst.empty() + (args.csi >= 0) != 1)
        throw std::invalid_argument("choose one source: --image, --csi or --gst");
    if (!args.image.empty() && args.frames <= 0)
        throw std::invalid_argument("--image needs --frames greater than 0");
    return args;
}

void print_row(const char* name, const edge::LatencyStats& s) {
    std::printf("%-12s %8.2f %8.2f %8.2f %8.2f\n", name, s.mean(), s.percentile(50), s.percentile(95),
                s.percentile(99));
}

int run(const Args& args) {
    auto source = !args.image.empty() ? edge::make_still_source(edge::load_ppm(args.image), args.frames)
                  : edge::make_gstreamer_source(args.csi >= 0 ? edge::csi_pipeline(args.csi, 1280, 720, 30)
                                                              : args.gst);
    auto detector = edge::make_tensorrt_detector(args.engine, args.detector);

    edge::LatencyStats pre, infer, post, total;
    int done = 0;
    auto process = [&](const Frame& frame) {
        edge::StageTimes t;
        const auto found = detector->detect(frame.image, t);
        const double total_ms = edge::elapsed_ms(frame.captured, edge::Clock::now());
        if (done++ >= args.warmup) {
            pre.add(t.preprocess_ms);
            infer.add(t.inference_ms);
            post.add(t.postprocess_ms);
            total.add(total_ms);
        }
        if (args.quiet) return;
        std::printf("frame %d: %zu detections, %.2f ms\n", done, found.size(), total_ms);
        for (const auto& d : found)
            std::printf("  class %d  %.2f  x=%.0f y=%.0f w=%.0f h=%.0f\n", d.class_id, d.confidence, d.x, d.y,
                        d.w, d.h);
    };
    auto finished = [&] { return g_stop || (args.frames > 0 && done >= args.frames); };

    std::uint64_t dropped = 0;
    if (source->live()) {
        // Capture on its own thread, so a slow frame never blocks the camera.
        edge::LatestSlot<Frame> slot;
        std::atomic<bool> stop_capture{false};
        std::exception_ptr capture_error, detect_error;
        std::thread capture([&] {
            try {
                Frame frame;
                while (!stop_capture && source->read(frame.image)) {
                    frame.captured = edge::Clock::now();
                    slot.push(frame);
                }
            } catch (...) {
                capture_error = std::current_exception();
            }
            slot.close();
        });
        try {
            while (!finished()) {
                auto frame = slot.pop();
                if (!frame) break;
                process(*frame);
            }
        } catch (...) {
            detect_error = std::current_exception();
        }
        stop_capture = true;
        capture.join();
        if (detect_error) std::rethrow_exception(detect_error);
        if (capture_error) std::rethrow_exception(capture_error);
        dropped = slot.dropped();
    } else {
        Frame frame;
        while (!finished() && source->read(frame.image)) {
            frame.captured = edge::Clock::now();
            process(frame);
        }
    }

    std::printf("\n%d frames, %llu dropped, first %d not timed\n", done,
                static_cast<unsigned long long>(dropped), std::min(done, args.warmup));
    if (total.count() > 0) {
        std::printf("%-12s %8s %8s %8s %8s\n", "ms", "mean", "p50", "p95", "p99");
        print_row("preprocess", pre);
        print_row("inference", infer);
        print_row("postprocess", post);
        print_row("total", total);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    std::signal(SIGINT, [](int) { g_stop = true; });
    try {
        if (command == "build" && (argc == 4 || (argc == 5 && std::string(argv[4]) == "--fp32"))) {
            edge::build_engine(argv[2], argv[3], argc == 4);
            std::cout << "wrote " << argv[3] << '\n';
            return 0;
        }
        if (command == "run" && argc >= 4) return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cerr << kUsage;
    return 2;
}
