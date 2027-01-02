// Uses GStreamer's test pattern, so no camera is needed.
#include <cstdio>
#include <stdexcept>

#include "check.hpp"
#include "edge/frame_source.hpp"

int main() {
    // 322 pixels is 966 bytes per row, which GStreamer pads to 968.
    auto source = edge::make_gstreamer_source(
        "videotestsrc num-buffers=5 pattern=red ! video/x-raw,format=BGR,width=322,height=240 ! appsink name=sink");
    edge::Image frame;
    int frames = 0;
    while (source->read(frame)) {
        ++frames;
        bool red = frame.width == 322 && frame.height == 240;
        for (std::size_t i = 0; i < frame.data.size(); i += 3)
            red = red && frame.data[i] < 5 && frame.data[i + 1] < 5 && frame.data[i + 2] > 250;
        CHECK(red);
    }
    CHECK(frames == 5);

    for (const char* bad : {"videotestsrc ! fakesink", "no_such_element ! appsink name=sink"}) {
        bool threw = false;
        try { edge::make_gstreamer_source(bad); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all GStreamer tests passed");
    return g_failures != 0;
}
