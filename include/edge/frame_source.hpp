#pragma once
#include <memory>
#include <string>

#include "edge/types.hpp"

namespace edge {

class FrameSource {
public:
    virtual ~FrameSource() = default;
    virtual bool read(Image& frame) = 0;   // false at the end of the stream
    virtual bool live() const = 0;         // true if unread frames go stale
};

Image load_ppm(const std::string& path);                  // binary PPM (P6)
void save_ppm(const std::string& path, const Image& image);

// The same picture `count` times.
std::unique_ptr<FrameSource> make_still_source(Image image, int count);

// A CSI camera, or any GStreamer pipeline that ends in an appsink named "sink"
// producing BGR. Only available when built with EDGE_WITH_GSTREAMER.
std::unique_ptr<FrameSource> make_gstreamer_source(const std::string& pipeline);
std::string csi_pipeline(int sensor, int width, int height, int fps);

}  // namespace edge
