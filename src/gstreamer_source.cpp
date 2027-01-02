#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <cstring>
#include <stdexcept>

#include "edge/frame_source.hpp"

namespace edge {
namespace {

class GstSource final : public FrameSource {
public:
    explicit GstSource(const std::string& description) {
        gst_init(nullptr, nullptr);
        GError* error = nullptr;
        pipeline_ = gst_parse_launch(description.c_str(), &error);
        if (error) {
            const std::string message = error->message;
            g_error_free(error);
            release();
            throw std::runtime_error("GStreamer: " + message);
        }
        sink_ = GST_IS_BIN(pipeline_) ? gst_bin_get_by_name(GST_BIN(pipeline_), "sink") : nullptr;
        if (!sink_ || !GST_IS_APP_SINK(sink_)) {
            release();
            throw std::runtime_error("the GStreamer pipeline needs an appsink named \"sink\"");
        }
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            release();
            throw std::runtime_error("GStreamer could not start the pipeline");
        }
    }
    ~GstSource() override { release(); }
    GstSource(const GstSource&) = delete;
    GstSource& operator=(const GstSource&) = delete;

    bool live() const override { return true; }

    bool read(Image& frame) override {
        GstSample* sample = gst_app_sink_pull_sample(GST_APP_SINK(sink_));
        if (!sample) {
            throw_if_failed();
            return false;  // end of stream
        }
        GstVideoInfo info;
        GstVideoFrame mapped;
        const bool ok = gst_video_info_from_caps(&info, gst_sample_get_caps(sample)) &&
                        GST_VIDEO_INFO_FORMAT(&info) == GST_VIDEO_FORMAT_BGR &&
                        gst_video_frame_map(&mapped, &info, gst_sample_get_buffer(sample), GST_MAP_READ);
        if (ok) {
            const int width = GST_VIDEO_FRAME_WIDTH(&mapped), height = GST_VIDEO_FRAME_HEIGHT(&mapped);
            if (frame.width != width || frame.height != height) frame = Image(width, height);
            const auto* src = static_cast<const std::uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&mapped, 0));
            const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&mapped, 0);
            for (int y = 0; y < height; ++y)
                std::memcpy(&frame.data[static_cast<std::size_t>(y) * width * 3],
                            src + static_cast<std::ptrdiff_t>(y) * stride, static_cast<std::size_t>(width) * 3);
            gst_video_frame_unmap(&mapped);
        }
        gst_sample_unref(sample);
        if (!ok) throw std::runtime_error("GStreamer delivered a frame that is not BGR");
        return true;
    }

private:
    void throw_if_failed() {
        GstBus* bus = gst_element_get_bus(pipeline_);
        GstMessage* message = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
        gst_object_unref(bus);
        if (!message) return;
        GError* error = nullptr;
        gst_message_parse_error(message, &error, nullptr);
        const std::string text = error->message;
        g_error_free(error);
        gst_message_unref(message);
        throw std::runtime_error("GStreamer: " + text);
    }

    void release() {
        if (pipeline_) gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (sink_) gst_object_unref(sink_);
        if (pipeline_) gst_object_unref(pipeline_);
        sink_ = pipeline_ = nullptr;
    }

    GstElement* pipeline_ = nullptr;
    GstElement* sink_ = nullptr;
};

}  // namespace

std::unique_ptr<FrameSource> make_gstreamer_source(const std::string& pipeline) {
    return std::make_unique<GstSource>(pipeline);
}

}  // namespace edge
