#include "edge/frame_source.hpp"

#include <fstream>
#include <stdexcept>
#include <utility>

namespace edge {
namespace {

int read_header_number(std::istream& in) {
    for (;;) {
        in >> std::ws;
        if (in.peek() != '#') break;
        std::string comment;
        std::getline(in, comment);
    }
    int value = 0;
    if (!(in >> value)) throw std::runtime_error("bad PPM header");
    return value;
}

void swap_red_blue(std::vector<std::uint8_t>& data) {
    for (std::size_t i = 0; i + 2 < data.size(); i += 3) std::swap(data[i], data[i + 2]);
}

class StillSource final : public FrameSource {
public:
    StillSource(Image image, int count) : image_(std::move(image)), left_(count) {}
    bool read(Image& frame) override {
        if (left_ <= 0) return false;
        --left_;
        frame = image_;
        return true;
    }
    bool live() const override { return false; }

private:
    Image image_;
    int left_;
};

}  // namespace

Image load_ppm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string magic;
    if (!(in >> magic) || magic != "P6") throw std::runtime_error(path + " is not a binary PPM file");
    const int width = read_header_number(in);
    const int height = read_header_number(in);
    const int max = read_header_number(in);
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384 || max != 255)
        throw std::runtime_error(path + ": unsupported PPM size or depth");
    in.get();  // the single whitespace byte before the pixels
    Image image(width, height);
    if (!in.read(reinterpret_cast<char*>(image.data.data()), static_cast<std::streamsize>(image.data.size())))
        throw std::runtime_error(path + " is truncated");
    swap_red_blue(image.data);
    return image;
}

void save_ppm(const std::string& path, const Image& image) {
    std::vector<std::uint8_t> rgb = image.data;
    swap_red_blue(rgb);
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (!out) throw std::runtime_error("cannot write " + path);
}

std::unique_ptr<FrameSource> make_still_source(Image image, int count) {
    return std::make_unique<StillSource>(std::move(image), count);
}

std::string csi_pipeline(int sensor, int width, int height, int fps) {
    return "nvarguscamerasrc sensor-id=" + std::to_string(sensor) +
           " ! video/x-raw(memory:NVMM),width=" + std::to_string(width) +
           ",height=" + std::to_string(height) + ",framerate=" + std::to_string(fps) + "/1" +
           " ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR" +
           " ! appsink name=sink max-buffers=1 drop=true sync=false";
}

#ifndef EDGE_WITH_GSTREAMER
std::unique_ptr<FrameSource> make_gstreamer_source(const std::string&) {
    throw std::runtime_error("built without camera support (EDGE_WITH_GSTREAMER)");
}
#endif

}  // namespace edge
