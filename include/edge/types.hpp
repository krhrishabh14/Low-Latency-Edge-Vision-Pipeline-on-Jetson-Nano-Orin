#pragma once
#include <cstdint>
#include <vector>

namespace edge {

// 8-bit BGR image, rows packed without padding (the layout OpenCV uses).
struct Image {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> data;

    Image() = default;
    Image(int w, int h) : width(w), height(h), data(static_cast<std::size_t>(w) * h * 3) {}
    bool empty() const { return data.empty(); }
};

// Box in pixels of the original frame. x and y are the top-left corner.
struct Detection {
    int class_id;
    float confidence;
    float x, y, w, h;
};

// How a frame was scaled and padded to fit the network input.
struct Letterbox {
    float scale;
    int pad_x, pad_y;       // padding on the left and top, in network pixels
    int new_w, new_h;       // size of the scaled frame, in network pixels
};

}  // namespace edge
