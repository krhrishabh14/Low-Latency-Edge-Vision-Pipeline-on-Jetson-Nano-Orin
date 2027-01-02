#include "edge/postprocess.hpp"

#include <algorithm>

namespace edge {

float iou(const Detection& a, const Detection& b) {
    const float w = std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x);
    const float h = std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y);
    if (w <= 0.0f || h <= 0.0f) return 0.0f;
    const float inter = w * h;
    return inter / (a.w * a.h + b.w * b.h - inter);
}

std::vector<Detection> non_maximum_suppression(std::vector<Detection> boxes, float iou_threshold) {
    std::stable_sort(boxes.begin(), boxes.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });
    std::vector<Detection> kept;
    for (const Detection& candidate : boxes) {
        const bool overlaps = std::any_of(kept.begin(), kept.end(), [&](const Detection& k) {
            return k.class_id == candidate.class_id && iou(k, candidate) > iou_threshold;
        });
        if (!overlaps) kept.push_back(candidate);
    }
    return kept;
}

std::vector<Detection> decode_yolo(const float* output, int classes, int anchors,
                                   const Letterbox& box, int frame_w, int frame_h,
                                   float confidence_threshold, float iou_threshold) {
    std::vector<Detection> found;
    for (int a = 0; a < anchors; ++a) {
        int best = 0;
        float score = output[4 * anchors + a];
        for (int c = 1; c < classes; ++c) {
            const float s = output[(4 + c) * anchors + a];
            if (s > score) {
                score = s;
                best = c;
            }
        }
        if (!(score >= confidence_threshold)) continue;  // also drops NaN

        const float cx = output[a], cy = output[anchors + a];
        const float w = output[2 * anchors + a], h = output[3 * anchors + a];
        auto to_x = [&](float v) { return std::clamp((v - box.pad_x) / box.scale, 0.0f, float(frame_w)); };
        auto to_y = [&](float v) { return std::clamp((v - box.pad_y) / box.scale, 0.0f, float(frame_h)); };
        const float x0 = to_x(cx - w / 2), x1 = to_x(cx + w / 2);
        const float y0 = to_y(cy - h / 2), y1 = to_y(cy + h / 2);
        if (x1 > x0 && y1 > y0) found.push_back({best, score, x0, y0, x1 - x0, y1 - y0});
    }
    return non_maximum_suppression(std::move(found), iou_threshold);
}

}  // namespace edge
