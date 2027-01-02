#pragma once
#include <vector>

#include "edge/types.hpp"

namespace edge {

// Overlap of two boxes: intersection area divided by union area.
float iou(const Detection& a, const Detection& b);

// Keep the most confident box of every overlapping group of the same class.
// The result is sorted by confidence, highest first.
std::vector<Detection> non_maximum_suppression(std::vector<Detection> boxes, float iou_threshold);

// Decode a YOLOv8/YOLO11 output tensor of shape [4 + classes][anchors], where
// the first four rows are the box centre and size in network pixels. Boxes are
// mapped back to the original frame and clipped to it.
std::vector<Detection> decode_yolo(const float* output, int classes, int anchors,
                                   const Letterbox& box, int frame_w, int frame_h,
                                   float confidence_threshold, float iou_threshold);

}  // namespace edge
