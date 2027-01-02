#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <thread>

#include "check.hpp"
#include "edge/frame_source.hpp"
#include "edge/latency.hpp"
#include "edge/latest_slot.hpp"
#include "edge/postprocess.hpp"
#include "edge/preprocess.hpp"

using namespace edge;

static bool near(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) < eps; }

static void test_letterbox() {
    const Letterbox wide = make_letterbox(1280, 720, 640, 640);
    CHECK(near(wide.scale, 0.5f) && wide.new_w == 640 && wide.new_h == 360);
    CHECK(wide.pad_x == 0 && wide.pad_y == 140);
    const Letterbox tall = make_letterbox(320, 640, 640, 640);
    CHECK(tall.new_w == 320 && tall.new_h == 640 && tall.pad_x == 160 && tall.pad_y == 0);
    const Letterbox thin = make_letterbox(10000, 1, 640, 640);
    CHECK(thin.new_h == 1);
    bool threw = false;
    try { make_letterbox(0, 10, 640, 640); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

static void test_preprocess() {
    Image image(4, 2);
    for (std::size_t i = 0; i < image.data.size(); i += 3) {
        image.data[i] = 255;      // blue
        image.data[i + 1] = 51;   // green
        image.data[i + 2] = 0;    // red
    }
    const Letterbox box = make_letterbox(4, 2, 8, 8);   // 8x4 picture, 2 rows of padding
    std::vector<float> out(3 * 64);
    preprocess_cpu(image, box, 8, 8, out.data());
    const int inside = 3 * 8 + 4;
    CHECK(near(out[inside], 0.0f) && near(out[64 + inside], 0.2f) && near(out[128 + inside], 1.0f));
    CHECK(near(out[0], 114 / 255.0f) && near(out[7 * 8 + 7], 114 / 255.0f));
    CHECK(near(out[128 + 2 * 8], 1.0f) && near(out[128 + 1 * 8], 114 / 255.0f));

    // Bilinear filtering: a 2-pixel ramp widened to 4 pixels.
    Image ramp(2, 1);
    ramp.data = {0, 0, 0, 200, 200, 200};
    std::vector<float> line(3 * 4 * 2);
    preprocess_cpu(ramp, make_letterbox(2, 1, 4, 2), 4, 2, line.data());
    CHECK(near(line[0] * 255, 0) && near(line[1] * 255, 50) && near(line[2] * 255, 150) && near(line[3] * 255, 200));
}

static void test_nms() {
    const Detection a{0, 0.9f, 0, 0, 10, 10}, b{0, 0.8f, 1, 0, 10, 10}, c{1, 0.7f, 0, 0, 10, 10},
        d{0, 0.6f, 50, 50, 10, 10};
    CHECK(near(iou(a, a), 1.0f) && near(iou(a, d), 0.0f) && near(iou(a, b), 90.0f / 110.0f));
    const auto kept = non_maximum_suppression({d, b, c, a}, 0.5f);
    CHECK(kept.size() == 3);   // b goes: same class as a, and it overlaps a
    CHECK(kept[0].confidence == 0.9f && kept[1].class_id == 1 && kept[2].x == 50);
    CHECK(non_maximum_suppression({a, b}, 0.9f).size() == 2);
    CHECK(non_maximum_suppression({}, 0.5f).empty());
}

static void test_decode() {
    const int classes = 2, anchors = 4;
    // Columns: a good box, a duplicate of it, a weak one, one over the edge.
    const float out[(4 + classes) * anchors] = {
        320, 322, 100, 0,       // centre x
        320, 320, 100, 320,     // centre y
        100, 100, 10, 40,       // width
        50, 50, 10, 40,         // height
        0.1f, 0.1f, 0.2f, 0.8f, // class 0
        0.9f, 0.7f, 0.1f, 0.3f, // class 1
    };
    const Letterbox box = make_letterbox(1280, 720, 640, 640);
    const auto found = decode_yolo(out, classes, anchors, box, 1280, 720, 0.25f, 0.45f);
    CHECK(found.size() == 2);
    if (found.size() != 2) return;
    CHECK(found[0].class_id == 1 && near(found[0].confidence, 0.9f));
    CHECK(near(found[0].x, 540) && near(found[0].y, 310) && near(found[0].w, 200) && near(found[0].h, 100));
    CHECK(found[1].class_id == 0 && near(found[1].x, 0) && near(found[1].w, 40));   // clipped
}

static void test_latency() {
    LatencyStats s;
    CHECK(s.percentile(50) == 0 && s.mean() == 0);
    for (int i = 100; i >= 1; --i) s.add(i);
    CHECK(s.percentile(50) == 50 && s.percentile(95) == 95 && s.percentile(99) == 99 && s.percentile(100) == 100);
    CHECK(s.mean() == 50.5);
}

static void test_slot() {
    LatestSlot<int> slot;
    slot.push(1);
    slot.push(2);
    CHECK(slot.pop() == 2 && slot.dropped() == 1);
    slot.push(3);
    slot.close();
    CHECK(slot.pop() == 3 && !slot.pop());

    // Values only ever go forward, and the last one always arrives.
    LatestSlot<int> shared;
    std::thread producer([&] {
        for (int i = 1; i <= 20000; ++i) shared.push(i);
        shared.close();
    });
    int last = 0, received = 0;
    bool ordered = true;
    while (auto v = shared.pop()) {
        ordered = ordered && *v > last;
        last = *v;
        ++received;
    }
    producer.join();
    CHECK(ordered && last == 20000);
    CHECK(received + shared.dropped() == 20000);
}

static void test_ppm() {
    Image image(3, 2);
    for (std::size_t i = 0; i < image.data.size(); ++i) image.data[i] = static_cast<std::uint8_t>(i * 13);
    const std::string path = "test_core_tmp.ppm";
    save_ppm(path, image);
    const Image loaded = load_ppm(path);
    CHECK(loaded.width == 3 && loaded.height == 2 && loaded.data == image.data);
    std::ofstream(path, std::ios::binary) << "P6\n# note\n9 9\n255\nshort";
    bool threw = false;
    try { load_ppm(path); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    std::remove(path.c_str());
}

int main() {
    test_letterbox();
    test_preprocess();
    test_nms();
    test_decode();
    test_latency();
    test_slot();
    test_ppm();
    std::printf("%s\n", g_failures ? "FAILED" : "all core tests passed");
    return g_failures != 0;
}
