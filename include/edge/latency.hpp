#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace edge {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

class LatencyStats {
public:
    void add(double ms) { samples_.push_back(ms); }
    std::size_t count() const { return samples_.size(); }

    double mean() const {
        double sum = 0;
        for (double s : samples_) sum += s;
        return samples_.empty() ? 0 : sum / samples_.size();
    }

    // Nearest-rank percentile, with p from 0 to 100.
    double percentile(double p) const {
        if (samples_.empty()) return 0;
        std::vector<double> sorted = samples_;
        std::sort(sorted.begin(), sorted.end());
        const auto rank = static_cast<std::size_t>(std::ceil(p / 100.0 * sorted.size()));
        return sorted[std::clamp<std::size_t>(rank, 1, sorted.size()) - 1];
    }

private:
    std::vector<double> samples_;
};

}  // namespace edge
