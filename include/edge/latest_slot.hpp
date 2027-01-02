#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

namespace edge {

// Hands frames from the camera thread to the inference thread. It holds one
// item, and a new one replaces an unread one, so inference always gets the
// newest frame and latency cannot build up in a queue.
template <typename T>
class LatestSlot {
public:
    void push(T value) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (value_) ++dropped_;
            value_ = std::move(value);
        }
        ready_.notify_one();
    }

    // No more items will come. An unread one can still be taken.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    // Wait for an item. Empty once the slot is closed and drained.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return value_ || closed_; });
        return std::exchange(value_, std::nullopt);
    }

    std::uint64_t dropped() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::optional<T> value_;
    bool closed_ = false;
    std::uint64_t dropped_ = 0;
};

}  // namespace edge
