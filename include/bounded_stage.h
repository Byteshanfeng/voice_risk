#pragma once
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace vr {
// One or more producers and a bounded set of consumers. Once accepted, every item
// is handled even after close(); close prevents new work and wakes all waiters.
// The handler owns item-level error handling. No worker exception escapes the
// thread; the error callback must finish recording/reporting the failure.
template <class T> class BoundedStage {
    static_assert(std::is_nothrow_move_constructible_v<T>, "queued items must transfer ownership without throwing");
  public:
    using Handler = std::function<void(T&)>;
    using OnError = std::function<void(T&, std::exception_ptr)>;
    using Prepare = std::function<void(std::vector<T>&)>;
    BoundedStage(size_t workers, size_t capacity, Handler handler, OnError error,
                 size_t batchSize = 1, std::chrono::milliseconds wait = {}, Prepare prepare = {})
        : capacity_(capacity), handler_(std::move(handler)), error_(std::move(error)),
          batchSize_(std::clamp(batchSize, size_t{1}, std::max(capacity, size_t{1}))),
          wait_(wait), prepare_(std::move(prepare)) {
        if (!workers || !capacity) throw std::invalid_argument("stage must have workers and capacity");
        try {
            for (size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { consume(); });
        } catch (...) {
            close();
            join();
            throw;
        }
    }
    ~BoundedStage() { close(); join(); }
    BoundedStage(const BoundedStage&) = delete;
    BoundedStage& operator=(const BoundedStage&) = delete;

    // Wait before claiming/preparing another item, bounding leases as well as
    // queued transcripts. Signals only set a flag; poll it without signal-unsafe
    // condition-variable operations in the handler.
    template <class Stop> bool waitForSpace(Stop stop) {
        std::unique_lock lock(mutex_);
        while (!closed_ && queue_.size() >= capacity_ && !stop())
            writable_.wait_for(lock, std::chrono::milliseconds(50));
        return !closed_ && !stop();
    }
    bool push(T item) {
        std::unique_lock lock(mutex_);
        writable_.wait(lock, [&] { return closed_ || queue_.size() < capacity_; });
        if (closed_) return false;
        queue_.push_back({std::move(item), std::chrono::steady_clock::now()});
        readable_.notify_one();
        return true;
    }
    void close() noexcept {
        std::lock_guard lock(mutex_);
        closed_ = true;
        readable_.notify_all();
        writable_.notify_all();
    }
    void join() noexcept {
        for (auto& thread : threads_) if (thread.joinable()) thread.join();
    }
    // Available after join(), including errors in the error reporter itself.
    std::exception_ptr error() const {
        std::lock_guard lock(mutex_);
        return firstError_;
    }

  private:
    void collect(std::vector<T>& items) {
        // One collector at a time so idle workers cannot split a partial batch.
        // The producer can still push, and other workers can process previous batches.
        std::lock_guard collector(collector_);
        std::unique_lock lock(mutex_);
        readable_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) return;
        const auto deadline = queue_.front().queuedAt + wait_;
        readable_.wait_until(lock, deadline, [&] { return closed_ || queue_.size() >= batchSize_; });
        while (!queue_.empty() && items.size() < batchSize_) {
            items.push_back(std::move(queue_.front().item));
            queue_.pop_front();
        }
        writable_.notify_all();
    }
    void consume() noexcept {
        std::vector<T> items;
        items.reserve(batchSize_);
        while (true) {
            items.clear();
            collect(items);
            if (items.empty()) return;
            std::exception_ptr batchError;
            try { if (prepare_ && items.size() > 1) prepare_(items); }
            catch (...) { batchError = std::current_exception(); }
            for (auto& item : items) {
                try {
                    if (batchError) std::rethrow_exception(batchError);
                    handler_(item);
                } catch (...) {
                    auto error = std::current_exception();
                    {
                        std::lock_guard lock(mutex_);
                        if (!firstError_) firstError_ = error;
                    }
                    try { error_(item, error); } catch (...) {}
                }
            }
        }
    }
    size_t capacity_;
    Handler handler_;
    OnError error_;
    mutable std::mutex mutex_;
    std::condition_variable readable_, writable_;
    size_t batchSize_;
    std::chrono::milliseconds wait_;
    Prepare prepare_;
    std::mutex collector_;
    struct Entry { T item; std::chrono::steady_clock::time_point queuedAt; };
    std::deque<Entry> queue_;
    bool closed_ = false;
    std::exception_ptr firstError_;
    std::vector<std::thread> threads_;
};
} // namespace vr
