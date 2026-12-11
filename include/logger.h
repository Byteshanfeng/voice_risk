#pragma once
#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <nlohmann/json.hpp>

namespace vr {
enum class LogLevel { DEBUG, INFO, WARN, ERROR };
struct LogContext {
    std::optional<std::string> call_id, task_id, request_id;
};
// Unspecified fields inherit the enclosing scope; destruction restores it.
// Context is thread-local: create a scope explicitly after handing work to another thread.
class ScopedLogContext {
  public:
    explicit ScopedLogContext(LogContext context);
    explicit ScopedLogContext(std::string callId, std::string taskId = "", std::string requestId = "");
    ~ScopedLogContext() noexcept;
    ScopedLogContext(const ScopedLogContext&) = delete;
    ScopedLogContext& operator=(const ScopedLogContext&) = delete;
  private:
    LogContext previous_;
};
LogContext currentLogContext();
// Call after loading .env, or to atomically reload configuration. Never change
// the process environment concurrently with logging/reconfiguration.
void configureLoggerFromEnv();
bool logEnabled(LogLevel level) noexcept;
void logEvent(LogLevel level, std::string_view component, std::string_view message,
              const nlohmann::json& fields = nlohmann::json::object()) noexcept;
using LogClock = std::chrono::steady_clock;
inline int64_t elapsedMs(LogClock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(LogClock::now() - start).count();
}
// Only the path/host portion is observable; discard query strings, fragments,
// and URL userinfo before logging object keys or HTTP paths.
std::string logSafePath(std::string value);
} // namespace vr

#define VR_LOG(level, comp, msg, ...) do { \
    if (::vr::logEnabled(::vr::LogLevel::level)) \
        ::vr::logEvent(::vr::LogLevel::level, (comp), (msg) __VA_OPT__(,) __VA_ARGS__); \
} while (false)
#define LOG_DEBUG(comp, msg) VR_LOG(DEBUG, comp, msg)
#define LOG_INFO(comp, msg) VR_LOG(INFO, comp, msg)
#define LOG_WARN(comp, msg) VR_LOG(WARN, comp, msg)
#define LOG_ERROR(comp, msg) VR_LOG(ERROR, comp, msg)
#define LOG_DEBUG_KV(comp, msg, ...) VR_LOG(DEBUG, comp, msg, __VA_ARGS__)
#define LOG_INFO_KV(comp, msg, ...) VR_LOG(INFO, comp, msg, __VA_ARGS__)
#define LOG_WARN_KV(comp, msg, ...) VR_LOG(WARN, comp, msg, __VA_ARGS__)
#define LOG_ERROR_KV(comp, msg, ...) VR_LOG(ERROR, comp, msg, __VA_ARGS__)
