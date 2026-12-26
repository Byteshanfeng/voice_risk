#include "logger.h"
#include "platform_compat.h"
#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>
#include <thread>
#include <vector>

namespace vr {
namespace {
thread_local LogContext context;
std::string envValue(const char* key, const char* fallback = "") {
    const auto* value = std::getenv(key);
    return value ? value : fallback;
}
std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    return value;
}
uint64_t envNumber(const char* key, uint64_t fallback, uint64_t minimum, uint64_t maximum) {
    const auto raw = envValue(key);
    uint64_t number = 0;
    const auto [end, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), number);
    return ec == std::errc{} && end == raw.data() + raw.size() && number >= minimum && number <= maximum
        ? number : fallback;
}
struct Config {
    LogLevel level = LogLevel::INFO;
    bool json = false, stderrEnabled = true;
    std::string file;
    uint64_t maxBytes = 52428800, backups = 5;
    std::vector<std::string> secrets;
    Config() {
        const auto levelName = lower(envValue("LOG_LEVEL", "INFO"));
        if (levelName == "debug") level = LogLevel::DEBUG;
        else if (levelName == "warn") level = LogLevel::WARN;
        else if (levelName == "error") level = LogLevel::ERROR;
        json = lower(envValue("LOG_FORMAT", "text")) == "json";
        file = envValue("LOG_FILE");
        stderrEnabled = file.empty() || envValue("LOG_STDERR", "1") != "0";
        maxBytes = envNumber("LOG_MAX_BYTES", 52428800, 1, UINT64_MAX);
        backups = envNumber("LOG_BACKUP_COUNT", 5, 0, 1000);
        for (const auto* name : {"DASHSCOPE_API_KEY", "S3_ACCESS_KEY", "S3_SECRET_KEY", "HTTP_API_KEY",
                                 "MYSQL_PASSWORD", "MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD"}) {
            auto value = envValue(name);
            if (!value.empty()) secrets.push_back(std::move(value));
        }
        std::sort(secrets.begin(), secrets.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    }
};
struct Logger {
    std::mutex mutex;
    Config config;
    std::ofstream file;
    uint64_t bytes = 0;
    bool fileFailed = false;
    void open() {
        if (file.is_open()) file.close();
        file.clear();
        bytes = 0;
        if (config.file.empty()) return;
        file.open(config.file, std::ios::app | std::ios::binary);
        if (file) {
            std::error_code ec;
            bytes = std::filesystem::file_size(config.file, ec);
            if (ec) bytes = 0;
        }
    }
    bool rotate() {
        file.close();
        namespace fs = std::filesystem;
        std::error_code ec;
        if (config.backups == 0) {
            fs::remove(config.file, ec);
            if (ec) return false;
        } else {
            fs::remove(config.file + "." + std::to_string(config.backups), ec);
            if (ec) return false;
            for (uint64_t i = config.backups; i > 1; --i) {
                auto source = config.file + "." + std::to_string(i - 1);
                if (fs::exists(source, ec)) {
                    platform::renameReplace(source, config.file + "." + std::to_string(i), ec);
                    if (ec) return false;
                } else if (ec) return false;
            }
            platform::renameReplace(config.file, config.file + ".1", ec);
            if (ec) return false;
        }
        open();
        return file.good();
    }
    Logger() { open(); }
};
Logger& logger() { static Logger instance; return instance; }
std::string redact(std::string value, const Config& cfg) {
    // Redact free-form header/credential assignments, including unknown tokens.
    static const std::regex assignment(
        R"((Authorization|X[-_]API[-_]Key|DASHSCOPE_API_KEY|S3_ACCESS_KEY|S3_SECRET_KEY|HTTP_API_KEY|MYSQL_PASSWORD|MINIO_ROOT_PASSWORD)\s*["']?\s*[:=]\s*[^\r\n]*)",
        std::regex::icase);
    for (const auto& secret : cfg.secrets) {
        size_t pos = 0;
        while ((pos = value.find(secret, pos)) != std::string::npos) {
            value.replace(pos, secret.size(), "[REDACTED]");
            pos += 10;
        }
    }
    return std::regex_replace(value, assignment, "$1=[REDACTED]");
}
bool sensitiveKey(std::string key) {
    key = lower(std::move(key));
    key.erase(std::remove_if(key.begin(), key.end(), [](char c) { return c == '-' || c == '_'; }), key.end());
    return key == "authorization" || key == "xapikey" || key == "apikey" || key == "dashscopeapikey" ||
        key == "s3accesskey" || key == "s3secretkey" || key == "httpapikey" || key == "mysqlpassword" ||
        key == "miniorootpassword" || key == "miniorootuser";
}
nlohmann::json sanitize(const nlohmann::json& value, const Config& cfg) {
    if (value.is_string()) return redact(value.get<std::string>(), cfg);
    if (value.is_object()) {
        auto result = nlohmann::json::object();
        for (auto it = value.begin(); it != value.end(); ++it)
            result[redact(it.key(), cfg)] = sensitiveKey(it.key()) ? nlohmann::json("[REDACTED]") : sanitize(it.value(), cfg);
        return result;
    }
    if (value.is_array()) {
        auto result = nlohmann::json::array();
        for (const auto& item : value) result.push_back(sanitize(item, cfg));
        return result;
    }
    return value;
}
const char* levelName(LogLevel level) {
    switch (level) {
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO: return "INFO";
        case LogLevel::WARN: return "WARN";
        case LogLevel::ERROR: return "ERROR";
    }
    return "INFO";
}
std::string timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::floor<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - seconds).count();
    auto time = std::chrono::system_clock::to_time_t(seconds);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(3) << std::setfill('0') << ms << 'Z';
    return out.str();
}
// JSON quoting keeps every text field on one physical line as well.
std::string quoted(const nlohmann::json& value) {
    return value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}
std::string textValue(const nlohmann::json& value) {
    if (value.is_string()) {
        const auto& str = value.get_ref<const std::string&>();
        if (!str.empty() && std::all_of(str.begin(), str.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '_' || c == '-' || c == '.' || c == '/' || c == ':';
        })) return str;
    }
    return quoted(value);
}
std::string formatLine(const Config& cfg, LogLevel level, std::string_view component,
                       std::string_view message, nlohmann::json event) {
    if (!event.is_object()) event = nlohmann::json::object();
    event["ts"] = timestamp();
    event["level"] = levelName(level);
    std::ostringstream tid;
    tid << std::hex << std::hash<std::thread::id>{}(std::this_thread::get_id());
    event["tid"] = tid.str();
    event["component"] = component;
    event["msg"] = message;
    if (context.call_id) event["call_id"] = *context.call_id;
    if (context.task_id) event["task_id"] = *context.task_id;
    if (context.request_id) event["request_id"] = *context.request_id;
    event = sanitize(event, cfg);
    if (cfg.json) return quoted(event) + '\n';
    auto line = event["ts"].get<std::string>() + " [" + event["level"].get<std::string>() + "] [t:" +
        event["tid"].get<std::string>() + "] [" + textValue(event["component"]) + "]";
    for (auto it = event.begin(); it != event.end(); ++it) {
        if (it.key() == "ts" || it.key() == "level" || it.key() == "tid" || it.key() == "component" || it.key() == "msg") continue;
        line += " " + textValue(it.key()) + "=" + textValue(it.value());
    }
    return line + " msg=" + quoted(event["msg"]) + '\n';
}
} // namespace

ScopedLogContext::ScopedLogContext(LogContext next) : previous_(context) {
    if (next.call_id) context.call_id = std::move(next.call_id);
    if (next.task_id) context.task_id = std::move(next.task_id);
    if (next.request_id) context.request_id = std::move(next.request_id);
}
ScopedLogContext::ScopedLogContext(std::string call, std::string task, std::string request)
    : ScopedLogContext(LogContext{call.empty() ? std::nullopt : std::optional(std::move(call)),
                                 task.empty() ? std::nullopt : std::optional(std::move(task)),
                                 request.empty() ? std::nullopt : std::optional(std::move(request))}) {}
ScopedLogContext::~ScopedLogContext() noexcept { context = std::move(previous_); }
LogContext currentLogContext() { return context; }
void configureLoggerFromEnv() {
    auto& state = logger();
    std::lock_guard lock(state.mutex);
    state.config = Config();
    state.fileFailed = false;
    state.open();
}
bool logEnabled(LogLevel level) noexcept {
    try {
        auto& state = logger();
        std::lock_guard lock(state.mutex);
        return level >= state.config.level;
    } catch (...) { return false; }
}
std::string logSafePath(std::string value) {
    value.erase(value.find_first_of("?#") == std::string::npos ? value.size() : value.find_first_of("?#"));
    const auto scheme = value.find("://");
    const auto start = scheme == std::string::npos ? 0 : scheme + 3;
    const auto at = value.find('@', start), slash = value.find('/', start);
    if (at != std::string::npos && (slash == std::string::npos || at < slash)) value.erase(start, at - start + 1);
    return value;
}
void logEvent(LogLevel level, std::string_view component, std::string_view message, const nlohmann::json& fields) noexcept {
    try {
        auto& state = logger();
        std::lock_guard lock(state.mutex);
        const auto& cfg = state.config;
        if (level < cfg.level) return;
        const auto line = formatLine(cfg, level, component, message, fields);
        bool fileOk = false;
        if (!cfg.file.empty()) {
            const char* operation = "open";
            if (!state.file.is_open() || !state.file.good()) state.open();
            // Rotate before exceeding the limit, except a single oversized line
            // is kept intact; it rotates on the next emission.
            bool ready = state.file.good();
            if (ready && state.bytes && (state.bytes >= cfg.maxBytes || line.size() > cfg.maxBytes - state.bytes)) {
                operation = "rotate";
                ready = state.rotate();
            }
            if (ready) {
                operation = "write";
                state.file.write(line.data(), static_cast<std::streamsize>(line.size()));
                state.file.flush();
                fileOk = state.file.good();
                if (fileOk) state.bytes += line.size();
            }
            // Report transitions directly: calling logEvent here would re-lock the mutex.
            if (!fileOk && !state.fileFailed) {
                std::cerr << formatLine(cfg, LogLevel::ERROR, "logger", "log file unavailable, using stderr",
                                        {{"operation", operation}, {"file", cfg.file}});
            } else if (fileOk && state.fileFailed && cfg.level <= LogLevel::INFO) {
                std::cerr << formatLine(cfg, LogLevel::INFO, "logger", "log file recovered", {{"file", cfg.file}});
            }
            state.fileFailed = !fileOk;
        }
        // Sink failures must not silently discard events, even with LOG_STDERR=0.
        if (cfg.stderrEnabled || !fileOk) {
            std::cerr.write(line.data(), static_cast<std::streamsize>(line.size()));
            std::cerr.flush();
        }
    } catch (...) {
        // Logging must never turn a recoverable service error into a failed task.
    }
}
} // namespace vr
