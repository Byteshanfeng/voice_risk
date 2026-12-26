#include "logger.h"
#include "http.h"
#include "platform_compat.h"
#include "recording_asr.h"
#include "whisper_runner.h"
#include <httplib.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
static int setenv(const char* k, const char* v, int overwrite) { return vr::platform::setEnv(k, v, overwrite != 0); }
static int unsetenv(const char* k) { return vr::platform::unsetEnv(k); }
#endif

using namespace vr;
namespace fs = std::filesystem;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
struct Environment {
    std::vector<std::pair<std::string, std::optional<std::string>>> values;
    Environment() {
        for (auto key : {"LOG_LEVEL", "LOG_FORMAT", "LOG_FILE", "LOG_STDERR", "LOG_MAX_BYTES", "LOG_BACKUP_COUNT",
                         "DASHSCOPE_API_KEY", "S3_ACCESS_KEY", "S3_SECRET_KEY", "HTTP_API_KEY", "MYSQL_PASSWORD", "MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD"}) {
            const auto* value = std::getenv(key);
            values.push_back({key, value ? std::optional<std::string>(value) : std::nullopt});
            unsetenv(key);
        }
    }
    ~Environment() {
        for (const auto& [key, value] : values) {
            if (value) setenv(key.c_str(), value->c_str(), 1);
            else unsetenv(key.c_str());
        }
        configureLoggerFromEnv();
    }
};
struct Capture {
    std::ostringstream err, out;
    std::streambuf *oldErr = std::cerr.rdbuf(err.rdbuf()), *oldOut = std::cout.rdbuf(out.rdbuf());
    ~Capture() { std::cerr.rdbuf(oldErr); std::cout.rdbuf(oldOut); }
    void clear() { err.str(""); err.clear(); }
};
std::vector<Json> jsonLines(const std::string& text) {
    std::istringstream input(text);
    std::string line;
    std::vector<Json> events;
    while (std::getline(input, line)) {
        check(!line.empty(), "blank JSONL line");
        auto event = Json::parse(line);
        check(event.is_object() && event.contains("ts") && event.contains("tid") && event.contains("msg"), "JSONL metadata missing");
        check(std::regex_match(event.at("ts").get<std::string>(), std::regex(R"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z)")), "invalid UTC timestamp");
        events.push_back(std::move(event));
    }
    return events;
}
std::string read(const fs::path& path) {
    std::ifstream input(path);
    check(input.good(), "cannot read log file");
    return {std::istreambuf_iterator<char>(input), {}};
}
void formattingAndContext(Capture& capture) {
    configureLoggerFromEnv();
    LOG_DEBUG("unit", "hidden");
    LOG_INFO_KV("unit", "hello\nworld", {{"count", 4}});
    auto text = capture.err.str();
    check(text.find("hidden") == std::string::npos && text.find("[INFO]") != std::string::npos &&
          text.find("[unit]") != std::string::npos && text.find("count=4") != std::string::npos &&
          text.find("msg=\"hello\\nworld\"") != std::string::npos, "text format or default INFO filtering failed");
    check(std::count(text.begin(), text.end(), '\n') == 1, "text message injected a log line");
    capture.clear();
    setenv("LOG_LEVEL", "dEbUg", 1);
    setenv("LOG_FORMAT", "JsOn", 1);
    configureLoggerFromEnv();
    LOG_DEBUG_KV("unit", "debug", {{"count", 2}, {"level", "FAKE"}});
    {
        ScopedLogContext outer("call-outer", "task-outer", "request-outer");
        LOG_INFO("unit", "outer");
        try {
            ScopedLogContext inner(LogContext{std::string("call-inner"), {}, std::string("request-inner")});
            LOG_WARN("unit", "inner");
            throw std::runtime_error("unwind");
        } catch (...) {}
        LOG_ERROR("unit", "restored");
    }
    LOG_INFO("unit", "empty");
    auto events = jsonLines(capture.err.str());
    check(events.size() == 5 && events[0]["level"] == "DEBUG" && events[0]["count"] == 2, "DEBUG or typed JSON fields failed");
    check(events[1]["call_id"] == "call-outer" && events[1]["task_id"] == "task-outer" && events[1]["request_id"] == "request-outer", "outer context absent");
    check(events[2]["call_id"] == "call-inner" && events[2]["task_id"] == "task-outer" && events[2]["request_id"] == "request-inner", "nested context inheritance failed");
    check(events[3]["call_id"] == "call-outer" && events[3]["request_id"] == "request-outer", "unwinding context restoration failed");
    check(!events[4].contains("call_id") && !events[4].contains("task_id") && !events[4].contains("request_id"), "context leaked");
    capture.clear();
    setenv("LOG_LEVEL", "warn", 1);
    configureLoggerFromEnv();
    logEvent(LogLevel::INFO, "unit", "hidden direct event");
    LOG_WARN("unit", "warning");
    LOG_ERROR("unit", "error");
    check(jsonLines(capture.err.str()).size() == 2, "WARN threshold failed");
}
void concurrent(Capture& capture) {
    capture.clear();
    setenv("LOG_LEVEL", "INFO", 1);
    configureLoggerFromEnv();
    std::vector<std::thread> workers;
    {
        ScopedLogContext parent("parent");
        for (int t = 0; t < 8; ++t) workers.emplace_back([t] {
            LOG_INFO_KV("unit", "thread starts empty", {{"worker", t}});
            ScopedLogContext context("call-" + std::to_string(t), "task-" + std::to_string(t), "request-" + std::to_string(t));
            for (int n = 0; n < 100; ++n)
                LOG_INFO_KV("unit", "concurrent \"message\"\n", {{"worker", t}, {"sequence", n}});
        });
        for (auto& worker : workers) worker.join();
    }
    auto events = jsonLines(capture.err.str());
    check(events.size() == 808, "concurrent events lost or interleaved");
    std::set<std::pair<int, int>> seen;
    std::set<std::string> tids;
    for (const auto& event : events) {
        const auto t = event.at("worker").get<int>();
        if (!event.contains("sequence")) {
            check(!event.contains("call_id"), "new thread inherited caller context");
            continue;
        }
        check(event.at("call_id") == "call-" + std::to_string(t) && event.at("task_id") == "task-" + std::to_string(t) &&
              event.at("request_id") == "request-" + std::to_string(t), "thread-local context crossed threads");
        check(seen.emplace(t, event.at("sequence").get<int>()).second, "duplicate concurrent event");
        tids.insert(event.at("tid").get<std::string>());
    }
    check(tids.size() == 8 && seen.size() == 800, "thread identities or event count incorrect");
}
void redaction(Capture& capture) {
    capture.clear();
    setenv("DASHSCOPE_API_KEY", "fixture-dashscope-secret", 1);
    setenv("S3_ACCESS_KEY", "fixture-s3-access", 1);
    setenv("S3_SECRET_KEY", "fixture-s3-secret", 1);
    setenv("HTTP_API_KEY", "fixture-http-secret", 1);
    setenv("MYSQL_PASSWORD", "fixture-mysql-secret", 1);
    configureLoggerFromEnv();
    LOG_WARN_KV("unit", "LLM fallback: fixture-dashscope-secret fixture-s3-access fixture-s3-secret fixture-http-secret fixture-mysql-secret",
        {{"Authorization", "Bearer unknown-token"}, {"nested", {{"MYSQL_PASSWORD", "unknown-password"}}}});
    LOG_WARN("unit", "Authorization: Bearer unknown-token");
    LOG_WARN("unit", "X-API-Key=unknown-key");
    const auto output = capture.err.str();
    for (auto forbidden : {"fixture-dashscope-secret", "fixture-s3-access", "fixture-s3-secret", "fixture-http-secret", "fixture-mysql-secret", "unknown-token", "unknown-password", "unknown-key"})
        check(output.find(forbidden) == std::string::npos, "credential leaked");
    check(output.find("LLM fallback:") != std::string::npos && jsonLines(output).size() == 3, "redaction damaged fallback marker or JSONL");
    check(logSafePath("https://user:password@host/key?token=private#fragment") == "https://host/key", "unsafe URL metadata");
}
void rotation(Capture& capture, const fs::path& dir) {
    capture.clear();
    const auto path = (dir / "events.log").string();
    setenv("LOG_FILE", path.c_str(), 1);
    setenv("LOG_STDERR", "0", 1);
    setenv("LOG_MAX_BYTES", "550", 1);
    setenv("LOG_BACKUP_COUNT", "2", 1);
    configureLoggerFromEnv();
    for (int i = 0; i < 30; ++i) LOG_INFO_KV("rotation", "rotating", {{"sequence", i}});
    check(capture.err.str().empty(), "LOG_STDERR=0 not respected");
    check(fs::exists(path + ".1") && fs::exists(path + ".2") && !fs::exists(path + ".3"), "rotation backup retention failed");
    int previous = -1, retained = 0;
    for (const auto& file : {path + ".2", path + ".1", path}) {
        check(fs::file_size(file) <= 550, "rotation exceeded configured size");
        for (const auto& event : jsonLines(read(file))) {
            const int sequence = event.at("sequence");
            if (previous >= 0) check(sequence == previous + 1, "rotated events not contiguous");
            previous = sequence;
            ++retained;
        }
    }
    check(previous == 29 && retained < 30, "newest rotation data absent");
    setenv("LOG_STDERR", "1", 1);
    configureLoggerFromEnv();
    LOG_INFO("rotation", "both sinks");
    check(jsonLines(capture.err.str()).size() == 1 && read(path).find("both sinks") != std::string::npos, "dual sink output failed");
    capture.clear();
    const auto zeroPath = (dir / "zero.log").string();
    setenv("LOG_FILE", zeroPath.c_str(), 1);
    setenv("LOG_STDERR", "0", 1);
    setenv("LOG_MAX_BYTES", "1", 1);
    setenv("LOG_BACKUP_COUNT", "0", 1);
    configureLoggerFromEnv();
    LOG_INFO("rotation", "oversized first");
    LOG_INFO("rotation", "oversized second");
    check(!fs::exists(zeroPath + ".1") && jsonLines(read(zeroPath)).size() == 1 &&
          read(zeroPath).find("oversized second") != std::string::npos, "zero backups or oversized line handling failed");
    const auto invalid = (dir / "missing" / "events.log").string();
    setenv("LOG_FILE", invalid.c_str(), 1);
    configureLoggerFromEnv();
    LOG_ERROR("rotation", "sink fallback");
    LOG_INFO("rotation", "sink fallback again");
    auto events = jsonLines(capture.err.str());
    check(events.size() == 3 && events[0]["component"] == "logger" && events[0]["level"] == "ERROR" &&
          events[0]["operation"] == "open" && events[1]["msg"] == "sink fallback" &&
          events[2]["msg"] == "sink fallback again", "file outage must report once and keep both events");
    capture.clear();
    fs::create_directories(dir / "missing");
    LOG_INFO("rotation", "back to file");
    events = jsonLines(capture.err.str());
    check(events.size() == 1 && events[0]["msg"] == "log file recovered" &&
          jsonLines(read(invalid)).at(0)["msg"] == "back to file", "file recovery failed");
    capture.clear();
    setenv("LOG_BACKUP_COUNT", "1", 1);
    configureLoggerFromEnv();
    fs::create_directories(invalid + ".1/blocked");
    LOG_INFO("rotation", "rotation fallback");
    events = jsonLines(capture.err.str());
    check(events.size() == 2 && events[0]["operation"] == "rotate" && events[1]["msg"] == "rotation fallback",
          "rotation failure did not reach stderr");
    unsetenv("LOG_FILE");
    configureLoggerFromEnv();
}
void whisperLogging(Capture& capture, const fs::path& dir) {
    capture.clear();
    WhisperLogScope logs;
    ScopedLogContext call("fixture-call");
    WhisperConfig cfg;
    cfg.modelPath = (dir / "missing-fixture-http-secret.bin").string();
    try { transcribePcm({1.f}, cfg); }
    catch (const std::runtime_error&) {}
    auto events = jsonLines(capture.err.str());
    check(events.size() == 1 && events[0]["component"] == "whisper" && events[0]["level"] == "ERROR" &&
          events[0]["call_id"] == "fixture-call" && capture.err.str().find("fixture-http-secret") == std::string::npos,
          "Whisper native logs bypassed filtering, context or redaction");
}
void decoderLogging(Capture& capture, const fs::path& dir) {
#ifdef _WIN32
    (void)capture;
    (void)dir;
    return;
#else
    capture.clear();
    const auto probe = dir / "ffprobe";
    std::ofstream(probe) << R"(#!/bin/sh
echo 'fixture-http-secret' >&2
printf '%150000s' x >&2
printf '{"streams":[{"channels":2}]}'
)";
    fs::permissions(probe, fs::perms::owner_all);
    const auto original = std::getenv("PATH");
    const auto path = original ? std::optional<std::string>(original) : std::nullopt;
    setenv("PATH", dir.string().c_str(), 1);
    const auto channels = probeChannelCount(dir / "audio.wav");
    if (path) setenv("PATH", path->c_str(), 1);
    else unsetenv("PATH");
    auto events = jsonLines(capture.err.str());
    check(channels == 2 && events.size() == 1 && events[0]["component"] == "ffprobe" &&
          events[0]["truncated"] == true && events[0]["exit_code"] == 0 &&
          events[0].at("detail").get<std::string>().size() <= 4096 &&
          capture.err.str().find("fixture-http-secret") == std::string::npos,
          "decoder diagnostics must be drained separately, bounded and redacted");
#endif
}
// Exercise the real HTTP parser, routing, exception handler and response writer
// without requiring a listening socket or a database.
class MemoryServer : public httplib::Server {
  public:
    httplib::Response requestForTest(const std::string& path, const httplib::Headers& headers = {}, const std::string& body = {}) {
        std::string request = (body.empty() ? "GET " : "POST ") + path + " HTTP/1.1\r\nHost: localhost\r\n";
        if (!body.empty()) request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        for (const auto& [name, value] : headers) request += name + ": " + value + "\r\n";
        request += "\r\n" + body;
        httplib::detail::BufferStream stream;
        stream.write(request.data(), request.size());
        bool closed = false;
        check(process_request(stream, "127.0.0.1", 1234, "127.0.0.1", 8080, false, closed, nullptr), "in-memory HTTP processing failed");
        const auto response = stream.get_buffer().substr(request.size());
        const auto bodyStart = response.find("\r\n\r\n");
        check(bodyStart != std::string::npos, "invalid HTTP response framing");
        httplib::Response result;
        std::istringstream input(response.substr(0, bodyStart));
        std::string line, version;
        std::getline(input, line);
        std::istringstream status(line);
        status >> version >> result.status;
        while (std::getline(input, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto colon = line.find(':');
            if (colon != std::string::npos) result.set_header(line.substr(0, colon), line.substr(colon + 2));
        }
        result.body = response.substr(bodyStart + 4);
        return result;
    }
    httplib::Response get(const std::string& path, const httplib::Headers& headers = {}) {
        return requestForTest(path, headers);
    }
};
void httpTracing(Capture& capture) {
    capture.clear();
    MemoryServer server;
    configureHttp(server, [](const auto&, const auto&, const auto&, unsigned, unsigned,
                             const auto&) {
        LOG_INFO("handler", "inside request");
        return Json::array();
    });
    server.Get("/throw", [](const auto&, auto&) { throw std::runtime_error("Authorization: Bearer unknown-error-token"); });
    ScopedLogContext outer("outer-call", "outer-task", "outer-request");
    const auto first = server.get("/api/v1/calls?private=never-log-query", {{"X-Request-Id", "trace-first"}, {"Authorization", "Bearer fixture-http-secret"}});
    check(first.status == 200 && first.get_header_value("X-Request-Id") == "trace-first" && Json::parse(first.body) == Json{{"calls", Json::array()}}, "request ID propagation changed HTTP response");
    check(currentLogContext().request_id == "outer-request", "HTTP request context was not restored");
    const auto second = server.get("/api/v1/calls", {{"X-API-Key", "fixture-http-secret"}});
    check(second.status == 200 && !second.get_header_value("X-Request-Id").empty() && second.get_header_value("X-Request-Id") != "trace-first", "request ID generation failed");
    const auto denied = server.get("/api/v1/calls", {{"X-Request-Id", "trace-denied"}, {"Authorization", "Bearer unknown-authorization"}, {"X-API-Key", "unknown-api-key"}});
    check(denied.status == 401 && denied.get_header_value("X-Request-Id") == "trace-denied", "auth failure tracing failed");
    const auto missing = server.get("/missing", {{"X-Request-Id", "trace-missing"}});
    check(missing.status == 404 && missing.get_header_value("X-Request-Id") == "trace-missing", "404 tracing failed");
    const auto invalid = server.get("/health", {{"X-Request-Id", "invalid id with spaces"}});
    check(invalid.status == 200 && !invalid.get_header_value("X-Request-Id").empty() && invalid.get_header_value("X-Request-Id") != "invalid id with spaces", "unsafe request ID propagated");
    const auto failure = server.get("/throw", {{"X-Request-Id", "trace-error"}});
    check(failure.status == 500 && failure.get_header_value("X-Request-Id") == "trace-error" && Json::parse(failure.body) == Json{{"error", "database or service failure"}}, "exception response changed");
    auto events = jsonLines(capture.err.str());
    int access = 0, handler = 0, errors = 0;
    for (const auto& event : events) {
        if (event["component"] == "handler") {
            ++handler;
            check(event.contains("request_id"), "handler context missing request ID");
        } else if (event["component"] == "http" && event.contains("status")) {
            ++access;
            check(event.contains("request_id") && event.contains("method") && event.contains("path") &&
                  event.contains("latency_ms") && event.contains("remote_addr"), "HTTP access metadata missing");
        } else if (event["component"] == "http" && event["level"] == "ERROR") {
            ++errors;
            check(event["request_id"] == "trace-error", "exception context absent");
        }
    }
    check(access == 6 && handler == 2 && errors == 1, "incorrect HTTP trace event count");
    for (auto forbidden : {"never-log-query", "fixture-http-secret", "unknown-authorization", "unknown-api-key", "unknown-error-token"})
        check(capture.err.str().find(forbidden) == std::string::npos, "HTTP secret leaked");
    capture.clear();
    const auto rejected = server.requestForTest("/api/v1/recordings/ready",
        {{"X-Request-Id", "trace-submit"}, {"X-API-Key", "fixture-http-secret"}},
        R"({"call_id":"call-submit","audio_path":"invalid.unsupported"})");
    events = jsonLines(capture.err.str());
    check(rejected.status == 400 && events.size() == 1 && events[0]["call_id"] == "call-submit" &&
          events[0]["request_id"] == "trace-submit" && currentLogContext().call_id == "outer-call",
          "recording request must correlate the call and request and restore the previous context");
}

} // namespace
int main() {
    try {
        Environment environment;
        const auto dir = fs::temp_directory_path() / ("voice-risk-logger-" + std::to_string(getpid()));
        fs::create_directories(dir);
        struct Cleanup { fs::path dir; ~Cleanup() { fs::remove_all(dir); } } cleanup{dir};
        {
            Capture capture;
            formattingAndContext(capture);
            concurrent(capture);
            redaction(capture);
            rotation(capture, dir);
            whisperLogging(capture, dir);
            decoderLogging(capture, dir);
            httpTracing(capture);
            check(capture.out.str().empty(), "logger wrote to stdout");
        }
        std::cout << "logger tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "logger test failure: " << e.what() << '\n';
        return 1;
    }
}
