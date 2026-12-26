#include "http.h"
#include "platform_compat.h"
#include "audio_path_safety.h"
#include "logger.h"
#include <openssl/rand.h>
#include <atomic>
#include <iomanip>
#include <sstream>
#include "env_utils.h"
#include "pipeline.h"
#include <httplib.h>
#include <openssl/crypto.h>
#include <openssl/sha.h>
#include <array>
#include <charconv>
#include <algorithm>
#include <string_view>
#include <strings.h>
#include <csignal>
#include <thread>

namespace vr {
namespace {
std::string requestId(const httplib::Request& req) {
    auto id = req.get_header_value("X-Request-Id");
    if (!id.empty() && id.size() <= 128 && std::all_of(id.begin(), id.end(), [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
    })) return id;
    std::array<unsigned char, 16> bytes{};
    if (RAND_bytes(bytes.data(), bytes.size()) == 1) {
        std::ostringstream out;
        for (auto byte : bytes) out << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
        return out.str();
    }
    static std::atomic<uint64_t> sequence{0};
    return "req-" + std::to_string(LogClock::now().time_since_epoch().count()) + "-" + std::to_string(sequence++);
}
struct RequestTrace {
    std::string id;
    LogClock::time_point start = LogClock::now();
    ScopedLogContext context;
    // Keep the call ID until the access event, including for rejected submissions.
    std::optional<ScopedLogContext> call;
    explicit RequestTrace(std::string value) : id(std::move(value)), context(LogContext{{}, {}, id}) {}
};
std::unique_ptr<RequestTrace>& activeRequest() {
    // Initialize logger TLS first so any unfinished scope is destroyed before
    // its underlying context when an HTTP worker exits.
    (void)currentLogContext();
    thread_local std::unique_ptr<RequestTrace> trace;
    return trace;
}
void reply(httplib::Response &res, int status, const Json &data) {
    res.status = status;
    res.set_content(data.dump(), "application/json; charset=utf-8");
}
unsigned number(const httplib::Request &req, const char *key, unsigned fallback) {
    if (!req.has_param(key))
        return fallback;
    auto s = req.get_param_value(key);
    unsigned value = 0;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument(std::string("invalid ") + key);
    return value;
}

using ApiKeyDigest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;
ApiKeyDigest apiKeyDigest(std::string_view key) {
    ApiKeyDigest digest;
    if (!SHA256(reinterpret_cast<const unsigned char *>(key.data()), key.size(), digest.data()))
        throw std::runtime_error("cannot hash API key");
    return digest;
}

bool authorized(const httplib::Request &req, const ApiKeyDigest &expected) {
    auto matches = [&](std::string_view key) {
        // Compare fixed-size digests so the comparison does not reveal the configured key length.
        const auto digest = apiKeyDigest(key);
        return CRYPTO_memcmp(digest.data(), expected.data(), digest.size()) == 0;
    };
    const auto auth = req.get_header_value("Authorization");
    constexpr std::string_view prefix = "Bearer ";
    if (auth.size() > prefix.size() && platform::strnicmp(auth.data(), prefix.data(), prefix.size()) == 0) {
        auto start = auth.find_first_not_of(' ', prefix.size());
        if (start != std::string::npos && matches(std::string_view(auth).substr(start)))
            return true;
    }
    const auto key = req.get_header_value("X-API-Key");
    return !key.empty() && matches(key);
}

void validateAudioPath(std::string_view path) {
    if (std::any_of(path.begin(), path.end(), [](unsigned char c) {
            return c < 0x20 || c == 0x7f || c == '#' || c == '?';
        }))
        throw std::invalid_argument("invalid recording path");
    std::error_code ec;
    if (!isObjectUri(path) && !path.empty() &&
        (isAbsoluteAudioPath(path) || std::filesystem::is_regular_file(std::filesystem::path(path), ec)) &&
        !allowedLocalAudio(std::filesystem::path(path)))
        throw std::invalid_argument("invalid recording path");
    for (;;) {
        const auto separator = path.find_first_of("/\\");
        const auto seg = path.substr(0, separator);
        if (seg == ".." || seg == ".")
            throw std::invalid_argument("invalid recording path");
        if (separator == std::string_view::npos)
            break;
        path.remove_prefix(separator + 1);
    }
}

std::string escapePromLabel(const std::string &v) {
    std::string out;
    out.reserve(v.size());
    for (char c : v) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}
static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> httpStopRequested{false};
void requestHttpStop(int) { httpStopRequested.store(true, std::memory_order_relaxed); }
struct HttpSignals {
#ifdef _WIN32
    void (*previousInt)(int) = SIG_DFL;
    void (*previousTerm)(int) = SIG_DFL;
    HttpSignals() {
        httpStopRequested.store(false, std::memory_order_relaxed);
        previousInt = std::signal(SIGINT, requestHttpStop);
        if (previousInt == SIG_ERR)
            throw std::runtime_error("cannot install HTTP signal handler");
        previousTerm = std::signal(SIGTERM, requestHttpStop);
        if (previousTerm == SIG_ERR) {
            std::signal(SIGINT, previousInt);
            throw std::runtime_error("cannot install HTTP signal handler");
        }
    }
    ~HttpSignals() {
        std::signal(SIGINT, previousInt);
        std::signal(SIGTERM, previousTerm);
    }
#else
    struct sigaction previousInt{}, previousTerm{};
    HttpSignals() {
        httpStopRequested.store(false, std::memory_order_relaxed);
        struct sigaction action{};
        action.sa_handler = requestHttpStop;
        sigemptyset(&action.sa_mask);
        if (sigaction(SIGINT, &action, &previousInt) != 0)
            throw std::runtime_error("cannot install HTTP signal handler");
        if (sigaction(SIGTERM, &action, &previousTerm) != 0) {
            sigaction(SIGINT, &previousInt, nullptr);
            throw std::runtime_error("cannot install HTTP signal handler");
        }
    }
    ~HttpSignals() {
        sigaction(SIGINT, &previousInt, nullptr);
        sigaction(SIGTERM, &previousTerm, nullptr);
    }
#endif
};
} // namespace
void configureHttp(httplib::Server &server, CallsQuery queryCalls) {
    server.set_payload_max_length(64 * 1024);
    server.set_read_timeout(15, 0);
    server.set_write_timeout(30, 0);
    server.set_keep_alive_timeout(10);
    const auto key = env::envOrDef("HTTP_API_KEY", "");
    const bool allowUnauth = env::envFlag("HTTP_ALLOW_UNAUTHENTICATED", false);
    const auto expected = key.empty() ? std::optional<ApiKeyDigest>{} : apiKeyDigest(key);
    if (!expected && !allowUnauth) {
        LOG_WARN("http", "HTTP_API_KEY is empty and HTTP_ALLOW_UNAUTHENTICATED!=1; /api/v1/* requests will be rejected with 401");
    }
    server.set_pre_routing_handler([expected, allowUnauth](const auto &req, auto &res) {
        auto& requestTrace = activeRequest();
        requestTrace.reset();
        requestTrace = std::make_unique<RequestTrace>(requestId(req));
        res.set_header("X-Request-Id", requestTrace->id);
        if (!req.path.starts_with("/api/v1/"))
            return httplib::Server::HandlerResponse::Unhandled;
        if (!expected) {
            if (allowUnauth)
                return httplib::Server::HandlerResponse::Unhandled;
        } else if (authorized(req, *expected)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        res.set_header("WWW-Authenticate", "Bearer");
        res.set_header("Connection", "close");
        reply(res, 401, {{"error", "unauthorized"}});
        return httplib::Server::HandlerResponse::Handled;
    });
    // Runs for routing errors and rejected authentication too. Finish the scope
    // before the worker serves another request on the same keep-alive socket.
    server.set_post_routing_handler([](const auto& req, auto& res) {
        auto& requestTrace = activeRequest();
        if (!requestTrace) requestTrace = std::make_unique<RequestTrace>(requestId(req));
        res.set_header("X-Request-Id", requestTrace->id);
        logEvent(res.status >= 500 ? LogLevel::ERROR : res.status >= 400 ? LogLevel::WARN : LogLevel::INFO,
            "http", "HTTP request completed", {{"method", req.method}, {"path", logSafePath(req.path)},
            {"status", res.status}, {"latency_ms", elapsedMs(requestTrace->start)}, {"remote_addr", req.remote_addr}});
        requestTrace.reset();
    });
    server.set_exception_handler([](const auto &, auto &res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const Json::exception &) {
            reply(res, 400, {{"error", "invalid JSON or field type"}});
        } catch (const std::invalid_argument &e) {
            reply(res, 400, {{"error", e.what()}});
        } catch (const std::domain_error &e) {
            reply(res, 409, {{"error", e.what()}});
        } catch (const std::exception &e) {
            LOG_ERROR("http", std::string("HTTP request failed: ") + e.what());
            reply(res, 500, {{"error", "database or service failure"}});
        }
    });
    server.Get("/health", [](const auto &, auto &res) { reply(res, 200, {{"status", "ok"}}); });
    server.Post("/api/v1/recordings/ready", [](const auto &req, auto &res) {
        auto body = Json::parse(req.body);
        Recording rec;
        rec.call = body.at("call_id").template get<std::string>();
        if (!rec.call.empty() && rec.call.size() <= 128)
            activeRequest()->call.emplace(rec.call);
        rec.path = body.value("audio_path", "");
        auto objectKey = body.value("audio_object_key", "");
        validateAudioPath(rec.path);
        validateAudioPath(objectKey);
        if (rec.path.empty())
            rec.path = std::move(objectKey);
        if (!supportedAudio(rec.path))
            throw std::invalid_argument("missing or unsupported recording path");
        rec.caller = body.value("caller_number", "");
        rec.callee = body.value("callee_number", "");
        if (body.contains("call_time_epoch") && !body.at("call_time_epoch").is_number_integer())
            throw std::invalid_argument("call_time_epoch must be an integer");
        rec.time = body.value("call_time_epoch", int64_t(0));
        bool added = Store().enqueue(rec);
        reply(res, added ? 202 : 200, {{"call_id", rec.call}, {"enqueued", added}});
    });
    server.Get("/api/v1/calls", [queryCalls = std::move(queryCalls)](const auto &req, auto &res) {
        const auto limit = number(req, "limit", 100);
        if (limit == 0 || limit > 500)
            throw std::invalid_argument("invalid limit");
        const auto offset = number(req, "offset", 0);
        if (offset > 10000)
            throw std::invalid_argument("offset exceeds maximum (10000)");
        auto calls = queryCalls(req.get_param_value("caller_number"), req.get_param_value("callee_number"),
                                req.get_param_value("call_id"), limit, offset,
                                req.get_param_value("customer_type"));
        reply(res, 200, {{"calls", std::move(calls)}});
    });
    server.Get(R"(/api/v1/calls/([^/]+)/transcript)", [](const auto &req, auto &res) {
        const auto callId = req.matches[1].str();
        if (callId.empty() || callId.size() > 128 || callId.find('\0') != std::string::npos)
            throw std::invalid_argument("invalid call_id");
        if (auto &trace = activeRequest()) trace->call.emplace(callId);
        const auto tid = req.get_param_value("transcript_id");
        if (!tid.empty() && (tid.size() > 64 || tid.find('\0') != std::string::npos))
            throw std::invalid_argument("invalid transcript_id");
        auto t = Store().transcript(callId, tid);
        if (!t) {
            reply(res, 404, {{"error", "transcript not found"}});
            return;
        }
        t->data.update(
            Json{{"transcript_id", t->id}, {"caller_number", t->caller}, {"callee_number", t->callee}});
        reply(res, 200, t->data);
    });
    server.Get("/api/v1/metrics", [](const auto &req, auto &res) {
        const auto m = Store().metrics();
        if (req.get_param_value("format") == "json") {
            reply(res, 200, m);
            return;
        }
        std::string body;
        body += "# HELP voice_risk_offline_tasks Offline task count by status\n";
        body += "# TYPE voice_risk_offline_tasks gauge\n";
        for (const auto &[k, v] : m.at("offline_tasks").items())
            body += "voice_risk_offline_tasks{status=\"" + escapePromLabel(k) + "\"} " + v.dump() + "\n";
        body += "# HELP voice_risk_call_labels_latest Latest call labels by customer_type\n";
        body += "# TYPE voice_risk_call_labels_latest gauge\n";
        for (const auto &[k, v] : m.at("call_labels_latest").items())
            body += "voice_risk_call_labels_latest{customer_type=\"" + escapePromLabel(k) + "\"} " + v.dump() + "\n";
        body += "# HELP voice_risk_call_transcripts_total Distinct transcribed calls\n";
        body += "# TYPE voice_risk_call_transcripts_total gauge\n";
        body += "voice_risk_call_transcripts_total " + m.at("call_transcripts_total").dump() + "\n";
        res.status = 200;
        res.set_content(body, "text/plain; version=0.0.4; charset=utf-8");
    });
}

void serveHttp() {
    HttpSignals signals;
    httplib::Server server;
    configureHttp(server, [](const auto &caller, const auto &callee, const auto &call, unsigned limit, unsigned offset,
                             const auto &customerType) {
        return Store().calls(caller, callee, call, limit, offset, customerType);
    });
    // The signal handler only sets a flag. stop() and logging run on a normal
    // thread, and listen_after_bind() drains the HTTP worker pool before return.
    if (!server.bind_to_port(env::envOrDef("HTTP_HOST", "127.0.0.1"),
                             std::stoi(env::envOrDef("HTTP_PORT", "18090"))))
        throw std::runtime_error("HTTP listen failed");
    std::jthread shutdown([&](std::stop_token stop) {
        while (!stop.stop_requested()) {
            if (httpStopRequested.load(std::memory_order_relaxed) && server.is_running()) {
                LOG_INFO("http", "HTTP shutdown requested");
                server.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });
    LOG_INFO_KV("http", "HTTP server starting", {{"mode", "http"}});
    if (!server.listen_after_bind())
        throw std::runtime_error("HTTP listen failed");
    LOG_INFO_KV("http", "HTTP server stopped", {{"mode", "http"}});
}
} // namespace vr
