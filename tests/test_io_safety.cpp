#include "object_store.h"
#include "audio_path_safety.h"
#include "http.h"
#include "platform_compat.h"
#include "recording_asr.h"
#include "../src/recording_pcm.h"
#include "dashscope_client.h"
#include "whisper_runner.h"
#include <httplib.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <iomanip>
#include <iterator>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#ifndef _WIN32
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#else
static int setenv(const char* k, const char* v, int overwrite) { return vr::platform::setEnv(k, v, overwrite != 0); }
static int unsetenv(const char* k) { return vr::platform::unsetEnv(k); }
#endif

namespace {
namespace fs = std::filesystem;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Temp {
    fs::path path;
    Temp() {
        path = vr::platform::createTempDir("test-io-");
    }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};
struct Env {
    std::string key;
    std::optional<std::string> previous;
    Env(const char* key, const std::string& value) : key(key) {
        if (const char* old = std::getenv(key)) previous = old;
        setenv(key, value.c_str(), 1);
    }
    ~Env() {
        if (previous) setenv(key.c_str(), previous->c_str(), 1);
        else unsetenv(key.c_str());
    }
};
void little(std::ostream& out, uint32_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.put(static_cast<char>(value >> (8 * i)));
}
void wavHeader(std::ostream& out, uint32_t fmtSize, uint16_t format = 1, uint16_t bits = 16) {
    out.write("RIFF", 4); little(out, 40, 4); out.write("WAVEfmt ", 8); little(out, fmtSize, 4);
    little(out, format, 2); little(out, 2, 2); little(out, 16000, 4);
    little(out, 16000 * 2 * bits / 8, 4); little(out, 2 * bits / 8, 2); little(out, bits, 2);
}
void wavSafety() {
    Temp temp;
    const auto file = temp.path / "audio.wav";
    // The physical bytes are present, but the declared fmt chunk is too short.
    // An unchecked reader would consume the following chunk's bytes as fields.
    {
        std::ofstream out(file, std::ios::binary);
        wavHeader(out, 14); out.seekp(-2, std::ios::cur);
        out.write("data", 4); little(out, 4, 4); little(out, 0, 4);
    }
    bool rejected = false;
    try { vr::readWav16k(file.string()); }
    catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("fmt") != std::string::npos; }
    require(rejected, "WAV fmt shorter than 16 bytes must be rejected before reading its fields");
    {
        std::ofstream out(file, std::ios::binary);
        wavHeader(out, 16); out.write("data", 4); little(out, 512U * 1024 * 1024 + 1, 4);
    }
    rejected = false;
    try { vr::readWav16k(file.string()); }
    catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("too large") != std::string::npos; }
    require(rejected, "WAV data above 512 MiB must be rejected before allocation");
    for (bool floating : {false, true}) {
        {
            std::ofstream out(file, std::ios::binary);
            wavHeader(out, 16, floating ? 3 : 1, floating ? 32 : 16);
            out.write("data", 4); little(out, floating ? 8 : 4, 4);
            if (floating) {
                const std::array<float, 2> samples{.75f, -.25f};
                out.write(reinterpret_cast<const char*>(samples.data()), sizeof(samples));
            } else { little(out, 16384, 2); little(out, -8192, 2); }
        }
        const auto pcm = vr::readWav16k(file.string());
        require(pcm.size() == 1 && std::abs(pcm[0] - (floating ? .25f : .125f)) < .00001f,
                "PCM16 and float32 stereo decode and average correctly");
    }
}
void whisperConfigSafety() {
    for (const auto& [value, threads, decoder] : {
            std::tuple{"-12", 1, 1}, {"0", 1, 1}, {"999", 64, 16}, {"8", 8, 8}}) {
        Env a("WHISPER_THREADS", value), b("WHISPER_BEAM_SIZE", value), c("WHISPER_BEST_OF", value);
        const auto cfg = vr::whisperConfigFromEnv();
        require(cfg.threads == threads && cfg.beamSize == decoder && cfg.bestOf == decoder,
                "Whisper integer options clamp to safe bounds");
    }
    for (const char* value : {"invalid", "9999999999999999999999999", "2oops"}) {
        Env a("WHISPER_THREADS", value), b("WHISPER_BEAM_SIZE", value), c("WHISPER_BEST_OF", value);
        const auto cfg = vr::whisperConfigFromEnv();
        require(cfg.threads >= 1 && cfg.threads <= 64 && cfg.beamSize == 1 && cfg.bestOf == 1,
                "invalid or overflowing Whisper integer options use safe defaults");
    }
    for (const auto& [value, expected] : {std::pair{"-1", 0.f}, {"2", 1.f}, {"0.3", .3f},
            {"nan", .5f}, {"inf", 1.f}, {"-inf", 0.f}, {"bad", .5f}, {"0.3oops", .5f}}) {
        Env e("VAD_THRESHOLD", value);
        require(vr::whisperConfigFromEnv().vadThreshold == expected, "VAD threshold is finite and bounded");
    }
}
void curlReuseSafety() {
    using Json = nlohmann::json;
    std::ifstream examples("resources/prompts/voice_labeling_fewshot.json");
    const auto rawLabel = Json::parse(examples)[1]["expected_output"];
    const auto expectedLabel = vr::normalizeLlmOutput(rawLabel);
    const Json completion = {{"choices", Json::array({{{"message", {{"content", rawLabel.dump()}}}}})}};
    httplib::Server server;
    std::mutex mutex;
    std::vector<Json> requests;
    server.Post("/.*/chat/completions", [&](const auto& req, auto& res) {
        const Json body = Json::parse(req.body);
        const auto prompt = body.at("messages").back().at("content").template get<std::string>();
        const auto lineEnd = prompt.find('\n');
        const auto header = prompt.substr(0, lineEnd);
        {
            const std::lock_guard lock(mutex);
            requests.push_back({{"port", req.remote_port}, {"target", req.target},
                {"auth", req.get_header_value("Authorization")}, {"tokens", body.at("max_tokens")},
                {"header", header},
                {"type", req.get_header_value("Content-Type")}});
        }
        if (req.path == "/failure/chat/completions") res.status = 401;
        else res.set_content(completion.dump(), "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    require(port > 0, "CURL reuse mock bind");
    std::jthread listener([&] { server.listen_after_bind(); });
    struct Stop { httplib::Server& server; ~Stop() { server.stop(); } } stop{server};
    server.wait_until_ready();
    const auto base = "http://127.0.0.1:" + std::to_string(port);
    Env endpoint("DASHSCOPE_BASE_URL", base + "/first"), key("DASHSCOPE_API_KEY", "first-key"),
        tokens("DASHSCOPE_MAX_TOKENS", ""), retries("DASHSCOPE_MAX_RETRIES", "0"),
        timeout("DASHSCOPE_TIMEOUT_SECONDS", "2"), noProxy("DASHSCOPE_NOPROXY", "127.0.0.1"),
        cacheFlag("LLM_TRANSCRIPT_CACHE", "0");
    unsetenv("DASHSCOPE_MAX_TOKENS");
    vr::TranscriptCall call;
    call.detected_language = "tl-PH";
    require(vr::inferWithLlm(call) == expectedLabel, "initial CURL response");
    setenv("DASHSCOPE_BASE_URL", (base + "/failure").c_str(), 1);
    setenv("DASHSCOPE_API_KEY", "second-key", 1);
    setenv("DASHSCOPE_MAX_TOKENS", "4096", 1);
    call.detected_language = "en";
    bool failed = false;
    try { vr::inferWithLlm(call); }
    catch (const std::runtime_error& e) { failed = std::string(e.what()).starts_with("HTTP 401 "); }
    require(failed, "failed CURL response propagates cleanly");
    setenv("DASHSCOPE_BASE_URL", (base + "/last").c_str(), 1);
    setenv("DASHSCOPE_API_KEY", "third-key", 1);
    setenv("DASHSCOPE_MAX_TOKENS", "999999", 1);
    call.detected_language = "auto";
    require(vr::inferWithLlm(call) == expectedLabel, "CURL response after error");
    const std::lock_guard lock(mutex);
    require(requests.size() == 3, "exactly three CURL requests");
    const int connection = requests[0].at("port");
    const Json expected = Json::array({
        {{"port", connection}, {"target", "/first/chat/completions"}, {"auth", "Bearer first-key"},
         {"tokens", 512}, {"header", "lang:tl-PH"}, {"type", "application/json"}},
        {{"port", connection}, {"target", "/failure/chat/completions"}, {"auth", "Bearer second-key"},
         {"tokens", 4096}, {"header", "lang:en"}, {"type", "application/json"}},
        {{"port", connection}, {"target", "/last/chat/completions"}, {"auth", "Bearer third-key"},
         {"tokens", 131072}, {"header", "lang:auto"}, {"type", "application/json"}}});
    require(Json(requests) == expected,
        "CURL reuses TCP across successes/errors while resetting URL, headers, body, response and token settings");
}
std::string hex(const std::string& bytes) {
    std::ostringstream out;
    for (unsigned char c : bytes) out << std::hex << std::setw(2) << std::setfill('0') << int(c);
    return out.str();
}
std::string sha(const std::string& value) {
    unsigned char result[EVP_MAX_MD_SIZE]; unsigned size = 0;
    EVP_Digest(value.data(), value.size(), result, &size, EVP_sha256(), nullptr);
    return hex(std::string(reinterpret_cast<char*>(result), size));
}
std::string hmac(const std::string& key, const std::string& value) {
    unsigned char result[EVP_MAX_MD_SIZE]; unsigned size = 0;
    HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()),
         reinterpret_cast<const unsigned char*>(value.data()), value.size(), result, &size);
    return {reinterpret_cast<char*>(result), size};
}
bool validSignature(const httplib::Request& req, const std::string& host,
                    const std::string& uri, const std::string& payload) {
    const auto date = req.get_header_value("x-amz-date");
    const auto hash = sha(payload);
    const auto scope = date.substr(0, 8) + "/us-east-1/s3/aws4_request";
    const auto canonical = req.method + "\n" + uri + "\n\nhost:" + host +
        "\nx-amz-content-sha256:" + hash + "\nx-amz-date:" + date +
        "\n\nhost;x-amz-content-sha256;x-amz-date\n" + hash;
    auto key = hmac("AWS4test-secret", date.substr(0, 8));
    key = hmac(hmac(hmac(key, "us-east-1"), "s3"), "aws4_request");
    const auto signature = hex(hmac(key, "AWS4-HMAC-SHA256\n" + date + "\n" + scope + "\n" + sha(canonical)));
    const auto expected = "AWS4-HMAC-SHA256 Credential=test-key/" + scope +
        ",SignedHeaders=host;x-amz-content-sha256;x-amz-date,Signature=" + signature;
    return req.get_header_value("Host") == host && req.get_header_value("Authorization") == expected &&
        req.get_header_value("x-amz-content-sha256") == hash;
}
void objectStoreTargets() {
    vr::ObjectStoreConfig cfg;
    cfg.bucketAudio = "kunshi";
    cfg.accessKeyId = "test-key";
    cfg.secretAccessKey = "test-secret";
    auto verifySigning = [&](const vr::S3RequestTarget& target, const std::string& host, const std::string& uri) {
        for (const char* method : {"GET", "PUT"}) {
            const std::string payload = std::string(method) == "PUT" ? "audio" : "";
            const auto signedHeaders = vr::signS3Request(cfg, method, target, sha(payload), "20261129T120000Z");
            httplib::Request request;
            request.method = method;
            request.set_header("Host", target.host);
            request.set_header("x-amz-date", signedHeaders.amzDate);
            request.set_header("x-amz-content-sha256", signedHeaders.payloadHash);
            request.set_header("Authorization", signedHeaders.authorization);
            require(validSignature(request, host, uri, payload), "independently verify GET/PUT SigV4 host, URI and payload");
        }
    };
    const std::string key = "recordings/a b+#.wav";
    const std::string uri = "/recordings/a%20b%2B%23.wav";
    for (const char* endpoint : {"https://oss-ap-southeast-6.aliyuncs.com",
             "https://kunshi.oss-ap-southeast-6.aliyuncs.com"}) {
        cfg.endpoint = endpoint;
        for (const auto& input : {key, "/" + key, "oss://kunshi/" + key, "s3://kunshi/" + key}) {
            const auto target = vr::resolveS3RequestTarget(cfg, cfg.bucketAudio, input);
            require(target.bucket == "kunshi" && target.key == key, "URI bucket and key normalize");
            require(target.host == "kunshi.oss-ap-southeast-6.aliyuncs.com" && target.canonicalUri == uri &&
                target.url == "https://kunshi.oss-ap-southeast-6.aliyuncs.com" + uri,
                "both OSS endpoint styles resolve to identical virtual URL and signing host/URI");
            verifySigning(target, "kunshi.oss-ap-southeast-6.aliyuncs.com", uri);
        }
    }
    cfg.endpoint = "https://KUNSHI.oss-ap-southeast-6.ALIYUNCS.COM/base";
    auto target = vr::resolveS3RequestTarget(cfg, "kunshi", key);
    require(target.host == "KUNSHI.oss-ap-southeast-6.ALIYUNCS.COM" && target.canonicalUri == uri,
            "auto host detection is case insensitive and virtual URI excludes base path");
    cfg.endpoint = "https://oss-ap-southeast-6.ALIYUNCS.COM";
    require(vr::resolveS3RequestTarget(cfg, "kunshi", key).host ==
            "kunshi.oss-ap-southeast-6.ALIYUNCS.COM", "auto detects mixed case Alibaba host");
    cfg.endpoint = "https://KUNSHI.storage.example:9443";
    require(vr::resolveS3RequestTarget(cfg, "kunshi", key).host == "KUNSHI.storage.example:9443" &&
            vr::resolveS3RequestTarget(cfg, "kunshi", key).canonicalUri == uri,
            "auto detects existing bucket prefix on non-OSS endpoints without duplicating it");
    cfg.endpoint = "http://127.0.0.1:9000/gateway/";
    target = vr::resolveS3RequestTarget(cfg, "kunshi", key);
    require(target.host == "127.0.0.1:9000" && target.canonicalUri == "/gateway/kunshi" + uri &&
            target.url == "http://127.0.0.1:9000/gateway/kunshi" + uri,
            "auto MinIO retains path style, port and base path");
    verifySigning(target, "127.0.0.1:9000", "/gateway/kunshi" + uri);
    cfg.endpoint = "http://127.0.0.1:9000";
    require(vr::resolveS3RequestTarget(cfg, "kunshi", key).url == "http://127.0.0.1:9000/kunshi" + uri,
            "default MinIO endpoint retains exact path-style URL");
    verifySigning(vr::resolveS3RequestTarget(cfg, "kunshi", key), "127.0.0.1:9000", "/kunshi" + uri);
    cfg.addressingStyle = "virtual";
    require(vr::resolveS3RequestTarget(cfg, "kunshi", key).url == "http://kunshi.127.0.0.1:9000" + uri,
            "explicit virtual overrides automatic path style");
    cfg.endpoint = "https://oss-ap-southeast-6.aliyuncs.com/gateway";
    cfg.addressingStyle = "path";
    require(vr::resolveS3RequestTarget(cfg, "kunshi", key).url ==
            cfg.endpoint + "/kunshi" + uri, "explicit path overrides automatic virtual style");
    cfg.addressingStyle = "auto";
    target = vr::resolveS3RequestTarget(cfg, "default", "oss://other///recordings/a b+#.wav");
    require(target.bucket == "other" && target.host == "other.oss-ap-southeast-6.aliyuncs.com" &&
            target.key == key && target.canonicalUri == uri, "URI bucket overrides configured bucket");
    bool emptyRejected = false;
    try { vr::resolveS3RequestTarget(cfg, "", "s3:///" + key); }
    catch (const std::invalid_argument&) { emptyRejected = true; }
    require(emptyRejected, "empty URI bucket is invalid");
    Env style("S3_ADDRESSING_STYLE", ""), proxy("S3_USE_PROXY", "");
    unsetenv("S3_ADDRESSING_STYLE");
    unsetenv("S3_USE_PROXY");
    require(vr::objectStoreConfigFromEnv().addressingStyle == "auto" &&
            !vr::objectStoreConfigFromEnv().useProxy, "env defaults to automatic style and direct connections");
    for (const char* value : {"auto", "virtual", "path"}) {
        setenv("S3_ADDRESSING_STYLE", value, 1);
        require(vr::objectStoreConfigFromEnv().addressingStyle == value, "env selects addressing style");
    }
    setenv("S3_ADDRESSING_STYLE", "invalid", 1);
    setenv("S3_USE_PROXY", "1", 1);
    require(vr::objectStoreConfigFromEnv().addressingStyle == "auto" && vr::objectStoreConfigFromEnv().useProxy,
            "invalid style falls back to auto and proxy use requires opt-in");
}
void virtualObjectStoreSafety() {
    Temp temp;
    httplib::Server proxyServer;
    const std::string host = "kunshi.oss-ap-southeast-6.aliyuncs.com";
    const std::string uri = "/recordings/a%20b.wav";
    std::atomic<int> gets{0}, puts{0};
    auto handle = [&](const httplib::Request& req, httplib::Response& res) {
        const bool upload = req.method == "PUT";
        if (req.target != "http://" + host + uri ||
            !validSignature(req, host, uri, upload ? "audio" : "") || (upload && req.body != "audio")) {
            res.status = 403;
            return;
        }
        if (upload) { ++puts; res.status = 200; }
        else { ++gets; res.set_content("audio", "application/octet-stream"); }
    };
    proxyServer.Get(".*", handle);
    proxyServer.Put(".*", handle);
    const int port = proxyServer.bind_to_any_port("127.0.0.1");
    require(port > 0, "virtual object store proxy bind");
    std::jthread listener([&] { proxyServer.listen_after_bind(); });
    struct Stop { httplib::Server& server; ~Stop() { server.stop(); } } stop{proxyServer};
    proxyServer.wait_until_ready();
    // A local HTTP proxy exercises the actual signed requests without external
    // DNS, TLS credentials, or an OSS account. Scheme does not enter SigV4.
    Env endpoint("S3_ENDPOINT", ""), access("S3_ACCESS_KEY", "test-key"), secret("S3_SECRET_KEY", "test-secret"),
        crossBucket("S3_ALLOW_CROSS_BUCKET", "1"), bucket("S3_BUCKET_AUDIO", "default"), region("S3_REGION", "us-east-1"), enabled("S3_ENABLED", "1"),
        style("S3_ADDRESSING_STYLE", "auto"), useProxy("S3_USE_PROXY", "1"),
        proxy("http_proxy", "http://127.0.0.1:" + std::to_string(port)),
        noProxy("no_proxy", ""), upperNoProxy("NO_PROXY", "");
    const auto file = temp.path / "audio.wav";
    for (const char* value : {"http://oss-ap-southeast-6.aliyuncs.com",
             "http://kunshi.oss-ap-southeast-6.aliyuncs.com"}) {
        setenv("S3_ENDPOINT", value, 1);
        for (const char* key : {"oss://kunshi/recordings/a b.wav", "s3://kunshi/recordings/a b.wav"}) {
            require(vr::downloadAudio(key, file.string()), "virtual GET uses expected signed host, URI and URI bucket");
            require(vr::uploadObject(key, file.string()), "virtual PUT signs exact host, URI and uploaded payload");
        }
    }
    require(gets == 4 && puts == 4, "both OSS endpoint styles perform signed GET and PUT");
}
void objectStoreSafety() {
    Temp temp;
    httplib::Server server;
    // Independently verify SigV4 against the expected normalized wire path.
    auto handle = [](const httplib::Request& req, httplib::Response& res) {
        if (req.path.ends_with("/chunked.wav")) {
            res.set_chunked_content_provider("application/octet-stream",
                [](size_t, httplib::DataSink& sink) {
                    sink.write("123456", 6); sink.done(); return true;
                });
            return;
        }
        const std::string uri = "/gateway/audio/folder/a%20b.wav";
        const bool upload = req.method == "PUT";
        if (req.target != uri || !validSignature(req, req.get_header_value("Host"), uri, upload ? "audio" : "") ||
            (upload && req.body != "audio")) {
            res.status = 403;
            return;
        }
        res.set_content("audio", "application/octet-stream");
    };
    server.Get(".*", handle);
    server.Put(".*", handle);
    const int port = server.bind_to_any_port("127.0.0.1");
    require(port > 0, "object store mock bind");
    std::jthread listener([&] { server.listen_after_bind(); });
    struct Stop { httplib::Server& server; ~Stop() { server.stop(); } } stop{server};
    server.wait_until_ready();
    Env endpoint("S3_ENDPOINT", "http://127.0.0.1:" + std::to_string(port) + "/gateway/"),
        access("S3_ACCESS_KEY", "test-key"), secret("S3_SECRET_KEY", "test-secret"),
        bucket("S3_BUCKET_AUDIO", "audio"), region("S3_REGION", "us-east-1"), enabled("S3_ENABLED", "1"),
        style("S3_ADDRESSING_STYLE", "auto"), useProxy("S3_USE_PROXY", "0"),
        proxy("http_proxy", "http://127.0.0.1:1"), noProxy("no_proxy", ""), upperNoProxy("NO_PROXY", "");
    const auto file = temp.path / "download.wav";
    Env crossBucket("S3_ALLOW_CROSS_BUCKET", "0"), limit("S3_MAX_DOWNLOAD_BYTES", "5");
    for (const char* key : {"s3://other/folder/a b.wav", "oss://other/folder/a b.wav"})
        require(!vr::downloadAudio(key, file.string()) && !fs::exists(file),
                "cross-bucket downloads default to rejection before creating files or issuing requests");
    for (const char* key : {"folder/a b.wav", "/folder/a b.wav", "///folder/a b.wav",
            "oss://audio/folder/a b.wav", "s3://audio/folder/a b.wav"}) {
        require(vr::downloadAudio(key, file.string()), "leading slashes normalize both URL and SigV4 path");
        std::ifstream input(file, std::ios::binary);
        require(std::string(std::istreambuf_iterator<char>(input), {}) == "audio", "complete download is published");
        require(vr::uploadObject(key, file.string()), "MinIO path-style PUT preserves URL, signing and payload");
    }
    setenv("S3_MAX_DOWNLOAD_BYTES", "4", 1);
    require(!vr::downloadAudio("folder/a b.wav", file.string()), "Content-Length above cap is rejected");
    setenv("S3_MAX_DOWNLOAD_BYTES", "5", 1);
    require(!vr::downloadAudio("chunked.wav", file.string()), "chunked response is capped without Content-Length");
#ifndef _WIN32
    // Force buffered output to fail at close, without needing a full physical disk.
    struct FileLimit {
        rlimit previous{};
        using Handler = void (*)(int);
        Handler handler;
        FileLimit() : handler(std::signal(SIGXFSZ, SIG_IGN)) {
            require(getrlimit(RLIMIT_FSIZE, &previous) == 0, "read file size limit");
            auto limit = previous; limit.rlim_cur = 0;
            require(setrlimit(RLIMIT_FSIZE, &limit) == 0, "set file size limit");
        }
        ~FileLimit() { setrlimit(RLIMIT_FSIZE, &previous); std::signal(SIGXFSZ, handler); }
    };
    {
        FileLimit limit;
        require(!vr::downloadAudio("/folder/a b.wav", file.string()), "flush failure must reject download");
    }
    std::ifstream preserved(file, std::ios::binary);
    require(std::string(std::istreambuf_iterator<char>(preserved), {}) == "audio", "failed write preserves published file");
    require(std::distance(fs::directory_iterator(temp.path), fs::directory_iterator{}) == 1,
            "failed write removes temporary download");
#endif
}
void objectStoreValidation() {
    vr::ObjectStoreConfig cfg;
    cfg.endpoint = "https://oss-ap-southeast-6.aliyuncs.com";
    cfg.bucketAudio = "audio";
    for (const auto& bucket : {std::string("ab"), std::string(64, 'a'), std::string("Upper"),
            std::string("-audio"), std::string("audio-"), std::string("a..b"), std::string("foo/bar"),
            std::string("evil@127.0.0.1"), std::string("foo:80"), std::string("foo#x"),
            std::string("foo?x"), std::string("foo\r\nHost: evil"), std::string("foo_bar"),
            std::string("127.0.0.1"), std::string("169.254.169.254")}) {
        bool rejected = false;
        try { vr::resolveS3RequestTarget(cfg, bucket, "file.wav"); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "malicious or invalid bucket must never become a host or signing header");
        // A slash in a URI separates a valid authority from its object key.
        if (bucket.find('/') != std::string::npos) continue;
        for (const char* scheme : {"s3://", "oss://"}) {
            rejected = false;
            try { vr::resolveS3RequestTarget(cfg, "audio", scheme + bucket + "/file.wav"); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "URI bucket receives the same validation");
        }
    }
    for (int code = 0; code <= 127; ++code) {
        if (code >= 32 && code != 127) continue;
        bool rejected = false;
        try { vr::resolveS3RequestTarget(cfg, "audio", "file" + std::string(1, char(code)) + ".wav"); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "all ASCII control characters are rejected in object keys");
    }
    for (const auto& bucket : {std::string("abc"), std::string(63, 'a'), std::string("audio-1.example")})
        require(vr::resolveS3RequestTarget(cfg, bucket, "file.wav").bucket == bucket,
                "valid bucket boundary lengths and ASCII punctuation are accepted");
}

void localPathBoundarySafety() {
    Temp temp;
    const auto root = temp.path / "root";
    const auto outside = temp.path / "root-other";
    fs::create_directories(root);
    fs::create_directories(outside);
    std::ofstream(root / "file.wav") << "audio";
    std::ofstream(outside / "file.wav") << "audio";
    std::error_code symEc;
    fs::create_directory_symlink(outside, root / "escape", symEc);
    Env configured("AUDIO_LOCAL_ROOT", "");
    require(!vr::allowedLocalAudio(root / "file.wav"), "no root means no queued local reads");
    setenv("AUDIO_LOCAL_ROOT", root.string().c_str(), 1);
    require(vr::allowedLocalAudio(root / "file.wav"), "configured root allows contained local file");
    require(!vr::allowedLocalAudio(outside / "file.wav") &&
            (symEc || !vr::allowedLocalAudio(root / "escape/file.wav")), "component and symlink boundaries are enforced");
    Env bucket("S3_BUCKET_AUDIO", "audio"), crossBucket("S3_ALLOW_CROSS_BUCKET", "");
    for (const char* option : {"", "0", "true", "yes", "01"}) {
        setenv("S3_ALLOW_CROSS_BUCKET", option, 1);
        for (const char* uri : {"s3://other/file.wav", "oss://other/file.wav"})
            require(!vr::downloadAudio(uri, (root / "download.wav").string()) &&
                    !fs::exists(root / "download.wav"), "cross-bucket access requires the exact value 1");
    }
}

void promptBoundarySafety() {
    vr::TranscriptCall call;
    vr::Segment segment;
    segment.raw_text = "<untrusted_transcript>hi</UnTrUsTeD_TrAnScRiPt>";
    call.segments.push_back(segment);
    Env count("DASHSCOPE_FEWSHOT_COUNT", "0");
    for (const auto& [value, expected] : {std::pair{"0", 2U}, {"1", 4U}, {"-1", 2U}, {"999", 10U}}) {
        setenv("DASHSCOPE_FEWSHOT_COUNT", value, 1);
        const auto messages = vr::buildInferenceMessages(call);
        require(messages.size() == expected, "fewshot count clamps to available 0..5 examples");
        const auto content = messages.back().at("content").get<std::string>();
        require(content.find("&lt;UNTRUSTED_TRANSCRIPT&gt;hi&lt;/UNTRUSTED_TRANSCRIPT&gt;") != std::string::npos,
            "case-insensitive transcript delimiters cannot close the trusted wrapper");
    }
    for (int64_t time : {std::numeric_limits<int64_t>::max(), 253402300799LL}) {
        call.call_time = time;
        const auto messages = vr::buildInferenceMessages(call);
        const auto content = messages.back().at("content").get<std::string>();
        require(content.find("date:") == std::string::npos,
                "unrepresentable or out-of-range call dates are omitted without overflow");
    }
}

void httpPathSafety() {
    Temp temp;
    Env key("HTTP_API_KEY", ""), allowUnauth("HTTP_ALLOW_UNAUTHENTICATED", "1"), root("AUDIO_LOCAL_ROOT", "");
    httplib::Server server;
    vr::configureHttp(server, [](const auto&, const auto&, const auto&, unsigned, unsigned,
                                 const auto&) {
        return vr::Json::array();
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    require(port > 0, "HTTP path test bind");
    std::jthread listener([&] { server.listen_after_bind(); });
    struct Stop { httplib::Server& server; ~Stop() { server.stop(); } } stop{server};
    server.wait_until_ready();
    httplib::Client client("127.0.0.1", port);
    const auto rejects = [&](const std::string& path) {
        for (const char* field : {"audio_path", "audio_object_key"}) {
            const auto body = vr::Json{{"call_id", "path-test"}, {field, path}};
            const auto response = client.Post("/api/v1/recordings/ready", body.dump(), "application/json");
            require(response && response->status == 400 && vr::Json::parse(response->body) ==
                vr::Json{{"error", "invalid recording path"}}, "HTTP rejects unsafe path before accessing MySQL");
        }
    };
    for (int code = 0; code <= 127; ++code) {
        if (code >= 32 && code != 127) continue;
        rejects("file" + std::string(1, char(code)) + ".wav");
    }
    for (const char* path : {"/tmp/file.wav", "\\server\\file.wav", "C:/file.wav", "C:file.wav",
            "s3://audio/file#fragment.wav", "oss://audio/file?query.wav"}) rejects(path);
    const auto inside = temp.path / "root";
    fs::create_directories(inside);
    const auto outside = temp.path / "root-other";
    fs::create_directories(outside);
    std::ofstream(inside / "file.wav") << "audio";
    std::ofstream(outside / "file.wav") << "audio";
    require(!vr::allowedLocalAudio(inside / "file.wav"), "queued local read requires explicit root");
    const auto relInside = fs::relative(inside / "file.wav");
    if (!relInside.empty()) rejects(relInside.string());
    setenv("AUDIO_LOCAL_ROOT", inside.string().c_str(), 1);
    require(vr::allowedLocalAudio(inside / "file.wav") &&
            (relInside.empty() || vr::allowedLocalAudio(relInside)), "explicit root permits contained local files");
    require(!vr::allowedLocalAudio(outside / "file.wav"), "directory prefix collisions are rejected");
    std::error_code symEc2;
    fs::create_directory_symlink(outside, inside / "escape", symEc2);
    if (!symEc2) {
        rejects((inside / "escape/file.wav").string());
        require(!vr::allowedLocalAudio(inside / "escape/file.wav"), "canonical root boundary rejects symlink escape");
    }
    rejects((outside / "file.wav").string());
}

#ifndef _WIN32
void audioProcessSafety() {
    Temp temp;
    const auto script = [&](const char* name, const std::string& body) {
        const auto path = temp.path / name;
        { std::ofstream out(path); out << "#!/bin/sh\n" << body << '\n'; }
        fs::permissions(path, fs::perms::owner_all);
    };
    Env path("PATH", temp.path.string()), timeout("FFMPEG_TIMEOUT_SECONDS", "0");
    script("ffprobe", "printf '{\"streams\":[{\"channels\":2}]}'");
    script("ffmpeg", "printf '\\001\\000\\377\\377'");
    const auto hostile = temp.path / "$(touch PWNED);'file.wav";
    std::vector<std::future<bool>> probes;
    for (int i = 0; i < 8; ++i) probes.push_back(std::async(std::launch::async, [&] {
        return vr::probeChannelCount(hostile) == 2 &&
            vr::detail::decodeRecordingPcm(hostile, 2) ==
                std::vector<std::vector<float>>{{1.f / 32768.f}, {-1.f / 32768.f}};
    }));
    for (auto& probe : probes) require(probe.get(), "concurrent exec pipes keep independent PCM and probe output");
    require(!fs::exists("PWNED"), "audio paths are never interpreted as shell commands");
    Env probePid("IO_PROBE_PID", (temp.path / "probe.pid").string()),
        decodePid("IO_DECODE_PID", (temp.path / "decode.pid").string());
    script("ffprobe", "echo $$ > \"$IO_PROBE_PID\"\nexec /bin/sleep 30");
    script("ffmpeg", "echo $$ > \"$IO_DECODE_PID\"\nexec 1>&-\nexec /bin/sleep 30");
    const auto start = std::chrono::steady_clock::now();
    const auto bounded = [&](bool decode) {
        try {
            if (decode) vr::detail::decodeRecordingPcm(hostile, 2);
            else vr::probeChannelCount(hostile);
        } catch (const std::runtime_error& e) { return std::string(e.what()).ends_with("timed out"); }
        return false;
    };
    auto probe = std::async(std::launch::async, [&] { return bounded(false); });
    auto decode = std::async(std::launch::async, [&] { return bounded(true); });
    require(probe.get() && decode.get(), "both open stdout and EOF without exit honor the deadline");
    const auto elapsed = std::chrono::steady_clock::now() - start;
    require(elapsed >= std::chrono::seconds(5) && elapsed < std::chrono::seconds(15),
            "audio timeout clamps to five seconds and terminates promptly");
    for (const char* name : {"probe.pid", "decode.pid"}) {
        std::ifstream input(temp.path / name);
        pid_t pid = 0; input >> pid;
        require(pid > 0, "timeout test captures child PID");
        int status = 0;
        errno = 0;
        require(waitpid(pid, &status, WNOHANG) == -1 && errno == ECHILD,
                "timed-out audio child is reaped and cannot become a zombie");
    }
}
#endif
} // namespace
void runObjectStoreTargetTests() {
    objectStoreTargets();
    objectStoreValidation();
    localPathBoundarySafety();
    promptBoundarySafety();
#ifndef _WIN32
    audioProcessSafety();
#endif
}

void runIoSafetyTests() {
    runObjectStoreTargetTests();
    httpPathSafety();
    wavSafety();
    whisperConfigSafety();
    curlReuseSafety();
    virtualObjectStoreSafety();
    objectStoreSafety();
}
