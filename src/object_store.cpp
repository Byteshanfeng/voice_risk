#include "object_store.h"
#include "curl_global.h"
#include "env_utils.h"
#include "logger.h"
#include "platform_compat.h"
#include <curl/curl.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <chrono>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <filesystem>
#include <sstream>
#include <thread>
#include <vector>
#include <set>
#include <stdexcept>

namespace vr {

ObjectStoreConfig objectStoreConfigFromEnv() {
    ObjectStoreConfig cfg;
    cfg.endpoint = env::envOrDef("S3_ENDPOINT", env::envOrDef("MINIO_ENDPOINT", "").c_str());
    while (!cfg.endpoint.empty() && cfg.endpoint.back() == '/')
        cfg.endpoint.pop_back();
    cfg.accessKeyId = env::envOrDef("S3_ACCESS_KEY", env::envOrDef("MINIO_ROOT_USER", "").c_str());
    cfg.secretAccessKey = env::envOrDef("S3_SECRET_KEY", env::envOrDef("MINIO_ROOT_PASSWORD", "").c_str());
    cfg.bucketAudio =
        env::envOrDef("S3_BUCKET_AUDIO", env::envOrDef("MINIO_AUDIO_BUCKET", "voice-risk-audio").c_str());
    cfg.region = env::envOrDef("S3_REGION", "us-east-1");
    cfg.addressingStyle = env::envOrDef("S3_ADDRESSING_STYLE", "auto");
    if (cfg.addressingStyle != "auto" && cfg.addressingStyle != "virtual" && cfg.addressingStyle != "path") {
        LOG_WARN("object_store", "Invalid S3_ADDRESSING_STYLE, using auto");
        cfg.addressingStyle = "auto";
    }
    cfg.useProxy = env::envOrDef("S3_USE_PROXY", "0") == "1";
    cfg.timeoutSeconds = env::boundedInt("S3_TIMEOUT_SECONDS", 30, 1, 3600);
    cfg.enabled = env::envFlag("S3_ENABLED", true);
    return cfg;
}

static std::string sha256Hex(const unsigned char* data, size_t len) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hashLen = 0;
    if (EVP_Digest(data, len, hash, &hashLen, EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("EVP_Digest failed");
    std::ostringstream oss;
    for (unsigned int i = 0; i < hashLen; ++i)
        oss << std::hex << std::setw(2) << std::setfill('0') << (int)hash[i];
    return oss.str();
}

static std::string hmacSha256(const std::string& key, const std::string& data) {
    unsigned char hmac[EVP_MAX_MD_SIZE];
    unsigned int hmacLen = 0;
    if (!HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()),
              reinterpret_cast<const unsigned char*>(data.data()), data.size(), hmac, &hmacLen))
        throw std::runtime_error("HMAC failed");
    return std::string(reinterpret_cast<char*>(hmac), hmacLen);
}

static std::string toHex(const std::string& binary) {
    std::ostringstream oss;
    for (unsigned char c : binary)
        oss << std::hex << std::setw(2) << std::setfill('0') << (int)c;
    return oss.str();
}

// 编码单个 URI 段（保留 '/' 作为路径分隔符）
static std::string urlEncode(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            oss << c;
        } else {
            oss << '%' << std::uppercase << std::hex << std::setw(2) << std::setfill('0') << (int)c;
        }
    }
    return oss.str();
}

// 编码对象键，保留 '/' 路径分隔符（S3 V4 规范），不丢弃末尾 '/'
static std::string urlEncodeKey(const std::string& key) {
    std::ostringstream oss;
    size_t pos = 0;
    while (pos <= key.size()) {
        const size_t slash = key.find('/', pos);
        const size_t end = (slash == std::string::npos) ? key.size() : slash;
        if (pos > 0) oss << '/';
        oss << urlEncode(key.substr(pos, end - pos));
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return oss.str();
}

static std::string buildCanonicalRequest(const std::string& method, const std::string& uri,
                                         const std::string& queryParams, const std::string& hostHeader,
                                         const std::string& amzDate, const std::string& payloadHash) {
    std::ostringstream oss;
    oss << method << "\n"
        << uri << "\n"
        << queryParams << "\n"
        << "host:" << hostHeader << "\n"
        << "x-amz-content-sha256:" << payloadHash << "\n"
        << "x-amz-date:" << amzDate << "\n"
        << "\n"
        << "host;x-amz-content-sha256;x-amz-date\n"
        << payloadHash;
    return oss.str();
}

static std::string buildStringToSign(const std::string& amzDate, const std::string& region,
                                     const std::string& canonicalRequest) {
    std::string dateStamp = amzDate.substr(0, 8);
    std::ostringstream oss;
    oss << "AWS4-HMAC-SHA256\n"
        << amzDate << "\n"
        << dateStamp << "/" << region << "/s3/aws4_request\n"
        << sha256Hex(reinterpret_cast<const unsigned char*>(canonicalRequest.data()),
                     canonicalRequest.size());
    return oss.str();
}

static std::string buildSigningKey(const std::string& secret, const std::string& dateStamp,
                                   const std::string& region, const std::string& service) {
    std::string kDate = hmacSha256("AWS4" + secret, dateStamp);
    std::string kRegion = hmacSha256(kDate, region);
    std::string kService = hmacSha256(kRegion, service);
    std::string kSigning = hmacSha256(kService, "aws4_request");
    return kSigning;
}

static std::string formatDate() {
    auto now = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(now);
    struct tm tm_buf;
#ifdef _WIN32
    gmtime_s(&tm_buf, &tt);
#else
    gmtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%dT%H%M%SZ", &tm_buf);
    return buf;
}

static std::string extractHost(const std::string& endpoint) {
    std::string host = endpoint;
    auto pos = host.find("://");
    if (pos != std::string::npos)
        host = host.substr(pos + 3);
    auto slash = host.find('/');
    if (slash != std::string::npos)
        host = host.substr(0, slash);
    return host;
}

static std::string extractBasePath(const std::string& endpoint) {
    auto scheme = endpoint.find("://");
    const size_t start = (scheme != std::string::npos) ? scheme + 3 : 0;
    auto slash = endpoint.find('/', start);
    if (slash == std::string::npos)
        return "";
    std::string base = endpoint.substr(slash);
    while (!base.empty() && base.back() == '/')
        base.pop_back();
    return base;
}

S3RequestTarget resolveS3RequestTarget(const ObjectStoreConfig& cfg, const std::string& bucket,
                                     const std::string& objectKey) {
    S3RequestTarget target;
    target.bucket = bucket.empty() ? cfg.bucketAudio : bucket;
    target.key = objectKey;
    for (unsigned char c : objectKey)
        if (c < 0x20 || c == 0x7f)
            throw std::invalid_argument("invalid object key");
    if (objectKey.starts_with("oss://") || objectKey.starts_with("s3://")) {
        const auto start = objectKey.find("://") + 3;
        const auto slash = objectKey.find('/', start);
        const auto uriBucket = objectKey.substr(start, slash == std::string::npos ? slash : slash - start);
        target.bucket = uriBucket;
        target.key = slash == std::string::npos ? "" : objectKey.substr(slash + 1);
    }
    const auto alnum = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    const auto isIpv4 = [](std::string_view value) {
        for (int part = 0; part < 4; ++part) {
            const auto dot = value.find('.');
            const auto octet = value.substr(0, dot);
            unsigned number = 0;
            const auto [end, error] = std::from_chars(octet.data(), octet.data() + octet.size(), number);
            if (error != std::errc{} || end != octet.data() + octet.size() || number > 255)
                return false;
            if (part == 3) return dot == std::string_view::npos;
            if (dot == std::string_view::npos) return false;
            value.remove_prefix(dot + 1);
        }
        return false;
    };
    if (target.bucket.size() < 3 || target.bucket.size() > 63 ||
        !alnum(target.bucket.front()) || !alnum(target.bucket.back()) ||
        target.bucket.find("..") != std::string::npos || isIpv4(target.bucket) ||
        !std::all_of(target.bucket.begin(), target.bucket.end(), [&](unsigned char c) {
            return alnum(c) || c == '.' || c == '-';
        }))
        throw std::invalid_argument("invalid S3 bucket");
    const auto first = target.key.find_first_not_of('/');
    target.key = first == std::string::npos ? "" : target.key.substr(first);
    // Reject path-traversal segments ('.' / '..') in object keys
    for (size_t pos = 0; pos < target.key.size();) {
        const size_t slash = target.key.find_first_of("/\\", pos);
        const std::string_view seg = (slash == std::string::npos)
            ? std::string_view(target.key).substr(pos)
            : std::string_view(target.key).substr(pos, slash - pos);
        if (seg == "." || seg == "..")
            throw std::invalid_argument("invalid object key path segment");
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    if (!cfg.endpoint.empty() && !cfg.endpoint.starts_with("http://") && !cfg.endpoint.starts_with("https://"))
        throw std::invalid_argument("S3_ENDPOINT must start with http:// or https://");
    target.host = extractHost(cfg.endpoint);
    auto lower = [](std::string value) {
        for (char& c : value)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return value;
    };
    const auto hostLower = lower(target.host);
    const bool hasBucket = !target.bucket.empty() && hostLower.starts_with(lower(target.bucket) + ".");
    const bool virtualHosted = cfg.addressingStyle == "virtual" ||
        (cfg.addressingStyle != "path" &&
         (hostLower.find(".aliyuncs.com") != std::string::npos || hasBucket));
    if (virtualHosted) {
        if (!hasBucket)
            target.host = target.bucket + "." + target.host;
        target.canonicalUri = "/" + urlEncodeKey(target.key);
        const auto scheme = cfg.endpoint.find("://");
        const auto prefix = scheme == std::string::npos ? "" : cfg.endpoint.substr(0, scheme + 3);
        target.url = prefix + target.host + target.canonicalUri;
    } else {
        target.canonicalUri = extractBasePath(cfg.endpoint) + "/" + target.bucket + "/" + urlEncodeKey(target.key);
        std::string endpoint = cfg.endpoint;
        while (!endpoint.empty() && endpoint.back() == '/')
            endpoint.pop_back();
        target.url = endpoint + "/" + target.bucket + "/" + urlEncodeKey(target.key);
    }
    return target;
}

static void applyCommonCurlOpts(CURL* curl, const ObjectStoreConfig& cfg, const std::string& caBundle) {
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, std::max(1L, static_cast<long>(cfg.timeoutSeconds)));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_PATH_AS_IS, 1L);
#ifdef CURLOPT_PROTOCOLS_STR
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
#else
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
    // Preserve direct connections by default, including localhost. Opting in
    // leaves proxy and NO_PROXY selection entirely to libcurl's environment.
    if (!cfg.useProxy)
        curl_easy_setopt(curl, CURLOPT_PROXY, "");
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);
    if (!caBundle.empty())
        curl_easy_setopt(curl, CURLOPT_CAINFO, caBundle.c_str());
}

S3SignedHeaders signS3Request(const ObjectStoreConfig& cfg, const std::string& method,
                             const S3RequestTarget& target, const std::string& payloadHash,
                             const std::string& amzDate) {
    S3SignedHeaders sh;
    sh.amzDate = amzDate.empty() ? formatDate() : amzDate;
    sh.payloadHash = payloadHash;

    std::string dateStamp = sh.amzDate.substr(0, 8);
    std::string canonical = buildCanonicalRequest(method, target.canonicalUri, "", target.host, sh.amzDate, payloadHash);
    std::string toSign = buildStringToSign(sh.amzDate, cfg.region, canonical);
    std::string signingKey = buildSigningKey(cfg.secretAccessKey, dateStamp, cfg.region, "s3");
    std::string signature = toHex(hmacSha256(signingKey, toSign));

    std::ostringstream oss;
    oss << "AWS4-HMAC-SHA256 Credential=" << cfg.accessKeyId << "/" << dateStamp << "/" << cfg.region
        << "/s3/aws4_request,"
        << "SignedHeaders=host;x-amz-content-sha256;x-amz-date,"
        << "Signature=" << signature;
    sh.authorization = oss.str();
    return sh;
}

static bool sha256FileHex(const std::string& path, std::string& hex, uint64_t& fileBytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return false;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx)
        return false;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
    std::array<char, 64 * 1024> buffer{};
    fileBytes = 0;
    while (ok && input) {
        input.read(buffer.data(), buffer.size());
        const std::streamsize got = input.gcount();
        if (got <= 0)
            break;
        ok = EVP_DigestUpdate(ctx, buffer.data(), static_cast<std::size_t>(got)) == 1;
        fileBytes += static_cast<uint64_t>(got);
    }
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int digestBytes = 0;
    ok = ok && !input.bad() && EVP_DigestFinal_ex(ctx, digest, &digestBytes) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok)
        return false;
    std::ostringstream encoded;
    for (unsigned int i = 0; i < digestBytes; ++i)
        encoded << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(digest[i]);
    hex = encoded.str();
    return true;
}

std::string objectFileSha256Hex(const std::string& localPath) {
    std::string hash;
    uint64_t bytes = 0;
    return sha256FileHex(localPath, hash, bytes) ? hash : "";
}

static curl_slist* requestHeaders(const S3RequestTarget& target, const S3SignedHeaders& sh) {
    curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, ("Host: " + target.host).c_str());
    headers = curl_slist_append(headers, ("x-amz-date: " + sh.amzDate).c_str());
    headers = curl_slist_append(headers, ("x-amz-content-sha256: " + sh.payloadHash).c_str());
    headers = curl_slist_append(headers, ("Authorization: " + sh.authorization).c_str());
    return headers;
}

namespace {
struct TransferLog {
    const char* operation;
    std::string host, key;
    LogClock::time_point start = LogClock::now();
    long status = 0;
    curl_off_t bytes = 0;
    bool success = false;
    TransferLog(const char* op, const S3RequestTarget& target)
        : operation(op), host(logSafePath(target.host)), key(logSafePath(target.key)) {
        LOG_INFO_KV("object_store", "object transfer started", {{"operation", operation}, {"stage", "start"},
            {"host", host}, {"key", key}, {"status_code", 0}, {"bytes", 0}, {"latency_ms", 0}});
    }
    ~TransferLog() noexcept {
        try {
            logEvent(success ? LogLevel::INFO : LogLevel::WARN, "object_store",
                success ? "object transfer completed" : "object transfer failed",
                {{"operation", operation}, {"host", host}, {"key", key}, {"status_code", status},
                 {"bytes", bytes}, {"latency_ms", elapsedMs(start)}, {"outcome", success ? "success" : "failure"}});
        } catch (...) {}
    }
};
// Reuse one CURL handle per thread to preserve DNS/TCP/TLS Keep-Alive connections to OSS/S3.
CURL* threadLocalS3Curl() {
    struct Guard {
        CURL* handle = curl_easy_init();
        ~Guard() { if (handle) curl_easy_cleanup(handle); }
    };
    thread_local Guard guard;
    if (!guard.handle) guard.handle = curl_easy_init();
    if (guard.handle) curl_easy_reset(guard.handle);
    return guard.handle;
}
} // namespace

bool downloadAudio(const std::string& objectKey, const std::string& localPath) {
    const auto cfg = objectStoreConfigFromEnv();
    if (!cfg.enabled)
        return false;
    if (cfg.endpoint.empty() || cfg.accessKeyId.empty() || cfg.secretAccessKey.empty()) {
        LOG_WARN("object_store", "downloadAudio: S3 not configured");
        return false;
    }
    const auto target = resolveS3RequestTarget(cfg, cfg.bucketAudio, objectKey);
    if (target.bucket.empty()) {
        LOG_WARN("object_store", "downloadAudio: S3 bucket not configured");
        return false;
    }
    if ((objectKey.starts_with("s3://") || objectKey.starts_with("oss://")) &&
        env::envOrDef("S3_ALLOW_CROSS_BUCKET", "0") != "1" &&
        !cfg.bucketAudio.empty() && target.bucket != cfg.bucketAudio) {
        LOG_WARN("object_store", "downloadAudio: cross-bucket download denied");
        return false;
    }
    curl_off_t maxDownloadBytes = 268435456;
    const auto rawLimit = env::envOrDef("S3_MAX_DOWNLOAD_BYTES", "268435456");
    curl_off_t parsedLimit = 0;
    const auto [end, error] = std::from_chars(rawLimit.data(), rawLimit.data() + rawLimit.size(), parsedLimit);
    if (error == std::errc{} && end == rawLimit.data() + rawLimit.size() && parsedLimit > 0)
        maxDownloadBytes = parsedLimit;
    TransferLog transfer("download", target);

    std::string payloadHash = sha256Hex(reinterpret_cast<const unsigned char*>(""), 0);
    const std::string caBundle = env::envOrDef("S3_CA_BUNDLE", "");

    ensureCurlGlobalInit();

    const auto parent = std::filesystem::path(localPath).parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);
    static std::atomic<uint64_t> gDownloadSeq{0};
    const std::string tempPath = localPath + ".downloading." + std::to_string(platform::getPid()) + "." +
                                 std::to_string(gDownloadSeq.fetch_add(1, std::memory_order_relaxed));
    struct TempFileGuard {
        std::string path;
        bool active = true;
        ~TempFileGuard() {
            if (active && !path.empty()) {
                std::error_code ec;
                std::filesystem::remove(path, ec);
            }
        }
    } tempGuard{tempPath, true};

    CURLcode rc = CURLE_OK;
    long& code = transfer.status;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(150 * attempt));
        auto sh = signS3Request(cfg, "GET", target, payloadHash);
        CURL* curl = threadLocalS3Curl();
        if (!curl)
            return false;
        std::ofstream output(tempPath, std::ios::binary | std::ios::trunc);
        if (!output)
            return false;
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(requestHeaders(target, sh),
                                                                            curl_slist_free_all);
        struct DownloadSink {
            std::ofstream& stream;
            curl_off_t limit, written = 0;
            bool exceeded = false;
        } sink{output, maxDownloadBytes};

        curl_easy_setopt(curl, CURLOPT_URL, target.url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers.get());
        curl_easy_setopt(
            curl, CURLOPT_WRITEFUNCTION,
            +[](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
                if (size != 0 && nmemb > SIZE_MAX / size)
                    return 0;
                const size_t bytes = size * nmemb;
                auto& sink = *static_cast<DownloadSink*>(userdata);
                if (bytes > static_cast<uint64_t>(sink.limit - sink.written)) {
                    sink.exceeded = true;
                    return 0;
                }
                sink.stream.write(ptr, static_cast<std::streamsize>(bytes));
                sink.written += static_cast<curl_off_t>(bytes);
                return sink.stream.good() ? bytes : 0;
            });
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &sink);
        curl_easy_setopt(curl, CURLOPT_MAXFILESIZE_LARGE, maxDownloadBytes);
        applyCommonCurlOpts(curl, cfg, caBundle);

        rc = curl_easy_perform(curl);
        code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
        curl_easy_getinfo(curl, CURLINFO_SIZE_DOWNLOAD_T, &transfer.bytes);
        output.close();
        if (!output.good()) {
            LOG_WARN("object_store", "downloadAudio: output write/flush failed");
            return false;
        }

        if (sink.exceeded || rc == CURLE_FILESIZE_EXCEEDED ||
            (rc == CURLE_OK && code != 429 && code < 500))
            break;
    }

    if (rc != CURLE_OK) {
        LOG_WARN("object_store", "downloadAudio: GET failed: " + std::string(curl_easy_strerror(rc)));
        return false;
    }
    if (code < 200 || code >= 300) {
        LOG_WARN("object_store", "downloadAudio: GET returned HTTP " + std::to_string(code));
        return false;
    }
    std::error_code ec;
    platform::renameReplace(tempPath, localPath, ec);
    if (ec) {
        LOG_ERROR("object_store", "downloadAudio: publish error");
        return false;
    }
    tempGuard.active = false;

    transfer.success = true;
    return true;
}

bool uploadObject(const std::string& objectKey, const std::string& localPath) {
    const auto cfg = objectStoreConfigFromEnv();
    if (!cfg.enabled)
        return false;
    if (cfg.endpoint.empty() || cfg.accessKeyId.empty() || cfg.secretAccessKey.empty()) {
        LOG_WARN("object_store", "uploadObject: S3 not configured");
        return false;
    }
    const auto target = resolveS3RequestTarget(cfg, cfg.bucketAudio, objectKey);
    if (target.bucket.empty()) {
        LOG_WARN("object_store", "uploadObject: S3 bucket not configured");
        return false;
    }
    if ((objectKey.starts_with("s3://") || objectKey.starts_with("oss://")) &&
        env::envOrDef("S3_ALLOW_CROSS_BUCKET", "0") != "1" &&
        !cfg.bucketAudio.empty() && target.bucket != cfg.bucketAudio) {
        LOG_WARN("object_store", "uploadObject: cross-bucket upload denied");
        return false;
    }
    TransferLog transfer("upload", target);
    std::string payloadHash;
    uint64_t fileBytes = 0;
    if (!sha256FileHex(localPath, payloadHash, fileBytes) ||
        fileBytes > static_cast<uint64_t>(std::numeric_limits<curl_off_t>::max()))
        return false;
    const auto caBundle = env::envOrDef("S3_CA_BUNDLE", "");
    ensureCurlGlobalInit();
    CURLcode rc = CURLE_OK;
    long& code = transfer.status;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(150 * attempt));
        std::ifstream input(localPath, std::ios::binary);
        if (!input)
            return false;
        CURL* curl = threadLocalS3Curl();
        if (!curl)
            return false;
        const auto sh = signS3Request(cfg, "PUT", target, payloadHash);
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(requestHeaders(target, sh),
                                                                            curl_slist_free_all);
        curl_easy_setopt(curl, CURLOPT_URL, target.url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers.get());
        curl_easy_setopt(curl, CURLOPT_UPLOAD, 1L);
        curl_easy_setopt(curl, CURLOPT_INFILESIZE_LARGE, static_cast<curl_off_t>(fileBytes));
        curl_easy_setopt(curl, CURLOPT_READFUNCTION,
            +[](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
                if (size != 0 && nmemb > SIZE_MAX / size)
                    return CURL_READFUNC_ABORT;
                auto* stream = static_cast<std::ifstream*>(userdata);
                stream->read(ptr, static_cast<std::streamsize>(size * nmemb));
                return stream->bad() ? CURL_READFUNC_ABORT : static_cast<size_t>(stream->gcount());
            });
        curl_easy_setopt(curl, CURLOPT_READDATA, &input);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION,
            +[](char*, size_t size, size_t nmemb, void*) -> size_t {
                return size != 0 && nmemb > SIZE_MAX / size ? 0 : size * nmemb;
            });
        applyCommonCurlOpts(curl, cfg, caBundle);
        rc = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
        curl_easy_getinfo(curl, CURLINFO_SIZE_UPLOAD_T, &transfer.bytes);
        if (rc == CURLE_OK && code != 429 && code < 500)
            break;
    }
    if (rc != CURLE_OK || code < 200 || code >= 300) {
        LOG_WARN("object_store", "uploadObject: PUT failed, HTTP " + std::to_string(code) + ": " +
            curl_easy_strerror(rc));
        return false;
    }
    transfer.success = true;
    return true;
}

} // namespace vr
