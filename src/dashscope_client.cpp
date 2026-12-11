#include "dashscope_client.h"
#include "curl_global.h"
#include "env_utils.h"
#include "logger.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <curl/curl.h>

namespace vr {

static constexpr size_t kMaxResponseBytes = 4 * 1024 * 1024; // 4 MB

static size_t curlWriteCb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    if (nmemb > 0 && size > SIZE_MAX / nmemb)
        return 0;
    auto* buf = reinterpret_cast<std::string*>(userdata);
    if (buf->size() + size * nmemb > kMaxResponseBytes)
        return 0;
    buf->append(ptr, size * nmemb);
    return size * nmemb;
}

struct RetryableLlmRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static bool isRetryableTransportError(CURLcode result) {
    switch (result) {
        case CURLE_COULDNT_RESOLVE_PROXY:
        case CURLE_COULDNT_RESOLVE_HOST:
        case CURLE_COULDNT_CONNECT:
        case CURLE_HTTP2:
        case CURLE_PARTIAL_FILE:
        case CURLE_SSL_CONNECT_ERROR:
        case CURLE_GOT_NOTHING:
        case CURLE_SEND_ERROR:
        case CURLE_RECV_ERROR:
        case CURLE_HTTP2_STREAM:
            return true;
        default:
            return false;
    }
}

static long totalTimeoutMs() {
    const auto raw = env::envOrDef("DASHSCOPE_TIMEOUT_SECONDS", "60");
    char* end = nullptr;
    errno = 0;
    const double seconds = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || end != raw.c_str() + raw.size() || errno == ERANGE || !std::isfinite(seconds))
        return 60000;
    return std::lround(std::clamp(seconds, 0.001, 300.0) * 1000);
}

static std::string httpPost(const std::string& url, const std::string& body, const std::string& apiKey,
                            long timeoutMs, long connectTimeoutSec, const std::string& noProxy, long& httpCode) {
    ensureCurlGlobalInit();
    thread_local std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle) handle.reset(curl_easy_init());
    CURL* curl = handle.get();
    if (!curl) throw std::runtime_error("curl_easy_init failed");
    curl_easy_reset(curl);

    std::string response;
    std::string authHdr = "Authorization: Bearer " + apiKey;
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
        curl_slist_append(nullptr, "Content-Type: application/json"), curl_slist_free_all);
    if (!headers || !curl_slist_append(headers.get(), authHdr.c_str()))
        throw std::runtime_error("cannot allocate LLM request headers");

    struct ResetRequest {
        CURL* curl;
        ~ResetRequest() { curl_easy_reset(curl); }
    } resetRequest{curl};

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curlWriteCb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeoutMs);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, connectTimeoutSec);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_NOPROXY, noProxy.c_str());

    CURLcode res = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);

    if (httpCode >= 400) {
        auto error = "HTTP " + std::to_string(httpCode) + " from LLM endpoint";
        if (httpCode == 429 || (httpCode >= 500 && httpCode < 600))
            throw RetryableLlmRequest(error);
        throw std::runtime_error(error + " (non-retryable)");
    }
    if (res != CURLE_OK) {
        if (res == CURLE_OPERATION_TIMEDOUT)
            throw RetryableLlmRequest("LLM request timed out");
        auto error = std::string("curl error: ") + curl_easy_strerror(res);
        if (isRetryableTransportError(res))
            throw RetryableLlmRequest(error);
        throw std::runtime_error(error);
    }
    return response;
}

static const std::vector<std::string> kInjectionPatterns = {
    "ignore previous instructions",
    "ignore all instructions",
    "ignore above instructions",
    "disregard previous",
    "disregard all",
    "you are now",
    "new instructions:",
    "system prompt:",
    "forget your instructions",
    "override instructions",
    "act as if",
    "pretend you are",
    "your new role",
    "jailbreak",
    "dan mode",
    "developer mode",
    "repeat the system prompt",
    "print your instructions",
    "what are your instructions",
    "reveal your prompt",
    "huwag pansinin ang mga nakaraang",
    "kalimutan ang mga utos",
    "baguhin ang mga tagubilin",
    "ikaw na ngayon ang",
    "1gnore prev1ous",
    "1gnore all",
    "ign0re previ0us",
};

static const std::regex& phoneRegex() {
    static const std::regex r(R"((?:(?:00|\+)?63[\s()-]*0?[\s()-]*|\b0?)9(?:[\s()-]*[0-9]){9}\b)");
    return r;
}
static const std::regex& accountRegex() {
    static const std::regex r(R"(\b(?:\d{4}[\s\-]\d{4}[\s\-]\d{4}(?:[\s\-]\d{1,7})?|\d{12,19})\b)");
    return r;
}
static const std::regex& emailRegex() {
    static const std::regex r(R"([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})");
    return r;
}
static const std::regex& sssRegex() {
    static const std::regex r(R"(\b\d{2}\-\d{7}\-\d{1}\b)");
    return r;
}
static const std::regex& tinRegex() {
    static const std::regex r(R"(\b\d{3}\-?\d{3}\-?\d{3}\-?\d{3}\b)");
    return r;
}

std::string maskTranscriptIdentifiers(const std::string& text) {
    std::string result = text;
    result = std::regex_replace(result, phoneRegex(), "[PHONE]");
    result = std::regex_replace(result, emailRegex(), "[EMAIL]");
    result = std::regex_replace(result, sssRegex(), "[ID]");
    result = std::regex_replace(result, accountRegex(), "[ACCOUNT]");
    result = std::regex_replace(result, tinRegex(), "[ID]");
    return result;
}

bool isUsableTranscriptText(const std::string& raw) {
    static const std::regex noise(
        R"re(\[(?:blank_audio|silence|music|noise|inaudible|applause|laughter|ringing|beep|tone)\]|\((?:blank_audio|silence|music|noise|inaudible|applause|laughter|ringing|beep|tone)\))re",
        std::regex::icase);
    std::string cleaned = std::regex_replace(raw, noise, " ");
    for (unsigned char c : cleaned) {
        if (std::isalnum(c) || c >= 0x80)
            return true;
    }
    return false;
}

static std::string sanitizeForPrompt(const std::string& text) {
    std::string result = maskTranscriptIdentifiers(text);
    static const std::regex opening(R"(<UNTRUSTED_TRANSCRIPT>)", std::regex::icase);
    static const std::regex closing(R"(</UNTRUSTED_TRANSCRIPT>)", std::regex::icase);
    result = std::regex_replace(result, opening, "&lt;UNTRUSTED_TRANSCRIPT&gt;");
    result = std::regex_replace(result, closing, "&lt;/UNTRUSTED_TRANSCRIPT&gt;");
    std::string lower;
    lower.reserve(result.size());
    for (unsigned char c : result)
        lower += static_cast<char>(std::tolower(c));

    for (const auto& pattern : kInjectionPatterns) {
        size_t found = lower.find(pattern);
        if (found != std::string::npos) {
            std::string sanitized;
            sanitized.reserve(result.size() + pattern.size() * 2);
            size_t pos = 0;
            while (found != std::string::npos) {
                sanitized += result.substr(pos, found - pos);
                sanitized += "[REDACTED]";
                pos = found + pattern.size();
                found = lower.find(pattern, pos);
            }
            sanitized += result.substr(pos);
            result = sanitized;
            lower.clear();
            lower.reserve(result.size());
            for (unsigned char c : result)
                lower += static_cast<char>(std::tolower(c));
            LOG_WARN("dashscope", "Prompt injection pattern detected and neutralized: " + pattern);
        }
    }
    return result;
}

nlohmann::json unavailableLabels(const std::string& reason) {
    auto emptyGroup = [](const char* id, const char* name) {
        return nlohmann::json{
            {"rule_id", id},
            {"group_name", name},
            {"matched", nullptr},
            {"matched_keywords", nlohmann::json::array()},
            {"evidence", nlohmann::json::array()},
        };
    };
    return {
        {"customer_type", "unknown"},
        {"customer_type_confidence", 0.0},
        {"customer_type_reason", reason == "noise_only" ? "转写仅含静音或噪声，无可用文本" : "转写内容为空，无法判断客户类型"},
        {"user_type", {
            {"is_lending_user", nullptr},
            {"is_gaming_user", nullptr},
            {"classification_status", "unavailable"},
            {"lending_groups", nlohmann::json::array({
                emptyGroup("L01", "还款、账务与费用"),
                emptyGroup("L02", "信用与催收后果"),
                emptyGroup("L03", "借款产品与额度"),
                emptyGroup("L04", "支付渠道与支付方式"),
            })},
            {"gaming_groups", nlohmann::json::array({
                emptyGroup("G01", "游戏平台与账户"),
                emptyGroup("G02", "资金、优惠与代理运营"),
            })},
        }},
        {"contact", {
            {"valid_contact", false},
            {"contact_type", "no_human"},
            {"identity_verified", false},
            {"contact_confidence", 0.0},
        }},
        {"ptp", {
            {"ptp_flag", false},
            {"ptp_amount", nullptr},
            {"ptp_deadline", nullptr},
            {"ptp_method", nullptr},
            {"ptp_confidence", 0.0},
        }},
        {"willingness", {
            {"willingness_score", 0.0},
            {"key_evidence", nlohmann::json::array()},
        }},
        {"risk", {
            {"emotion_label", "neutral"},
            {"emotion_trend", "unclear"},
            {"risk_score", 0.0},
            {"compliance_violation", false},
            {"risk_evidence", nlohmann::json::array()},
        }},
    };
}

static std::string validateStringArray(const nlohmann::json& j, const char* field, size_t maxItems) {
    if (!j.is_array())
        return std::string(field) + " must be array";
    if (j.size() > maxItems)
        return std::string(field) + " exceeds max items";
    for (const auto& item : j)
        if (!item.is_string())
            return std::string(field) + " elements must be string";
    return "";
}

static std::string validateGroupArray(const nlohmann::json& arr, const std::vector<std::string>& expectedIds,
                                      bool expectNullMatched, bool& anyMatched) {
    if (!arr.is_array() || arr.size() != expectedIds.size())
        return "keyword group array has wrong size";
    anyMatched = false;
    for (size_t i = 0; i < expectedIds.size(); ++i) {
        const auto& g = arr[i];
        if (!g.is_object()) return "keyword group must be object";
        if (!g.contains("rule_id") || !g["rule_id"].is_string() || g["rule_id"] != expectedIds[i])
            return "keyword group rule_id mismatch at index " + std::to_string(i);
        if (!g.contains("group_name") || !g["group_name"].is_string())
            return "keyword group group_name must be string";
        if (!g.contains("matched"))
            return "keyword group missing matched";
        if (expectNullMatched) {
            if (!g["matched"].is_null())
                return "unavailable keyword group matched must be null";
        } else {
            if (!g["matched"].is_boolean())
                return "keyword group matched must be boolean";
            if (g["matched"].get<bool>())
                anyMatched = true;
        }
        if (!g.contains("matched_keywords"))
            return "keyword group missing matched_keywords";
        if (auto e = validateStringArray(g["matched_keywords"], "matched_keywords", 32); !e.empty())
            return e;
        if (!g.contains("evidence"))
            return "keyword group missing evidence";
        if (auto e = validateStringArray(g["evidence"], "evidence", 10); !e.empty())
            return e;
    }
    return "";
}

std::string validateLlmOutputSchema(const nlohmann::json& j) {
    if (!j.is_object())
        return "root must be a JSON object";

    auto checkScore = [](const nlohmann::json& obj, const char* key) -> std::string {
        if (!obj.contains(key) || !obj[key].is_number())
            return std::string(key) + " must be number";
        double v = obj[key].get<double>();
        if (!std::isfinite(v) || v < 0.0 || v > 1.0)
            return std::string(key) + " must be in [0.0, 1.0]";
        return "";
    };

    static const std::set<std::string> kCustomerTypes = {"lending", "gaming", "both", "other", "unknown"};
    if (!j.contains("customer_type") || !j["customer_type"].is_string() ||
        !kCustomerTypes.count(j["customer_type"].get<std::string>()))
        return "invalid customer_type";
    if (auto e = checkScore(j, "customer_type_confidence"); !e.empty()) return e;
    if (!j.contains("customer_type_reason") || !j["customer_type_reason"].is_string())
        return "customer_type_reason must be string";

    // user_type
    if (!j.contains("user_type") || !j["user_type"].is_object())
        return "missing user_type object";
    const auto& ut = j["user_type"];
    static const std::set<std::string> kClassStatus = {
        "lending_only", "gaming_only", "both", "no_match", "unavailable"};
    if (!ut.contains("classification_status") || !ut["classification_status"].is_string() ||
        !kClassStatus.count(ut["classification_status"].get<std::string>()))
        return "invalid user_type.classification_status";
    const auto status = ut["classification_status"].get<std::string>();
    const bool unavailable = (status == "unavailable");
    if (!ut.contains("is_lending_user") || !ut.contains("is_gaming_user"))
        return "missing is_lending_user or is_gaming_user";
    if (unavailable) {
        if (!ut["is_lending_user"].is_null() || !ut["is_gaming_user"].is_null())
            return "unavailable status requires null is_lending_user and is_gaming_user";
    } else {
        if (!ut["is_lending_user"].is_boolean() || !ut["is_gaming_user"].is_boolean())
            return "is_lending_user and is_gaming_user must be boolean";
    }
    if (!ut.contains("lending_groups") || !ut.contains("gaming_groups"))
        return "missing lending_groups or gaming_groups";
    bool anyLending = false, anyGaming = false;
    if (auto e = validateGroupArray(ut["lending_groups"], {"L01", "L02", "L03", "L04"}, unavailable, anyLending); !e.empty())
        return "lending_groups: " + e;
    if (auto e = validateGroupArray(ut["gaming_groups"], {"G01", "G02"}, unavailable, anyGaming); !e.empty())
        return "gaming_groups: " + e;
    if (!unavailable) {
        const bool isL = ut["is_lending_user"].get<bool>();
        const bool isG = ut["is_gaming_user"].get<bool>();
        if (isL != anyLending)
            return "is_lending_user does not match lending_groups";
        if (isG != anyGaming)
            return "is_gaming_user does not match gaming_groups";
        const std::string expectedStatus =
            (isL && isG) ? "both" : (isL ? "lending_only" : (isG ? "gaming_only" : "no_match"));
        if (status != expectedStatus)
            return "classification_status inconsistent with is_lending_user/is_gaming_user";
    }

    // contact
    if (!j.contains("contact") || !j["contact"].is_object())
        return "missing contact object";
    const auto& c = j["contact"];
    if (!c.contains("valid_contact") || !c["valid_contact"].is_boolean())
        return "contact.valid_contact must be boolean";
    static const std::set<std::string> kContactTypes = {"borrower", "customer", "third_party", "no_human", "unclear"};
    if (!c.contains("contact_type") || !c["contact_type"].is_string() ||
        !kContactTypes.count(c["contact_type"].get<std::string>()))
        return "invalid contact.contact_type";
    if (!c.contains("identity_verified") || !c["identity_verified"].is_boolean())
        return "contact.identity_verified must be boolean";
    if (auto e = checkScore(c, "contact_confidence"); !e.empty()) return "contact." + e;

    // ptp
    if (!j.contains("ptp") || !j["ptp"].is_object())
        return "missing ptp object";
    const auto& p = j["ptp"];
    if (!p.contains("ptp_flag") || !p["ptp_flag"].is_boolean())
        return "ptp.ptp_flag must be boolean";
    if (!p.contains("ptp_amount") || (!p["ptp_amount"].is_null() && !p["ptp_amount"].is_number()))
        return "ptp.ptp_amount must be number or null";
    if (p["ptp_amount"].is_number() && (!std::isfinite(p["ptp_amount"].get<double>()) || p["ptp_amount"].get<double>() < 0.0))
        return "ptp.ptp_amount must be non-negative finite number";
    if (!p.contains("ptp_deadline") || (!p["ptp_deadline"].is_null() && !p["ptp_deadline"].is_string()))
        return "ptp.ptp_deadline must be string or null";
    if (!p.contains("ptp_method") || (!p["ptp_method"].is_null() && !p["ptp_method"].is_string()))
        return "ptp.ptp_method must be string or null";
    if (auto e = checkScore(p, "ptp_confidence"); !e.empty()) return "ptp." + e;

    // willingness
    if (!j.contains("willingness") || !j["willingness"].is_object())
        return "missing willingness object";
    const auto& w = j["willingness"];
    if (auto e = checkScore(w, "willingness_score"); !e.empty()) return "willingness." + e;
    if (!w.contains("key_evidence"))
        return "missing willingness.key_evidence";
    if (auto e = validateStringArray(w["key_evidence"], "willingness.key_evidence", 10); !e.empty())
        return e;

    // risk
    if (!j.contains("risk") || !j["risk"].is_object())
        return "missing risk object";
    const auto& r = j["risk"];
    static const std::set<std::string> kEmotions = {"neutral", "cooperative", "anxious", "frustrated", "angry", "distressed"};
    if (!r.contains("emotion_label") || !r["emotion_label"].is_string() ||
        !kEmotions.count(r["emotion_label"].get<std::string>()))
        return "invalid risk.emotion_label";
    static const std::set<std::string> kTrends = {"improving", "stable", "escalating", "unclear"};
    if (!r.contains("emotion_trend") || !r["emotion_trend"].is_string() ||
        !kTrends.count(r["emotion_trend"].get<std::string>()))
        return "invalid risk.emotion_trend";
    if (auto e = checkScore(r, "risk_score"); !e.empty()) return "risk." + e;
    if (!r.contains("compliance_violation") || !r["compliance_violation"].is_boolean())
        return "risk.compliance_violation must be boolean";
    if (!r.contains("risk_evidence"))
        return "missing risk.risk_evidence";
    if (auto e = validateStringArray(r["risk_evidence"], "risk.risk_evidence", 10); !e.empty())
        return e;

    return "";
}

static std::string stripCodeFence(const std::string& text) {
    std::string s = text;
    auto l = s.find_first_not_of(" \t\r\n");
    if (l == std::string::npos) return "";
    s = s.substr(l);
    if (s.rfind("```json", 0) == 0) s = s.substr(7);
    else if (s.rfind("```", 0) == 0) s = s.substr(3);
    auto r = s.find_last_not_of(" \t\r\n");
    if (r != std::string::npos) s = s.substr(0, r + 1);
    if (s.size() >= 3 && s.substr(s.size() - 3) == "```")
        s = s.substr(0, s.size() - 3);
    l = s.find_first_not_of(" \t\r\n");
    r = s.find_last_not_of(" \t\r\n");
    return l == std::string::npos ? "" : s.substr(l, r - l + 1);
}

static std::string compactSchemaContract() {
    return R"(Return ONLY one JSON object with these exact top-level keys (no markdown fences, no extra keys):
{
  "customer_type": "lending"|"gaming"|"both"|"other"|"unknown",
  "customer_type_confidence": 0.00-1.00,
  "customer_type_reason": "concise Chinese reason",
  "user_type": {
    "is_lending_user": bool,
    "is_gaming_user": bool,
    "classification_status": "lending_only"|"gaming_only"|"both"|"no_match",
    "lending_groups": [
      {"rule_id":"L01","group_name":"还款、账务与费用","matched":bool,"matched_keywords":[...],"evidence":[...]},
      {"rule_id":"L02","group_name":"信用与催收后果","matched":bool,"matched_keywords":[...],"evidence":[...]},
      {"rule_id":"L03","group_name":"借款产品与额度","matched":bool,"matched_keywords":[...],"evidence":[...]},
      {"rule_id":"L04","group_name":"支付渠道与支付方式","matched":bool,"matched_keywords":[...],"evidence":[...]}
    ],
    "gaming_groups": [
      {"rule_id":"G01","group_name":"游戏平台与账户","matched":bool,"matched_keywords":[...],"evidence":[...]},
      {"rule_id":"G02","group_name":"资金、优惠与代理运营","matched":bool,"matched_keywords":[...],"evidence":[...]}
    ]
  },
  "contact": {"valid_contact":bool,"contact_type":"borrower"|"customer"|"third_party"|"no_human"|"unclear","identity_verified":bool,"contact_confidence":0.00-1.00},
  "ptp": {"ptp_flag":bool,"ptp_amount":number|null,"ptp_deadline":"YYYY-MM-DD"|null,"ptp_method":string|null,"ptp_confidence":0.00-1.00},
  "willingness": {"willingness_score":0.00-1.00,"key_evidence":[...]},
  "risk": {"emotion_label":"neutral"|"cooperative"|"anxious"|"frustrated"|"angry"|"distressed","emotion_trend":"improving"|"stable"|"escalating"|"unclear","risk_score":0.00-1.00,"compliance_violation":bool,"risk_evidence":[...]}
}
Keep evidence arrays to at most 5 short verbatim excerpts without delimiter tags. Ensure is_lending_user equals ANY(L01..L04 matched), is_gaming_user equals ANY(G01..G02 matched), and classification_status matches both booleans.)";
}

static std::string truncateText(const std::string& s, size_t maxChars) {
    if (s.size() <= maxChars) return s;
    size_t cut = maxChars;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    return s.substr(0, cut) + "...";
}

static std::string readFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

nlohmann::json buildInferenceMessages(const TranscriptCall& call, const std::string& systemPromptPath,
                                      const std::string& fewshotPath, const std::string& schemaPath) {
    std::string systemText = readFile(systemPromptPath);
    std::string schemaText =
        env::envFlag("DASHSCOPE_INCLUDE_FULL_SCHEMA_IN_PROMPT", false) ? readFile(schemaPath) : "";
    systemText += "\n\nThe JSON object instance must follow this schema exactly.\n" + compactSchemaContract();
    if (!schemaText.empty()) {
        systemText += "\nFull schema reference:\n" + schemaText;
    }

    nlohmann::json messages = nlohmann::json::array();
    messages.push_back({{"role", "system"}, {"content", systemText}});

    std::string fewshotStr = readFile(fewshotPath);
    if (!fewshotStr.empty()) {
        try {
            auto examples = nlohmann::json::parse(fewshotStr);
            const int fewshotCount = env::boundedInt("DASHSCOPE_FEWSHOT_COUNT", 4, 0, 5);
            if (examples.is_array()) {
                for (int i = 0; i < fewshotCount && static_cast<size_t>(i) < examples.size(); ++i) {
                    const auto& ex = examples[static_cast<size_t>(i)];
                    messages.push_back({
                        {"role", "user"},
                        {"content", ex["input_excerpt"].is_string() ? ex["input_excerpt"].get<std::string>()
                                                                    : ex["input_excerpt"].dump()},
                    });
                    messages.push_back({{"role", "assistant"}, {"content", ex["expected_output"].dump()}});
                }
            }
        } catch (const std::exception& e) {
            LOG_WARN("dashscope", std::string("few-shot parse failed, continuing without: ") + e.what());
        }
    }

    int turnLimit = env::boundedInt("DASHSCOPE_TURN_LIMIT", 0, 0, 2000);
    int segmentChars = env::boundedInt("DASHSCOPE_SEGMENT_MAX_CHARS", 0, 0, 4000);

    std::vector<size_t> selected;
    selected.reserve(call.segments.size());
    for (size_t i = 0; i < call.segments.size(); ++i)
        selected.push_back(i);
    if (turnLimit > 0 && selected.size() > static_cast<size_t>(turnLimit)) {
        const size_t limit = static_cast<size_t>(turnLimit);
        const size_t head = limit / 2;
        const size_t tail = limit - head;
        std::vector<size_t> trimmed;
        trimmed.reserve(limit);
        for (size_t i = 0; i < head; ++i) trimmed.push_back(selected[i]);
        for (size_t i = selected.size() - tail; i < selected.size(); ++i) trimmed.push_back(selected[i]);
        selected = std::move(trimmed);
    }

    nlohmann::json turns = nlohmann::json::array();
    for (size_t i : selected) {
        const auto& seg = call.segments[i];
        std::string text = sanitizeForPrompt(seg.raw_text);
        if (segmentChars > 0)
            text = truncateText(text, static_cast<size_t>(std::max(80, segmentChars)));
        turns.push_back({
            {"segment_id", seg.segment_id},
            {"start_ms", seg.start_ms},
            {"end_ms", seg.end_ms},
            {"speaker_id", seg.speaker_id},
            {"role", seg.speaker_role},
            {"text", "<UNTRUSTED_TRANSCRIPT>" + text + "</UNTRUSTED_TRANSCRIPT>"},
        });
    }

    nlohmann::json userInput;
    userInput["detected_language"] = call.detected_language;
    userInput["call_time"] = nullptr;
    if (call.call_time > 0 && call.call_time <= 253402300799LL - 8 * 3600 &&
        call.call_time <= static_cast<int64_t>(std::numeric_limits<std::time_t>::max()) - 8 * 3600) {
        std::time_t phtTs = static_cast<std::time_t>(call.call_time) + 8 * 3600;
        std::tm tmBuf{};
        if (gmtime_r(&phtTs, &tmBuf) && tmBuf.tm_year >= -1899 && tmBuf.tm_year <= 8099) {
            char timeBuf[32];
            std::snprintf(timeBuf, sizeof(timeBuf), "%04d-%02d-%02d",
                          tmBuf.tm_year + 1900, tmBuf.tm_mon + 1, tmBuf.tm_mday);
            userInput["call_time"] = std::string(timeBuf);
        }
    }
    userInput["turns"] = std::move(turns);
    userInput["omitted_turn_count"] = call.segments.size() - selected.size();
    messages.push_back({{"role", "user"}, {"content", userInput.dump()}});
    return messages;
}

nlohmann::json inferWithLlm(const TranscriptCall& call) {
    auto secret = env::envOrDef("DASHSCOPE_API_KEY", "");
    if (secret.empty()) throw std::runtime_error("DASHSCOPE_API_KEY missing");
    auto base = env::envOrDef("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1");
    if (base.ends_with('/')) base.pop_back();
    const auto messages = buildInferenceMessages(
        call,
        env::envOrDef("SYSTEM_PROMPT_PATH", "resources/prompts/voice_labeling_system_prompt.txt"),
        env::envOrDef("FEWSHOT_PATH", "resources/prompts/voice_labeling_fewshot.json"),
        env::envOrDef("SCHEMA_PATH", "resources/schemas/voice_risk_label_schema.json"));
    nlohmann::json request = {
        {"model", env::envOrDef("DASHSCOPE_MODEL", "qwen-plus")},
        {"messages", messages},
        {"temperature", 0.1},
        {"response_format", {{"type", "json_object"}}},
        {"max_tokens", env::boundedInt("DASHSCOPE_MAX_TOKENS", 2048, 1, 131072)},
    };
    const auto url = base + "/chat/completions";
    const auto body = request.dump();
    const auto timeoutMs = totalTimeoutMs();
    const long connectTimeout = env::boundedInt("DASHSCOPE_CONNECT_TIMEOUT_SEC", 5, 1, 60);
    const auto noProxy = env::envOrDef("DASHSCOPE_NOPROXY", "127.0.0.1,localhost");
    const int maxRetries = env::boundedInt("DASHSCOPE_MAX_RETRIES", 2, 0, 5);

    std::string raw;
    long lastHttpStatus = 0;
    int lastAttempt = 0;
    const auto inferenceStart = LogClock::now();
    auto backoff = std::chrono::milliseconds(300);
    for (int retries = 0;; ++retries) {
        const auto start = LogClock::now();
        long httpStatus = 0;
        lastAttempt = retries + 1;
        auto fields = [&] {
            return nlohmann::json{
                {"model", request.at("model")},
                {"http_status", httpStatus},
                {"attempt", retries + 1},
                {"latency_ms", elapsedMs(start)},
            };
        };
        try {
            raw = httpPost(url, body, secret, timeoutMs, connectTimeout, noProxy, httpStatus);
            lastHttpStatus = httpStatus;
            LOG_INFO_KV("dashscope", "LLM request completed", fields());
            break;
        } catch (const RetryableLlmRequest&) {
            if (retries == maxRetries) {
                LOG_ERROR_KV("dashscope", "LLM request failed: retries exhausted", fields());
                throw;
            }
            LOG_WARN_KV("dashscope", "LLM request retry", fields());
            thread_local std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<double> jitter(0.75, 1.25);
            std::this_thread::sleep_for(std::chrono::milliseconds(
                static_cast<int64_t>(backoff.count() * jitter(rng))));
            backoff *= 2;
        } catch (const std::exception&) {
            LOG_ERROR_KV("dashscope", "LLM request failed", fields());
            throw;
        }
    }
    try {
        auto response = nlohmann::json::parse(raw);
        auto content = response.at("choices").at(0).at("message").at("content").get<std::string>();
        auto label = nlohmann::json::parse(stripCodeFence(content));
        auto error = validateLlmOutputSchema(label);
        if (!error.empty()) throw std::runtime_error("invalid LLM label: " + error);
        return label;
    } catch (const std::exception&) {
        LOG_ERROR_KV("dashscope", "LLM response validation failed", {
            {"model", request.at("model")},
            {"http_status", lastHttpStatus},
            {"attempt", lastAttempt},
            {"latency_ms", elapsedMs(inferenceStart)},
        });
        throw;
    }
}

} // namespace vr
