#include "dashscope_client.h"
#include "curl_global.h"
#include "env_utils.h"
#include "logger.h"
#include "platform_compat.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <openssl/sha.h>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>
#include <curl/curl.h>

namespace vr {

static constexpr size_t kMaxResponseBytes = 4 * 1024 * 1024; // 4 MB
static size_t maxCacheEntries() {
    return static_cast<size_t>(env::boundedInt("LLM_CACHE_MAX_ENTRIES", 65536, 256, 500000));
}

static size_t curlWriteCb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    if (nmemb > 0 && size > SIZE_MAX / nmemb)
        return 0;
    auto* buf = reinterpret_cast<std::string*>(userdata);
    if (buf->size() + size * nmemb > kMaxResponseBytes)
        return 0;
    buf->append(ptr, size * nmemb);
    return size * nmemb;
}

struct EndpointUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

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

static double envDouble(const char* name, double fallback, double lo, double hi) {
    const auto raw = env::envOrDef(name, "");
    if (raw.empty()) return fallback;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || end != raw.c_str() + raw.size() || errno == ERANGE || !std::isfinite(v))
        return fallback;
    return std::clamp(v, lo, hi);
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
        if (httpCode == 401 || httpCode == 403 || httpCode == 404)
            throw EndpointUnavailable(error);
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
    "disregard all instructions",
    "new instructions:",
    "system prompt:",
    "forget your instructions",
    "override instructions",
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
    static const std::regex r(R"((?:(?:00|\+)?63[\s()-]{0,2}0?[\s()-]{0,2}|\b0?)9(?:[\s()-]{0,2}[0-9]){9}\b)");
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
    const bool hasDigit = std::any_of(result.begin(), result.end(),
                                      [](unsigned char c) { return std::isdigit(c) != 0; });
    if (hasDigit) {
        result = std::regex_replace(result, phoneRegex(), "[PHONE]");
    }
    if (result.find('@') != std::string::npos) {
        result = std::regex_replace(result, emailRegex(), "[EMAIL]");
    }
    if (hasDigit) {
        result = std::regex_replace(result, sssRegex(), "[ID]");
        result = std::regex_replace(result, accountRegex(), "[ACCOUNT]");
        result = std::regex_replace(result, tinRegex(), "[ID]");
    }
    return result;
}

static std::string stripWhisperNoiseTags(const std::string& raw) {
    static const std::regex noise(
        R"re(\[(?:blank_audio|silence|music|noise|inaudible|applause|laughter|ringing|beep|tone)\]|\((?:blank_audio|silence|music|noise|inaudible|applause|laughter|ringing|beep|tone)\))re",
        std::regex::icase);
    return std::regex_replace(raw, noise, " ");
}

bool isUsableTranscriptText(const std::string& raw) {
    std::string cleaned = stripWhisperNoiseTags(raw);
    for (unsigned char c : cleaned) {
        if (std::isalnum(c) || c >= 0x80)
            return true;
    }
    return false;
}

static std::string sanitizeForPrompt(const std::string& text) {
    std::string result = maskTranscriptIdentifiers(text);
    static const std::regex opening(R"(<\s*UNTRUSTED_TRANSCRIPT\b[^>]*>)", std::regex::icase);
    static const std::regex closing(R"(<\s*/\s*UNTRUSTED_TRANSCRIPT\b[^>]*>)", std::regex::icase);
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

struct GroupMeta {
    const char* id;
    const char* name;
    bool isLending;
};

static constexpr std::array<GroupMeta, 6> kGroupCatalog = {{
    {"L01", "repayment_billing_fees", true},
    {"L02", "credit_collection_consequences", true},
    {"L03", "loan_products_limits", true},
    {"L04", "payment_channels", true},
    {"G01", "gaming_platform_account", false},
    {"G02", "gaming_funds_promos_agent", false},
}};

nlohmann::json unavailableLabels(const std::string& reason) {
    (void)reason;
    auto emptyGroup = [](const GroupMeta& m) {
        return nlohmann::json{
            {"rule_id", m.id},
            {"group_name", m.name},
            {"matched", nullptr},
            {"matched_keywords", nlohmann::json::array()},
            {"evidence", nlohmann::json::array()},
        };
    };
    nlohmann::json lending = nlohmann::json::array();
    nlohmann::json gaming = nlohmann::json::array();
    for (const auto& m : kGroupCatalog) {
        if (m.isLending) lending.push_back(emptyGroup(m));
        else gaming.push_back(emptyGroup(m));
    }
    return {
        {"customer_type", "unknown"},
        {"customer_type_confidence", 0.0},
        {"user_type", {
            {"is_lending_user", nullptr},
            {"is_gaming_user", nullptr},
            {"lending_groups", std::move(lending)},
            {"gaming_groups", std::move(gaming)},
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
        if (auto e = validateStringArray(g["evidence"], "evidence", 5); !e.empty())
            return e;
        if (expectNullMatched) {
            if (!g["matched_keywords"].empty() || !g["evidence"].empty())
                return "unavailable group must have empty keywords and evidence";
        } else {
            const bool isMatched = g["matched"].get<bool>();
            if (isMatched && g["matched_keywords"].empty())
                return "matched group must have non-empty matched_keywords";
            if (!isMatched && (!g["matched_keywords"].empty() || !g["evidence"].empty()))
                return "unmatched group must have empty keywords and evidence";
        }
    }
    return "";
}

namespace {

std::string canonicalizeGroupKeyword(const std::string& gid, const std::string& rawKw) {
    static const std::unordered_map<std::string, std::set<std::string>> kCanonical = {
        {"L01", {"repayment", "settlement", "overdue", "due_date", "bill", "debt", "penalty", "late_fee", "interest"}},
        {"L02", {"cannot_borrow_again", "credit_record", "credit_score", "collection_letter", "legal_referral", "credit_bureau_report"}},
        {"L03", {"loan", "borrow", "credit_limit", "limit_increase", "drawdown", "interest_free_coupon", "zero_interest", "due_date"}},
        {"L04", {"GCash", "Maya", "PayMaya", "7-Eleven", "ShopeePay", "BPI", "qr_code"}},
        {"G01", {"online_casino", "player", "player_account", "username"}},
        {"G02", {"deposit", "withdraw", "cashback", "free_play", "upgrade_agent", "play_experience_check"}},
    };
    auto cit = kCanonical.find(gid);
    if (cit == kCanonical.end()) return "";
    if (cit->second.count(rawKw)) return rawKw;

    std::string low = rawKw;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    auto trimWs = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string{};
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    low = trimWs(low);
    if (low.empty()) return "";

    // Case-insensitive & separator-normalized lookup against canonical set itself
    std::string snake = low;
    for (char& ch : snake) {
        if (ch == '-' || ch == ' ') ch = '_';
    }
    for (const auto& canon : cit->second) {
        std::string clow = canon;
        std::transform(clow.begin(), clow.end(), clow.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low == clow || snake == clow) return canon;
    }

    static const std::unordered_map<std::string, std::unordered_map<std::string, std::string>> kAliases = {
        {"L01", {
            {"还款", "repayment"}, {"repay", "repayment"}, {"payment", "repayment"},
            {"bayad", "repayment"}, {"magbayad", "repayment"}, {"pagbabayad", "repayment"},
            {"结清", "settlement"}, {"settle", "settlement"}, {"fully paid", "settlement"},
            {"逾期", "overdue"}, {"past due", "overdue"},
            {"到期", "due_date"}, {"due date", "due_date"}, {"judate", "due_date"},
            {"账单", "bill"}, {"billing", "bill"}, {"loan statement", "bill"},
            {"欠款", "debt"}, {"balance", "debt"}, {"balanse", "debt"}, {"utang", "debt"},
            {"罚金", "penalty"}, {"multa", "penalty"},
            {"滞纳金", "late_fee"}, {"late fee", "late_fee"},
            {"利息", "interest"}, {"interes", "interest"},
        }},
        {"L02", {
            {"以后借不到", "cannot_borrow_again"}, {"cannot borrow again", "cannot_borrow_again"}, {"blacklist", "cannot_borrow_again"},
            {"信用记录", "credit_record"}, {"credit record", "credit_record"}, {"credit history", "credit_record"},
            {"信用评分", "credit_score"}, {"credit score", "credit_score"},
            {"催收函", "collection_letter"}, {"collection letter", "collection_letter"}, {"demand letter", "collection_letter"}, {"formal notice", "collection_letter"},
            {"转法务", "legal_referral"}, {"legal", "legal_referral"}, {"legal action", "legal_referral"}, {"legal dept", "legal_referral"},
            {"向征信机构报送", "credit_bureau_report"}, {"cic", "credit_bureau_report"}, {"credit bureau", "credit_bureau_report"},
        }},
        {"L03", {
            {"贷款", "loan"}, {"lending", "loan"}, {"cash loan", "loan"}, {"paylater", "loan"},
            {"pautang", "loan"}, {"financing", "loan"}, {"skyro", "loan"}, {"atome", "loan"},
            {"mocamoca", "loan"}, {"moca moca", "loan"}, {"mocha mocha", "loan"}, {"juanhand", "loan"},
            {"借款", "borrow"}, {"mangutang", "borrow"},
            {"额度", "credit_limit"}, {"credit limit", "credit_limit"},
            {"提额", "limit_increase"}, {"limit increase", "limit_increase"}, {"credit limit increase", "limit_increase"},
            {"提款", "drawdown"}, {"disbursement", "drawdown"}, {"loan release", "drawdown"},
            {"免息券", "interest_free_coupon"}, {"interest-free coupon", "interest_free_coupon"},
            {"零利息", "zero_interest"}, {"zero interest", "zero_interest"},
            {"到期", "due_date"}, {"due date", "due_date"},
        }},
        {"L04", {
            {"gcash", "GCash"}, {"g-cash", "GCash"},
            {"maya", "Maya"}, {"maya bank", "Maya"},
            {"paymaya", "PayMaya"},
            {"7-eleven", "7-Eleven"}, {"seven eleven", "7-Eleven"}, {"7 eleven", "7-Eleven"},
            {"shopeepay", "ShopeePay"}, {"bpi", "BPI"},
            {"二维码", "qr_code"}, {"qr", "qr_code"}, {"qr code", "qr_code"}, {"qrph", "qr_code"},
        }},
        {"G01", {
            {"在线赌场", "online_casino"}, {"online casino", "online_casino"}, {"casino", "online_casino"},
            {"jili", "online_casino"}, {"jiligg", "online_casino"}, {"bingo plus", "online_casino"},
            {"bingoplus", "online_casino"}, {"arenaplus", "online_casino"}, {"arena plus", "online_casino"},
            {"casino plus", "online_casino"}, {"playtime", "online_casino"}, {"okbet", "online_casino"},
            {"玩家", "player"},
            {"玩家账户", "player_account"}, {"player account", "player_account"}, {"vip account", "player_account"},
            {"用户名", "username"}, {"user id", "username"},
        }},
        {"G02", {
            {"充值", "deposit"}, {"deposits", "deposit"}, {"top up", "deposit"}, {"top-up", "deposit"}, {"cash in", "deposit"},
            {"提现", "withdraw"}, {"withdrawal", "withdraw"}, {"cash out", "withdraw"},
            {"返现", "cashback"}, {"rebate", "cashback"}, {"bonus", "cashback"},
            {"免费试玩", "free_play"}, {"free play", "free_play"}, {"free trial", "free_play"}, {"free spins", "free_play"},
            {"升级代理", "upgrade_agent"}, {"upgrade agent", "upgrade_agent"},
            {"玩得还顺不顺利", "play_experience_check"},
        }},
    };
    if (auto ait = kAliases.find(gid); ait != kAliases.end()) {
        if (auto mit = ait->second.find(low); mit != ait->second.end())
            return mit->second;
    }
    return "";
}

} // namespace

nlohmann::json normalizeLlmOutput(const nlohmann::json& raw) {
    if (!raw.is_object())
        throw std::runtime_error("LLM output must be a JSON object");

    // Full format pass-through (backwards compatible with mocks & full schema outputs)
    if (raw.contains("customer_type") && raw.contains("user_type"))
        return raw;

    // Compact format: {"t": "...", "c": 0.95, "h": [{"g": "L01", "k": [...], "e": [...]}]}
    if (!raw.contains("t") || !raw["t"].is_string())
        throw std::runtime_error("compact LLM output missing string field 't'");
    if (!raw.contains("c") || !raw["c"].is_number())
        throw std::runtime_error("compact LLM output missing numeric field 'c'");
    const double conf = raw["c"].get<double>();
    if (!std::isfinite(conf) || conf < 0.0 || conf > 1.0)
        throw std::runtime_error("compact LLM output 'c' out of [0, 1]");
    if (!raw.contains("h") || !raw["h"].is_array())
        throw std::runtime_error("compact LLM output missing array field 'h'");

    std::unordered_map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>> hits;
    for (const auto& item : raw["h"]) {
        if (!item.is_object() || !item.contains("g") || !item["g"].is_string())
            throw std::runtime_error("compact hit missing string field 'g'");
        const auto gid = item["g"].get<std::string>();
        bool known = false;
        for (const auto& m : kGroupCatalog)
            if (gid == m.id) known = true;
        if (!known)
            throw std::runtime_error("compact hit has unknown group id: " + gid);
        auto& [kws, evs] = hits[gid];
        if (item.contains("k") && item["k"].is_array()) {
            for (const auto& k : item["k"]) {
                if (k.is_string() && !k.get<std::string>().empty()) {
                    const auto s = canonicalizeGroupKeyword(gid, k.get<std::string>());
                    if (!s.empty() && std::find(kws.begin(), kws.end(), s) == kws.end() && kws.size() < 32)
                        kws.push_back(s);
                }
            }
        }
        if (item.contains("e") && item["e"].is_array()) {
            for (const auto& e : item["e"]) {
                if (e.is_string() && !e.get<std::string>().empty() && evs.size() < 5)
                    evs.push_back(e.get<std::string>());
            }
        }
    }

    // "due_date" belongs to BOTH L01 and L03; deterministically sync dual membership.
    auto syncDue = [&](const char* srcId, const char* dstId) {
        auto it = hits.find(srcId);
        if (it == hits.end()) return;
        const auto& srcKws = it->second.first;
        if (std::find(srcKws.begin(), srcKws.end(), "due_date") == srcKws.end()) return;
        const std::string firstEv = it->second.second.empty() ? std::string{} : it->second.second.front();
        auto& [dstKws, dstEvs] = hits[dstId];
        if (std::find(dstKws.begin(), dstKws.end(), "due_date") == dstKws.end())
            dstKws.push_back("due_date");
        if (dstEvs.empty() && !firstEv.empty())
            dstEvs.push_back(firstEv);
    };
    syncDue("L01", "L03");
    syncDue("L03", "L01");

    bool anyLending = false, anyGaming = false;
    nlohmann::json lending = nlohmann::json::array();
    nlohmann::json gaming = nlohmann::json::array();
    for (const auto& m : kGroupCatalog) {
        auto it = hits.find(m.id);
        const bool matched = (it != hits.end() && !it->second.first.empty());
        nlohmann::json entry = {
            {"rule_id", m.id},
            {"group_name", m.name},
            {"matched", matched},
            {"matched_keywords", matched ? nlohmann::json(it->second.first) : nlohmann::json::array()},
            {"evidence", matched ? nlohmann::json(it->second.second) : nlohmann::json::array()},
        };
        if (m.isLending) {
            if (matched) anyLending = true;
            lending.push_back(std::move(entry));
        } else {
            if (matched) anyGaming = true;
            gaming.push_back(std::move(entry));
        }
    }

    std::string ctype = raw["t"].get<std::string>();
    // Deterministically align customer_type with matched groups
    if (anyLending && anyGaming) ctype = "both";
    else if (anyLending) ctype = "lending";
    else if (anyGaming) ctype = "gaming";
    else if (ctype != "other" && ctype != "unknown") ctype = "unknown";

    return {
        {"customer_type", ctype},
        {"customer_type_confidence", conf},
        {"user_type", {
            {"is_lending_user", anyLending},
            {"is_gaming_user", anyGaming},
            {"lending_groups", std::move(lending)},
            {"gaming_groups", std::move(gaming)},
        }},
    };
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

    if (!j.contains("user_type") || !j["user_type"].is_object())
        return "missing user_type object";
    const auto& ut = j["user_type"];
    if (!ut.contains("is_lending_user") || !ut.contains("is_gaming_user"))
        return "missing is_lending_user or is_gaming_user";
    const bool unavailable = ut["is_lending_user"].is_null() && ut["is_gaming_user"].is_null();
    if (!unavailable && (!ut["is_lending_user"].is_boolean() || !ut["is_gaming_user"].is_boolean()))
        return "is_lending_user and is_gaming_user must both be boolean or both be null";
    if (!ut.contains("lending_groups") || !ut.contains("gaming_groups"))
        return "missing lending_groups or gaming_groups";
    bool anyLending = false, anyGaming = false;
    if (auto e = validateGroupArray(ut["lending_groups"], {"L01", "L02", "L03", "L04"}, unavailable, anyLending); !e.empty())
        return "lending_groups: " + e;
    if (auto e = validateGroupArray(ut["gaming_groups"], {"G01", "G02"}, unavailable, anyGaming); !e.empty())
        return "gaming_groups: " + e;
    const auto ctype = j["customer_type"].get<std::string>();
    if (!unavailable) {
        const bool isL = ut["is_lending_user"].get<bool>();
        const bool isG = ut["is_gaming_user"].get<bool>();
        if (isL != anyLending)
            return "is_lending_user does not match lending_groups";
        if (isG != anyGaming)
            return "is_gaming_user does not match gaming_groups";
        const bool typeOk =
            (isL && isG && ctype == "both") ||
            (isL && !isG && ctype == "lending") ||
            (!isL && isG && ctype == "gaming") ||
            (!isL && !isG && (ctype == "other" || ctype == "unknown"));
        if (!typeOk)
            return "customer_type inconsistent with is_lending_user/is_gaming_user";
    } else if (ctype != "unknown") {
        return "unavailable labels require customer_type=unknown";
    }
    return "";
}

static std::string stripCodeFence(const std::string& text) {
    std::string s = text;
    auto l = s.find_first_not_of(" \t\r\n");
    if (l == std::string::npos) return "";
    s = s.substr(l);
    if (s.rfind("```", 0) == 0) {
        const auto nl = s.find('\n');
        s = (nl == std::string::npos) ? s.substr(3) : s.substr(nl + 1);
    }
    auto r = s.find_last_not_of(" \t\r\n");
    if (r != std::string::npos) s = s.substr(0, r + 1);
    if (s.size() >= 3 && s.substr(s.size() - 3) == "```")
        s = s.substr(0, s.size() - 3);
    l = s.find_first_not_of(" \t\r\n");
    r = s.find_last_not_of(" \t\r\n");
    return l == std::string::npos ? "" : s.substr(l, r - l + 1);
}

static std::string utf8SafePrefix(const std::string& s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t cut = maxBytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    return s.substr(0, cut);
}

static std::string utf8SafeSuffix(const std::string& s, size_t maxBytes) {
    if (s.size() <= maxBytes) return s;
    size_t start = s.size() - maxBytes;
    while (start < s.size() && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) ++start;
    return s.substr(start);
}

static std::string readFile(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::string shortChannelTag(const std::string& speakerId, const std::string& role) {
    if (role == "agent") return "A";
    if (role == "customer") return "C";
    if (speakerId.rfind("channel-", 0) == 0 && speakerId.size() > 8)
        return "ch" + speakerId.substr(8);
    return speakerId.empty() ? "ch0" : speakerId;
}

static std::string collapseRepeatedPhrases(const std::string& text) {
    // Collapse consecutive Whisper hallucination loops (1..8 word phrases repeated >= 3 times)
    // down to 2 repetitions. Keeping 2 preserves legitimate doubled brand names (e.g. "Moca Moca").
    std::vector<std::string> words;
    std::vector<std::string> norms;
    size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        if (pos >= text.size()) break;
        size_t end = pos;
        while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))) ++end;
        std::string w = text.substr(pos, end - pos);
        std::string n;
        n.reserve(w.size());
        for (unsigned char c : w) {
            if (std::isalnum(c)) n.push_back(static_cast<char>(std::tolower(c)));
            else if (c >= 0x80) n.push_back(static_cast<char>(c));
        }
        words.push_back(std::move(w));
        norms.push_back(std::move(n));
        pos = end;
    }
    if (words.size() < 3) return text;

    std::string out;
    out.reserve(text.size());
    auto appendWord = [&](const std::string& w) {
        if (!out.empty()) out.push_back(' ');
        out += w;
    };

    size_t i = 0;
    while (i < words.size()) {
        size_t bestUnit = 0;
        size_t bestReps = 0;
        const size_t maxUnit = std::min<size_t>(8, (words.size() - i) / 3);
        for (size_t unit = 1; unit <= maxUnit; ++unit) {
            bool nonEmpty = false;
            for (size_t k = 0; k < unit; ++k) {
                if (!norms[i + k].empty()) { nonEmpty = true; break; }
            }
            if (!nonEmpty) continue;
            size_t reps = 1;
            while (i + (reps + 1) * unit <= words.size()) {
                bool match = true;
                for (size_t k = 0; k < unit; ++k) {
                    if (norms[i + reps * unit + k] != norms[i + k]) { match = false; break; }
                }
                if (!match) break;
                ++reps;
            }
            if (reps >= 3) {
                bestUnit = unit;
                bestReps = reps;
                break;
            }
        }
        if (bestUnit > 0) {
            for (size_t k = 0; k < bestUnit * 2; ++k) appendWord(words[i + k]);
            i += bestUnit * bestReps;
        } else {
            appendWord(words[i]);
            ++i;
        }
    }
    return out;
}

static std::string compactTranscriptBody(const TranscriptCall& call) {
    // Merge adjacent turns from the same speaker/channel first, then sanitize to prevent cross-segment injection.
    std::vector<std::pair<std::string, std::string>> merged;
    for (const auto& seg : call.segments) {
        std::string text = stripWhisperNoiseTags(seg.raw_text);
        auto l = text.find_first_not_of(" \t\r\n");
        if (l == std::string::npos) continue;
        auto r = text.find_last_not_of(" \t\r\n");
        text = text.substr(l, r - l + 1);
        if (text.empty()) continue;
        std::string tag = shortChannelTag(seg.speaker_id, seg.speaker_role);
        if (!merged.empty() && merged.back().first == tag) {
            merged.back().second += " ";
            merged.back().second += text;
        } else {
            merged.emplace_back(std::move(tag), std::move(text));
        }
    }
    std::ostringstream oss;
    for (size_t i = 0; i < merged.size(); ++i) {
        if (i > 0) oss << '\n';
        oss << '[' << merged[i].first << "] " << collapseRepeatedPhrases(sanitizeForPrompt(merged[i].second));
    }
    std::string body = oss.str();
    const int maxChars = env::boundedInt("DASHSCOPE_MAX_TRANSCRIPT_CHARS", 6000, 200, 100000);
    if (body.size() > static_cast<size_t>(maxChars)) {
        const size_t headLen = static_cast<size_t>(maxChars) * 45 / 100;
        const size_t tailLen = static_cast<size_t>(maxChars) * 40 / 100;
        const size_t midBudget = static_cast<size_t>(maxChars) - headLen - tailLen;

        // Preserve high-signal middle lines (L02 legal/credit, G01/G02 gaming, L04 payment) before truncating.
        static const std::regex kMidSignalRe(
            R"(credit|accredited|cic\b|legal|notice|letter|blacklist|re-?loan|casino|bingo|jili|arena|bonus|rebate|gcash|maya|bpi|7-?eleven|shopeepay)",
            std::regex_constants::icase);
        std::string head = utf8SafePrefix(body, headLen);
        std::string tail = utf8SafeSuffix(body, tailLen);
        std::string midSnippets;
        if (body.size() > head.size() + tail.size() && midBudget > 64) {
            std::istringstream midIn(body.substr(head.size(), body.size() - head.size() - tail.size()));
            std::string line;
            while (std::getline(midIn, line)) {
                if (line.empty() || !std::regex_search(line, kMidSignalRe)) continue;
                if (midSnippets.size() + line.size() + 1 > midBudget) continue;
                if (!midSnippets.empty()) midSnippets += '\n';
                midSnippets += line;
            }
        }
        body = head + "\n...[truncated]...\n";
        if (!midSnippets.empty()) body += midSnippets + "\n...[truncated]...\n";
        body += tail;
    }
    return body;
}

static std::string sha256Hex(const std::string& input) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(), digest);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2, '\0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 0x0F];
    }
    return out;
}

// Thread-safe LRU cache keyed by SHA-256 of the inference policy and masked messages.
// Supports optional cross-process persistence via LLM_CACHE_FILE (JSONL).
struct TranscriptLruCache {
    std::mutex mu;
    std::mutex diskMu;
    std::list<std::pair<std::string, nlohmann::json>> items;
    std::unordered_map<std::string, std::list<std::pair<std::string, nlohmann::json>>::iterator> index;
    std::string loadedFile;
    size_t diskLines = 0;
    std::unordered_map<std::string, std::shared_future<nlohmann::json>> pending;

    void ensureLoadedLocked(const std::string& path) {
        if (path.empty() || path == loadedFile) return;
        loadedFile = path;
        diskLines = 0;
        std::ifstream in(path);
        if (!in) return;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            ++diskLines;
            try {
                auto obj = nlohmann::json::parse(line);
                if (!obj.is_object() || !obj.contains("k") || !obj["k"].is_string() || !obj.contains("v"))
                    continue;
                if (!validateLlmOutputSchema(obj["v"]).empty()) continue;
                const auto key = obj["k"].get<std::string>();
                auto it = index.find(key);
                if (it != index.end()) {
                    it->second->second = obj["v"];
                    items.splice(items.begin(), items, it->second);
                } else {
                    items.emplace_front(key, obj["v"]);
                    index[key] = items.begin();
                    if (items.size() > maxCacheEntries()) {
                        index.erase(items.back().first);
                        items.pop_back();
                    }
                }
            } catch (...) {
            }
        }
    }

    // Lookup and reservation are atomic. Only the owner may issue an HTTP request.
    bool reserve(const std::string& key, nlohmann::json& out, const std::string& cacheFile,
                 std::promise<nlohmann::json>& owner, std::shared_future<nlohmann::json>& wait) {
        std::lock_guard<std::mutex> lock(mu);
        ensureLoadedLocked(cacheFile);
        auto it = index.find(key);
        if (it == index.end()) {
            auto other = pending.find(key);
            if (other != pending.end()) {
                wait = other->second;
                return false;
            }
            pending.emplace(key, owner.get_future().share());
            return true;
        }
        items.splice(items.begin(), items, it->second);
        out = it->second->second;
        return false;
    }
    void release(const std::string& key) {
        std::lock_guard lock(mu);
        pending.erase(key);
    }
    void put(const std::string& key, const nlohmann::json& val, const std::string& cacheFile) {
        bool needCompact = false;
        std::vector<std::pair<std::string, nlohmann::json>> snapshot;
        {
            std::lock_guard<std::mutex> lock(mu);
            ensureLoadedLocked(cacheFile);
            auto it = index.find(key);
            if (it != index.end()) {
                it->second->second = val;
                items.splice(items.begin(), items, it->second);
            } else {
                items.emplace_front(key, val);
                index[key] = items.begin();
                if (items.size() > maxCacheEntries()) {
                    index.erase(items.back().first);
                    items.pop_back();
                }
            }
            if (!cacheFile.empty()) {
                ++diskLines;
                if (diskLines > maxCacheEntries() * 2) {
                    needCompact = true;
                    diskLines = items.size();
                    snapshot.assign(items.begin(), items.end());
                }
            }
        }
        if (!cacheFile.empty()) {
            std::lock_guard<std::mutex> dlock(diskMu);
            try {
                const auto parent = std::filesystem::path(cacheFile).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                if (needCompact) {
                    const std::string tmp = cacheFile + ".tmp." + std::to_string(platform::getPid());
#ifdef _WIN32
                    bool writeOk = false;
                    {
                        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                        if (out) {
                            writeOk = true;
                            for (auto rit = snapshot.rbegin(); rit != snapshot.rend() && writeOk; ++rit) {
                                const std::string row = nlohmann::json{{"k", rit->first}, {"v", rit->second}}.dump() + '\n';
                                out.write(row.data(), static_cast<std::streamsize>(row.size()));
                                if (!out) writeOk = false;
                            }
                            out.flush();
                            if (!out) writeOk = false;
                        }
                    }
                    std::error_code ec;
                    if (writeOk) {
                        platform::renameReplace(tmp, cacheFile, ec);
                        if (ec) {
                            std::filesystem::remove(tmp, ec);
                            LOG_WARN("dashscope", "failed to rename compacted LLM cache file");
                        }
                    } else {
                        std::filesystem::remove(tmp, ec);
                        LOG_WARN("dashscope", "failed to write compacted LLM cache file");
                    }
#else
                    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                    if (fd >= 0) {
                        bool writeOk = true;
                        for (auto rit = snapshot.rbegin(); rit != snapshot.rend() && writeOk; ++rit) {
                            const std::string row = nlohmann::json{{"k", rit->first}, {"v", rit->second}}.dump() + '\n';
                            size_t off = 0;
                            while (off < row.size()) {
                                const ssize_t n = ::write(fd, row.data() + off, row.size() - off);
                                if (n < 0) {
                                    if (errno == EINTR) continue;
                                    writeOk = false;
                                    break;
                                }
                                if (n == 0) { writeOk = false; break; }
                                off += static_cast<size_t>(n);
                            }
                        }
                        if (::close(fd) != 0) writeOk = false;
                        std::error_code ec;
                        if (writeOk) {
                            platform::renameReplace(tmp, cacheFile, ec);
                            if (ec) {
                                std::filesystem::remove(tmp, ec);
                                LOG_WARN("dashscope", "failed to rename compacted LLM cache file");
                            }
                        } else {
                            std::filesystem::remove(tmp, ec);
                            LOG_WARN("dashscope", "failed to write compacted LLM cache file");
                        }
                    }
#endif
                } else {
#ifdef _WIN32
                    std::ofstream out(cacheFile, std::ios::binary | std::ios::app);
                    if (out) {
                        const std::string row = nlohmann::json{{"k", key}, {"v", val}}.dump() + '\n';
                        out.write(row.data(), static_cast<std::streamsize>(row.size()));
                        if (!out) LOG_WARN("dashscope", "failed to append LLM cache entry");
                    }
#else
                    int fd = ::open(cacheFile.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
                    if (fd >= 0) {
                        const std::string row = nlohmann::json{{"k", key}, {"v", val}}.dump() + '\n';
                        if (::write(fd, row.data(), row.size()) < 0)
                            LOG_WARN("dashscope", "failed to append LLM cache entry");
                        ::close(fd);
                    }
#endif
                }
            } catch (const std::exception& e) {
                LOG_WARN("dashscope", std::string("LLM disk cache write failed: ") + e.what());
            }
        }
    }
    void clear() {
        std::lock_guard<std::mutex> lock(mu);
        items.clear();
        index.clear();
        loadedFile.clear();
        diskLines = 0;
    }
};

static TranscriptLruCache& transcriptCache() {
    static TranscriptLruCache cache;
    return cache;
}

void clearLlmTranscriptCache() {
    transcriptCache().clear();
}

static std::vector<std::string> cleanTranscriptSegments(const TranscriptCall& call) {
    std::vector<std::string> out;
    out.reserve(call.segments.size());
    for (const auto& seg : call.segments)
        out.push_back(sanitizeForPrompt(stripWhisperNoiseTags(seg.raw_text)));
    return out;
}

static bool isTrivialGreetingCleaned(const std::vector<std::string>& segments) {
    static const std::set<std::string> kTrivialWords = {
        "hello", "halo", "helo", "hi", "hey", "yes", "yeah", "yep", "no", "nope",
        "ok", "okay", "opo", "po", "oho", "ho", "bye", "goodbye", "thank", "thanks",
        "you", "salamat", "sorry", "excuse", "me", "maam", "mam", "sir", "good",
        "morning", "afternoon", "evening", "um", "uh", "ah", "oh", "hmm", "hm",
        "huh", "ha", "wait", "lang", "sandali", "wrong", "number", "dial", "please",
        "pls", "sige", "oo", "hindi", "wala", "teka",
        "magandang", "maganda", "umaga", "hapon", "gabi", "lo", "for", "answering",
    };
    size_t wordCount = 0;
    for (const auto& text : segments) {
        std::string token;
        auto flushToken = [&]() -> bool {
            if (token.empty()) return true;
            ++wordCount;
            if (wordCount > 6) return false;
            if (!kTrivialWords.count(token)) return false;
            token.clear();
            return true;
        };
        for (unsigned char c : text) {
            if (std::isalnum(c)) {
                if (std::isdigit(c)) return false; // Any digit could be amount/phone/account/date
                token.push_back(static_cast<char>(std::tolower(c)));
            } else if (c >= 0x80) {
                return false; // Non-ASCII (e.g., Chinese/accented) -> send to LLM
            } else if (c == '\'') {
                // Skip apostrophe inside contractions/ma'am
            } else {
                if (!flushToken()) return false;
            }
        }
        if (!flushToken()) return false;
    }
    return wordCount > 0;
}

bool isTrivialGreetingTranscript(const TranscriptCall& call) {
    return isTrivialGreetingCleaned(cleanTranscriptSegments(call));
}

static bool isCarrierVoicemailCleaned(const std::vector<std::string>& segments) {
    // Strict whitelist short-circuit for standard PH carrier / voicemail prompts.
    // Any digit, non-ASCII text, or unrecognized residual word falls back to LLM.
    std::string normalized;
    for (const auto& text : segments) {
        for (unsigned char c : text) {
            if (std::isdigit(c) || c >= 0x80) return false;
            if (std::isalpha(c)) {
                normalized.push_back(static_cast<char>(std::tolower(c)));
            } else if (c != '\'') {
                if (!normalized.empty() && normalized.back() != ' ') normalized.push_back(' ');
            }
        }
        if (!normalized.empty() && normalized.back() != ' ') normalized.push_back(' ');
    }
    if (!normalized.empty() && normalized.back() == ' ') normalized.pop_back();
    if (normalized.empty() || normalized.size() > 400) return false;

    static const std::array<const char*, 22> kStrongVoicemailCues = {
        "subscriber cannot be reached",
        "cannot be reached at the moment",
        "out of coverage area",
        "number you have dialed",
        "number you dialed",
        "automated voice messaging system",
        "voice messaging system",
        "leave a message after the tone",
        "leave your message after the beep",
        "leave a message after the beep",
        "mailbox is full",
        "cannot be completed as dialed",
        "ang numerong iyong tinatawagan",
        "ang numerong tinatawagan",
        "hindi maabot sa ngayon",
        "hindi makontak sa ngayon",
        "forwarded to voicemail",
        "person youre trying to reach",
        "record your name and reason for calling",
        "ai assistant recording this call",
        "leave a message at the tone",
        "leave a message at the town",
    };

    const std::string padded = " " + normalized + " ";
    bool hasStrongCue = false;
    for (const char* cue : kStrongVoicemailCues) {
        if (padded.find(std::string(" ") + cue + " ") != std::string::npos) {
            hasStrongCue = true;
            break;
        }
    }
    if (!hasStrongCue) return false;

    static const std::array<const char*, 36> kTemplatePhrases = {
        "your call has been forwarded to an automated voice messaging system",
        "your call has been forwarded to a voice messaging system",
        "the subscriber cannot be reached",
        "subscriber cannot be reached",
        "cannot be reached at the moment",
        "either unattended or out of coverage area",
        "out of coverage area",
        "the number you have dialed is",
        "the number you dialed is",
        "number you have dialed",
        "number you dialed",
        "automated voice messaging system",
        "voice messaging system",
        "at the tone please record your message",
        "please record your message",
        "when you have finished recording",
        "you may hang up or press",
        "leave a message after the tone",
        "leave your message after the beep",
        "leave a message after the beep",
        "please try your call later",
        "please try again later",
        "please call again later",
        "is not available at the moment",
        "is currently unavailable",
        "is busy at the moment",
        "cannot be completed as dialed",
        "check the number and dial again",
        "mailbox is full",
        "voice mailbox",
        "ang numerong iyong tinatawagan ay",
        "ang numerong tinatawagan mo ay",
        "hindi maabot sa ngayon",
        "hindi makontak sa ngayon",
        "pakisubukan muli mamaya",
        "subukan muli mamaya",
    };

    std::string residual = padded;
    for (const char* phrase : kTemplatePhrases) {
        const std::string needle = std::string(" ") + phrase + " ";
        size_t pos = residual.find(needle);
        while (pos != std::string::npos) {
            residual.replace(pos, needle.size(), " ");
            pos = residual.find(needle, pos);
        }
    }

    static const std::set<std::string> kAllowedResidualWords = {
        "the", "a", "an", "is", "are", "be", "to", "of", "or", "and", "at", "in", "on", "for", "by", "if",
        "all", "this", "that", "as", "its", "your", "you", "youre", "ill", "im", "i", "we", "who", "why",
        "when", "have", "has", "been", "may", "can", "see", "call", "calling", "number", "phone", "line",
        "subscriber", "person", "moment", "now", "later", "please", "sorry", "thank", "thanks", "goodbye",
        "bye", "hello", "hi", "try", "trying", "reach", "again", "after", "tone", "town", "patone", "atone",
        "beep", "message", "voicemail", "voice", "messaging", "system", "automated", "mailbox", "hang", "up",
        "cannot", "cant", "isnt", "not", "available", "unavailable", "busy", "reached", "forwarded",
        "record", "recording", "finished", "finish", "talking", "leave", "name", "reason", "ai", "assistant",
        "say", "either", "unattended", "out", "coverage", "area", "dialed", "completed", "check", "dial",
        "press", "currently", "po", "ay", "na", "sa", "ng", "wala", "muli", "mamaya", "ang", "mo", "iyong",
        "hindi", "maabot", "makontak", "numerong", "tinatawagan", "pakisubukan", "subukan",
    };

    std::istringstream iss(residual);
    std::string w;
    while (iss >> w) {
        if (!kAllowedResidualWords.count(w)) return false;
    }
    return true;
}

bool isCarrierVoicemailTranscript(const TranscriptCall& call) {
    return isCarrierVoicemailCleaned(cleanTranscriptSegments(call));
}

static bool isOtpCleaned(const std::vector<std::string>& segments) {
    // Strict whitelist short-circuit for pure automated OTP / verification-code voice calls.
    // Any non-ASCII text or unrecognized business/brand word falls back to LLM.
    std::string normalized;
    for (const auto& text : segments) {
        for (unsigned char c : text) {
            if (c >= 0x80) return false;
            if (std::isalnum(c)) {
                normalized.push_back(static_cast<char>(std::tolower(c)));
            } else if (c != '\'') {
                if (!normalized.empty() && normalized.back() != ' ') normalized.push_back(' ');
            }
        }
        if (!normalized.empty() && normalized.back() != ' ') normalized.push_back(' ');
    }
    if (!normalized.empty() && normalized.back() == ' ') normalized.pop_back();
    if (normalized.empty() || normalized.size() > 300) return false;

    static const std::array<const char*, 6> kStrongOtpCues = {
        "one time password",
        "onetime password",
        "one time pin",
        "verification code",
        "security code",
        "otp code",
    };
    const std::string padded = " " + normalized + " ";
    bool hasStrongCue = false;
    for (const char* cue : kStrongOtpCues) {
        if (padded.find(std::string(" ") + cue + " ") != std::string::npos) {
            hasStrongCue = true;
            break;
        }
    }
    if (!hasStrongCue) return false;

    static const std::set<std::string> kAllowedOtpWords = {
        "your", "the", "a", "an", "is", "are", "this", "that", "it", "to", "for", "of", "in", "on", "with", "anyone",
        "one", "time", "onetime", "password", "pin", "otp", "verification", "security", "code", "number", "passcode",
        "do", "not", "dont", "never", "share", "give", "tell", "repeat", "again", "once", "more", "i", "will",
        "please", "enter", "use", "valid", "minutes", "seconds", "thank", "you", "goodbye", "bye", "hello", "hi",
        "zero", "oh", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    };

    std::istringstream iss(normalized);
    std::string w;
    while (iss >> w) {
        bool allDigits = !w.empty() && std::all_of(w.begin(), w.end(), [](unsigned char c) { return std::isdigit(c); });
        if (!allDigits && !kAllowedOtpWords.count(w)) return false;
    }
    return true;
}

bool isOtpTranscript(const TranscriptCall& call) {
    return isOtpCleaned(cleanTranscriptSegments(call));
}

static std::string normalizeCacheMessages(const nlohmann::json& messages) {
    // Normalize case, punctuation and whitespace ONLY inside <UNTRUSTED_TRANSCRIPT>...</UNTRUSTED_TRANSCRIPT>,
    // preserving outer metadata (e.g. lang:tl-PH) and delimiter boundaries verbatim.
    nlohmann::json copy = messages;
    if (copy.is_array() && !copy.empty() && copy.back().is_object() &&
        copy.back().contains("content") && copy.back()["content"].is_string()) {
        const auto& raw = copy.back()["content"].get_ref<const std::string&>();
        constexpr std::string_view openTag = "<UNTRUSTED_TRANSCRIPT>\n";
        constexpr std::string_view closeTag = "\n</UNTRUSTED_TRANSCRIPT>";
        const size_t bodyStart = raw.find(openTag);
        const size_t bodyEnd = raw.rfind(closeTag);
        if (bodyStart != std::string::npos && bodyEnd != std::string::npos && bodyEnd >= bodyStart + openTag.size()) {
            const size_t innerStart = bodyStart + openTag.size();
            std::string norm;
            norm.reserve(bodyEnd - innerStart);
            bool prevSpace = false;
            for (size_t idx = innerStart; idx < bodyEnd; ++idx) {
                const unsigned char c = static_cast<unsigned char>(raw[idx]);
                if (std::isalnum(c)) {
                    norm.push_back(static_cast<char>(std::tolower(c)));
                    prevSpace = false;
                } else if (c >= 0x80) {
                    norm.push_back(static_cast<char>(c));
                    prevSpace = false;
                } else if (!prevSpace && !norm.empty()) {
                    norm.push_back(' ');
                    prevSpace = true;
                }
            }
            if (!norm.empty() && norm.back() == ' ') norm.pop_back();
            copy.back()["content"] = raw.substr(0, innerStart) + norm + raw.substr(bodyEnd);
        }
    }
    return copy.dump();
}

static nlohmann::json trivialGreetingLabels() {
    nlohmann::json lending = nlohmann::json::array();
    nlohmann::json gaming = nlohmann::json::array();
    for (const auto& m : kGroupCatalog) {
        nlohmann::json entry = {
            {"rule_id", m.id},
            {"group_name", m.name},
            {"matched", false},
            {"matched_keywords", nlohmann::json::array()},
            {"evidence", nlohmann::json::array()},
        };
        if (m.isLending) lending.push_back(std::move(entry));
        else gaming.push_back(std::move(entry));
    }
    return {
        {"customer_type", "unknown"},
        {"customer_type_confidence", 0.95},
        {"user_type", {
            {"is_lending_user", false},
            {"is_gaming_user", false},
            {"lending_groups", std::move(lending)},
            {"gaming_groups", std::move(gaming)},
        }},
    };
}

nlohmann::json buildInferenceMessages(const TranscriptCall& call, const std::string& systemPromptPath,
                                      const std::string& fewshotPath, const std::string& schemaPath) {
    std::string systemText = readFile(systemPromptPath);
    if (systemText.empty())
        throw std::runtime_error("cannot read system prompt: " + systemPromptPath);
    if (env::envFlag("DASHSCOPE_INCLUDE_FULL_SCHEMA_IN_PROMPT", false)) {
        std::string schemaText = readFile(schemaPath);
        if (!schemaText.empty())
            systemText += "\nFull schema reference:\n" + schemaText;
    }

    nlohmann::json messages = nlohmann::json::array();
    messages.push_back({{"role", "system"}, {"content", systemText}});

    const int fewshotCount = env::boundedInt("DASHSCOPE_FEWSHOT_COUNT", 0, 0, 5);
    if (fewshotCount > 0) {
        std::string fewshotStr = readFile(fewshotPath);
        if (!fewshotStr.empty()) {
            try {
                auto examples = nlohmann::json::parse(fewshotStr);
                if (examples.is_array()) {
                    for (int i = 0; i < fewshotCount && static_cast<size_t>(i) < examples.size(); ++i) {
                        const auto& ex = examples[static_cast<size_t>(i)];
                        if (!ex.is_object() || !ex.contains("input_excerpt") || !ex.contains("expected_output"))
                            continue;
                        const auto& excerpt = ex.at("input_excerpt");
                        messages.push_back({
                            {"role", "user"},
                            {"content", excerpt.is_string() ? excerpt.get<std::string>() : excerpt.dump()},
                        });
                        messages.push_back({{"role", "assistant"}, {"content", ex.at("expected_output").dump()}});
                    }
                }
            } catch (const std::exception& e) {
                LOG_WARN("dashscope", std::string("few-shot parse failed, continuing without: ") + e.what());
            }
        }
    }

    std::string userContent = "lang:" + call.detected_language;
    userContent += "\n<UNTRUSTED_TRANSCRIPT>\n" + compactTranscriptBody(call) + "\n</UNTRUSTED_TRANSCRIPT>";
    messages.push_back({{"role", "user"}, {"content", std::move(userContent)}});
    return messages;
}

// This WorkBuddy route still reports reasoning tokens with enable_thinking=false.
// Keep single-call reviews on their original settings by default unless DEEPSEEK_SINGLE_REASONING_EFFORT is set.
static bool disableBatchReasoning(const std::string& model) {
    return model == "workbuddy-ai/deepseek-v4.1-flash" &&
           env::envFlag("DASHSCOPE_DISABLE_THINKING", true) &&
           env::envFlag("DEEPSEEK_BATCH_NO_REASONING", true);
}

static std::string singleReasoningEffort(const std::string& model) {
    if (model != "workbuddy-ai/deepseek-v4.1-flash" || !env::envFlag("DASHSCOPE_DISABLE_THINKING", true))
        return "";
    auto raw = env::envOrDef("DEEPSEEK_SINGLE_REASONING_EFFORT", "");
    std::transform(raw.begin(), raw.end(), raw.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (raw == "none" || raw == "low" || raw == "medium" || raw == "high")
        return raw;
    return "";
}

static nlohmann::json invokeRawJsonOnce(const std::string& model, const nlohmann::json& messages,
                                        const std::string& base, const std::string& secret,
                                        int maxTokens, size_t batchCount, int& retries) {
    nlohmann::json request = {
        {"model", model},
        {"messages", messages},
        {"temperature", 0.0},
        {"response_format", {{"type", "json_object"}}},
        {"max_tokens", maxTokens},
    };
    if (env::envFlag("DASHSCOPE_DISABLE_THINKING", true))
        request["enable_thinking"] = false;
    if (batchCount > 1 && disableBatchReasoning(model)) {
        request["reasoning_effort"] = "none";
    } else if (batchCount == 1) {
        if (auto effort = singleReasoningEffort(model); !effort.empty())
            request["reasoning_effort"] = effort;
    }
    const auto url = base + "/chat/completions";
    const auto body = request.dump();
    const auto timeoutMs = totalTimeoutMs();
    const long connectTimeout = env::boundedInt("DASHSCOPE_CONNECT_TIMEOUT_SEC", 5, 1, 60);
    const auto noProxy = env::envOrDef("DASHSCOPE_NOPROXY", "127.0.0.1,localhost");
    const int maxRetries = env::boundedInt("DASHSCOPE_MAX_RETRIES", 2, 0, 5);

    auto backoff = std::chrono::milliseconds(300);
    for (;; ++retries) {
        const auto start = LogClock::now();
        long httpStatus = 0;
        auto fields = [&] {
            nlohmann::json f = {
                {"model", model},
                {"http_status", httpStatus},
                {"attempt", retries + 1},
                {"latency_ms", elapsedMs(start)},
            };
            f["batch_size"] = batchCount;
            return f;
        };
        try {
            const std::string raw = httpPost(url, body, secret, timeoutMs, connectTimeout, noProxy, httpStatus);
            nlohmann::json response;
            try {
                response = nlohmann::json::parse(raw);
            } catch (const std::exception&) {
                if (batchCount > 1) throw std::runtime_error("malformed upstream JSON");
                throw RetryableLlmRequest("malformed upstream JSON");
            }
            nlohmann::json usageFields = fields();
            if (response.contains("usage") && response["usage"].is_object()) {
                const auto& u = response["usage"];
                if (u.contains("prompt_tokens")) usageFields["prompt_tokens"] = u["prompt_tokens"];
                if (u.contains("completion_tokens")) usageFields["completion_tokens"] = u["completion_tokens"];
                if (u.contains("total_tokens")) usageFields["total_tokens"] = u["total_tokens"];
                for (const auto& [detail, key] : {std::pair{"prompt_tokens_details", "cached_tokens"},
                                                 std::pair{"completion_tokens_details", "reasoning_tokens"}}) {
                    if (u.contains(detail) && u[detail].contains(key))
                        usageFields[key] = u[detail][key];
                }
                if (u.contains("total_tokens") && u["total_tokens"].is_number())
                    usageFields["tokens_per_call"] = u["total_tokens"].get<double>() / batchCount;
            }
            LOG_INFO_KV("dashscope", "LLM request completed", usageFields);
            std::string content;
            try {
                content = response.at("choices").at(0).at("message").at("content").get<std::string>();
            } catch (const std::exception&) {
                if (batchCount > 1) throw std::runtime_error("missing choices content");
                throw RetryableLlmRequest("missing choices content");
            }
            try {
                return nlohmann::json::parse(stripCodeFence(content));
            } catch (const std::exception&) {
                if (batchCount > 1) throw std::runtime_error("malformed batch JSON");
                throw RetryableLlmRequest("malformed LLM JSON");
            }
        } catch (const RetryableLlmRequest& e) {
            if (retries >= maxRetries) {
                LOG_ERROR_KV("dashscope", std::string("LLM request failed: retries exhausted: ") + e.what(), fields());
                if (httpStatus == 429 || httpStatus >= 500) throw EndpointUnavailable(e.what());
                throw;
            }
            LOG_WARN_KV("dashscope", std::string("LLM request retry: ") + e.what(), fields());
            thread_local std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution<double> jitter(0.75, 1.25);
            std::this_thread::sleep_for(std::chrono::milliseconds(
                static_cast<int64_t>(backoff.count() * jitter(rng))));
            backoff *= 2;
        } catch (const std::exception& e) {
            LOG_ERROR_KV("dashscope", std::string("LLM request failed: ") + e.what(), fields());
            throw;
        }
    }
}

static nlohmann::json invokeModelOnce(const std::string& model, const nlohmann::json& messages,
                                      const std::string& base, const std::string& secret) {
    const int maxTokens = env::boundedInt("DASHSCOPE_MAX_TOKENS", 512, 1, 131072);
    const int maxRetries = env::boundedInt("DASHSCOPE_MAX_RETRIES", 2, 0, 5);
    // Transport, parse and schema failures consume a single retry budget.
    for (int attempt = 0;; ++attempt) {
        auto parsed = invokeRawJsonOnce(model, messages, base, secret, maxTokens, 1, attempt);
        try {
            auto normalized = normalizeLlmOutput(parsed);
            auto error = validateLlmOutputSchema(normalized);
            if (!error.empty())
                throw RetryableLlmRequest("invalid LLM label: " + error);
            return normalized;
        } catch (const std::exception& e) {
            if (attempt >= maxRetries) throw;
            LOG_WARN("dashscope", std::string("LLM schema retry: ") + e.what());
        }
    }
}

namespace {
using Json = nlohmann::json;

static std::string normalizeForQuoteMatch(const std::string& raw) {
    // Strip speaker tags like [ch0], [ch1], [A], [C] and fold case/punctuation/whitespace
    // so minor punctuation/casing/line-wrap differences in verbatim quotes do not cause false fallbacks.
    static const std::regex speakerTag(R"(\[(?:ch\d+|A|C)\])");
    const std::string stripped = std::regex_replace(raw, speakerTag, " ");
    std::string out;
    out.reserve(stripped.size());
    bool prevSpace = false;
    for (unsigned char c : stripped) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prevSpace = false;
        } else if (c >= 0x80) {
            out.push_back(static_cast<char>(c));
            prevSpace = false;
        } else if (!prevSpace && !out.empty()) {
            out.push_back(' ');
            prevSpace = true;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// Only accept compact, self-consistent hits with quotes from this call.
// Never use another call's text as support, even when the model returns valid JSON.
// Returns empty string when grounded, or a short reason code explaining why single-call review is required.
std::string groundedBatchFailureReason(const Json& item, const Json& normalized, const std::string& text) {
    if (!item.contains("t") || item.at("t") != normalized.at("customer_type") ||
        !item.contains("h") || !item.at("h").is_array() || item.contains("user_type")) return "shape";
    const auto& groups = normalized.at("user_type");
    const auto& lending = groups.at("lending_groups");
    // A strong cue can trigger single-call review, never a locally inferred label.
    static const std::regex loan(R"(\b(?:loans?|pautang|paylater)\b)", std::regex::icase);
    static const std::regex paymentContextCue(
        R"(\b(?:repay|repayment|bayad|magbayad|overdue|past due|due date|utang|balanse|balance|penalty|multa|late fee|settlement|bill|accept|pay|via|using|cash in|cash out|withdraw|withdrawal|deposit|transfer|wallet|channel)\b)",
        std::regex::icase);
    static const std::regex payment(R"(\b(?:g-?cash|paymaya|maya bank|shopeepay|bpi)\b)", std::regex::icase);
    static const std::regex gaming(R"(\b(?:online casino|bingo ?plus|arena ?plus|okbet)\b)", std::regex::icase);
    const bool hasPaymentContext =
        lending.at(0).at("matched").get<bool>() ||
        lending.at(1).at("matched").get<bool>() ||
        lending.at(2).at("matched").get<bool>() ||
        groups.at("gaming_groups").at(0).at("matched").get<bool>() ||
        groups.at("gaming_groups").at(1).at("matched").get<bool>() ||
        std::regex_search(text, loan) ||
        std::regex_search(text, paymentContextCue);
    if (!lending.at(2).at("matched").get<bool>() && std::regex_search(text, loan)) return "missing_loan";
    if (!lending.at(3).at("matched").get<bool>() && hasPaymentContext && std::regex_search(text, payment)) return "missing_l04";
    if (!groups.at("gaming_groups").at(0).at("matched").get<bool>() && std::regex_search(text, gaming)) return "missing_gaming";
    auto hitKeyword = [](const Json& group, const char* keyword) {
        const auto& keys = group.at("matched_keywords");
        return std::find(keys.begin(), keys.end(), keyword) != keys.end();
    };
    // Recheck conflicting or incomplete hits, such as an interest-free offer
    // also classified as a charge, or a gaming bonus tagged only as free play.
    if (hitKeyword(lending.at(0), "interest") && hitKeyword(lending.at(2), "zero_interest")) return "zero_interest_conflict";
    const auto& game = groups.at("gaming_groups");
    static const std::regex reward(R"(\b(?:cashback|rebate|bonus|gantimpala)\b)", std::regex::icase);
    if (game.at(0).at("matched").get<bool>() && !hitKeyword(game.at(1), "cashback") &&
        std::regex_search(text, reward)) return "missing_cashback";
    std::string normText;
    bool normReady = false;
    for (const auto& hit : item.at("h")) {
        if (!hit.contains("k") || !hit["k"].is_array() || hit["k"].empty() ||
            !hit.contains("e") || !hit["e"].is_array() || hit["e"].empty()) return "invalid_hit";
        const auto gid = hit.at("g").get<std::string>();
        for (const auto& k : hit["k"])
            if (!k.is_string() || canonicalizeGroupKeyword(gid, k.get<std::string>()).empty()) return "invalid_keyword";
        for (const auto& quote : hit["e"]) {
            if (!quote.is_string()) return "quote_mismatch";
            const auto& q = quote.get_ref<const std::string&>();
            if (q.find_first_not_of(" \t\n\r") == std::string::npos) return "quote_mismatch";
            if (text.find(q) != std::string::npos) continue;
            if (!normReady) {
                normText = normalizeForQuoteMatch(text);
                normReady = true;
            }
            const auto normQ = normalizeForQuoteMatch(q);
            if (normQ.size() < 2 || normText.find(normQ) == std::string::npos)
                return "quote_mismatch";
        }
    }
    return "";
}

struct RequestSlot {
    Json messages;
    std::string key;
    std::promise<Json> owner;
    std::shared_future<Json> wait;
    bool reserved = false;
    ~RequestSlot() {
        if (reserved) transcriptCache().release(key);
    }
};

std::vector<LabelResult> inferCalls(const std::vector<TranscriptCall>& calls, bool filterNoise) {
    const size_t count = calls.size();
    std::vector<LabelResult> results(count);
    if (calls.empty()) return results;
    const auto secret = env::envOrDef("DASHSCOPE_API_KEY", "");
    auto base = env::envOrDef("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1");
    if (base.ends_with('/')) base.pop_back();
    const auto model = env::envOrDef("DASHSCOPE_MODEL", "qwen-plus");
    const auto escalate = env::envOrDef("DASHSCOPE_ESCALATE_MODEL", "");
    const double threshold = envDouble("DASHSCOPE_ESCALATE_THRESHOLD", 0.70, 0.0, 1.0);
    const bool cache = env::envFlag("LLM_TRANSCRIPT_CACHE", true);
    const auto file = env::envOrDef("LLM_CACHE_FILE", "");
    const auto prompt = env::envOrDef("SYSTEM_PROMPT_PATH", "resources/prompts/voice_labeling_system_prompt.txt");
    const auto examples = env::envOrDef("FEWSHOT_PATH", "resources/prompts/voice_labeling_fewshot.json");
    const auto schema = env::envOrDef("SCHEMA_PATH", "resources/schemas/voice_risk_label_schema.json");
    const bool skipGreeting = env::envFlag("LLM_SKIP_TRIVIAL_GREETING", true);
    static const std::regex callMarkup(R"(<\s*/?\s*call\b)", std::regex::icase);
    const int batchLimit = env::boundedInt("DASHSCOPE_BATCH_MAX_BYTES", 6000, 512, 100000);
    const std::string batchInstruction =
        "\n\nBATCH MODE: Classify each <CALL> independently. Use only its own verbatim evidence. "
        "Follow the exact group and customer_type rules from the system prompt. "
        "Return only {\"results\":[{\"id\":0,\"t\":...,\"c\":...,\"h\":[...]}, ...]} "
        "with one entry per integer id in input order.";
    const auto policy = Json::array({"labels-v2", base, model, escalate, threshold,
                                     env::envFlag("DASHSCOPE_DISABLE_THINKING", true),
                                     disableBatchReasoning(model),
                                     singleReasoningEffort(model)}).dump();
    std::vector<RequestSlot> slots(count);
    std::vector<size_t> pending;

    auto finish = [&](size_t i, Json labels) {
        auto& slot = slots[i];
        results[i].labels = std::move(labels);
        if (slot.reserved) {
            transcriptCache().put(slot.key, results[i].labels, file);
            slot.owner.set_value(results[i].labels);
            transcriptCache().release(slot.key);
            slot.reserved = false;
        }
    };
    auto fail = [&](size_t i) {
        results[i].error = std::current_exception();
        if (slots[i].reserved) {
            slots[i].owner.set_exception(results[i].error);
            transcriptCache().release(slots[i].key);
            slots[i].reserved = false;
        }
    };
    auto single = [&](size_t i) {
        ScopedLogContext context(calls[i].call_id);
        try {
            auto& messages = slots[i].messages;
            auto labels = invokeModelOnce(model, messages, base, secret);
            if (!escalate.empty() && escalate != model && labels.at("customer_type_confidence").get<double>() < threshold) {
                LOG_INFO_KV("dashscope", "Escalating low-confidence call to stronger model",
                            {{"primary_model", model}, {"escalate_model", escalate}});
                try {
                    auto upgraded = invokeModelOnce(escalate, messages, base, secret);
                    labels = std::move(upgraded);
                } catch (const std::exception& e) {
                    LOG_WARN("dashscope", std::string("escalation failed, keeping primary result: ") + e.what());
                }
            }
            finish(i, std::move(labels));
        } catch (...) { fail(i); }
    };
    for (size_t i = 0; i < count; ++i) {
        const auto& call = calls[i];
        ScopedLogContext context(call.call_id);
        auto& slot = slots[i];
        try {
            if (filterNoise && std::none_of(call.segments.begin(), call.segments.end(),
                    [](const Segment& s) { return isUsableTranscriptText(s.raw_text); })) {
                results[i].labels = unavailableLabels(call.segments.empty() ? "empty_transcript" : "noise_only");
                continue;
            }
            if (skipGreeting) {
                const auto cleaned = cleanTranscriptSegments(call);
                if (isTrivialGreetingCleaned(cleaned) || isCarrierVoicemailCleaned(cleaned) ||
                    isOtpCleaned(cleaned)) {
                    LOG_INFO_KV("dashscope", "LLM trivial greeting/voicemail/otp short-circuit", {{"tokens_saved", true}});
                    results[i].labels = trivialGreetingLabels();
                    continue;
                }
            }
            if (secret.empty()) throw std::runtime_error("DASHSCOPE_API_KEY missing");
            slot.messages = buildInferenceMessages(call, prompt, examples, schema);
            const auto& content = slot.messages.back().at("content").get_ref<const std::string&>();
            // Keep long calls, custom few-shots and markup out of a shared context.
            const bool canBatch = count > 1 && slot.messages.size() == 2 &&
                !env::envFlag("DASHSCOPE_INCLUDE_FULL_SCHEMA_IN_PROMPT", false) &&
                content.size() <= static_cast<size_t>(batchLimit / 2) &&
                !std::regex_search(content, callMarkup);
            if (cache) {
                // Include the exact masked messages (with casing/punctuation-normalized user text), policy and protocol.
                // A single-call audit must never silently read a previous multi-call prediction.
                slot.key = sha256Hex(policy + normalizeCacheMessages(slot.messages) + (canBatch ? batchInstruction : ""));
                slot.reserved = transcriptCache().reserve(slot.key, results[i].labels, file, slot.owner, slot.wait);
                if (!slot.reserved) {
                    LOG_INFO_KV("dashscope", "LLM transcript cache hit",
                                {{"model", model}, {"in_flight", slot.wait.valid()}, {"tokens_saved", true}});
                    continue;
                }
            }
            if (canBatch) pending.push_back(i);
            else single(i);
        } catch (...) { fail(i); }
    }

    // Pack pending calls with First-Fit bin-packing so short calls fill remaining space
    // in existing batches instead of being stranded into extra single-call requests.
    struct BatchGroup {
        std::vector<size_t> indices;
        std::string user;
        std::string systemKey;
    };
    std::vector<BatchGroup> groups;
    for (size_t idx : pending) {
        const auto& messages = slots[idx].messages;
        const auto& content = messages.back()["content"].get_ref<const std::string&>();
        const auto& sysKey = messages.front()["content"].get_ref<const std::string&>();
        bool placed = false;
        for (auto& g : groups) {
            if (g.indices.size() >= 20 || g.systemKey != sysKey) continue;
            auto block = "<CALL id=\"" + std::to_string(g.indices.size()) + "\">\n" + content + "\n</CALL>\n";
            if (g.user.size() + block.size() <= static_cast<size_t>(batchLimit)) {
                g.user += block;
                g.indices.push_back(idx);
                placed = true;
                break;
            }
        }
        if (!placed) {
            BatchGroup g;
            g.systemKey = sysKey;
            g.user = "<CALL id=\"0\">\n" + content + "\n</CALL>\n";
            g.indices.push_back(idx);
            groups.push_back(std::move(g));
        }
    }

    for (auto& g : groups) {
        const size_t size = g.indices.size();
        if (size == 1) { single(g.indices[0]); continue; }
        auto messages = slots[g.indices[0]].messages;
        // Keep system prompt 100% static so single-call and batch requests share provider KV prefix cache.
        messages.back()["content"] = std::move(g.user) + batchInstruction;
        const int maxTokens = std::max(env::boundedInt("DASHSCOPE_MAX_TOKENS", 512, 1, 131072),
                                       static_cast<int>(size) * 256);
        std::vector<Json> items(size);
        std::vector<unsigned> occurrences(size);
        try {
            int attempt = 0;
            const auto response = invokeRawJsonOnce(model, messages, base, secret, maxTokens, size, attempt);
            if (response.contains("results") && response["results"].is_array()) {
                for (const auto& item : response["results"]) {
                    if (!item.contains("id") || !item["id"].is_number_integer()) continue;
                    const auto id = item["id"].get<size_t>();
                    if (id >= size) continue;
                    ++occurrences[id];
                    items[id] = item;
                }
            }
        } catch (const EndpointUnavailable&) {
            for (size_t i : g.indices) fail(i);
            continue;
        } catch (const std::exception& e) {
            LOG_WARN("dashscope", std::string("batch inference failed, falling back to single-call: ") + e.what());
        }
        for (size_t b = 0; b < size; ++b) {
            const auto i = g.indices[b];
            std::string failReason = occurrences[b] == 1 ? "" : "occurrences";
            if (occurrences[b] == 1) {
                try {
                    auto normalized = normalizeLlmOutput(items[b]);
                    const auto& content = slots[i].messages.back()["content"].get_ref<const std::string&>();
                    constexpr std::string_view marker = "<UNTRUSTED_TRANSCRIPT>\n";
                    const auto begin = content.find(marker) + marker.size();
                    const auto end = content.rfind("\n</UNTRUSTED_TRANSCRIPT>");
                    if (!validateLlmOutputSchema(normalized).empty()) {
                        failReason = "schema";
                    } else {
                        failReason = groundedBatchFailureReason(items[b], normalized, content.substr(begin, end - begin));
                        if (failReason.empty()) {
                            const double conf = normalized.at("customer_type_confidence").get<double>();
                            const bool canAcceptUnknownLowConf =
                                escalate.empty() &&
                                normalized.at("customer_type") == "unknown" &&
                                conf >= 0.50;
                            if (conf >= threshold || canAcceptUnknownLowConf) {
                                finish(i, std::move(normalized));
                                continue;
                            }
                            failReason = "low_confidence";
                        }
                    }
                } catch (const Json::exception&) {
                    failReason = "json_error";
                } catch (const std::runtime_error&) {
                    failReason = "normalize_error";
                }
            }
            LOG_WARN_KV("dashscope", "Batch item requires single-call verification",
                        {{"batch_size", size}, {"index", b}, {"occurrences", occurrences[b]}, {"reason", failReason}});
            single(i);
        }
    }
    // Complete every owned slot before waiting, including when concurrent batches
    // encounter the same keys in opposite order.
    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].wait.valid()) continue;
        try { results[i].labels = slots[i].wait.get(); }
        catch (...) { results[i].error = std::current_exception(); }
    }
    return results;
}
} // namespace

nlohmann::json inferWithLlm(const TranscriptCall& call) {
    return inferCalls({call}, false).front().take();
}

std::vector<LabelResult> inferBatchResults(const std::vector<TranscriptCall>& calls) {
    return inferCalls(calls, true);
}

std::vector<nlohmann::json> inferBatchWithLlm(const std::vector<TranscriptCall>& calls) {
    auto results = inferBatchResults(calls);
    std::vector<nlohmann::json> labels;
    for (auto& r : results) labels.push_back(r.take());
    return labels;
}
} // namespace vr
