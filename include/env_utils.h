#pragma once
// I4: 共享环境变量辅助函数 — 从所有 .cpp 文件中去重提取。

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>

namespace vr {
namespace env {

// 返回环境变量的值，如果未设置或为空则返回默认值。
inline std::string envOrDef(const char* key, const char* def) {
    const char* v = std::getenv(key);
    return (v && *v) ? v : def;
}

inline int boundedInt(const char* key, int fallback, int minimum, int maximum) {
    const char* raw = std::getenv(key);
    if (!raw || !*raw)
        return fallback;
    const std::string_view text(raw);
    int value;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        return fallback;
    return std::clamp(value, minimum, maximum);
}

// 返回布尔类型的环境变量值。
// 接受 "1"、"true"、"yes"、"on" 为 true；"0"、"false"、"no"、"off" 为 false。
inline bool envFlag(const char* key, bool def = false) {
    const char* v = std::getenv(key);
    if (!v || !*v)
        return def;
    std::string s(v);
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return def;
    s = s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "1" || s == "true" || s == "yes" || s == "on")
        return true;
    if (s == "0" || s == "false" || s == "no" || s == "off")
        return false;
    return def;
}

} // namespace env
} // namespace vr
