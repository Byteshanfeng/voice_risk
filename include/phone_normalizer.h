#pragma once
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <regex>
#include <string>

namespace vr {
inline std::string trim(const std::string &input) {
    const auto start = input.find_first_not_of(" \t\r\n\v\f");
    if (start == std::string::npos)
        return {};
    return input.substr(start, input.find_last_not_of(" \t\r\n\v\f") - start + 1);
}

inline std::string normalizePhPhoneNumber(const std::string &raw) {
    auto original = trim(raw);
    std::string number;
    for (unsigned char c : original) {
        if (!std::isspace(c) && c != '-' && c != '(' && c != ')')
            number += c;
    }
    static const std::regex mobile(R"(^(?:\+63|0063|63|0)?(9[0-9]{9})$)");
    std::smatch parts;
    return std::regex_match(number, parts, mobile) ? "0" + parts[1].str() : original;
}

inline void parseRecordingPartiesFromFilename(const std::string &path, std::string &callerNumber,
                                              std::string &calleeNumber) {
    callerNumber = normalizePhPhoneNumber(callerNumber);
    calleeNumber = normalizePhPhoneNumber(calleeNumber);
    if (!callerNumber.empty() && !calleeNumber.empty())
        return;
    auto name = std::filesystem::path(path).filename().string();
    if (name.size() > 255)
        return;
    static const std::regex filename(
        R"(^[0-9]{14}-(.+?)_[0-9]+-(.+?)_[0-9]+-(?:[0-9]{1,3}\.){3}[0-9]{1,3}-(?:[0-9]{1,3}\.){3}[0-9]{1,3}-[0-9]+(?:\.rec)?\.(?:rec|mp3|wav|m4a|flac)(?:\.enc)?$)",
        std::regex::icase);
    std::smatch parts;
    if (std::regex_match(name, parts, filename)) {
        if (callerNumber.empty())
            callerNumber = normalizePhPhoneNumber(parts[1].str());
        if (calleeNumber.empty())
            calleeNumber = normalizePhPhoneNumber(parts[2].str());
    }
}
} // namespace vr
