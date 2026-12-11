#pragma once
#include "env_utils.h"
#include <filesystem>
#include <string_view>

namespace vr {
inline bool isObjectUri(std::string_view path) {
    return path.starts_with("s3://") || path.starts_with("oss://");
}

inline bool isAbsoluteAudioPath(std::string_view path) {
    return !path.empty() && (path.front() == '/' || path.front() == '\\' ||
        (path.size() >= 2 && ((path[0] >= 'A' && path[0] <= 'Z') ||
                             (path[0] >= 'a' && path[0] <= 'z')) && path[1] == ':'));
}

inline bool allowedLocalAudio(const std::filesystem::path& audio) {
    const auto configured = env::envOrDef("AUDIO_LOCAL_ROOT", "");
    if (configured.empty()) return false;
    std::error_code ec;
    const auto absoluteRoot = std::filesystem::absolute(configured, ec);
    if (ec) return false;
    const auto root = std::filesystem::weakly_canonical(absoluteRoot, ec);
    if (ec || root.empty()) return false;
    const auto absoluteAudio = std::filesystem::absolute(audio, ec);
    if (ec) return false;
    const auto candidate = std::filesystem::weakly_canonical(absoluteAudio, ec);
    if (ec || candidate.empty()) return false;
    auto child = candidate.begin();
    for (auto part = root.begin(); part != root.end(); ++part, ++child)
        if (child == candidate.end() || *child != *part) return false;
    return child != candidate.end();
}
} // namespace vr
