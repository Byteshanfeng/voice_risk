#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace vr {

struct Segment {
    int segment_id{0};
    int64_t start_ms{0};
    int64_t end_ms{0};
    std::string raw_text;
    std::string speaker_id;
    std::string speaker_role{"unknown"}; // "agent" | "customer" | "unknown"
    float speaker_role_confidence{0.0f};
    float asr_confidence{1.0f};
};

struct TranscriptCall {
    std::string call_id;
    std::string detected_language{"tl-PH"};
    int64_t call_time{0};
    std::optional<int64_t> recording_duration_ms;
    std::vector<Segment> segments;
};

} // namespace vr
