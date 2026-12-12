#pragma once
#include "types.h"
#include "whisper_runner.h"
#include <filesystem>

namespace vr {
struct RecordingScratch {
    std::filesystem::path path;
    RecordingScratch();
    ~RecordingScratch();
    RecordingScratch(const RecordingScratch&) = delete;
    RecordingScratch& operator=(const RecordingScratch&) = delete;
};

std::string externalAsrId(const nlohmann::json& artifact);
int probeChannelCount(const std::filesystem::path& audio);
std::string asrFingerprint(const std::string& audioHash, const WhisperConfig& cfg,
                           int channels, bool packetCapture);
nlohmann::json transcribeRecordingAudio(const std::filesystem::path& audio,
                                        const std::filesystem::path& scratch,
                                        int channels, const WhisperConfig& cfg);
nlohmann::json transcribeChannelsPcm(const std::vector<std::vector<float>>& channelsPcm,
                                     const WhisperConfig& cfg);
std::vector<Segment> readAsrSegments(const nlohmann::json& segments, int channels);
} // namespace vr
