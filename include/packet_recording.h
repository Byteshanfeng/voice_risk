#pragma once
#include <filesystem>
#include <optional>
#include <vector>

namespace vr {
// Materialize supported packet captures inside the worker's private scratch directory.
// Regular media files are returned unchanged.
std::filesystem::path unpackPacketRecording(const std::filesystem::path &input,
                                            const std::filesystem::path &scratch);

// Decode a v3 packet capture (.rec) directly into per-channel 16kHz float PCM in memory
// (0 intermediate WAV disk writes; 0 ffmpeg subprocesses for PCMU/PCMA).
// Returns std::nullopt if input is not a v3 packet capture.
std::optional<std::vector<std::vector<float>>> decodePacketRecordingPcm16k(
    const std::filesystem::path &input,
    const std::filesystem::path &scratch,
    int maxDurationSec = 0);
} // namespace vr
