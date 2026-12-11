#pragma once
#include <filesystem>
#include <vector>

namespace vr::detail {
// Internal decoder seam shared with the PCM parity tests.
std::vector<std::vector<float>> decodeRecordingPcm(const std::filesystem::path& audio, int channels);
}
