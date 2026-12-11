#pragma once
#include <filesystem>

namespace vr {
// Materialize supported packet captures inside the worker's private scratch directory.
// Regular media files are returned unchanged.
std::filesystem::path unpackPacketRecording(const std::filesystem::path &input,
                                            const std::filesystem::path &scratch);
} // namespace vr
