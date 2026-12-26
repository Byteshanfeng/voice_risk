#include "packet_recording.h"
#include "logger.h"
#include "platform_compat.h"
#include "recording_asr.h"
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using Json = nlohmann::json;

int main(int argc, char** argv) {
    try {
        vr::configureLoggerFromEnv();
        vr::WhisperLogScope whisperLogs;
        // One process per CUDA device reuses the Whisper model across all input lines.
        std::error_code dirEc;
        if (argc != 2 || !fs::is_directory(argv[1], dirEc) || dirEc) {
            LOG_ERROR("asr", "usage: voice_risk_asr <artifact-directory> < manifest.jsonl");
            return 2;
        }
    const auto cfg = vr::whisperConfigFromEnv();
    std::string line;
    bool failed = false;
    while (std::getline(std::cin, line)) {
        try {
            const auto input = Json::parse(line);
            const auto hash = input.at("sha256").get<std::string>();
            if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::invalid_argument("invalid recording SHA-256");
            const fs::path source(input.at("path").get<std::string>());
            const fs::path result = fs::path(argv[1]) / (hash + ".json");
            vr::RecordingScratch scratch;
            const auto audio = vr::unpackPacketRecording(source, scratch.path);
            const auto channels = vr::probeChannelCount(audio);
            auto artifact = vr::transcribeRecordingAudio(audio, scratch.path, channels, cfg);
            artifact["schema_version"] = 1;
            artifact["audio_sha256"] = hash;
            artifact["channels"] = channels;
            artifact["packet_capture"] = audio != source;
            artifact["asr_fingerprint"] = vr::asrFingerprint(hash, cfg, channels, audio != source);
            auto pending = result;
            pending += ".tmp." + std::to_string(vr::platform::getPid());
            struct PendingGuard {
                fs::path p;
                bool active = true;
                ~PendingGuard() {
                    if (active) {
                        std::error_code ec;
                        fs::remove(p, ec);
                    }
                }
            } guard{pending, true};
            {
                std::ofstream f(pending);
                f << artifact.dump() << '\n';
                f.close();
                if (!f) throw std::runtime_error("cannot write ASR artifact");
            }
            std::error_code renEc;
            vr::platform::renameReplace(pending, result, renEc);
            if (renEc) throw std::runtime_error("cannot rename ASR artifact: " + renEc.message());
            guard.active = false;
            std::cout << hash << '\n' << std::flush;
        } catch (const std::exception& e) {
            failed = true;
            LOG_ERROR("asr", std::string("ASR export: ") + e.what());
        }
    }
    return failed ? 1 : 0;
    } catch (const std::exception& e) {
        LOG_ERROR("asr", std::string("fatal error: ") + e.what());
        return 1;
    }
}
