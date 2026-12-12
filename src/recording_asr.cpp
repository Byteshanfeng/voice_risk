#include "recording_asr.h"
#include "recording_pcm.h"
#include "env_utils.h"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>

namespace fs = std::filesystem;
namespace vr {
using Json = nlohmann::json;
// Private scratch space for recording unpacking and other intermediate artifacts.
RecordingScratch::RecordingScratch() {
    auto pattern = (fs::temp_directory_path() / "voice-mvp-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
        throw std::runtime_error("cannot create recording scratch directory");
    path = pattern;
}

RecordingScratch::~RecordingScratch() {
    std::error_code ec;
    fs::remove_all(path, ec);
}

namespace {
// Only argv is passed to exec; paths and filters never pass through a shell.
// Both stdout draining and child exit share one deadline (EOF alone is not exit).
template <class Consume>
void runAudioProcess(const std::vector<std::string>& args, Consume consume) {
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    int descriptors[2];
#ifdef __linux__
    if (pipe2(descriptors, O_CLOEXEC) != 0)
#else
    if (pipe(descriptors) != 0)
#endif
        throw std::runtime_error("cannot create audio process pipe");
    struct Pipe {
        int read, write;
        ~Pipe() { if (read >= 0) close(read); if (write >= 0) close(write); }
    } pipe{descriptors[0], descriptors[1]};
    if (fcntl(pipe.read, F_SETFD, FD_CLOEXEC) == -1 ||
        fcntl(pipe.write, F_SETFD, FD_CLOEXEC) == -1 ||
        fcntl(pipe.read, F_SETFL, O_NONBLOCK) == -1)
        throw std::runtime_error("cannot configure audio process pipe");
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env::boundedInt("FFMPEG_TIMEOUT_SECONDS", 120, 5, 3600));
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("cannot fork audio process");
    if (pid == 0) {
        setpgid(0, 0);
        close(pipe.read);
        if (dup2(pipe.write, STDOUT_FILENO) == -1) _exit(126);
        if (fcntl(STDOUT_FILENO, F_SETFD, 0) == -1) _exit(126);
        if (pipe.write != STDOUT_FILENO) close(pipe.write);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    setpgid(pid, pid);
    close(pipe.write);
    pipe.write = -1;
    struct Child {
        pid_t pid;
        bool reaped = false, complete = false;
        ~Child() {
            if (!complete) {
                kill(-pid, SIGKILL); // Also stop descendants retaining stdout.
                if (!reaped) kill(pid, SIGKILL);
            }
            if (!reaped) {
                int status;
                while (waitpid(pid, &status, 0) == -1 && errno == EINTR) {}
            }
        }
    } child{pid};
    bool eof = false;
    int status = 0;
    std::array<unsigned char, 64 * 1024> buffer;
    while (!eof || !child.reaped) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error(args[0] + " timed out");
        pollfd fd{eof ? -1 : pipe.read, POLLIN, 0};
        const int ready = poll(&fd, 1, 25);
        if (ready < 0 && errno != EINTR)
            throw std::runtime_error(args[0] + " poll failed");
        if (ready > 0 && (fd.revents & (POLLIN | POLLHUP | POLLERR))) {
            const auto bytes = read(pipe.read, buffer.data(), buffer.size());
            if (bytes > 0) consume(buffer.data(), static_cast<size_t>(bytes));
            else if (bytes == 0) eof = true;
            else if (errno != EAGAIN && errno != EINTR)
                throw std::runtime_error(args[0] + " read failed");
        }
        if (!child.reaped) {
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid) child.reaped = true;
            else if (result < 0 && errno != EINTR)
                throw std::runtime_error(args[0] + " wait failed");
        }
    }
    child.complete = true;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error(args[0] + " failed");
}
} // namespace

std::vector<std::vector<float>> detail::decodeRecordingPcm(const fs::path& audio, int count) {
    if (count < 1 || count > 64)
        throw std::runtime_error("invalid audio channel count");
    const std::vector<std::string> args = {
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i",
        fs::absolute(audio).string(), "-map", "0:a:0", "-ac", std::to_string(count),
        // Keep the planar conversion kernels used by the original decoder.
        "-af", "aformat=sample_fmts=u8p|s16p|s32p|s64p|fltp|dblp,aresample=16000:osf=s16p",
        "-ar", "16000", "-f", "s16le", "-c:a", "pcm_s16le", "pipe:1"};

    constexpr size_t maxPcmBytes = 512ULL * 1024 * 1024;
    const size_t frameBytes = static_cast<size_t>(count) * 2;
    std::vector<std::vector<float>> channelsPcm(count);
    // Retain incomplete frames between reads, including a split int16 sample.
    std::array<unsigned char, 64 * 1024 + 128> buffer;
    size_t pending = 0, totalBytes = 0;
    runAudioProcess(args, [&](const unsigned char* data, size_t bytes) {
        std::memcpy(buffer.data() + pending, data, bytes);
        if (bytes > maxPcmBytes - totalBytes)
            throw std::runtime_error("ffmpeg PCM exceeds 512 MiB");
        totalBytes += bytes;
        const size_t available = pending + bytes;
        const size_t frames = available / frameBytes;
        for (int ch = 0; ch < count; ++ch) {
            auto& pcm = channelsPcm[ch];
            const size_t offset = pcm.size();
            pcm.resize(offset + frames);
            for (size_t frame = 0; frame < frames; ++frame) {
                const auto* sample = buffer.data() + frame * frameBytes + ch * 2;
                const unsigned raw = unsigned(sample[0]) | (unsigned(sample[1]) << 8);
                const int value = raw < 32768 ? static_cast<int>(raw) : static_cast<int>(raw) - 65536;
                pcm[offset + frame] = static_cast<float>(value) * (1.0f / 32768.0f);
            }
        }
        pending = available % frameBytes;
        std::memmove(buffer.data(), buffer.data() + frames * frameBytes, pending);
    });
    if (pending != 0) throw std::runtime_error("ffmpeg PCM contains an incomplete frame");
    return channelsPcm;
}

int probeChannelCount(const fs::path &path) {
    const std::vector<std::string> args = {"ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "json",
        fs::absolute(path).string()};
    std::string output;
    runAudioProcess(args, [&](const unsigned char* data, size_t bytes) {
        if (bytes > 1024 * 1024 - output.size())
            throw std::runtime_error("ffprobe output too large");
        output.append(reinterpret_cast<const char*>(data), bytes);
    });
    const auto info = Json::parse(output);
    const auto &stream = info.at("streams").at(0);
    const auto &channels = stream.at("channels");
    if (!channels.is_number_integer() || channels < 1 || channels > 64)
        throw std::runtime_error("invalid audio channel count");
    return channels.get<int>();
}

static std::string digestId(const std::string &bytes) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned len = 0;
    if (!EVP_Digest(bytes.data(), bytes.size(), digest, &len, EVP_sha256(), nullptr))
        throw std::runtime_error("SHA-256 unavailable");
    static constexpr char hex[] = "0123456789abcdef";
    std::string id;
    for (unsigned i = 0; i < len; ++i) {
        id += hex[digest[i] >> 4];
        id += hex[digest[i] & 15];
    }
    return id;
}

std::string externalAsrId(const Json& artifact) {
    return digestId("external-asr-v1:" + artifact.dump());
}

std::string asrFingerprint(const std::string &audioHash, const WhisperConfig &cfg, int channels, bool packetCapture) {
    if (audioHash.empty())
        throw std::runtime_error("cannot hash recording");
    Json config = {{"audio_sha256", audioHash},
                   {"model", fs::path(cfg.modelPath).filename().string()},
                   {"channels", channels},
                   {"language", cfg.language},
                   {"vad", cfg.enableVad},
                   {"vad_threshold", cfg.vadThreshold},
                   {"vad_model", fs::path(cfg.vadModelPath).filename().string()},
                   {"sampling", cfg.sampling},
                   {"beam", cfg.beamSize},
                   {"best_of", cfg.bestOf},
                   {"prompt", cfg.initialPrompt},
                   {"words", cfg.wordTimestamps},
                   {"entropy", cfg.entropyThold},
                   {"logprob", cfg.logprobThold}};
    if (packetCapture) config["recording_decoder"] = "rtp-rec-v3.1";
    return digestId(config.dump());
}

Json transcribeRecordingAudio(const fs::path &audio, const fs::path &temp, int count,
                const WhisperConfig &cfg) {
    (void)temp; // Kept for compatibility; PCM no longer needs a temporary WAV.
    auto channelsPcm = detail::decodeRecordingPcm(audio, count);
    int64_t decodedDurationMs = 0;
    std::vector<Segment> segments;
    std::string language = "tl-PH";
    for (int i = 0; i < count; ++i) {
        const auto& pcm = channelsPcm[i];
        decodedDurationMs = std::max(decodedDurationMs, static_cast<int64_t>((pcm.size() + 8) / 16));
        if (count > 1 && std::count_if(pcm.begin(), pcm.end(), [](float v) { return v != 0.f; }) < 160)
            continue;
        auto result = transcribePcm(pcm, cfg);
        if (!result.detected_language.empty())
            language = result.detected_language;
        for (const auto &item : result.segments) {
            Segment s;
            s.raw_text = item.at("text");
            s.start_ms = std::max<int64_t>(0, item.at("offsets").at("from").get<int64_t>());
            s.end_ms = std::max(s.start_ms, item.at("offsets").at("to").get<int64_t>());
            s.speaker_id = "channel-" + std::to_string(i);
            s.speaker_role = "unknown";
            s.speaker_role_confidence = 0.f;
            s.asr_confidence = std::isfinite(result.average_confidence)
                ? std::clamp(result.average_confidence, 0.f, 1.f) : 1.f;
            if (item.contains("words") && !item["words"].empty()) {
                double sum = 0;
                for (const auto &w : item["words"])
                    sum += w.at("probability").get<double>();
                const float avg = static_cast<float>(sum / item["words"].size());
                s.asr_confidence = std::isfinite(avg) ? std::clamp(avg, 0.f, 1.f) : 1.f;
            }
            segments.push_back(std::move(s));
        }
    }
    std::stable_sort(segments.begin(), segments.end(),
                     [](const auto &a, const auto &b) { return a.start_ms < b.start_ms; });
    Json result = {{"duration_ms", decodedDurationMs}, {"detected_language", language},
                   {"segments", Json::array()}};
    for (const auto& segment : segments) {
        result["segments"].push_back({{"start_ms", segment.start_ms}, {"end_ms", segment.end_ms},
                                      {"raw_text", segment.raw_text}, {"speaker_id", segment.speaker_id},
                                      {"asr_confidence", segment.asr_confidence}});
    }
    return result;
}

std::vector<Segment> readAsrSegments(const Json& rows, int channels) {
    if (!rows.is_array()) throw std::invalid_argument("expected an array of ASR segments");
    std::vector<Segment> segments;
    segments.reserve(rows.size());
    for (const auto& row : rows) {
        Segment segment;
        segment.start_ms = row.at("start_ms").get<int64_t>();
        segment.end_ms = row.at("end_ms").get<int64_t>();
        segment.raw_text = row.at("raw_text").get<std::string>();
        segment.speaker_id = row.at("speaker_id").get<std::string>();
        segment.asr_confidence = row.at("asr_confidence").get<float>();
        segment.speaker_role = "unknown";
        segment.speaker_role_confidence = 0.f;
        constexpr std::string_view prefix = "channel-";
        int channel = -1;
        const auto& track = segment.speaker_id;
        if (track.starts_with(prefix)) {
            auto [end, error] = std::from_chars(track.data() + prefix.size(), track.data() + track.size(), channel);
            if (error != std::errc{} || end != track.data() + track.size()) channel = -1;
        }
        if (channel < 0 || channel >= channels || segment.start_ms < 0 ||
            segment.end_ms < segment.start_ms || !std::isfinite(segment.asr_confidence) ||
            segment.asr_confidence < 0.f || segment.asr_confidence > 1.f)
            throw std::invalid_argument("invalid ASR segment");
        if (!segments.empty() && segment.start_ms < segments.back().start_ms)
            throw std::invalid_argument("ASR segments are out of order");
        segments.push_back(std::move(segment));
    }
    return segments;
}
} // namespace vr
