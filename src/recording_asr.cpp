#include "recording_asr.h"
#include "recording_pcm.h"
#include "env_utils.h"
#include "logger.h"
#include "platform_compat.h"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <cerrno>
#include <chrono>
#include <thread>
#ifndef _WIN32
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace vr {
using Json = nlohmann::json;
// Private scratch space for recording unpacking and other intermediate artifacts.
RecordingScratch::RecordingScratch() {
    path = platform::createTempDir("voice-mvp-");
}

RecordingScratch::~RecordingScratch() {
    std::error_code ec;
    fs::remove_all(path, ec);
}

namespace {
#ifdef _WIN32
struct WinPipe {
    HANDLE reader = nullptr;
    HANDLE writer = nullptr;
    WinPipe() {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        if (!::CreatePipe(&reader, &writer, &sa, 0))
            throw std::runtime_error("cannot create audio process pipe");
        if (!::SetHandleInformation(reader, HANDLE_FLAG_INHERIT, 0)) {
            ::CloseHandle(reader);
            ::CloseHandle(writer);
            reader = writer = nullptr;
            throw std::runtime_error("cannot configure audio process pipe");
        }
    }
    WinPipe(const WinPipe&) = delete;
    WinPipe& operator=(const WinPipe&) = delete;
    ~WinPipe() {
        if (reader) ::CloseHandle(reader);
        if (writer) ::CloseHandle(writer);
    }
    void closeWriter() {
        if (writer) {
            ::CloseHandle(writer);
            writer = nullptr;
        }
    }
};

template <class Consume>
void runAudioProcess(const std::vector<std::string>& args, Consume consume) {
    if (args.empty()) throw std::runtime_error("empty audio process command");
    WinPipe output, diagnostics;
    SECURITY_ATTRIBUTES nulSa{};
    nulSa.nLength = sizeof(nulSa);
    nulSa.bInheritHandle = TRUE;
    HANDLE nulIn = ::CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                 &nulSa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nulIn != INVALID_HANDLE_VALUE ? nulIn : nullptr;
    si.hStdOutput = output.writer;
    si.hStdError = diagnostics.writer;

    std::string cmdLine = platform::buildWindowsCommandLine(args);
    PROCESS_INFORMATION pi{};
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env::boundedInt("FFMPEG_TIMEOUT_SECONDS", 120, 5, 3600));
    const BOOL ok = ::CreateProcessA(nullptr, cmdLine.data(), nullptr, nullptr, TRUE,
                                     CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (nulIn != INVALID_HANDLE_VALUE) ::CloseHandle(nulIn);
    if (!ok) throw std::runtime_error("cannot spawn audio process: " + args[0]);
    output.closeWriter();
    diagnostics.closeWriter();

    struct ChildGuard {
        HANDLE proc = nullptr;
        HANDLE thread = nullptr;
        std::atomic<bool> complete{false};
        ~ChildGuard() {
            if (proc) {
                if (!complete.load(std::memory_order_acquire)) {
                    ::TerminateProcess(proc, 1);
                    ::WaitForSingleObject(proc, 5000);
                }
                ::CloseHandle(proc);
            }
            if (thread) ::CloseHandle(thread);
        }
    } child{pi.hProcess, pi.hThread};

    std::string detail;
    constexpr size_t maxDetail = 4096;
    bool truncated = false;
    std::thread stderrReader([&]() {
        std::array<char, 8192> buf;
        DWORD n = 0;
        while (::ReadFile(diagnostics.reader, buf.data(), static_cast<DWORD>(buf.size()), &n, nullptr) && n > 0) {
            const size_t keep = std::min<size_t>(n, maxDetail - detail.size());
            detail.append(buf.data(), keep);
            truncated |= keep < n;
        }
    });

    std::atomic<bool> timedOut{false};
    std::thread watchdog([&]() {
        while (!child.complete.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                timedOut.store(true, std::memory_order_relaxed);
                ::TerminateProcess(child.proc, 1);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    std::array<unsigned char, 64 * 1024> buffer;
    DWORD bytes = 0;
    while (::ReadFile(output.reader, buffer.data(), static_cast<DWORD>(buffer.size()), &bytes, nullptr) && bytes > 0) {
        consume(buffer.data(), static_cast<size_t>(bytes));
        if (std::chrono::steady_clock::now() >= deadline) {
            timedOut.store(true, std::memory_order_relaxed);
            ::TerminateProcess(child.proc, 1);
            break;
        }
    }

    ::WaitForSingleObject(child.proc, 5000);
    child.complete.store(true, std::memory_order_release);
    if (watchdog.joinable()) watchdog.join();
    if (stderrReader.joinable()) stderrReader.join();

    if (timedOut.load(std::memory_order_relaxed))
        throw std::runtime_error(args[0] + " timed out");

    DWORD exitCode = 1;
    if (!::GetExitCodeProcess(child.proc, &exitCode)) exitCode = 1;
    const bool failed = exitCode != 0;
    if (!detail.empty() || failed)
        logEvent(failed ? LogLevel::ERROR : LogLevel::WARN, args[0], "audio process diagnostic",
                 {{"detail", detail}, {"truncated", truncated},
                  {"exit_code", static_cast<int>(exitCode)}});
    if (failed)
        throw std::runtime_error(args[0] + " failed");
}
#else
struct AudioPipe {
    int reader = -1, writer = -1;
    AudioPipe() {
        int fds[2];
#ifdef __linux__
        if (pipe2(fds, O_CLOEXEC) != 0)
#else
        if (pipe(fds) != 0)
#endif
            throw std::runtime_error("cannot create audio process pipe");
        if (fcntl(fds[0], F_SETFD, FD_CLOEXEC) == -1 ||
            fcntl(fds[1], F_SETFD, FD_CLOEXEC) == -1 ||
            fcntl(fds[0], F_SETFL, O_NONBLOCK) == -1) {
            close(fds[0]);
            close(fds[1]);
            throw std::runtime_error("cannot configure audio process pipe");
        }
        reader = fds[0];
        writer = fds[1];
    }
    AudioPipe(const AudioPipe&) = delete;
    AudioPipe& operator=(const AudioPipe&) = delete;
    ~AudioPipe() {
        close(reader);
        if (writer >= 0) close(writer);
    }
    void closeWriter() {
        close(writer);
        writer = -1;
    }
    void redirect(int target) const {
        close(reader);
        if (dup2(writer, target) == -1 || fcntl(target, F_SETFD, 0) == -1) _exit(126);
        if (writer != target) close(writer);
    }
};

// Only argv is passed to exec; paths and filters never pass through a shell.
// Both stdout draining and child exit share one deadline (EOF alone is not exit).
template <class Consume>
void runAudioProcess(const std::vector<std::string>& args, Consume consume) {
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    AudioPipe output, diagnostics;
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env::boundedInt("FFMPEG_TIMEOUT_SECONDS", 120, 5, 3600));
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("cannot fork audio process");
    if (pid == 0) {
        setpgid(0, 0);
        output.redirect(STDOUT_FILENO);
        diagnostics.redirect(STDERR_FILENO);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    setpgid(pid, pid);
    output.closeWriter();
    diagnostics.closeWriter();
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
    pollfd streams[] = {{output.reader, POLLIN, 0}, {diagnostics.reader, POLLIN, 0}};
    std::string detail;
    constexpr size_t maxDetail = 4096;
    bool truncated = false;
    int status = 0;
    std::array<unsigned char, 64 * 1024> buffer;
    while (streams[0].fd >= 0 || streams[1].fd >= 0 || !child.reaped) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error(args[0] + " timed out");
        if (poll(streams, 2, 25) < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(args[0] + " poll failed");
        }
        for (auto& stream : streams) {
            if (!stream.revents) continue;
            const auto bytes = read(stream.fd, buffer.data(), buffer.size());
            if (bytes == 0) stream.fd = -1;
            else if (bytes < 0) {
                if (errno != EAGAIN && errno != EINTR) throw std::runtime_error(args[0] + " read failed");
            } else if (stream.fd == output.reader) {
                consume(buffer.data(), static_cast<size_t>(bytes));
            } else {
                // Drain even after the cap so a noisy decoder cannot block PCM output.
                const auto keep = std::min(static_cast<size_t>(bytes), maxDetail - detail.size());
                detail.append(reinterpret_cast<const char*>(buffer.data()), keep);
                truncated |= keep < static_cast<size_t>(bytes);
            }
        }
        if (!child.reaped) {
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid) child.reaped = true;
            else if (result < 0 && errno != EINTR)
                throw std::runtime_error(args[0] + " wait failed");
        }
    }
    child.complete = true;
    const bool failed = !WIFEXITED(status) || WEXITSTATUS(status) != 0;
    if (!detail.empty() || failed)
        logEvent(failed ? LogLevel::ERROR : LogLevel::WARN, args[0], "audio process diagnostic",
                 {{"detail", detail}, {"truncated", truncated},
                  {"exit_code", WIFEXITED(status) ? WEXITSTATUS(status) : -1}});
    if (failed)
        throw std::runtime_error(args[0] + " failed");
}
#endif
} // namespace

std::vector<std::vector<float>> detail::decodeRecordingPcm(const fs::path& audio, int count) {
    if (count < 1 || count > 64)
        throw std::runtime_error("invalid audio channel count");
    const int maxDurationSec = env::boundedInt("ASR_MAX_DURATION_SEC", 0, 0, 86400);
    std::vector<std::string> args = {
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i",
        fs::absolute(audio).string(), "-map", "0:a:0", "-ac", std::to_string(count)};
    if (maxDurationSec > 0) {
        args.push_back("-t");
        args.push_back(std::to_string(maxDurationSec));
    }
    args.insert(args.end(), {
        // Keep the planar conversion kernels used by the original decoder.
        "-af", "aformat=sample_fmts=u8p|s16p|s32p|s64p|fltp|dblp,aresample=16000:osf=s16p",
        "-ar", "16000", "-f", "s16le", "-c:a", "pcm_s16le", "pipe:1"});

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

static int tryReadWavChannelCount(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;
    unsigned char hdr[12];
    if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return 0;
    if (std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return 0;
    for (int chunks = 0; chunks < 32; ++chunks) {
        unsigned char ch[8];
        if (!in.read(reinterpret_cast<char*>(ch), sizeof(ch))) break;
        const uint32_t size = uint32_t(ch[4]) | (uint32_t(ch[5]) << 8) | (uint32_t(ch[6]) << 16) | (uint32_t(ch[7]) << 24);
        if (std::memcmp(ch, "fmt ", 4) == 0 && size >= 4) {
            unsigned char fmt[4];
            if (!in.read(reinterpret_cast<char*>(fmt), sizeof(fmt))) break;
            const int channels = int(uint16_t(fmt[2]) | (uint16_t(fmt[3]) << 8));
            if (channels >= 1 && channels <= 64) return channels;
            break;
        }
        const uint64_t skip = uint64_t(size) + (size & 1U);
        in.seekg(static_cast<std::streamoff>(skip), std::ios::cur);
        if (!in) break;
    }
    return 0;
}

int probeChannelCount(const fs::path &path) {
    if (const int wavChannels = tryReadWavChannelCount(path); wavChannels > 0)
        return wavChannels;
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

Json transcribeChannelsPcm(const std::vector<std::vector<float>>& channelsPcm,
                           const WhisperConfig& cfg) {
    const int count = static_cast<int>(channelsPcm.size());
    int64_t decodedDurationMs = 0;
    std::vector<int> activeChannels;
    for (int i = 0; i < count; ++i) {
        const auto& pcm = channelsPcm[i];
        decodedDurationMs = std::max(decodedDurationMs, static_cast<int64_t>((pcm.size() + 8) / 16));
        if (count > 1 && std::count_if(pcm.begin(), pcm.end(), [](float v) { return v != 0.f; }) < 160)
            continue;
        activeChannels.push_back(i);
    }
    std::vector<WhisperResult> channelResults(activeChannels.size());
    const bool parallelChannels = activeChannels.size() > 1 && env::envFlag("WHISPER_PARALLEL_CHANNELS", true);
    if (parallelChannels) {
        const auto parentCtx = currentLogContext();
        std::vector<std::future<WhisperResult>> futures;
        futures.reserve(activeChannels.size() - 1);
        for (size_t idx = 1; idx < activeChannels.size(); ++idx) {
            const int ch = activeChannels[idx];
            futures.push_back(std::async(std::launch::async, [&, ch, parentCtx] {
                ScopedLogContext scoped(parentCtx);
                return transcribePcm(channelsPcm[ch], cfg);
            }));
        }
        channelResults[0] = transcribePcm(channelsPcm[activeChannels[0]], cfg);
        for (size_t idx = 1; idx < activeChannels.size(); ++idx)
            channelResults[idx] = futures[idx - 1].get();
    } else {
        for (size_t idx = 0; idx < activeChannels.size(); ++idx)
            channelResults[idx] = transcribePcm(channelsPcm[activeChannels[idx]], cfg);
    }
    std::vector<Segment> segments;
    std::string language = "tl-PH";
    for (size_t idx = 0; idx < activeChannels.size(); ++idx) {
        const int i = activeChannels[idx];
        const auto& result = channelResults[idx];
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

Json transcribeRecordingAudio(const fs::path &audio, const fs::path &temp, int count,
                              const WhisperConfig &cfg) {
    (void)temp;
    return transcribeChannelsPcm(detail::decodeRecordingPcm(audio, count), cfg);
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
