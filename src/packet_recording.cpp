#include "packet_recording.h"
#include "env_utils.h"
#include "platform_compat.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vr {
namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
constexpr uint32_t sampleRate = 8000;
// Cap unpacked .rec duration at 4 hours (8kHz) to prevent multi-GB sparse-write amplification DoS.
constexpr uint64_t maxSamples = uint64_t(sampleRate) * 3600 * 4;

int runFfmpegNoShell(const std::vector<std::string> &args, int timeoutSec = 0) {
    if (args.empty()) return -1;
    if (timeoutSec <= 0) timeoutSec = env::boundedInt("FFMPEG_TIMEOUT_SECONDS", 120, 5, 3600);
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE nul = ::CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    if (nul != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = nul;
        si.hStdOutput = nul;
        si.hStdError = nul;
    }
    std::string cmdLine = platform::buildWindowsCommandLine(args);
    PROCESS_INFORMATION pi{};
    const BOOL ok = ::CreateProcessA(nullptr, cmdLine.data(), nullptr, nullptr,
                                     nul != INVALID_HANDLE_VALUE ? TRUE : FALSE,
                                     CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (nul != INVALID_HANDLE_VALUE) ::CloseHandle(nul);
    if (!ok) return -1;
    const DWORD waitMs = static_cast<DWORD>(std::min<int64_t>(int64_t(timeoutSec) * 1000, 0x7FFFFFFF));
    const DWORD wr = ::WaitForSingleObject(pi.hProcess, waitMs);
    DWORD exitCode = 1;
    if (wr == WAIT_OBJECT_0) {
        ::GetExitCodeProcess(pi.hProcess, &exitCode);
    } else {
        ::TerminateProcess(pi.hProcess, 1);
        ::WaitForSingleObject(pi.hProcess, 5000);
        exitCode = 1;
    }
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return exitCode == 0 ? 0 : -1;
#else
    // Construct argv before fork() so the child never calls async-signal-unsafe malloc().
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const auto &a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        ::setpgid(0, 0);
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::dup2(devnull, STDOUT_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSec);
    int status = 0;
    for (;;) {
        pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
#endif
}
constexpr std::array<uint8_t, 4> signature{0xff, 0xff, 0, 3};

[[noreturn]] void invalid(const std::string &reason) { throw std::runtime_error("REC: " + reason); }
uint16_t le16(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t be32(const uint8_t *p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
uint64_t le64(const uint8_t *p) {
    uint64_t n = 0;
    for (unsigned i = 0; i < 8; ++i)
        n |= uint64_t(p[i]) << (8 * i);
    return n;
}
void little(std::ostream &out, uint32_t n, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
        out.put(static_cast<char>(n >> (i * 8)));
}

struct Packet {
    uint64_t captureMs;
    uint32_t timestamp, ssrc;
    uint16_t sequence;
    uint8_t type;
    size_t offset, length;
    uint64_t start = 0;
};
using Tracks = std::array<std::vector<Packet>, 2>;

bool packetAt(const Bytes &d, size_t pos, uint64_t origin) {
    if (pos > d.size() || d.size() - pos < 22)
        return false;
    const auto *p = d.data() + pos;
    const auto n = le16(p);
    const auto clock = le64(p + 2);
    // The recorder uses bit 6 of the first RTP octet for direction. Its fixed
    // headers in format 3 have no CSRC list, RTP extension, or padding.
    return n >= 20 && size_t(n) <= d.size() - pos - 2 && (p[10] == 0x80 || p[10] == 0xc0) && clock >= origin &&
           clock - origin <= maxSamples / 8;
}

size_t blockHeader(const Bytes &d, size_t pos) {
    const size_t left = d.size() - pos;
    if (left >= 4 && le16(&d[pos]) && le16(&d[pos + 2]))
        return 4;
    if (left >= 12 && !le16(&d[pos]) && !le16(&d[pos + 2]) && !le16(&d[pos + 6]) && !le16(&d[pos + 10]) &&
        (bool(le16(&d[pos + 4])) != bool(le16(&d[pos + 8]))))
        return 12;
    invalid("invalid port block");
}

Tracks parse(const Bytes &d) {
    if (d.size() < 60)
        invalid("truncated recording header");
    const auto origin = le64(&d[48]);
    // After the capture clocks, each group starts with a two-port or one-port descriptor.
    size_t pos = 56;
    pos += blockHeader(d, pos);
    Tracks tracks;
    while (pos < d.size()) {
        if (!packetAt(d, pos, origin)) {
            pos += blockHeader(d, pos);
            if (!packetAt(d, pos, origin))
                invalid("truncated or unsupported packet header");
        }
        const auto *p = &d[pos];
        const auto type = uint8_t(p[11] & 0x7f);
        const size_t size = le16(p);
        if (type != 0 && type != 8 && type != 18)
            invalid("unsupported RTP payload type " + std::to_string(type));
        if (size == 20 || (type == 18 && (size - 20) % 10 != 0 && (size - 20) % 10 != 2))
            invalid("invalid encoded frame length");
        tracks[(p[10] & 0x40) != 0].push_back({le64(p + 2), be32(p + 14), be32(p + 18),
                                               uint16_t((uint16_t(p[12]) << 8) | p[13]), type, pos + 22,
                                               size - 20});
        pos += size + 2;
    }
    if (tracks[0].empty() && tracks[1].empty())
        invalid("no audio packets");
    return tracks;
}

void position(std::vector<Packet> &packets, uint64_t origin) {
    std::stable_sort(packets.begin(), packets.end(),
                     [](const Packet &a, const Packet &b) { return a.captureMs < b.captureMs; });
    uint32_t timestamp = 0, ssrc = 0;
    int64_t anchor = 0;
    bool first = true;
    for (auto &p : packets) {
        const auto captured = int64_t((p.captureMs - origin) * 8);
        const uint32_t ticks = p.timestamp - timestamp;
        const int64_t delta = ticks <= INT32_MAX ? int64_t(ticks) : int64_t(ticks) - (int64_t(1) << 32);
        auto offset = anchor + delta;
        // RTP timestamps have an independent origin per side and may restart
        // mid-call. Use capture time for a new epoch, RTP sample time within it.
        if (first || ssrc != p.ssrc || offset < 0 || std::abs(offset - captured) > sampleRate) {
            first = false;
            timestamp = p.timestamp;
            ssrc = p.ssrc;
            anchor = offset = captured;
        }
        p.start = uint64_t(offset);
    }
    std::stable_sort(packets.begin(), packets.end(),
                     [](const Packet &a, const Packet &b) { return a.start < b.start; });
    packets.erase(std::unique(packets.begin(), packets.end(),
                              [](const Packet &a, const Packet &b) {
                                  return a.start == b.start && a.ssrc == b.ssrc && a.sequence == b.sequence &&
                                         a.timestamp == b.timestamp;
                              }),
                  packets.end());
}

int16_t g711(uint8_t code, uint8_t type) {
    if (type == 0) {
        code = uint8_t(~code);
        int amplitude = (((code & 15) << 3) + 132) << ((code >> 4) & 7);
        return int16_t((code & 128) ? 132 - amplitude : amplitude - 132);
    }
    code ^= 0x55;
    int shift = (code >> 4) & 7;
    int amplitude = ((code & 15) << 4) + (shift ? 264 : 8);
    if (shift > 1)
        amplitude <<= shift - 1;
    return int16_t((code & 128) ? amplitude : -amplitude);
}

uint64_t renderTrack(const Bytes &d, const std::vector<Packet> &packets, const fs::path &scratch,
                     const fs::path &mono) {
    std::ofstream output(mono, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t total = 0;
    size_t i = 0;
    while (i < packets.size()) {
        const size_t first = i;
        const bool compressed = packets[i].type == 18;
        while (i < packets.size() && (packets[i].type == 18) == compressed &&
               (!compressed || packets[i].ssrc == packets[first].ssrc))
            ++i;
        std::ifstream decoded;
        if (compressed) {
            auto raw = scratch / "frames.g729", pcm = scratch / "frames.pcm";
            std::ofstream data(raw, std::ios::binary);
            data.exceptions(std::ios::badbit | std::ios::failbit);
            for (size_t j = first; j < i; ++j) {
                const auto &p = packets[j];
                data.write(reinterpret_cast<const char *>(&d[p.offset]), p.length / 10 * 10);
            }
            data.close();
            if (fs::file_size(raw)) {
                if (runFfmpegNoShell({"ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
                                      "-f", "g729", "-i", raw.string(), "-c:a", "pcm_s16le", "-f", "s16le",
                                      pcm.string()}) != 0)
                    invalid("G.729 decoding failed");
                decoded.open(pcm, std::ios::binary);
                decoded.exceptions(std::ios::badbit | std::ios::failbit);
            }
        }
        for (size_t j = first; j < i; ++j) {
            const auto &p = packets[j];
            const size_t speech = compressed ? (p.length / 10) * 80 : p.length;
            const size_t silence = compressed && p.length % 10 == 2 ? 80 : 0;
            if (p.start + speech + silence > maxSamples)
                invalid("audio exceeds WAV size limit");
            output.seekp(static_cast<std::streamoff>(p.start * 2));
            if (compressed) {
                std::vector<char> audio(speech * 2);
                if (!audio.empty()) {
                    decoded.read(audio.data(), static_cast<std::streamsize>(audio.size()));
                    output.write(audio.data(), static_cast<std::streamsize>(audio.size()));
                }
                for (size_t s = 0; s < silence; ++s)
                    little(output, 0, 2);
            } else {
                for (size_t s = 0; s < p.length; ++s)
                    little(output, uint16_t(g711(d[p.offset + s], p.type)), 2);
            }
            total = std::max(total, p.start + speech + silence);
        }
    }
    output.close();
    return total;
}
} // namespace

fs::path unpackPacketRecording(const fs::path &input, const fs::path &scratch) {
    std::ifstream in(input, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open recording");
    std::array<uint8_t, 4> magic{};
    in.read(reinterpret_cast<char *>(magic.data()), magic.size());
    if (!in || magic != signature)
        return input;
    const auto size = fs::file_size(input);
    if (size > 256ULL * 1024 * 1024)
        invalid("unsupported recording size");
    Bytes data(size);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size)))
        invalid("incomplete read");
    auto tracks = parse(data);
    uint64_t origin = UINT64_MAX;
    for (const auto &track : tracks)
        for (const auto &p : track)
            origin = std::min(origin, p.captureMs);
    std::vector<std::ifstream> audio;
    uint64_t samples = 0;
    for (size_t channel = 0; channel < tracks.size(); ++channel) {
        auto &track = tracks[channel];
        if (track.empty())
            continue;
        position(track, origin);
        const auto path = scratch / ("track-" + std::to_string(channel) + ".pcm");
        samples = std::max(samples, renderTrack(data, track, scratch, path));
        audio.emplace_back(path, std::ios::binary);
        if (!audio.back())
            invalid("cannot read decoded track");
    }
    const auto dest = scratch / "capture.wav";
    std::ofstream wav(dest, std::ios::binary);
    wav.exceptions(std::ios::failbit | std::ios::badbit);
    const uint32_t channels = static_cast<uint32_t>(audio.size()), bytes = uint32_t(samples * channels * 2);
    wav.write("RIFF", 4);
    little(wav, 36 + bytes, 4);
    wav.write("WAVEfmt ", 8);
    little(wav, 16, 4);
    little(wav, 1, 2);
    little(wav, channels, 2);
    little(wav, sampleRate, 4);
    little(wav, sampleRate * channels * 2, 4);
    little(wav, channels * 2, 2);
    little(wav, 16, 2);
    wav.write("data", 4);
    little(wav, bytes, 4);
    constexpr size_t chunk = 4096;
    std::array<std::array<char, 2 * chunk>, 2> blocks{};
    std::array<char, 4 * chunk> interleaved{};
    for (uint64_t pos = 0; pos < samples; pos += chunk) {
        auto n = size_t(std::min<uint64_t>(chunk, samples - pos));
        for (size_t c = 0; c < channels; ++c) {
            audio[c].read(blocks[c].data(), static_cast<std::streamsize>(n * 2));
            if (audio[c].bad())
                invalid("error reading decoded track");
            std::fill(blocks[c].begin() + audio[c].gcount(), blocks[c].begin() + n * 2, 0);
        }
        for (size_t i = 0; i < n; ++i)
            for (size_t c = 0; c < channels; ++c) {
                interleaved[(i * channels + c) * 2] = blocks[c][i * 2];
                interleaved[(i * channels + c) * 2 + 1] = blocks[c][i * 2 + 1];
            }
        wav.write(interleaved.data(), static_cast<std::streamsize>(n * channels * 2));
    }
    wav.close();
    return dest;
}

namespace {
// Decode one track directly into an 8kHz int16 vector in memory (capped by sampleCap).
std::vector<int16_t> renderTrackMemory(const Bytes &d, const std::vector<Packet> &packets,
                                       const fs::path &scratch, uint64_t sampleCap) {
    std::vector<int16_t> out;
    size_t i = 0;
    while (i < packets.size()) {
        const size_t first = i;
        const bool compressed = packets[i].type == 18;
        while (i < packets.size() && (packets[i].type == 18) == compressed &&
               (!compressed || packets[i].ssrc == packets[first].ssrc))
            ++i;
        std::ifstream decoded;
        if (compressed) {
            auto raw = scratch / "frames.g729", pcm = scratch / "frames.pcm";
            std::ofstream data(raw, std::ios::binary);
            data.exceptions(std::ios::badbit | std::ios::failbit);
            for (size_t j = first; j < i; ++j) {
                const auto &p = packets[j];
                if (p.start >= sampleCap) continue;
                data.write(reinterpret_cast<const char *>(&d[p.offset]), p.length / 10 * 10);
            }
            data.close();
            if (fs::file_size(raw)) {
                if (runFfmpegNoShell({"ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file",
                                      "-f", "g729", "-i", raw.string(), "-c:a", "pcm_s16le", "-f", "s16le",
                                      pcm.string()}) != 0)
                    invalid("G.729 decoding failed");
                decoded.open(pcm, std::ios::binary);
                decoded.exceptions(std::ios::badbit | std::ios::failbit);
            }
        }
        for (size_t j = first; j < i; ++j) {
            const auto &p = packets[j];
            if (p.start >= sampleCap) continue;
            const size_t speech = compressed ? (p.length / 10) * 80 : p.length;
            const size_t silence = compressed && p.length % 10 == 2 ? 80 : 0;
            if (p.start + speech + silence > maxSamples)
                invalid("audio exceeds WAV size limit");
            const uint64_t endPos = std::min<uint64_t>(p.start + speech + silence, sampleCap);
            if (endPos > out.size()) out.resize(static_cast<size_t>(endPos), 0);
            if (compressed) {
                std::vector<char> audio(speech * 2);
                if (!audio.empty()) {
                    decoded.read(audio.data(), static_cast<std::streamsize>(audio.size()));
                    const size_t copyN = static_cast<size_t>(std::min<uint64_t>(speech, sampleCap - p.start));
                    for (size_t s = 0; s < copyN; ++s) {
                        const uint16_t rawSample = uint16_t(uint8_t(audio[2 * s])) |
                                                   (uint16_t(uint8_t(audio[2 * s + 1])) << 8);
                        out[static_cast<size_t>(p.start + s)] = static_cast<int16_t>(rawSample);
                    }
                }
            } else {
                const size_t copyN = static_cast<size_t>(std::min<uint64_t>(p.length, sampleCap - p.start));
                for (size_t s = 0; s < copyN; ++s)
                    out[static_cast<size_t>(p.start + s)] = g711(d[p.offset + s], p.type);
            }
        }
    }
    return out;
}

// 4-tap Catmull-Rom 2x upsampler (8kHz int16 -> 16kHz float [-1, 1]).
std::vector<float> upsample8kTo16k(const std::vector<int16_t> &in, size_t total8k) {
    std::vector<float> out(total8k * 2, 0.0f);
    if (in.empty() || total8k == 0) return out;
    constexpr float scale = 1.0f / 32768.0f;
    auto at = [&](size_t idx) -> float {
        return idx < in.size() ? static_cast<float>(in[idx]) * scale : 0.0f;
    };
    for (size_t i = 0; i < total8k; ++i) {
        const float y1 = at(i);
        out[2 * i] = y1;
        const float y0 = i > 0 ? at(i - 1) : y1;
        const float y2 = (i + 1 < total8k) ? at(i + 1) : y1;
        const float y3 = (i + 2 < total8k) ? at(i + 2) : y2;
        const float mid = (-y0 + 9.0f * y1 + 9.0f * y2 - y3) * (1.0f / 16.0f);
        out[2 * i + 1] = std::clamp(mid, -1.0f, 1.0f);
    }
    return out;
}
} // namespace

std::optional<std::vector<std::vector<float>>> decodePacketRecordingPcm16k(
    const fs::path &input, const fs::path &scratch, int maxDurationSec) {
    std::ifstream in(input, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open recording");
    std::array<uint8_t, 4> magic{};
    in.read(reinterpret_cast<char *>(magic.data()), magic.size());
    if (!in || magic != signature)
        return std::nullopt;
    const auto size = fs::file_size(input);
    if (size > 256ULL * 1024 * 1024)
        invalid("unsupported recording size");
    Bytes data(size);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size)))
        invalid("incomplete read");
    auto tracks = parse(data);
    uint64_t origin = UINT64_MAX;
    for (const auto &track : tracks)
        for (const auto &p : track)
            origin = std::min(origin, p.captureMs);
    const uint64_t sampleCap = maxDurationSec > 0
        ? std::min<uint64_t>(maxSamples, static_cast<uint64_t>(maxDurationSec) * sampleRate)
        : maxSamples;
    std::vector<std::vector<int16_t>> tracks8k;
    size_t maxLen8k = 0;
    for (auto &track : tracks) {
        if (track.empty()) continue;
        position(track, origin);
        tracks8k.push_back(renderTrackMemory(data, track, scratch, sampleCap));
        maxLen8k = std::max(maxLen8k, tracks8k.back().size());
    }
    std::vector<std::vector<float>> channels16k;
    channels16k.reserve(tracks8k.size());
    for (const auto &t8 : tracks8k)
        channels16k.push_back(upsample8kTo16k(t8, maxLen8k));
    return channels16k;
}
} // namespace vr
