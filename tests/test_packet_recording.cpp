#include "packet_recording.h"
#include "platform_compat.h"
#include "recording_asr.h"
#include "../src/recording_pcm.h"
#include <cmath>
#include <optional>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
static int setenv(const char* k, const char* v, int overwrite) { return vr::platform::setEnv(k, v, overwrite != 0); }
static int unsetenv(const char* k) { return vr::platform::unsetEnv(k); }
#endif

namespace fs = std::filesystem;
namespace {
using Bytes = std::vector<uint8_t>;

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Temp {
    fs::path path;
    Temp() {
        path = vr::platform::createTempDir("test-rec-");
    }
    ~Temp() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void append(Bytes &b, uint64_t value, unsigned width, bool little = true) {
    for (unsigned i = 0; i < width; ++i)
        b.push_back(uint8_t(value >> (8 * (little ? i : width - i - 1))));
}

Bytes header(bool mono = false) {
    Bytes d(48);
    d[0] = d[1] = 0xff;
    d[3] = 3;
    append(d, 1000, 8);
    if (mono)
        d.insert(d.end(), 8, 0);
    append(d, 40001, 2);
    append(d, mono ? 0 : 40002, 2);
    return d;
}

void frame(Bytes &b, int side, uint8_t pt, uint64_t timeMs, uint32_t timestamp, uint16_t sequence,
           const Bytes &audio) {
    append(b, 20 + audio.size(), 2);
    append(b, timeMs, 8);
    b.push_back(side == 0 ? 0x80 : 0xc0);
    b.push_back(pt | 0x80);
    append(b, sequence, 2, false);
    append(b, timestamp, 4, false);
    append(b, 17, 4, false);
    b.insert(b.end(), audio.begin(), audio.end());
}

fs::path save(const Temp &t, const Bytes &input) {
    auto src = t.path / "original.rec";
    std::ofstream out(src, std::ios::binary);
    out.write(reinterpret_cast<const char *>(input.data()), input.size());
    return src;
}

Bytes read(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void verifyPacketFormat() {
    Temp t;
    auto src = save(t, {0xff, 0xe3, 0x28, 0x64, 0x00});
    require(vr::unpackPacketRecording(src, t.path) == src, "ordinary media must use the original path");
    auto data = header();
    frame(data, 0, 0, 1000, 0xfffffffe, 42, {0xff, 0x00});
    frame(data, 1, 8, 1001, 413, 2, {0xd5, 0x55});
    append(data, 40001, 2);
    append(data, 40002, 2);
    frame(data, 0, 0, 1001, 6, 43, {0x80});
    frame(data, 0, 0, 1001, 6, 43, {0x80});
    auto wav = read(vr::unpackPacketRecording(save(t, data), t.path));
    require(wav.size() == 44 + 10 * 4 && wav.at(22) == 2, "stereo timeline including packet gap and wrap");
    auto sample = [&](unsigned frame, unsigned track) {
        const size_t i = 44 + 4 * frame + 2 * track;
        return int16_t(unsigned(wav.at(i)) | (unsigned(wav.at(i + 1)) << 8));
    };
    require(sample(0, 0) == 0 && sample(1, 0) == -32124 && sample(8, 0) == 32124, "PCMU samples");
    require(sample(8, 1) == 8 && sample(9, 1) == -8, "PCMA samples on later track");
    require(sample(7, 0) == 0 && sample(7, 1) == 0 && sample(9, 0) == 0, "timeline silence");
    auto mono = header(true);
    frame(mono, 1, 18, 1000, 1, 1, Bytes(20));
    auto g729 = read(vr::unpackPacketRecording(save(t, mono), t.path));
    require(g729.size() == 44 + 160 * 2 && g729.at(22) == 1, "two G.729 frames decode to 20 ms mono");
    auto rejected = [&](const Bytes &bytes) {
        try {
            vr::unpackPacketRecording(save(t, bytes), t.path);
        } catch (const std::runtime_error &) {
            return true;
        }
        return false;
    };
    data.pop_back();
    require(rejected(data), "truncated capture rejected");
    auto unsupported = header();
    frame(unsupported, 0, 96, 1000, 0, 1, {0xff});
    require(rejected(unsupported), "dynamic payload without codec mapping rejected");

    // A sparse file exercises the allocation guard without writing 256 MiB.
    const auto oversized = save(t, header());
    fs::resize_file(oversized, 256ULL * 1024 * 1024 + 1);
    bool sizeRejected = false;
    try {
        vr::unpackPacketRecording(oversized, t.path);
    } catch (const std::runtime_error &e) {
        sizeRejected = std::string(e.what()) == "REC: unsupported recording size";
    }
    require(sizeRejected, "recordings above 256 MiB must be rejected before allocation or parsing");
}
struct Env {
    std::string key;
    std::optional<std::string> previous;
    Env(const char* key, const std::string& value) : key(key) {
        if (const char* old = std::getenv(key)) previous = old;
        setenv(key, value.c_str(), 1);
    }
    ~Env() {
        if (previous) setenv(key.c_str(), previous->c_str(), 1);
        else unsetenv(key.c_str());
    }
};
void little(std::ostream& out, uint32_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.put(static_cast<char>(value >> (8 * i)));
}
std::string shellQuote(const fs::path& path) {
#ifdef _WIN32
    return "\"" + path.string() + "\"";
#else
    std::string out = "'";
    for (char c : path.string()) out += c == '\'' ? "'\\''" : std::string(1, c);
    return out + "'";
#endif
}
void recordingPcmParity() {
    Temp temp;
    const auto audio = temp.path / "stereo ' input.wav";
    // Cross multiple pipe reads, exercise signed extrema, unequal tracks and
    // resampling, and compare every sample to the former per-channel decoder.
    for (bool floating : {false, true}) {
        for (unsigned rate : {8000U, 16000U, 44100U, 48000U}) {
            constexpr unsigned frames = 40009;
            {
                std::ofstream out(audio, std::ios::binary);
                const unsigned frameBytes = floating ? 8 : 4;
                out.write("RIFF", 4); little(out, 36 + frames * frameBytes, 4);
                out.write("WAVEfmt ", 8); little(out, 16, 4);
                little(out, floating ? 3 : 1, 2); little(out, 2, 2); little(out, rate, 4);
                little(out, rate * frameBytes, 4); little(out, frameBytes, 2); little(out, floating ? 32 : 16, 2);
                out.write("data", 4); little(out, frames * frameBytes, 4);
                for (unsigned i = 0; i < frames; ++i) {
                    if (floating) {
                        little(out, std::bit_cast<uint32_t>(static_cast<float>(std::sin(i * .13))), 4);
                        little(out, std::bit_cast<uint32_t>(static_cast<float>(std::cos(i * .19))), 4);
                    } else {
                        little(out, (i * 7919) % 65536, 2);
                        little(out, (65535 - i * 3571) % 65536, 2);
                    }
                }
            }
            const auto channels = vr::detail::decodeRecordingPcm(audio, 2);
            require(channels.size() == 2, "stereo PCM keeps both channels");
            for (int ch = 0; ch < 2; ++ch) {
                const auto wav = temp.path / ("legacy-" + std::to_string(ch) + ".wav");
                const auto command = "ffmpeg -nostdin -v error -y -protocol_whitelist file -i " + shellQuote(audio) +
                    " -map 0:a:0 -af \"pan=mono|c0=c" + std::to_string(ch) +
                    "\" -ar 16000 -c:a pcm_s16le " + shellQuote(wav);
                require(std::system(command.c_str()) == 0, "legacy PCM reference conversion");
                const auto legacy = vr::readWav16k(wav.string());
                require(channels[ch].size() == legacy.size(), "single-pass PCM preserves resampled frame count");
                require(channels[ch] == legacy, "single-pass PCM preserves exact legacy samples and normalization");
            }
        }
    }
    // Both tracks have fewer than 160 nonzero samples: retain the exact silence
    // skip, duration rounding and JSON without ever loading a Whisper model.
    {
        std::ofstream out(audio, std::ios::binary);
        constexpr unsigned frames = 16009;
        out.write("RIFF", 4); little(out, 36 + frames * 4, 4);
        out.write("WAVEfmt ", 8); little(out, 16, 4);
        little(out, 1, 2); little(out, 2, 2); little(out, 16000, 4);
        little(out, 64000, 4); little(out, 4, 2); little(out, 16, 2);
        out.write("data", 4); little(out, frames * 4, 4);
        for (unsigned i = 0; i < frames; ++i) {
            little(out, i < 159 ? 32767 : 0, 2);
            little(out, i < 159 ? -32768 : 0, 2);
        }
    }
    vr::WhisperConfig cfg;
    cfg.modelPath = "must-not-be-loaded";
    const auto scratch = temp.path / "unused-scratch";
    require(vr::transcribeRecordingAudio(audio, scratch, 2, cfg) ==
        nlohmann::json{{"duration_ms", 1001}, {"detected_language", "tl-PH"}, {"segments", nlohmann::json::array()}},
        "stereo silence skip preserves duration and exact JSON");
    require(!fs::exists(scratch), "PCM decode does not create temporary channel WAVs");

#ifndef _WIN32
    // A fake executable makes pipe failures deterministic, without a model.
    const auto executable = temp.path / "ffmpeg";
    Env path("PATH", temp.path.string());
    const auto script = [&](const std::string& body) {
        std::ofstream out(executable);
        out << "#!/bin/sh\n" << body << '\n';
        out.close();
        fs::permissions(executable, fs::perms::owner_all);
    };
    const auto rejects = [&] {
        try { vr::detail::decodeRecordingPcm(audio, 2); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    script("printf '\\001\\000\\377\\177'\nexit 7");
    require(rejects(), "complete PCM with failed pclose is rejected");
    script("printf '\\001\\000\\377'");
    require(rejects(), "incomplete interleaved frame is rejected");
    script("printf '\\000\\200\\377\\177'");
    require(vr::detail::decodeRecordingPcm(audio, 2) == std::vector<std::vector<float>>{{-1.f}, {32767.f / 32768.f}},
        "little-endian extrema preserve channels and normalization");
    const auto log = temp.path / "invocations";
    script("printf 'call\\n' >> " + shellQuote(log) + "\nprintf '\\000\\200\\377\\177'");
    require(vr::transcribeRecordingAudio(audio, scratch, 2, cfg).at("segments").empty(), "short stereo tracks skip ASR");
    std::ifstream calls(log);
    require(std::string(std::istreambuf_iterator<char>(calls), {}) == "call\n", "recording uses exactly one ffmpeg invocation");

    const auto interleaved = temp.path / "three-channel.pcm";
    std::vector<std::vector<float>> expected(3);
    {
        std::ofstream out(interleaved, std::ios::binary);
        for (int frame = 0; frame < 11001; ++frame) {
            for (int ch = 0; ch < 3; ++ch) {
                const int value = (frame * 13 + ch * 7919) % 65536 - 32768;
                little(out, value, 2);
                expected[ch].push_back(value / 32768.f);
            }
        }
    }
    script("exec /bin/cat " + shellQuote(interleaved));
    require(vr::detail::decodeRecordingPcm(audio, 3) == expected, "partial PCM frames survive pipe buffer boundaries");
#endif
}
} // namespace

int main() {
    try {
        verifyPacketFormat();
        recordingPcmParity();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
