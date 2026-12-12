#include "whisper_runner.h"
#include "env_utils.h"
#include "logger.h"
#include <stdexcept>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <vector>
#include <thread>
#include <algorithm>
#include <type_traits>
#include "whisper.h"

namespace vr {

WhisperLogScope::WhisperLogScope() {
    whisper_log_set([](ggml_log_level level, const char* text, void*) noexcept {
        if (!text || level == GGML_LOG_LEVEL_NONE) return;
        // Model metadata and per-segment diagnostics are verbose even at native INFO.
        auto severity = level == GGML_LOG_LEVEL_ERROR ? LogLevel::ERROR :
                        level == GGML_LOG_LEVEL_WARN ? LogLevel::WARN : LogLevel::DEBUG;
        if (!logEnabled(severity)) return;
        std::string_view message(text);
        while (!message.empty() && (message.back() == '\r' || message.back() == '\n'))
            message.remove_suffix(1);
        if (!message.empty()) logEvent(severity, "whisper", message);
    }, nullptr);
}

WhisperLogScope::~WhisperLogScope() {
    // Cached backends can emit diagnostics after the logger and TLS have gone away.
    whisper_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
}

WhisperConfig whisperConfigFromEnv() {
    WhisperConfig cfg;
    cfg.modelPath = env::envOrDef("WHISPER_MODEL_PATH", "third_party/whisper.cpp/ggml-medium.bin");
    cfg.language = env::envOrDef("WHISPER_LANGUAGE", "auto");
    cfg.sampling = env::envOrDef("WHISPER_SAMPLING", "greedy");
    // 默认线程数：使用硬件并发数（上限 12 以避免过度订阅）
    int defaultThreads = std::min(12, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    cfg.threads = env::boundedInt("WHISPER_THREADS", defaultThreads, 1, 64);
    // 贪婪解码（beam=1, best_of=1）对催收通话已足够。
    // 相比 beam_search(5)/best_of(5)，延迟降低约 5 倍，精度损失可忽略。
    cfg.beamSize = env::boundedInt("WHISPER_BEAM_SIZE", 1, 1, 16);
    cfg.bestOf = env::boundedInt("WHISPER_BEST_OF", 1, 1, 16);
    // 默认留空以避免 Whisper 在静音/噪声段将 initial_prompt 中的品牌词产生幻觉输出。
    cfg.initialPrompt = env::envOrDef("WHISPER_INITIAL_PROMPT", "");
    try {
        cfg.wordTimestamps = std::stoi(env::envOrDef("WHISPER_WORD_TIMESTAMPS", "1")) != 0;
    } catch (...) {
        cfg.wordTimestamps = true;
    }
    // TSD §2: VAD——生产环境默认启用
    try {
        cfg.enableVad = std::stoi(env::envOrDef("VAD_ENABLED", "1")) != 0;
    } catch (...) {
        cfg.enableVad = true;
    }
    try {
        const auto threshold = env::envOrDef("VAD_THRESHOLD", "0.5");
        size_t parsed = 0;
        const float value = std::stof(threshold, &parsed);
        cfg.vadThreshold = parsed == threshold.size() && !std::isnan(value)
            ? std::clamp(value, 0.f, 1.f) : 0.5f;
    } catch (...) {
        cfg.vadThreshold = 0.5f;
    }
    cfg.vadModelPath = env::envOrDef("VAD_MODEL_PATH", "");
    // Token 质量过滤器
    auto parseFiniteFloat = [](const char* key, const char* defStr, float defVal) {
        try {
            const auto raw = env::envOrDef(key, defStr);
            size_t parsed = 0;
            const float value = std::stof(raw, &parsed);
            return (parsed == raw.size() && std::isfinite(value)) ? value : defVal;
        } catch (...) {
            return defVal;
        }
    };
    cfg.entropyThold = parseFiniteFloat("WHISPER_ENTROPY_THOLD", "2.4", 2.4f);
    cfg.logprobThold = parseFiniteFloat("WHISPER_LOGPROB_THOLD", "-1.0", -1.0f);
    return cfg;
}

// 加载 WAV 文件为 PCM f32 采样（16kHz 单声道）。
std::vector<float> readWav16k(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Failed to open audio: " + path);

    auto readU32 = [&]() -> uint32_t {
        uint32_t v = 0;
        f.read(reinterpret_cast<char*>(&v), sizeof(v));
        if (!f)
            throw std::runtime_error("WAV read error (u32) in: " + path);
        return v;
    };
    auto readU16 = [&]() -> uint16_t {
        uint16_t v = 0;
        f.read(reinterpret_cast<char*>(&v), sizeof(v));
        if (!f)
            throw std::runtime_error("WAV read error (u16) in: " + path);
        return v;
    };

    char riff[4], wave[4];
    f.read(riff, 4);
    if (!f)
        throw std::runtime_error("WAV too short to read RIFF header: " + path);
    uint32_t riffSize = readU32();
    (void)riffSize;
    f.read(wave, 4);
    if (!f)
        throw std::runtime_error("WAV too short to read WAVE header: " + path);
    if (std::strncmp(riff, "RIFF", 4) != 0 || std::strncmp(wave, "WAVE", 4) != 0)
        throw std::runtime_error("Only RIFF/WAVE input is supported by C++ whisper runner: " + path);

    uint16_t audioFormat = 0, channels = 0, bitsPerSample = 0;
    uint32_t sampleRate = 0;
    std::vector<char> data;

    bool foundData = false;
    while (f && (!audioFormat || !foundData)) {
        char id[4];
        f.read(id, 4);
        if (!f)
            break;
        uint32_t size = readU32();
        uint32_t padded = size + (size & 1);
        if (padded < size)
            throw std::runtime_error("WAV chunk size overflow in: " + path);
        std::streampos next = f.tellg();
        next += static_cast<std::streamoff>(padded);

        if (std::strncmp(id, "fmt ", 4) == 0) {
            if (size < 16)
                throw std::runtime_error("WAV fmt chunk too short: " + path);
            audioFormat = readU16();
            channels = readU16();
            sampleRate = readU32();
            (void)readU32(); // byte rate
            (void)readU16(); // block align
            bitsPerSample = readU16();
        } else if (std::strncmp(id, "data", 4) == 0) {
            foundData = true;
            // Reject corrupt chunk lengths before allocating the input buffer.
            if (size > 512U * 1024 * 1024) {
                throw std::runtime_error("WAV data chunk too large: " + std::to_string(size) + " bytes in " +
                                         path);
            }
            data.resize(size);
            f.read(data.data(), size);
            if (static_cast<uint32_t>(f.gcount()) != size) {
                throw std::runtime_error("WAV data chunk truncated: expected " + std::to_string(size) +
                                         " bytes, got " + std::to_string(f.gcount()) + " in " + path);
            }
        }
        f.seekg(next);
    }

    if (sampleRate != 16000)
        throw std::runtime_error("WAV must be 16 kHz for whisper.cpp runner: " + path);
    if (channels == 0 || !foundData)
        throw std::runtime_error("Invalid WAV data: " + path);

    if (data.empty()) return {};

    // C5: 防止缓冲区越界读取——数据必须至少包含一帧
    size_t bytesPerFrame = (audioFormat == 1) ? static_cast<size_t>(sizeof(int16_t)) * channels
                                              : static_cast<size_t>(sizeof(float)) * channels;
    if (data.size() < bytesPerFrame)
        throw std::runtime_error("WAV data too short for even one frame: " + path);

    std::vector<float> pcm;
    if (audioFormat == 1 && bitsPerSample == 16) {
        size_t frames = data.size() / sizeof(int16_t) / channels;
        pcm.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            int32_t acc = 0;
            for (uint16_t ch = 0; ch < channels; ++ch) {
                int16_t sample;
                std::memcpy(&sample, data.data() + (i * channels + ch) * sizeof(sample), sizeof(sample));
                acc += sample;
            }
            pcm[i] = static_cast<float>(acc) / static_cast<float>(channels * 32768.0f);
        }
    } else if (audioFormat == 3 && bitsPerSample == 32) {
        size_t frames = data.size() / sizeof(float) / channels;
        pcm.resize(frames);
        for (size_t i = 0; i < frames; ++i) {
            float acc = 0.0f;
            for (uint16_t ch = 0; ch < channels; ++ch) {
                float sample;
                std::memcpy(&sample, data.data() + (i * channels + ch) * sizeof(sample), sizeof(sample));
                acc += sample;
            }
            pcm[i] = acc / channels;
        }
    } else {
        throw std::runtime_error("Unsupported WAV format; use 16-bit PCM or 32-bit float WAV: " + path);
    }

    return pcm;
}

namespace {
// Metal has device-global mutable resources. Serialize GPU inference and backend
// creation/destruction; CPU inference takes a shared lock and remains parallel.
// Shared ownership also keeps this lock alive through thread-local teardown.
std::shared_ptr<std::shared_mutex> backendMutex() {
    static auto mutex = std::make_shared<std::shared_mutex>();
    return mutex;
}

std::shared_ptr<whisper_context> modelContext(const std::string& path, bool useGpu) {
    static std::mutex cacheMutex;
    static std::map<std::pair<std::string, bool>, std::shared_ptr<whisper_context>> cache;
    const std::lock_guard cacheLock(cacheMutex);
    const auto key = std::make_pair(path, useGpu);
    if (const auto found = cache.find(key); found != cache.end()) return found->second;

    const auto mutex = backendMutex();
    auto params = whisper_context_default_params();
    params.use_gpu = useGpu;
    whisper_context* loaded = nullptr;
    {
        const std::unique_lock backendLock(*mutex);
        // No unused default state: all mutable inference data belongs to workers.
        loaded = whisper_init_from_file_with_params_no_state(path.c_str(), params);
    }
    if (!loaded) throw std::runtime_error("cannot load Whisper model: " + path);
    std::shared_ptr<whisper_context> context(loaded, [mutex](whisper_context* ctx) {
        const std::unique_lock backendLock(*mutex);
        whisper_free(ctx);
    });
    cache.emplace(key, context);
    return context;
}

struct StateDeleter {
    std::shared_ptr<std::shared_mutex> mutex = backendMutex();
    void operator()(whisper_state* state) const {
        const std::unique_lock backendLock(*mutex);
        whisper_free_state(state);
    }
};

struct WorkerWhisperState {
    // Destroy state before releasing the context that owns its model weights.
    std::shared_ptr<whisper_context> context;
    std::unique_ptr<whisper_state, StateDeleter> state;
    bool vadInitialized = false;

    whisper_state* get(const std::shared_ptr<whisper_context>& next) {
        if (context != next) {
            state.reset();
            context = next;
        }
        if (!state) {
            whisper_state* created = nullptr;
            {
                const std::unique_lock backendLock(*state.get_deleter().mutex);
                created = whisper_init_state(context.get());
            }
            if (!created) throw std::runtime_error("cannot initialize Whisper state");
            state.reset(created);
            vadInitialized = false;
        }
        return state.get();
    }
};
} // namespace

static WhisperResult runWhisper(const std::vector<float>& pcm, const WhisperConfig& cfg);

// ── ASR 前 VAD：基于能量的语音片段检测 ──────────────────────────────────
// 在发送到 Whisper 之前将 PCM 分割为纯语音片段。
// 减少处理时间并避免转录静音/噪声。
struct VadSegment {
    int64_t startSample;
    int64_t endSample;
};

static std::vector<VadSegment> detectSpeechSegments(const std::vector<float>& pcm, int sampleRate = 16000) {
    const int frameSize = sampleRate / 40;    // 25ms = 400 samples at 16kHz
    const int frameStride = sampleRate / 100; // 10ms = 160 samples at 16kHz
    const float energyThreshold = 0.01f;      // RMS energy threshold for speech
    const float minSpeechDuration = 0.3f;     // minimum speech segment (seconds)
    const float maxGapToMerge = 0.5f;         // merge segments closer than this (seconds)
    const float paddingSec = 0.1f;            // padding around speech segments (seconds)
    const int paddingSamples = static_cast<int>(paddingSec * sampleRate);

    if (pcm.size() < static_cast<size_t>(frameSize))
        return {};
    int nFrames = (static_cast<int>(pcm.size()) - frameSize) / frameStride + 1;
    if (nFrames <= 0)
        return {};

    // 计算逐帧 RMS 能量
    std::vector<float> energy(nFrames, 0.0f);
    for (int i = 0; i < nFrames; ++i) {
        int start = i * frameStride;
        float sumSq = 0.0f;
        for (int j = 0; j < frameSize && start + j < static_cast<int>(pcm.size()); ++j) {
            float s = pcm[start + j];
            sumSq += s * s;
        }
        energy[i] = std::sqrt(sumSq / frameSize);
    }

    // 自适应阈值：使用中位能量 * 0.3 作为下限，但不低于 energyThreshold
    {
        std::vector<float> sortedE = energy;
        std::sort(sortedE.begin(), sortedE.end());
        float medianE = sortedE[sortedE.size() / 2];
        float adaptiveThresh = std::max(energyThreshold, medianE * 0.5f);

        // 标记语音帧
        std::vector<bool> isSpeech(nFrames, false);
        for (int i = 0; i < nFrames; ++i)
            isSpeech[i] = energy[i] > adaptiveThresh;

        // 将连续语音帧分组为原始片段
        std::vector<VadSegment> rawSegs;
        int segStart = -1;
        for (int i = 0; i < nFrames; ++i) {
            if (isSpeech[i] && segStart < 0) {
                segStart = i;
            } else if (!isSpeech[i] && segStart >= 0) {
                rawSegs.push_back({segStart * frameStride, i * frameStride + frameSize});
                segStart = -1;
            }
        }
        if (segStart >= 0)
            rawSegs.push_back({segStart * frameStride, static_cast<int64_t>(pcm.size())});

        // 合并间隔小于 maxGapToMerge 的片段
        std::vector<VadSegment> merged;
        int mergeGapSamples = static_cast<int>(maxGapToMerge * sampleRate);
        for (auto& seg : rawSegs) {
            if (!merged.empty() && seg.startSample - merged.back().endSample < mergeGapSamples) {
                merged.back().endSample = seg.endSample;
            } else {
                merged.push_back(seg);
            }
        }

        // 过滤掉短于 minSpeechDuration 的片段
        int minSamples = static_cast<int>(minSpeechDuration * sampleRate);
        std::vector<VadSegment> filtered;
        for (auto& seg : merged) {
            if (seg.endSample - seg.startSample >= minSamples) {
                // 添加填充
                seg.startSample = std::max<int64_t>(0, seg.startSample - paddingSamples);
                seg.endSample = std::min<int64_t>(pcm.size(), seg.endSample + paddingSamples);
                filtered.push_back(seg);
            }
        }

        // PRD §2.2: 流式片段必须为 3-5 秒。
        // 将超过 5 秒的片段拆分为子片段。
        const int maxSegSamples = 5 * sampleRate; // 5 seconds
        std::vector<VadSegment> result;
        for (auto& seg : filtered) {
            int64_t len = seg.endSample - seg.startSample;
            if (len <= maxSegSamples) {
                result.push_back(seg);
            } else {
                int64_t pos = seg.startSample;
                while (pos < seg.endSample) {
                    int64_t remaining = seg.endSample - pos;
                    if (remaining <= maxSegSamples) {
                        result.push_back({pos, seg.endSample});
                        break;
                    }

                    // 如果剩余的大于 5s，在 [pos + 3.5s, pos + 4.5s] 之间寻找静音点
                    int64_t searchStart = pos + static_cast<int64_t>(3.5f * sampleRate);
                    int64_t searchEnd = pos + static_cast<int64_t>(4.5f * sampleRate);

                    // 边界保护：限制 searchEnd，保证剩下的部分至少有 1.5s
                    if (searchEnd > seg.endSample - static_cast<int64_t>(1.5f * sampleRate)) {
                        searchEnd = seg.endSample - static_cast<int64_t>(1.5f * sampleRate);
                    }

                    if (searchStart >= searchEnd) {
                        // 搜索区间太窄或无效，退化为硬切 4s
                        int64_t chunkLen = std::min<int64_t>(4 * sampleRate, remaining);
                        result.push_back({pos, pos + chunkLen});
                        pos += chunkLen;
                        continue;
                    }

                    // 在 [searchStart, searchEnd] 中寻找 RMS 能量最小的 10ms 帧（160 samples）
                    int64_t bestSplit = searchStart + (searchEnd - searchStart) / 2; // 默认中点
                    float minEnergy = 1e9f;

                    const int winSize = sampleRate / 100; // 10ms = 160 采样
                    const int stride = sampleRate / 100;  // 10ms 步长滑动

                    for (int64_t p = searchStart; p + winSize <= searchEnd; p += stride) {
                        float sumSq = 0.0f;
                        for (int j = 0; j < winSize; ++j) {
                            float s = pcm[p + j];
                            sumSq += s * s;
                        }
                        float rms = std::sqrt(sumSq / winSize);
                        if (rms < minEnergy) {
                            minEnergy = rms;
                            bestSplit = p + winSize / 2; // 取该帧的中点作为物理切分点
                        }
                    }

                    result.push_back({pos, bestSplit});
                    pos = bestSplit;
                }
            }
        }
        return result;
    }
}

// 应用 ASR 前 VAD：提取语音片段，分别转录，合并结果。
static WhisperResult runWhisperWithVad(const std::vector<float>& pcm, const WhisperConfig& cfg) {
    auto speechSegs = detectSpeechSegments(pcm);
    if (speechSegs.empty()) {
        // 纯静音不送入 Whisper，避免产生静音幻觉
        WhisperResult empty;
        empty.average_confidence = 0.0f;
        return empty;
    }

    // 如果只有一个片段覆盖 >90% 的音频，跳过拆分
    if (speechSegs.size() == 1) {
        int64_t totalLen = static_cast<int64_t>(pcm.size());
        int64_t speechLen = speechSegs[0].endSample - speechSegs[0].startSample;
        if (speechLen > totalLen * 9 / 10) {
            return runWhisper(pcm, cfg);
        }
    }

    // 分别转录每个语音片段并合并结果
    std::vector<nlohmann::json> allSegments;
    std::string detectedLang;
    int totalTokens = 0;
    double totalProb = 0.0;
    for (auto& seg : speechSegs) {
        std::vector<float> chunk(pcm.begin() + seg.startSample, pcm.begin() + seg.endSample);
        auto segResult = runWhisper(chunk, cfg);
        if (detectedLang.empty())
            detectedLang = segResult.detected_language;
        totalTokens += segResult._token_count;
        totalProb += segResult._total_prob;
        // 根据片段在原始音频中的偏移量调整时间戳
        int64_t offsetMs = seg.startSample * 1000 / 16000;
        for (auto& sr : segResult.segments) {
            if (sr.contains("offsets")) {
                sr["offsets"]["from"] = sr["offsets"]["from"].get<int64_t>() + offsetMs;
                sr["offsets"]["to"] = sr["offsets"]["to"].get<int64_t>() + offsetMs;
            }
            if (sr.contains("words")) {
                for (auto& w : sr["words"]) {
                    w["start_ms"] = w["start_ms"].get<int64_t>() + offsetMs;
                    w["end_ms"] = w["end_ms"].get<int64_t>() + offsetMs;
                }
            }
            allSegments.push_back(std::move(sr));
        }
    }
    WhisperResult res;
    res.segments = allSegments;
    res.detected_language = detectedLang;
    res._token_count = totalTokens;
    res._total_prob = totalProb;
    res.average_confidence = totalTokens > 0 ? static_cast<float>(totalProb / totalTokens) : 1.0f;
    return res;
}

// whisper_full_params::carry_initial_prompt 从 whisper.cpp v1.8 起才存在。
// 用 C++17 成员探测 trait 兼容 v1.7.x 与 v1.8.x（third_party 版本可能回退）。
// 注意：if constexpr 必须位于模板函数中，被丢弃分支才不会实例化报错。
namespace {
template <typename T, typename = void>
struct HasCarryInitialPrompt : std::false_type {};
template <typename T>
struct HasCarryInitialPrompt<T, decltype((void)&T::carry_initial_prompt, void())> : std::true_type {};

template <typename ParamsT>
void applyCarryInitialPrompt(ParamsT& params) {
    if constexpr (HasCarryInitialPrompt<ParamsT>::value)
        params.carry_initial_prompt = false;
}
} // namespace

static WhisperResult runWhisper(const std::vector<float>& pcm, const WhisperConfig& cfg) {
    // 预先计算采样模式（在重试循环之外）
    std::string sampling = cfg.sampling;
    std::transform(sampling.begin(), sampling.end(), sampling.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool useBeam = sampling == "beam" || sampling == "beam_search" || cfg.beamSize > 1;

    const bool useGpu = env::envFlag("WHISPER_USE_GPU", true);
    const auto context = modelContext(cfg.modelPath, useGpu);
    auto* ctx = context.get();
    thread_local WorkerWhisperState worker;
    // Retry transient failures with a fresh state, retaining shared model weights.
    constexpr int kMaxRetries = 2;
    for (int attempt = 0; attempt <= kMaxRetries; ++attempt) {
        auto* state = worker.get(context);
        whisper_full_params params =
            whisper_full_default_params(useBeam ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
        params.print_progress = false;
        params.print_special = false;
        params.print_realtime = false;
        params.print_timestamps = true;
        params.translate = false;
        params.token_timestamps = cfg.wordTimestamps;
        params.n_threads = cfg.threads;
        params.greedy.best_of = std::max(1, cfg.bestOf);
        params.beam_search.beam_size = std::max(1, cfg.beamSize);
        params.temperature = 0.0f;
        params.temperature_inc = 0.2f;
        params.suppress_blank = true;
        params.suppress_nst = true;
        params.language = cfg.language.c_str();
        if (!cfg.initialPrompt.empty()) {
            params.initial_prompt = cfg.initialPrompt.c_str();
            applyCarryInitialPrompt(params);
        }

        // TSD §2: 当存在 Silero VAD 模型路径时启用内置 Silero VAD，同时保持 no_speech_prob 过滤生效
        params.vad = cfg.enableVad && !cfg.vadModelPath.empty();
        params.vad_params.threshold = cfg.vadThreshold;
        params.no_speech_thold = cfg.vadThreshold;
        params.vad_model_path = cfg.vadModelPath.empty() ? nullptr : cfg.vadModelPath.c_str();

        // Token 质量过滤器（减少幻觉）
        params.entropy_thold = cfg.entropyThold;
        params.logprob_thold = cfg.logprobThold;

        int status;
        {
            const auto mutex = backendMutex();
            std::unique_lock<std::shared_mutex> gpuLock(*mutex, std::defer_lock);
            std::shared_lock<std::shared_mutex> cpuLock(*mutex, std::defer_lock);
            // Silero's first use creates backends and changes ggml's global log
            // callback. Protect that initialization even for a CPU-only model.
            if (useGpu || (params.vad && !worker.vadInitialized)) gpuLock.lock();
            else cpuLock.lock();
            status = whisper_full_with_state(ctx, state, params, pcm.data(), (int)pcm.size());
        }
        if (status != 0) {
            worker.state.reset();
            if (attempt < kMaxRetries) {
                LOG_WARN("whisper", "whisper_full failed, retrying (attempt " + std::to_string(attempt + 1) +
                                        "/" + std::to_string(kMaxRetries) + ")");
                continue;
            }
            throw std::runtime_error("whisper_full failed after " + std::to_string(kMaxRetries + 1) +
                                     " attempts");
        }
        worker.vadInitialized = worker.vadInitialized || params.vad;

        // 捕获 Whisper 自动检测或显式指定的语言
        std::string detectedLang;
        if (cfg.language == "auto") {
            int langId = whisper_full_lang_id_from_state(state);
            if (langId >= 0) {
                const char* langStr = whisper_lang_str(langId);
                if (langStr)
                    detectedLang = langStr;
            }
        } else if (!cfg.language.empty()) {
            detectedLang = cfg.language;
        }

        std::vector<nlohmann::json> segments;
        int nSegs = whisper_full_n_segments_from_state(state);
        double total_prob = 0.0;
        int token_count = 0;
        for (int i = 0; i < nSegs; ++i) {
            // TSD §2: VAD 启用时过滤无语音片段
            if (cfg.enableVad) {
                float noSpeechProb = whisper_full_get_segment_no_speech_prob_from_state(state, i);
                if (noSpeechProb > cfg.vadThreshold)
                    continue;
            }

            nlohmann::json seg;
            const char* segText = whisper_full_get_segment_text_from_state(state, i);
            seg["text"] = segText ? std::string(segText) : std::string();
            seg["offsets"]["from"] = (int64_t)whisper_full_get_segment_t0_from_state(state, i) * 10;
            seg["offsets"]["to"] = (int64_t)whisper_full_get_segment_t1_from_state(state, i) * 10;

            int nTokens = whisper_full_n_tokens_from_state(state, i);
            nlohmann::json words = nlohmann::json::array();
            for (int t = 0; t < nTokens; ++t) {
                auto tdata = whisper_full_get_token_data_from_state(state, i, t);
                const char* rawTok = whisper_full_get_token_text_from_state(ctx, state, i, t);
                if (!rawTok || rawTok[0] == '\0' || rawTok[0] == '[')
                    continue;
                std::string tok(rawTok);

                total_prob += tdata.p;
                token_count++;

                if (cfg.wordTimestamps) {
                    nlohmann::json w;
                    w["word"] = tok;
                    w["probability"] = tdata.p;
                    w["start_ms"] = (int64_t)tdata.t0 * 10;
                    w["end_ms"] = (int64_t)tdata.t1 * 10;
                    words.push_back(w);
                }
            }
            if (cfg.wordTimestamps) {
                seg["words"] = words;
            }
            segments.push_back(seg);
        }
        WhisperResult res;
        res.segments = segments;
        res.detected_language = detectedLang;
        res._token_count = token_count;
        res._total_prob = total_prob;
        res.average_confidence = token_count > 0 ? static_cast<float>(total_prob / token_count) : 1.0f;
        return res;
    }
    throw std::runtime_error("whisper_full failed: unreachable");
}

WhisperResult transcribePcm(const std::vector<float>& pcm, const WhisperConfig& cfg) {
    return cfg.enableVad ? runWhisperWithVad(pcm, cfg) : runWhisper(pcm, cfg);
}

} // namespace vr
