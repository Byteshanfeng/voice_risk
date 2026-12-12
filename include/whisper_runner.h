#pragma once
#include "types.h"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace vr {

// Own the process-wide callback from startup until all workers have joined.
struct WhisperLogScope {
    WhisperLogScope();
    ~WhisperLogScope();
    WhisperLogScope(const WhisperLogScope&) = delete;
    WhisperLogScope& operator=(const WhisperLogScope&) = delete;
};

struct WhisperConfig {
    std::string modelPath;          // ggml-medium.bin 模型路径
    std::string language{"auto"};
    std::string sampling{"greedy"}; // greedy（贪心）或 beam（束搜索）
    int threads{4};
    int beamSize{5};
    int bestOf{5};
    std::string initialPrompt;
    bool wordTimestamps{true};
    // TSD §2: VAD（语音活动检测）
    bool enableVad{false};    // 启用 whisper.cpp 内置 Silero VAD
    float vadThreshold{0.5f}; // 用于过滤的非语音概率阈值
    std::string vadModelPath; // silero-vad ggml 模型路径
    // Token 质量过滤器（减少幻觉）
    float entropyThold{2.4f};  // token 过滤的熵阈值
    float logprobThold{-1.0f}; // token 过滤的对数概率阈值
};

WhisperConfig whisperConfigFromEnv();

// Whisper 转录结果，包含检测到的语言。
struct WhisperResult {
    std::vector<nlohmann::json> segments;
    std::string detected_language; // Whisper 自动检测的 BCP-47 标签（例如 "en"、"tl"）
    float average_confidence{1.0f};

    // 辅助字段，用于 VAD 段落合并时的加权计算
    int _token_count{0};
    double _total_prob{0.0};
};

// 解码 16 kHz PCM WAV 为单声道浮点采样。
std::vector<float> readWav16k(const std::string& path);

// 转录 16kHz 原始 PCM f32 样本。
WhisperResult transcribePcm(const std::vector<float>& pcm, const WhisperConfig& cfg);

} // namespace vr
