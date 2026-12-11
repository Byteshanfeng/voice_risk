#pragma once
#include "types.h"
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>

namespace vr {

// ── Taglish / 菲律宾英语通话转录文本归一化 ────────────────────────────

// 归一化单个文本字符串：小写转换、Taglish 映射、空白清理。
std::string normalizeText(const std::string& text);
std::string stripWhisperArtifacts(const std::string& raw);
bool identifiesAsRelative(const std::string& text);

// 方言感知归一化：在 Taglish 基础处理之前应用 Cebuano/Ilocano 替换。
// dialect: "tl-PH"（Tagalog）、"ceb-PH"（Cebuano）、"ilo-PH"（Ilocano）
std::string normalizeText(const std::string& text, const std::string& dialect);

std::optional<std::string> inferPaymentMethod(const std::string& text);

// 从归一化文本中提取 PHP 货币金额。
std::optional<float> extractCurrency(const std::string& text);
std::optional<float> extractInstallmentAmount(const std::string& text);
// Transcript-aware bill extraction; detached numeric continuations need a reliable stem.
std::optional<float> extractBillAmount(const std::vector<Segment>& segments);
// Include a meridiem from the following segment when it continues this speaker's text.
std::string currencySearchText(const std::vector<Segment>& segments, size_t i);

// 提取日期短语："today"、"tomorrow"、"later"、"--MM-DD"、"YYYY-MM-DD"、"payroll_anchor"、"next_<weekday>"。
std::optional<std::string> extractDatePhrase(const std::string& text);
std::optional<std::string> normalizeRelativeDate(const std::string& phrase, int64_t baseTime);

// 对单个归一化句子中的承诺强度进行分类。
std::string detectPromiseStrength(const std::string& text);

// 单个句子的初始情绪提示。
std::string detectEmotion(const std::string& text);

bool isAgentPaymentPrompt(const std::string& text);
bool isAgentPaymentQuestion(const std::string& text);
bool isDirectNamedGreeting(const std::string& text);
bool isPaymentRefusal(const std::string& normalizedText);
// Past transactions and contingent funding are not executable future promises.
bool isNonExecutablePayment(const std::string& normalizedText);
// Account/amount disputes stay open until a fresh explicit dated payment commitment.
bool hasUnresolvedPaymentDispute(const std::vector<Segment>& segments);
bool isPaymentRetryPhrase(const std::string& normalizedText);
// A clock approximation only; callers must establish an earlier firm same-day payment.
bool isApproximatePaymentTime(const std::string& normalizedText);
bool isPaymentCommitmentSegment(const std::string& text);

// 从已处理的段落构建对话级特征。
ConversationFeatures buildConversationFeatures(const std::vector<Segment>& segments);

// 重载：从已对齐的 Segment 列表构建 NormalizedCall。
NormalizedCall normalizeCall(const std::string& callId, const std::string& detectedLanguage, int64_t callTime,
                             const std::vector<Segment>& segments);


} // namespace vr
