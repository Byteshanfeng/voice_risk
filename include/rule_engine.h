#pragma once
#include "types.h"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace vr {

// 意愿分数 [0,1] + 证据列表。
bool isIncidentalWillingnessReply(const std::string& rawText);
BorrowerSignals extractBorrowerSignals(const std::vector<Segment>& segments);
std::pair<float, std::vector<std::string>> scoreWillingness(const std::vector<Segment>& segments,
                                                            const ConversationFeatures& conv, bool confirmedPtp = false);

PtpLabel detectPtp(const NormalizedCall& nc);
std::optional<std::string> customerPaymentMethod(const Segment& turn);
std::optional<std::string> groundedPaymentDate(const std::string& text, int64_t callTime);
WillingnessLabel detectWillingness(const NormalizedCall& nc, bool confirmedPtp = false);
ContactLabel detectContactEffectiveness(const NormalizedCall& nc, bool acceptedPayment = false);
// Positive identity/relay evidence, never third-person balance pronouns alone.
bool hasConfirmedThirdPartyIdentity(const std::vector<Segment>& segments);
// Model-only compliance must cite actual agent conduct or confirmed debt disclosure.
bool supportsLlmCompliance(const std::vector<Segment>& segments,
                          const std::vector<Segment>& agentEvidence, const ContactLabel& contact);
EmotionLabel detectEmotionCompliance(const NormalizedCall& nc, bool acceptedPayment = false);

// 从 JSON 文件加载 BSP 红线规则到全局缓存。
// 启动时调用一次；forceReload=true 时忽略路径缓存强制重载。
void loadBspRules(const std::string& path, bool forceReload = false);

// 使用全局加载的 BSP 规则进行完整规则标注。
RuleResult labelCall(const NormalizedCall& nc);

} // namespace vr
