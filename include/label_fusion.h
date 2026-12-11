#pragma once
#include "types.h"

namespace vr {
bool isNoHumanContact(const ContactLabel& contact);
void applyPtpWillingness(RuleResult& result);
RuleResult fuseRuleOnly(const RuleResult& rule);
RuleResult fuseCall(const RuleResult& rule, const nlohmann::json& llm,
                     int64_t callTime, const std::vector<Segment>& segments = {});
std::string computeEmotionTrendFromSegments(const std::vector<Segment>& segments,
                                           const std::string& modelTrend,
                                           const ContactLabel& contact = {});

} // namespace vr
