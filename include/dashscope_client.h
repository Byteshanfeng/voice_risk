#pragma once
#include "types.h"
namespace vr {
std::string maskTranscriptIdentifiers(const std::string& text);
nlohmann::json buildInferenceMessages(const NormalizedCall& nc, const RuleResult& rule,
    const std::string& systemPromptPath = "resources/prompts/voice_labeling_system_prompt.txt",
    const std::string& fewshotPath = "resources/prompts/voice_labeling_fewshot.json",
    const std::string& schemaPath = "resources/schemas/voice_risk_label_schema.json");
nlohmann::json inferWithLlm(const NormalizedCall& nc, const RuleResult& rule);
}
