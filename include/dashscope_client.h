#pragma once
#include "types.h"
#include <string>

namespace vr {

std::string maskTranscriptIdentifiers(const std::string& text);
bool isUsableTranscriptText(const std::string& raw);
bool isTrivialGreetingTranscript(const TranscriptCall& call);
nlohmann::json unavailableLabels(const std::string& reason = "empty_transcript");
std::string validateLlmOutputSchema(const nlohmann::json& j);
nlohmann::json normalizeLlmOutput(const nlohmann::json& raw);
void clearLlmTranscriptCache();

nlohmann::json buildInferenceMessages(
    const TranscriptCall& call,
    const std::string& systemPromptPath = "resources/prompts/voice_labeling_system_prompt.txt",
    const std::string& fewshotPath = "resources/prompts/voice_labeling_fewshot.json",
    const std::string& schemaPath = "resources/schemas/voice_risk_label_schema.json");

nlohmann::json inferWithLlm(const TranscriptCall& call);
std::vector<nlohmann::json> inferBatchWithLlm(const std::vector<TranscriptCall>& calls);

} // namespace vr
