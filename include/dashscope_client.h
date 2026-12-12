#pragma once
#include "types.h"
#include <string>
#include <exception>

namespace vr {

std::string maskTranscriptIdentifiers(const std::string& text);
bool isUsableTranscriptText(const std::string& raw);
bool isTrivialGreetingTranscript(const TranscriptCall& call);
bool isCarrierVoicemailTranscript(const TranscriptCall& call);
bool isOtpTranscript(const TranscriptCall& call);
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
struct LabelResult {
    nlohmann::json labels;
    std::exception_ptr error;
    nlohmann::json take() {
        if (error) std::rethrow_exception(error);
        return std::move(labels);
    }
};
std::vector<LabelResult> inferBatchResults(const std::vector<TranscriptCall>& calls);
std::vector<nlohmann::json> inferBatchWithLlm(const std::vector<TranscriptCall>& calls);

} // namespace vr
