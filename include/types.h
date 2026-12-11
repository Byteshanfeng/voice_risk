#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
namespace vr {
// ── 已处理的对话段落 ──────────────────────────────────────────────────
struct Segment {
    int segment_id{0};
    int64_t start_ms{0};
    int64_t end_ms{0};
    std::string raw_text;
    std::string normalized_text;
    std::string speaker_id;
    std::string speaker_role;        // "agent" | "customer" | "unknown"
    float speaker_role_confidence{0.55f};
    float asr_confidence{1.0f};
    std::string promise_strength{"none"}; // "strong"（强）| "weak"（弱）| "none"（无）
    std::string emotion_hint{"neutral"};  // "frustrated"（沮丧）| "cooperative"（合作）| "neutral"（中性）
};
// ── 对话级特征 ──────────────────────────────────────────────────────────
struct ConversationFeatures {
    std::optional<float> amount_due_php;
    std::optional<std::string> promised_payment_date;
    std::string promise_strength{"none"};
    bool has_refusal_signal{false};
    bool identity_confirmed_by_customer{false};
    std::string dominant_emotion_hint{"neutral"};
    bool explicit_identity_reply{false}; // Customer-side evidence, independent of the agent's acknowledgment.
};

// ── 归一化通话数据（normalizer 的输出）────────────────────────────────────
struct NormalizedCall {
    std::string call_id;
    std::string detected_language{"tl-PH"};
    int64_t call_time{0};
    std::vector<Segment> segments;
    std::optional<int64_t> recording_duration_ms;
    ConversationFeatures conversation_features;
    std::string combined_normalized_text;
};

// ── 四个输出标签 ────────────────────────────────────────────────────────
struct PtpLabel {
    bool ptp_flag{false};
    bool full_balance_promised{false};
    float ptp_confidence{0.0f};
    std::optional<float> ptp_amount_php;
    std::optional<std::string> ptp_deadline;
    std::optional<std::string> candidate_ptp_deadline;
    std::optional<std::string> ptp_method;
    std::string promise_strength{"none"};
    std::vector<std::string> evidence;
};

struct WillingnessLabel {
    float willingness_score{0.0f};
    std::vector<std::string> key_evidence;
    bool explicit_payment_intent{false};
    // Preserve the unattenuated score so contact guards are idempotent in fusion.
    std::optional<float> borrower_score;
};

struct ContactLabel {
    bool valid_contact{false};
    std::string contact_type{"unclear"};
    bool identity_verified{false};
    float confidence{0.5f};
    std::optional<std::string> invalid_reason;
};

struct EmotionLabel {
    std::string emotion_label{"neutral"};
    float risk_score{0.0f};
    std::string compliance_risk_level{"low"};
    bool compliance_violation{false};
    std::string emotion_trend{"stable"};
    std::vector<std::string> risk_evidence;
};

struct ComplianceLabel {
    std::string label_id;
    std::string label_name;
    std::string severity;
};

// ── 完整规则引擎结果 ──────────────────────────────────────────────────────
// Internal features only: never serialized or persisted as additional labels.
struct BorrowerSignals {
    bool has_customer_speech{false};
    bool has_substantive_speech{false};
    bool strong_commitment{false};
    bool customer_amount{false};
    bool specific_deadline{false};
    float deadline_specificity{0.f};
    float engagement{0.f};
    float participation_ratio{0.f};
    float evidence_density{0.f};
    float positive_density{0.f};
    float refusal_density{0.f};
    float hardship_density{0.f};
    float hesitation_density{0.f};
    float hostility_density{0.f};
    float emotion_valence{0.f};
};

struct RuleResult {
    std::string call_id;
    PtpLabel ptp;
    WillingnessLabel willingness;
    ContactLabel contact_effectiveness;
    EmotionLabel emotion_compliance;
    std::vector<ComplianceLabel> compliance_labels; // PRD A01-A10
    BorrowerSignals scoring_signals;
};

} // namespace vr
