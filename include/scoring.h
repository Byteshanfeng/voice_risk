#pragma once
#include "types.h"
#include <filesystem>
#include <map>
#include <memory>

namespace vr {
// Defaults are used only for missing/invalid configuration. All scoring tuning lives here
// and in configs/scoring_weights.json; the engine consumes typed immutable snapshots.
struct ScoringWeights {
    struct Ptp {
        float commitment_strength{0.9f};
        float amount_presence{0.35f};
        float customer_amount_bonus{0.25f};
        float full_balance_bonus{0.15f};
        float deadline_presence{0.25f};
        float deadline_specificity{0.35f};
        float payment_method{0.25f};
        float customer_evidence_density{0.5f};
        float participation_ratio{0.2f};
        float emotion_valence_adjustment{0.1f};
        float early_refusal_penalty{0.6f};
        float hesitation_penalty{0.45f};
        float confirmed_min{0.72f};
        float non_ptp_cap{0.7f};
        float weak_commitment_scale{0.3f};
        float accepted_commitment_scale{0.65f};
    } ptp;
    struct Willingness {
        float base_borrower_engagement{0.32f};
        float customer_participation_ratio{0.3f};
        float commitment_strength{0.38f};
        float amount_completeness{0.08f};
        float deadline_completeness{0.1f};
        float method_completeness{0.08f};
        float customer_evidence_density{0.1f};
        float positive_cues{0.16f};
        float refusal_penalty{0.3f};
        float hardship_penalty{0.14f};
        float hesitation_penalty{0.18f};
        float hostility_penalty{0.28f};
        float emotion_valence_adjustment{0.12f};
        float unverified_contact_scale{0.22f};
        float confirmed_min{0.75f};
        float explicit_intent_min{0.7f};
        float non_intent_cap{0.65f};
    } willingness;
    struct Risk {
        float borrower_baseline{0.12f};
        float invalid_contact_baseline{0.04f};
        float no_human_baseline{0.0f};
        float emotion_severity{0.85f};
        float escalating_trend{0.15f};
        float volatile_trend{0.1f};
        float deescalating_discount{0.08f};
        float borrower_unwillingness_gap{0.28f};
        float hostility_density{0.4f};
        float refusal_density{0.12f};
    } risk;
    struct Features {
        float engagement_word_scale{12.0f};
        float relative_day_specificity{0.6f};
        float calendar_day_specificity{1.0f};
        float payroll_specificity{0.8f};
        float accepted_deadline_specificity{0.5f};
    } features;
    struct Fusion {
        float llm_weight_ptp{0.70f};
        float llm_weight_willingness{0.70f};
        float llm_weight_contact{0.70f};
        float llm_weight_risk{0.70f};
        float ptp_threshold{0.50f};
        float ptp_promotion_threshold{0.55f};
        float grounded_ptp_promotion_threshold{0.60f};
        float semantic_confidence_threshold{0.70f};
        float explicit_intent_threshold{0.80f};
        float cultural_evasion_exemption_threshold{0.6f};
    } fusion;
    std::map<std::string, float> emotion_severity{{"cooperative", 0.0f}, {"neutral", 0.0f}, {"anxious", 0.45f}, {"frustrated", 0.65f}, {"distressed", 0.7f}, {"angry", 0.9f}, {"hostile", 1.0f}, {"deceptive", 0.4f}};
    std::map<std::string, float> emotion_valence{{"cooperative", 1.0f}, {"neutral", 0.0f}, {"anxious", -0.3f}, {"frustrated", -0.6f}, {"distressed", -0.7f}, {"angry", -0.9f}, {"hostile", -1.0f}, {"deceptive", -0.4f}};
    std::map<std::string, float> compliance_level{{"low", 0.0f}, {"medium", 0.65f}, {"high", 0.95f}, {"critical", 0.97f}};
};

// Search cwd, executable directory/parent, then the compiled repository directory.
std::filesystem::path resolveConfigPath(const std::string& path);
// Atomically replace the snapshot; missing/malformed files use defaults. Relative paths
// are resolved by resolveConfigPath. Call with forceReload for an intentional reload.
bool loadScoringWeights(const std::string& path = "configs/scoring_weights.json", bool forceReload = false);
std::shared_ptr<const ScoringWeights> scoringWeights();

float scorePtpConfidence(const PtpLabel& ptp, const BorrowerSignals& signals);
float scoreBorrowerWillingness(const PtpLabel& ptp, const BorrowerSignals& signals, bool explicitIntent);
float scoreSignalRisk(const ContactLabel& contact, const EmotionLabel& emotion,
                      float willingness, const BorrowerSignals& signals);
float calibrateConfirmedScore(float score, float minimum);
} // namespace vr
