#include "logger.h"
#include "scoring.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace vr {
namespace {
std::mutex weightsMutex;
std::shared_ptr<const ScoringWeights> weightsSnapshot;
std::string loadedPath;
bool loadedFromFile = false;
float unit(float x) { return std::isfinite(x) ? std::clamp(x, 0.f, 1.f) : 0.f; }
float strength(float x) {
    if (!std::isfinite(x)) return x > 0.f ? 1.f : 0.f;
    x = std::max(0.f, x);
    return x / (1.f + x);
}
float lookup(const std::map<std::string, float>& values, const std::string& key) {
    const auto it = values.find(key);
    return it == values.end() ? 0.f : it->second;
}
void readNumber(const nlohmann::json& section, const char* key, float& target, bool signedValue = false) {
    if (!section.contains(key)) return;
    if (!section[key].is_number()) throw std::runtime_error(std::string(key) + " must be numeric");
    const float value = section[key].get<float>();
    if (!std::isfinite(value) || (!signedValue && value < 0.f))
        throw std::runtime_error(std::string(key) + " is out of range");
    target = value;
}
ScoringWeights parseWeights(const nlohmann::json& j) {
    if (!j.is_object()) throw std::runtime_error("scoring weights must be an object");
    ScoringWeights w;
    if (j.contains("ptp")) {
        const auto& s = j.at("ptp");
        if (!s.is_object()) throw std::runtime_error("ptp must be an object");
        readNumber(s, "commitment_strength", w.ptp.commitment_strength);
        readNumber(s, "amount_presence", w.ptp.amount_presence);
        readNumber(s, "customer_amount_bonus", w.ptp.customer_amount_bonus);
        readNumber(s, "full_balance_bonus", w.ptp.full_balance_bonus);
        readNumber(s, "deadline_presence", w.ptp.deadline_presence);
        readNumber(s, "deadline_specificity", w.ptp.deadline_specificity);
        readNumber(s, "payment_method", w.ptp.payment_method);
        readNumber(s, "customer_evidence_density", w.ptp.customer_evidence_density);
        readNumber(s, "participation_ratio", w.ptp.participation_ratio);
        readNumber(s, "emotion_valence_adjustment", w.ptp.emotion_valence_adjustment);
        readNumber(s, "early_refusal_penalty", w.ptp.early_refusal_penalty);
        readNumber(s, "hesitation_penalty", w.ptp.hesitation_penalty);
        readNumber(s, "confirmed_min", w.ptp.confirmed_min);
        readNumber(s, "non_ptp_cap", w.ptp.non_ptp_cap);
        readNumber(s, "weak_commitment_scale", w.ptp.weak_commitment_scale);
        readNumber(s, "accepted_commitment_scale", w.ptp.accepted_commitment_scale);
    }
    if (j.contains("willingness")) {
        const auto& s = j.at("willingness");
        if (!s.is_object()) throw std::runtime_error("willingness must be an object");
        readNumber(s, "base_borrower_engagement", w.willingness.base_borrower_engagement);
        readNumber(s, "customer_participation_ratio", w.willingness.customer_participation_ratio);
        readNumber(s, "commitment_strength", w.willingness.commitment_strength);
        readNumber(s, "amount_completeness", w.willingness.amount_completeness);
        readNumber(s, "deadline_completeness", w.willingness.deadline_completeness);
        readNumber(s, "method_completeness", w.willingness.method_completeness);
        readNumber(s, "customer_evidence_density", w.willingness.customer_evidence_density);
        readNumber(s, "positive_cues", w.willingness.positive_cues);
        readNumber(s, "refusal_penalty", w.willingness.refusal_penalty);
        readNumber(s, "hardship_penalty", w.willingness.hardship_penalty);
        readNumber(s, "hesitation_penalty", w.willingness.hesitation_penalty);
        readNumber(s, "hostility_penalty", w.willingness.hostility_penalty);
        readNumber(s, "emotion_valence_adjustment", w.willingness.emotion_valence_adjustment);
        readNumber(s, "unverified_contact_scale", w.willingness.unverified_contact_scale);
        readNumber(s, "confirmed_min", w.willingness.confirmed_min);
        readNumber(s, "explicit_intent_min", w.willingness.explicit_intent_min);
        readNumber(s, "non_intent_cap", w.willingness.non_intent_cap);
    }
    if (j.contains("risk")) {
        const auto& s = j.at("risk");
        if (!s.is_object()) throw std::runtime_error("risk must be an object");
        readNumber(s, "borrower_baseline", w.risk.borrower_baseline);
        readNumber(s, "invalid_contact_baseline", w.risk.invalid_contact_baseline);
        readNumber(s, "no_human_baseline", w.risk.no_human_baseline);
        readNumber(s, "emotion_severity", w.risk.emotion_severity);
        readNumber(s, "escalating_trend", w.risk.escalating_trend);
        readNumber(s, "volatile_trend", w.risk.volatile_trend);
        readNumber(s, "deescalating_discount", w.risk.deescalating_discount);
        readNumber(s, "borrower_unwillingness_gap", w.risk.borrower_unwillingness_gap);
        readNumber(s, "hostility_density", w.risk.hostility_density);
        readNumber(s, "refusal_density", w.risk.refusal_density);
    }
    if (j.contains("features")) {
        const auto& s = j.at("features");
        if (!s.is_object()) throw std::runtime_error("features must be an object");
        readNumber(s, "engagement_word_scale", w.features.engagement_word_scale);
        readNumber(s, "relative_day_specificity", w.features.relative_day_specificity);
        readNumber(s, "calendar_day_specificity", w.features.calendar_day_specificity);
        readNumber(s, "payroll_specificity", w.features.payroll_specificity);
        readNumber(s, "accepted_deadline_specificity", w.features.accepted_deadline_specificity);
    }
    if (j.contains("fusion")) {
        const auto& s = j.at("fusion");
        if (!s.is_object()) throw std::runtime_error("fusion must be an object");
        readNumber(s, "llm_weight_ptp", w.fusion.llm_weight_ptp);
        readNumber(s, "llm_weight_willingness", w.fusion.llm_weight_willingness);
        readNumber(s, "llm_weight_contact", w.fusion.llm_weight_contact);
        readNumber(s, "llm_weight_risk", w.fusion.llm_weight_risk);
        readNumber(s, "ptp_threshold", w.fusion.ptp_threshold);
        readNumber(s, "ptp_promotion_threshold", w.fusion.ptp_promotion_threshold);
        readNumber(s, "grounded_ptp_promotion_threshold", w.fusion.grounded_ptp_promotion_threshold);
        readNumber(s, "semantic_confidence_threshold", w.fusion.semantic_confidence_threshold);
        readNumber(s, "explicit_intent_threshold", w.fusion.explicit_intent_threshold);
        readNumber(s, "cultural_evasion_exemption_threshold", w.fusion.cultural_evasion_exemption_threshold);
    }
    if (j.contains("emotion_severity")) {
        const auto& s = j.at("emotion_severity");
        if (!s.is_object()) throw std::runtime_error("emotion_severity must be an object");
        for (auto& [key, value] : w.emotion_severity) readNumber(s, key.c_str(), value, false);
    }
    if (j.contains("emotion_valence")) {
        const auto& s = j.at("emotion_valence");
        if (!s.is_object()) throw std::runtime_error("emotion_valence must be an object");
        for (auto& [key, value] : w.emotion_valence) readNumber(s, key.c_str(), value, true);
    }
    if (j.contains("compliance_level")) {
        const auto& s = j.at("compliance_level");
        if (!s.is_object()) throw std::runtime_error("compliance_level must be an object");
        for (auto& [key, value] : w.compliance_level) readNumber(s, key.c_str(), value, false);
    }
    for (float v : {w.ptp.confirmed_min, w.ptp.non_ptp_cap, w.ptp.weak_commitment_scale,
                    w.ptp.accepted_commitment_scale, w.willingness.confirmed_min,
                    w.willingness.explicit_intent_min, w.willingness.non_intent_cap,
                    w.willingness.unverified_contact_scale,
                    w.risk.borrower_baseline, w.risk.invalid_contact_baseline, w.risk.no_human_baseline})
        if (v >= 1.f) throw std::runtime_error("score scales and calibration bounds must be below one");
    if (w.features.engagement_word_scale <= 0.f)
        throw std::runtime_error("normalization scales must be positive");
    for (float v : {w.features.relative_day_specificity, w.features.calendar_day_specificity,
                    w.features.payroll_specificity, w.features.accepted_deadline_specificity,
                    w.fusion.llm_weight_ptp, w.fusion.llm_weight_willingness,
                    w.fusion.llm_weight_contact, w.fusion.llm_weight_risk,
                    w.fusion.ptp_threshold, w.fusion.ptp_promotion_threshold,
                    w.fusion.grounded_ptp_promotion_threshold, w.fusion.semantic_confidence_threshold, w.fusion.explicit_intent_threshold,
                    w.fusion.cultural_evasion_exemption_threshold})
        if (v > 1.f) throw std::runtime_error("feature scales and thresholds must be in [0,1]");
    for (const auto* m : {&w.emotion_severity, &w.compliance_level})
        for (const auto& [key, v] : *m)
            if (v > 1.f) throw std::runtime_error(key + " must be at most one");
    for (const auto& [key, v] : w.emotion_valence)
        if (std::abs(v) > 1.f) throw std::runtime_error(key + " valence must be in [-1,1]");
    return w;
}
} // namespace

std::filesystem::path resolveConfigPath(const std::string& path) {
    namespace fs = std::filesystem;
    if (path.empty()) return {};
    const fs::path requested(path);
    std::vector<fs::path> candidates{requested};
    if (!requested.is_absolute()) {
        fs::path executable;
#ifdef __APPLE__
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> buffer(size);
        if (_NSGetExecutablePath(buffer.data(), &size) == 0) executable = fs::path(buffer.data());
#elif defined(__linux__)
        std::error_code ec;
        executable = fs::read_symlink("/proc/self/exe", ec);
#endif
        if (!executable.empty()) {
            candidates.push_back(executable.parent_path() / requested);
            candidates.push_back(executable.parent_path().parent_path() / requested);
        }
#ifdef MVP_SOURCE_DIR
        candidates.push_back(fs::path(MVP_SOURCE_DIR) / requested);
#endif
    }
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec)) return fs::weakly_canonical(candidate, ec);
    }
    return {};
}

bool loadScoringWeights(const std::string& path, bool forceReload) {
    std::lock_guard lock(weightsMutex);
    if (!forceReload && weightsSnapshot && loadedPath == path) return loadedFromFile;
    ScoringWeights next;
    bool success = false;
    const auto resolved = resolveConfigPath(path);
    if (!resolved.empty()) {
        try {
            std::ifstream input(resolved);
            next = parseWeights(nlohmann::json::parse(input));
            success = true;
        } catch (const std::exception& error) {
            LOG_WARN("scoring", resolved.string() + ": " + error.what() + "; using defaults");
        }
    }
    weightsSnapshot = std::make_shared<const ScoringWeights>(std::move(next));
    loadedPath = path;
    loadedFromFile = success;
    return success;
}

std::shared_ptr<const ScoringWeights> scoringWeights() {
    {
        std::lock_guard lock(weightsMutex);
        if (weightsSnapshot) return weightsSnapshot;
    }
    const char* configured = std::getenv("SCORING_WEIGHTS_PATH");
    loadScoringWeights(configured && *configured ? configured : "configs/scoring_weights.json");
    std::lock_guard lock(weightsMutex);
    return weightsSnapshot;
}

float calibrateConfirmedScore(float score, float minimum) {
    // Reserve the lower interval for unconfirmed results, distributing evidence
    // throughout the remaining headroom instead of clamping everything to a floor.
    return minimum + (1.f - minimum) * unit(score);
}
static float commitment(const PtpLabel& p, const BorrowerSignals& s, const ScoringWeights& w) {
    if (s.strong_commitment) return 1.f;
    if (p.ptp_flag || p.promise_strength == "strong") return w.ptp.accepted_commitment_scale;
    return s.hesitation_density > 0.f || p.promise_strength == "weak" ? w.ptp.weak_commitment_scale : 0.f;
}
float scorePtpConfidence(const PtpLabel& p, const BorrowerSignals& s) {
    if (!s.has_customer_speech) return 0.f;
    const auto config = scoringWeights(); const auto& w = config->ptp;
    const bool amount = p.ptp_amount_php && *p.ptp_amount_php > 0.f;
    const bool date = p.ptp_deadline && !p.ptp_deadline->empty();
    float value = w.commitment_strength * commitment(p, s, *config) +
        w.amount_presence * amount + w.customer_amount_bonus * s.customer_amount +
        w.full_balance_bonus * p.full_balance_promised +
        w.deadline_presence * (date || p.candidate_ptp_deadline.has_value()) +
        w.deadline_specificity * (s.specific_deadline ? s.deadline_specificity
                                 : date ? config->features.accepted_deadline_specificity : 0.f) +
        w.payment_method * p.ptp_method.has_value() + w.customer_evidence_density * s.evidence_density +
        w.participation_ratio * s.participation_ratio + w.emotion_valence_adjustment * s.emotion_valence -
        w.early_refusal_penalty * s.refusal_density - w.hesitation_penalty * s.hesitation_density;
    const float evidence = strength(value);
    return p.ptp_flag ? calibrateConfirmedScore(evidence, w.confirmed_min) : w.non_ptp_cap * evidence;
}
float scoreBorrowerWillingness(const PtpLabel& p, const BorrowerSignals& s, bool explicitIntent) {
    if (!s.has_customer_speech || (!s.has_substantive_speech && !p.ptp_flag && !explicitIntent)) return 0.f;
    const auto config = scoringWeights(); const auto& w = config->willingness;
    const float value = w.base_borrower_engagement * s.engagement +
        w.customer_participation_ratio * s.participation_ratio +
        w.commitment_strength * commitment(p, s, *config) +
        w.amount_completeness * p.ptp_amount_php.has_value() +
        w.deadline_completeness * (p.ptp_deadline.has_value() || s.specific_deadline) +
        w.method_completeness * p.ptp_method.has_value() + w.customer_evidence_density * s.evidence_density +
        w.positive_cues * s.positive_density - w.refusal_penalty * s.refusal_density -
        w.hardship_penalty * s.hardship_density - w.hesitation_penalty * s.hesitation_density -
        w.hostility_penalty * s.hostility_density + w.emotion_valence_adjustment * s.emotion_valence;
    const float evidence = strength(value);
    if (p.ptp_flag) return calibrateConfirmedScore(evidence, w.confirmed_min);
    if (explicitIntent) return calibrateConfirmedScore(evidence, w.explicit_intent_min);
    return w.non_intent_cap * evidence;
}
float scoreSignalRisk(const ContactLabel& c, const EmotionLabel& e, float willingness, const BorrowerSignals& s) {
    const auto config = scoringWeights(); const auto& w = config->risk;
    const bool noHuman = !c.valid_contact &&
        (c.contact_type == "no_human" || c.contact_type == "no_answer" ||
         c.contact_type == "voicemail" || c.contact_type == "ivr" ||
         c.invalid_reason == "empty_or_unreachable_number");
    // One-way reminders carry no customer emotion or default risk. Actual
    // agent violations still retain their configured compliance floor below.
    if (noHuman && !e.compliance_violation) return w.no_human_baseline;
    const float baseline = c.valid_contact ? w.borrower_baseline
                         : noHuman ? w.no_human_baseline
                                   : w.invalid_contact_baseline;
    float value = w.emotion_severity * lookup(config->emotion_severity, e.emotion_label) +
        w.escalating_trend * (e.emotion_trend == "escalating") +
        w.volatile_trend * (e.emotion_trend == "volatile") -
        w.deescalating_discount * ((e.emotion_trend == "de-escalating" || e.emotion_trend == "improving")) +
        w.hostility_density * s.hostility_density;
    // Missing borrower interaction is not unwillingness. Third-party refusals do not
    // describe the borrower either; only their hostility/emotion can increase risk.
    if (c.valid_contact)
        value += w.borrower_unwillingness_gap * (1.f - unit(willingness)) + w.refusal_density * s.refusal_density;
    const float probability = baseline + (1.f - baseline) * strength(value);
    const float compliance = e.compliance_violation
        ? std::max(lookup(config->compliance_level, e.compliance_risk_level), lookup(config->compliance_level, "high"))
        : lookup(config->compliance_level, e.compliance_risk_level);
    return calibrateConfirmedScore(probability, compliance);
}
} // namespace vr
