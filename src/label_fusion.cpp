#include "label_fusion.h"
#include "aho_corasick.h"
#include "env_utils.h"
#include "normalizer.h"
#include "rule_engine.h"
#include "scoring.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <iostream>
#include <regex>
#include <vector>

namespace vr {

bool hasValidPtpAmount(const PtpLabel& ptp) {
    return ptp.ptp_amount_php && std::isfinite(*ptp.ptp_amount_php) && *ptp.ptp_amount_php > 0;
}

// Whisper can insert three extra zeros in a payment quote. A grounded quote
// alone cannot validate that amount when the bill establishes a 1000x mismatch.
static std::optional<float> realisticAmountForInflation(const RuleResult& rule,
        const std::vector<Segment>& segments, float modelAmount) {
    if (!std::isfinite(modelAmount) || modelAmount < 100000.f) return std::nullopt;
    const auto matches = [&](std::optional<float> amount) {
        return amount && std::isfinite(*amount) && *amount > 0.f && *amount < 100000.f &&
            modelAmount / *amount >= 900.f && modelAmount / *amount <= 1100.f;
    };
    if (matches(rule.ptp.ptp_amount_php)) return rule.ptp.ptp_amount_php;
    const auto bill = buildConversationFeatures(segments).amount_due_php;
    if (matches(bill)) return bill;
    static const std::regex loanContext(R"(\b(?:loan|balance|installment|overdue|past due|amount due)\b)",
                                        std::regex::icase | std::regex::optimize);
    static const std::regex fees(R"(\b(?:service fee|processing fee|penalty|late fee|surcharge)\b)",
                                 std::regex::icase | std::regex::optimize);
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& turn = segments[i];
        const auto text = turn.raw_text + " " + turn.normalized_text;
        if (turn.speaker_role != "agent" || !std::regex_search(text, loanContext) || std::regex_search(text, fees))
            continue;
        const auto amount = extractInstallmentAmount(currencySearchText(segments, i));
        if (matches(amount)) return amount;
    }
    return std::nullopt;
}

static float clamp01(float v) {
    if (!std::isfinite(v))
        return 0.0f;
    return std::max(0.f, std::min(1.f, v));
}

static float safeGetFloat(const nlohmann::json& j, const std::string& key, float def) {
    if (!j.contains(key) || j[key].is_null())
        return def;
    if (j[key].is_number()) {
        float val = j[key].get<float>();
        return std::isfinite(val) ? val : def;
    }
    if (j[key].is_string()) {
        try {
            float val = std::stof(j[key].get<std::string>());
            return std::isfinite(val) ? val : def;
        } catch (...) {
            return def;
        }
    }
    return def;
}

static bool safeGetBool(const nlohmann::json& j, const std::string& key, bool def) {
    if (!j.contains(key) || j[key].is_null())
        return def;
    if (j[key].is_boolean())
        return j[key].get<bool>();
    if (j[key].is_string()) {
        std::string s = j[key].get<std::string>();
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "true" || s == "yes" || s == "1")
            return true;
        if (s == "false" || s == "no" || s == "0")
            return false;
    }
    if (j[key].is_number())
        return j[key].get<int>() != 0;
    return def;
}

static std::string safeGetString(const nlohmann::json& j, const std::string& key, const std::string& def) {
    if (!j.contains(key) || j[key].is_null() || !j[key].is_string())
        return def;
    return j[key].get<std::string>();
}

// PRD §4.4: 配合型(-1) → 中性(0) → 焦虑型(1) → 沮丧型(2) → 愤怒型(3)
static const std::unordered_map<std::string, int> kEmotionSeverityMap = {
    {"cooperative", -1}, {"neutral", 0}, {"anxious", 1}, {"frustrated", 2},
    {"distressed", 2},   {"angry", 3},   {"hostile", 3}, {"deceptive", 1},
};

int emotionSeverity(const std::string& label) {
    auto it = kEmotionSeverityMap.find(label);
    return it != kEmotionSeverityMap.end() ? it->second : 0;
}

static void applyCulturalEvasion(PtpLabel& ptp, bool confirmedRetry = false, bool confirmedSameDay = false) {
    if (ptp.ptp_flag) {
        // 三要素完整性：付款金额 + 截止日期 + 强承诺
        // The exemption confidence is configurable with the scoring weights.
        bool hasAmt = ptp.ptp_amount_php.has_value();
        bool hasDeadline = ptp.ptp_deadline.has_value() && !ptp.ptp_deadline->empty();
        bool hasStrongPromise = (ptp.promise_strength == "strong");
        bool isHighConfidence = (ptp.ptp_confidence >= scoringWeights()->fusion.cultural_evasion_exemption_threshold);

        if (hasAmt && hasDeadline && hasStrongPromise && isHighConfidence) {
            // 满足豁免条件，豁免一票否决
            return;
        }

        // 不满足豁免条件，则执行文化规避一票否决
        static const auto kEvasions = makeAC({
            "baka",
            "try ko",
            "will try",
            "i'll try",
            "i’ll try",
            "subukan ko",
            "depende",
            "maybe",
            "siguro",
            "i will try",
            "next time",
            "pag may pera",
            "kapag may pera",
            "when i have money",
            "if i have money",
            "no money yet",
        });
        for (auto& e : ptp.evidence) {
            if (confirmedRetry && isPaymentRetryPhrase(normalizeText(e))) continue;
            if (confirmedSameDay && isApproximatePaymentTime(normalizeText(e))) continue;
            std::string elow = e;
            std::transform(elow.begin(), elow.end(), elow.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (kEvasions.hasAnyWholeWord(elow)) {
                ptp.ptp_flag = false;
                return;
            }
        }
    }
}

static void clearNonExecutablePtpSlots(PtpLabel& ptp, bool clearCandidate = false) {
    if (ptp.ptp_flag)
        return;
    ptp.ptp_deadline = std::nullopt;
    ptp.ptp_amount_php = std::nullopt;
    ptp.ptp_method = std::nullopt;
    if (clearCandidate)
        ptp.candidate_ptp_deadline = std::nullopt;
}

// High severity compliance labels remain authoritative; risk is computed once
// after applying their level, using the configured continuous calibration.
static void applyComplianceLabelOverrides(RuleResult& f) {
    for (const auto& cl : f.compliance_labels) {
        if (cl.label_id.starts_with("A") && (cl.severity == "high" || cl.severity == "critical")) {
            f.emotion_compliance.compliance_violation = true;
            if (cl.severity == "critical") {
                f.emotion_compliance.compliance_risk_level = "critical";
            } else if (f.emotion_compliance.compliance_risk_level == "low" ||
                       f.emotion_compliance.compliance_risk_level == "medium") {
                f.emotion_compliance.compliance_risk_level = "high";
            }
            std::string tag = cl.label_id + ":" + cl.label_name;
            if (std::find(f.emotion_compliance.risk_evidence.begin(),
                          f.emotion_compliance.risk_evidence.end(),
                          tag) == f.emotion_compliance.risk_evidence.end()) {
                f.emotion_compliance.risk_evidence.push_back(tag);
            }
        }
    }
}

static bool hasNonEmptyStringEvidence(const nlohmann::json& evidence) {
    if (!evidence.is_array())
        return false;
    for (const auto& item : evidence) {
        if (item.is_string() && !item.get<std::string>().empty())
            return true;
    }
    return false;
}

static bool evidenceLooksLikeAgentPaymentPrompt(const nlohmann::json& evidence) {
    if (!evidence.is_array())
        return false;

    static const std::vector<std::string> kPaymentCues = {
        "pay", "settle", "babayaran", "magbabayad", "magbabayaran", "bayaran", "gcash",
    };
    static const std::vector<std::string> kQuestionCues = {
        "?", " ba ", "will you", "can you", "could you", "you need to", "niyo", "nyo", "ninyo",
    };

    for (const auto& item : evidence) {
        if (!item.is_string())
            continue;
        std::string text = item.get<std::string>();
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        bool hasPayment = false;
        for (const auto& cue : kPaymentCues) {
            if (text.find(cue) != std::string::npos) {
                hasPayment = true;
                break;
            }
        }
        if (!hasPayment)
            continue;
        for (const auto& cue : kQuestionCues) {
            if (text.find(cue) != std::string::npos)
                return true;
        }
    }
    return false;
}

static bool isIdentityVerificationPrompt(const Segment& segment) {
    if (segment.speaker_role != "agent") return false;
    std::string text = normalizeText(segment.raw_text + " " + segment.normalized_text);
    static const std::vector<std::string> identityCues = {
        "is this", "am i speaking", "can i speak", "may i speak", "kausap ko", "ba ito",
        "verify your identity", "last four digits", "date of birth", "full name", "birthday",
        "ikaw ba si", "sino po ito",
    };
    return std::any_of(identityCues.begin(), identityCues.end(), [&](const auto& cue) {
        return text.find(cue) != std::string::npos;
    });
}

// Validate LLM string output against allowed enum values; fall back to rule default on hallucination.
static std::string validateEnum(const std::string& val, const std::vector<std::string>& allowed,
                                const std::string& fallback) {
    for (const auto& a : allowed) {
        if (val == a)
            return val;
    }
    return fallback;
}

// 当合规规则触发时返回 true。README/PRD 要求合规违规默认进入
// LLM 复核以降低 ASR 误报；仅在显式关闭时允许纯规则门控。
static bool hasHighSeverityComplianceLabel(const RuleResult& rule) {
    for (const auto& cl : rule.compliance_labels) {
        if (cl.label_id.starts_with("A") && (cl.severity == "high" || cl.severity == "critical"))
            return true;
    }
    return false;
}

bool isNoHumanContact(const ContactLabel& c) {
    if (c.contact_type == "no_human" || c.contact_type == "voicemail" || c.contact_type == "no_answer")
        return true;
    return !c.valid_contact && (c.invalid_reason == "no_customer_speech" || c.invalid_reason == "no_speech" ||
                                c.invalid_reason == "automated_broadcast" || c.invalid_reason == "automated_hold" ||
                                c.invalid_reason == "voicemail" ||
                                c.invalid_reason == "empty_or_unreachable_number");
}

void applyPtpWillingness(RuleResult& result) {
    auto& willingness = result.willingness;
    for (auto* quotes : {&willingness.key_evidence, &result.ptp.evidence}) {
        for (auto& quote : *quotes) quote = stripWhisperArtifacts(quote);
        std::erase_if(*quotes, [](const auto& quote) { return quote.find_first_not_of(" .,!?:-") == std::string::npos; });
    }
    if (willingness.key_evidence.size() > 5) willingness.key_evidence.resize(5);
    const auto config = scoringWeights();
    const auto& contact = result.contact_effectiveness;
    const float borrowerScore = willingness.borrower_score.value_or(willingness.willingness_score);
    willingness.borrower_score = borrowerScore;
    if (!contact.valid_contact) {
        const bool noBorrower = isNoHumanContact(contact) || contact.contact_type == "third_party" ||
            contact.contact_type == "family_shared_phone" || contact.contact_type == "wrong_number";
        willingness.willingness_score = noBorrower || !result.scoring_signals.has_substantive_speech
            ? 0.f : config->willingness.unverified_contact_scale * clamp01(borrowerScore);
        if (isNoHumanContact(contact) || contact.invalid_reason == "unverified_broadcast_reply") willingness.key_evidence.clear();
        result.ptp.ptp_flag = false;
        result.ptp.ptp_confidence = 0.f;
        return;
    }
    willingness.willingness_score = clamp01(borrowerScore);
    if (!result.ptp.ptp_flag) return;
    auto& evidence = willingness.key_evidence;
    for (const auto& quote : result.ptp.evidence) {
        if (!quote.empty() && std::find(evidence.begin(), evidence.end(), quote) == evidence.end())
            evidence.push_back(quote);
    }
    auto bareAssent = [](const std::string& quote) {
        const auto text = normalizeText(quote);
        const auto first = text.find_first_not_of(" .,!?'");
        if (first == std::string::npos) return true;
        const auto word = text.substr(first, text.find_last_not_of(" .,!?'") - first + 1);
        return word == "yes" || word == "okay" || word == "oo" || word == "apo" ||
               word == "opo" || word == "sige" || word == "ok";
    };
    if (std::any_of(evidence.begin(), evidence.end(), [&](const auto& quote) { return !bareAssent(quote); }))
        std::erase_if(evidence, [&](const auto& quote) {
            // A quoted proposal and the customer's yes together establish the commitment.
            return bareAssent(quote) && (result.ptp.evidence.empty() || quote != result.ptp.evidence.front());
        });
    if (evidence.size() > 5) evidence.resize(5);
}

static void capUnconfirmedPtpConfidence(PtpLabel& ptp) {
    ptp.ptp_confidence = clamp01(ptp.ptp_confidence);
    if (ptp.ptp_flag) return;
    // Leave one output unit of headroom so rounding to the existing two-decimal
    // JSON representation cannot turn a rejected promise into threshold confidence.
    constexpr float outputUnit = 1.f / 100.f;
    const float cap = std::max(0.f, scoringWeights()->fusion.ptp_threshold - outputUnit);
    ptp.ptp_confidence = std::min(ptp.ptp_confidence, cap);
}

RuleResult fuseRuleOnly(const RuleResult& rule) {
    RuleResult f = rule;
    applyComplianceLabelOverrides(f);
    const bool previous = f.ptp.ptp_flag;
    applyCulturalEvasion(f.ptp);
    bool rejectedPtp = previous && !f.ptp.ptp_flag;
    if (!f.contact_effectiveness.valid_contact) {
        if (f.contact_effectiveness.contact_type == "borrower" || f.contact_effectiveness.contact_type == "self")
            f.contact_effectiveness.contact_type = "unclear";
        f.contact_effectiveness.identity_verified = false;
        f.ptp.ptp_flag = false;
        f.ptp.ptp_confidence = 0.f;
    } else if (!f.ptp.ptp_flag) {
        f.ptp.ptp_confidence = scorePtpConfidence(f.ptp, f.scoring_signals);
    }
    if (f.ptp.ptp_confidence < scoringWeights()->fusion.ptp_threshold) {
        rejectedPtp |= f.ptp.ptp_flag;
        f.ptp.ptp_flag = false;
    }
    if (!f.ptp.ptp_flag)
        clearNonExecutablePtpSlots(f.ptp, previous);
    capUnconfirmedPtpConfidence(f.ptp);
    if (rejectedPtp) {
        f.willingness.borrower_score = scoreBorrowerWillingness(f.ptp, f.scoring_signals,
            f.willingness.explicit_payment_intent);
    }
    applyPtpWillingness(f);
    f.emotion_compliance.risk_score = scoreSignalRisk(f.contact_effectiveness, f.emotion_compliance,
        f.willingness.willingness_score, f.scoring_signals);
    return f;
}
nlohmann::json normalizeLlmLabel(const nlohmann::json& llmRaw, const RuleResult& rule,
                                 const std::string& callId) {
    // §8.3 健壮的 JSON 规范化（处理 LLM 幻觉类型）
    nlohmann::json normalized;
    normalized["call_id"] = callId;

    static const std::vector<std::string> kPromiseStrengths = {"none", "weak", "soft", "strong"};

    auto ptp = llmRaw.contains("ptp") ? llmRaw["ptp"] : nlohmann::json::object();
    nlohmann::json ptpAmount = nlohmann::json(nullptr);
    if (ptp.contains("ptp_amount_php")) {
        ptpAmount = ptp["ptp_amount_php"];
    } else if (ptp.contains("ptp_amount")) {
        ptpAmount = ptp["ptp_amount"];
    }
    normalized["ptp"] = {
        {"ptp_flag", safeGetBool(ptp, "ptp_flag", rule.ptp.ptp_flag)},
        {"ptp_confidence", clamp01(safeGetFloat(ptp, "ptp_confidence", rule.ptp.ptp_confidence))},
        {"ptp_amount_php", ptpAmount},
        {"ptp_amount", ptpAmount},
        {"ptp_deadline", ptp.contains("ptp_deadline") ? ptp["ptp_deadline"] : nlohmann::json(nullptr)},
        {"ptp_method", ptp.contains("ptp_method") ? ptp["ptp_method"] : nlohmann::json(nullptr)},
        {"full_balance_promised", safeGetBool(ptp, "full_balance_promised", false)},
        {"promise_strength", validateEnum(safeGetString(ptp, "promise_strength", rule.ptp.promise_strength),
                                          kPromiseStrengths, rule.ptp.promise_strength)},
        {"evidence", ptp.contains("evidence") ? ptp["evidence"] : nlohmann::json::array()}};

    auto will = llmRaw.contains("willingness") ? llmRaw["willingness"] : nlohmann::json::object();
    float ws = clamp01(safeGetFloat(will, "willingness_score", rule.willingness.willingness_score));
    normalized["willingness"] = {
        {"willingness_score", ws},
        {"key_evidence", will.contains("key_evidence") ? will["key_evidence"] : nlohmann::json::array()}};

    // Allowed enum values from voice_risk_label_schema.json
    static const std::vector<std::string> kContactTypes = {
        "borrower", "no_human", "self", "possible_self", "third_party", "family_shared_phone",
        "voicemail", "wrong_number",  "no_answer",   "unclear"};
    static const std::vector<std::string> kInvalidReasons = {"short_call_lt_5s",
                                                             "empty_or_unreachable_number",
                                                             "voicemail",
                                                             "third_party_or_shared_phone",
                                                             "family_shared_phone",
                                                             "poor_connection_insufficient_response",
                                                             "insufficient_customer_response",
                                                             "busy_signal"};
    static const std::vector<std::string> kEmotionLabels = {
        "neutral", "cooperative", "anxious", "frustrated", "angry", "hostile", "deceptive", "distressed"};
    static const std::vector<std::string> kEmotionTrends = {"improving", "stable", "escalating", "de-escalating",
                                                            "volatile", "unclear"};
    static const std::vector<std::string> kComplianceRiskLevels = {"low", "medium", "high", "critical"};

    auto cont =
        llmRaw.contains("contact_effectiveness") ? llmRaw["contact_effectiveness"] : nlohmann::json::object();
    nlohmann::json invalidReason =
        cont.contains("invalid_reason") ? cont["invalid_reason"] : nlohmann::json(nullptr);
    if (invalidReason.is_string()) {
        std::string ir = validateEnum(invalidReason.get<std::string>(), kInvalidReasons, "");
        invalidReason = ir.empty() ? nlohmann::json(nullptr) : nlohmann::json(ir);
    }
    normalized["contact_effectiveness"] = {
        {"valid_contact", safeGetBool(cont, "valid_contact", rule.contact_effectiveness.valid_contact)},
        {"contact_type",
         validateEnum(safeGetString(cont, "contact_type", rule.contact_effectiveness.contact_type),
                      kContactTypes, "unclear")},
        {"identity_verified",
         safeGetBool(cont, "identity_verified", rule.contact_effectiveness.identity_verified)},
        {"confidence", clamp01(safeGetFloat(cont, "confidence", rule.contact_effectiveness.confidence))},
        {"invalid_reason", invalidReason}};

    auto emo =
        llmRaw.contains("emotion_compliance") ? llmRaw["emotion_compliance"] : nlohmann::json::object();
    normalized["emotion_compliance"] = {
        {"emotion_label",
         validateEnum(safeGetString(emo, "emotion_label", rule.emotion_compliance.emotion_label),
                      kEmotionLabels, "neutral")},
        {"risk_score", clamp01(safeGetFloat(emo, "risk_score", rule.emotion_compliance.risk_score))},
        {"emotion_trend",
         validateEnum(safeGetString(emo, "emotion_trend", rule.emotion_compliance.emotion_trend),
                      kEmotionTrends, "unclear")},
        {"compliance_violation",
         safeGetBool(emo, "compliance_violation", rule.emotion_compliance.compliance_violation)},
        {"compliance_risk_level", validateEnum(safeGetString(emo, "compliance_risk_level",
                                                             rule.emotion_compliance.compliance_risk_level),
                                               kComplianceRiskLevels, "low")},
        {"risk_evidence", emo.contains("risk_evidence") ? emo["risk_evidence"] : nlohmann::json::array()}};

    return normalized;
}

// ── 主融合函数 ─────────────────────────────────────────────────────────────────
RuleResult fuseCall(const RuleResult& rule, const nlohmann::json& llmLabel,
                     int64_t callTime, const std::vector<Segment>& segments) {
    if (!llmLabel.is_object() || llmLabel.empty()) return fuseRuleOnly(rule);
    // Merge only transcript-grounded model evidence.
    auto uniqueMerge = [](const std::vector<std::string>& a, const nlohmann::json& b, int limit = 5) {
        std::vector<std::string> res = a;
        if (b.is_array())
            for (auto& x : b) {
                if (x.is_string()) {
                    std::string s = x.get<std::string>();
                    if (std::find(res.begin(), res.end(), s) == res.end())
                        res.push_back(s);
                }
            }
        if ((int)res.size() > limit)
            res.resize(limit);
        return res;
    };

    nlohmann::json llm = normalizeLlmLabel(llmLabel, rule, rule.call_id);
    // Keep an exact contiguous passage from a customer turn. Normalization allows
    // punctuation/case differences; return the actual utterance for verification.
    auto quotationWords = [](const std::string& text) {
        std::string words = " ";
        for (unsigned char ch : text) {
            if (ch >= 128 || std::isalnum(ch)) words += static_cast<char>(std::tolower(ch));
            else if (words.back() != ' ') words += ' ';
        }
        if (words.back() != ' ') words += ' ';
        return words;
    };
    auto transcriptQuotes = [&](const nlohmann::json& quotes, const std::string& role = "customer",
                                bool wholeTurn = true) {
        auto grounded = nlohmann::json::array();
        if (!quotes.is_array()) return grounded;
        for (const auto& quote : quotes) {
            if (!quote.is_string()) continue;
            const auto words = quotationWords(stripWhisperArtifacts(quote.get<std::string>()));
            if (words == " ") continue;
            for (const auto& turn : segments) {
                if (!role.empty() && turn.speaker_role != role) continue;
                const auto raw = stripWhisperArtifacts(turn.raw_text);
                if (quotationWords(raw).find(words) != std::string::npos) {
                    grounded.push_back(wholeTurn ? raw : quote.get<std::string>());
                    break;
                }
            }
        }
        return grounded;
    };
    llm["ptp"]["evidence"] = transcriptQuotes(llm["ptp"]["evidence"], "customer", false);
    // Ground compliance against agents independently: an earlier customer quote
    // with the same keyword must not take the agent's evidence slot.
    const auto agentRiskQuotes = transcriptQuotes(llm["emotion_compliance"]["risk_evidence"], "agent");
    llm["emotion_compliance"]["risk_evidence"] =
        uniqueMerge(agentRiskQuotes.get<std::vector<std::string>>(),
                    transcriptQuotes(llm["emotion_compliance"]["risk_evidence"], ""));
    auto willingnessQuotes = transcriptQuotes(llm["willingness"]["key_evidence"]);
    const bool hadGroundedQuotes = !willingnessQuotes.empty();
    const bool groundedCustomerEvidence = hadGroundedQuotes || !llm["ptp"]["evidence"].empty() ||
        !transcriptQuotes(llm["emotion_compliance"]["risk_evidence"]).empty();
    const bool groundedRiskEvidence = groundedCustomerEvidence || !llm["emotion_compliance"]["risk_evidence"].empty();
    auto& willEvidence = willingnessQuotes.get_ref<nlohmann::json::array_t&>();
    std::erase_if(willEvidence, [](const nlohmann::json& quote) {
        return isIncidentalWillingnessReply(quote.get_ref<const std::string&>());
    });
    const bool onlyIncidentalQuotes = hadGroundedQuotes && willEvidence.empty();
    llm["willingness"]["key_evidence"] = std::move(willingnessQuotes);
    RuleResult f;
    f.call_id = rule.call_id;
    const auto config = scoringWeights(); const auto& tuning = config->fusion;
    const float ptpTh = tuning.ptp_threshold;
    const float promotionThreshold = std::max(ptpTh, tuning.ptp_promotion_threshold);
    f.scoring_signals = segments.empty() ? rule.scoring_signals : extractBorrowerSignals(segments);
    // Constrain contact changes with the same identity evidence the rules use.
    f.contact_effectiveness = rule.contact_effectiveness;
    const auto& modelContact = llm["contact_effectiveness"];
    const auto& ruleType = rule.contact_effectiveness.contact_type;
    const bool ruleNoHuman = ruleType == "no_human" || ruleType == "voicemail" || ruleType == "no_answer";
    const bool confirmedThirdParty = hasConfirmedThirdPartyIdentity(segments);
    const bool namedContact = rule.contact_effectiveness.valid_contact && ruleType == "borrower" &&
        std::any_of(segments.begin(), segments.end(), [](const Segment& turn) {
            return turn.speaker_role == "agent" && isDirectNamedGreeting(turn.raw_text);
        });
    const bool modelBorrower = modelContact["valid_contact"] == true &&
        (modelContact["contact_type"] == "borrower" || modelContact["contact_type"] == "self" ||
         modelContact["contact_type"] == "possible_self");
    const bool protectedContact = ruleNoHuman || (ruleType == "third_party" && confirmedThirdParty) ||
        (namedContact && !modelBorrower && !confirmedThirdParty);
    const float contactWeight = groundedCustomerEvidence && !protectedContact
        ? tuning.llm_weight_contact : 0.f;
    const float modelContactConfidence = modelContact["confidence"].get<float>();
    const bool unsupportedThirdParty = modelContact["contact_type"] == "third_party" && !confirmedThirdParty &&
        buildConversationFeatures(segments).identity_confirmed_by_customer;
    if (!protectedContact && groundedCustomerEvidence &&
        modelContactConfidence >= tuning.semantic_confidence_threshold && !unsupportedThirdParty) {
        f.contact_effectiveness.valid_contact = modelContact["valid_contact"].get<bool>();
        f.contact_effectiveness.contact_type = modelContact["contact_type"].get<std::string>();
        f.contact_effectiveness.identity_verified = modelContact["identity_verified"].get<bool>() &&
            (!namedContact || rule.contact_effectiveness.identity_verified ||
             buildConversationFeatures(segments).identity_confirmed_by_customer);
        f.contact_effectiveness.invalid_reason = std::nullopt;
    }
    auto& contact = f.contact_effectiveness;
    contact.confidence = clamp01((1.f - contactWeight) * rule.contact_effectiveness.confidence +
                                 contactWeight * modelContactConfidence);
    const auto& type = contact.contact_type;
    const bool thirdParty = type == "third_party" || type == "family_shared_phone" || type == "wrong_number";
    if (thirdParty || isNoHumanContact(contact)) {
        contact.valid_contact = false;
        contact.identity_verified = false;
    }
    if (contact.valid_contact) {
        contact.contact_type = "borrower";
        contact.invalid_reason = std::nullopt;
    } else {
        if (type == "borrower" || type == "self" || type == "possible_self") contact.contact_type = "unclear";
        contact.identity_verified = false;
        if (!contact.invalid_reason)
            contact.invalid_reason = thirdParty ? "third_party_or_shared_phone" : "insufficient_customer_response";
    }

    const float llmPtpConfidence = safeGetFloat(llm["ptp"], "ptp_confidence", 0.f);
    const bool llmPtpHasEvidence =
        hasNonEmptyStringEvidence(llm["ptp"].value("evidence", nlohmann::json::array()));
    const float ptpLlmWeight = llmPtpHasEvidence ? tuning.llm_weight_ptp : 0.f;
    const float ptpRuleWeight = 1.0f - ptpLlmWeight;

    float ptpConf =
        clamp01(ptpRuleWeight * rule.ptp.ptp_confidence + ptpLlmWeight * llmPtpConfidence);

    std::optional<std::string> deadline = rule.ptp.ptp_deadline;
    const auto modelDate = llm["ptp"]["ptp_deadline"].is_string()
        ? groundedPaymentDate(normalizeText(llm["ptp"]["ptp_deadline"].get<std::string>()), callTime)
        : std::nullopt;

    bool hasStrongPromise = rule.ptp.promise_strength == "strong";
    bool modelCommitment = false;
    bool directPaymentEvidence = false;
    const Segment* acceptedProposal = nullptr;
    std::optional<float> acceptedAmount;
    bool quotedFullBalance = false;
    bool customerQuotedAmount = false;
    const float modelAmount = safeGetFloat(llm["ptp"], "ptp_amount_php", -1.f);
    bool quotedModelAmount = false;
    std::optional<float> groundedCustomerPtpAmount;
    bool groundedCustomerModelCommitment = false;
    // Only customer evidence following the last refusal can establish a new promise.
    auto lastRefusal = std::find_if(segments.rbegin(), segments.rend(), [](const Segment& s) {
        return s.speaker_role == "customer" && (isNonExecutablePayment(s.normalized_text) || s.promise_strength == "weak");
    });
    const auto& modelPtp = llm["ptp"];
    const bool confirmedSameDay = rule.ptp.ptp_flag && rule.ptp.ptp_deadline &&
        rule.ptp.ptp_deadline == normalizeRelativeDate("today", callTime);
    bool groundedRejection = false;
    for (const auto& quote : modelPtp["evidence"]) {
        const auto words = normalizeText(quote.get<std::string>());
        groundedRejection |= !modelPtp.at("ptp_flag").get<bool>() &&
            (isNonExecutablePayment(words) || (detectPromiseStrength(words) == "weak" &&
             !(confirmedSameDay && isApproximatePaymentTime(words))) ||
             (!rule.ptp.ptp_flag && llmPtpConfidence < ptpTh && modelPtp.at("promise_strength") != "strong"));
    }
    if (modelPtp.at("ptp_flag") == true && modelPtp.at("promise_strength") == "strong") {
        static const std::regex affirmative(R"(^(?:yes|opo|oo|okay|ok|sige)\b)", std::regex::optimize);
        for (const auto& quote : modelPtp["evidence"]) {
            const auto& rawQuote = quote.get_ref<const std::string&>();
            const auto words = normalizeText(rawQuote);
            const auto quoteStrength = detectPromiseStrength(words);
            if (words.empty() || quoteStrength == "weak" || isNonExecutablePayment(words)) continue;
            const auto quotedWords = quotationWords(rawQuote);
            for (auto it = lastRefusal.base(); it != segments.end(); ++it) {
                const auto& seg = *it;
                if (seg.speaker_role != "customer" ||
                    quotationWords(stripWhisperArtifacts(seg.raw_text)).find(quotedWords) == std::string::npos)
                    continue;
                const auto* previous = it != segments.begin() ? &*std::prev(it) : nullptr;
                const auto* proposal = previous && previous->speaker_role == "agent" &&
                    seg.start_ms - previous->end_ms <= 15000 &&
                    isAgentPaymentPrompt(previous->normalized_text) ? previous : nullptr;
                const bool agrees = proposal && std::regex_search(words, affirmative) &&
                    std::regex_search(seg.normalized_text, affirmative);
                if (!agrees && (isAgentPaymentQuestion(seg.normalized_text) ||
                    (words.find(' ') == std::string::npos && quoteStrength != "strong")))
                    continue;
                const bool explicitCommitment = quoteStrength == "strong" && isPaymentCommitmentSegment(words);
                modelCommitment = true;
                directPaymentEvidence |= agrees || explicitCommitment;
                if (agrees) {
                    acceptedProposal = proposal;
                    acceptedAmount = extractCurrency(currencySearchText(segments, it - segments.begin() - 1));
                }
                if (!deadline) {
                    auto date = groundedPaymentDate(seg.normalized_text, callTime);
                    if (!date) date = groundedPaymentDate(seg.raw_text, callTime);
                    if (!date && proposal) date = groundedPaymentDate(proposal->normalized_text, callTime);
                    // A separate timing question can elicit the date of this promise.
                    if (!date && segments.end() - it >= 3) {
                        const auto& prompt = *std::next(it);
                        const auto& reply = *std::next(it, 2);
                        if (prompt.speaker_role == "agent" && reply.speaker_role == "customer" &&
                            (isAgentPaymentPrompt(prompt.normalized_text) ||
                             prompt.normalized_text.find("when should we expect") != std::string::npos))
                            date = groundedPaymentDate(reply.normalized_text, callTime);
                    }
                    if (date && (date == modelDate || agrees || explicitCommitment)) deadline = date;
                }
                quotedFullBalance |= words.find("full balance") != std::string::npos ||
                    words.find("in full") != std::string::npos || words.find("full amount") != std::string::npos ||
                    words.find("buong") != std::string::npos || words.find("lahat") != std::string::npos;
                auto customerAmount = extractCurrency(currencySearchText(segments, it - segments.begin()));
                customerQuotedAmount |= customerAmount.has_value();
                const auto quotedAmount = extractCurrency(words);
                const auto matchesModel = [&](const std::optional<float>& amount) {
                    return amount && modelAmount > 0.f && std::abs(*amount - modelAmount) < .005f;
                };
                quotedModelAmount |= (matchesModel(quotedAmount) && matchesModel(customerAmount)) ||
                    (!customerAmount && agrees && matchesModel(acceptedAmount));
            }
        }
    }
    // A strong LLM PTP can still be grounded when Whisper garbles the customer's
    // assent enough that the rule-side prompt/keyword recognizers do not fire.
    // Require a real customer quotation after the last withdrawal and reject a
    // bare answer to an identity check.
    if (modelPtp.at("ptp_flag") == true && modelPtp.at("promise_strength") != "weak" &&
        llmPtpHasEvidence) {
        const std::optional<size_t> lastRefusalIndex = lastRefusal == segments.rend()
            ? std::nullopt
            : std::optional<size_t>(static_cast<size_t>(std::distance(segments.begin(), lastRefusal.base()) - 1));
        for (const auto& quote : modelPtp["evidence"]) {
            const auto cleanedQuote = stripWhisperArtifacts(quote.get<std::string>());
            const auto quotedWords = quotationWords(cleanedQuote);
            std::istringstream quoteTokens(cleanedQuote);
            size_t quoteWordCount = 0;
            for (std::string token; quoteTokens >> token;) ++quoteWordCount;
            for (size_t i = 0; i < segments.size(); ++i) {
                const auto& customer = segments[i];
                if (customer.speaker_role != "customer" || (lastRefusalIndex && i <= *lastRefusalIndex) ||
                    quotationWords(stripWhisperArtifacts(customer.raw_text)).find(quotedWords) == std::string::npos ||
                    isNonExecutablePayment(customer.normalized_text) || customer.promise_strength == "weak")
                    continue;
                static const std::regex bareAffirmative(R"(^\s*(?:yes|yeah|yep|opo|oo|okay|ok|sige)\s*[.!]?\s*$)",
                                                         std::regex::icase | std::regex::optimize);
                const bool promptedPaymentAssent = quoteWordCount == 1 &&
                    std::regex_match(cleanedQuote, bareAffirmative) && i > 0 &&
                    segments[i - 1].speaker_role == "agent" &&
                    isAgentPaymentPrompt(segments[i - 1].normalized_text);
                if (quoteWordCount < 2 && !promptedPaymentAssent)
                    continue;
                const auto customerAmount = extractCurrency(currencySearchText(segments, i));
                auto customerDate = groundedPaymentDate(customer.normalized_text, callTime);
                if (!customerDate) customerDate = groundedPaymentDate(customer.raw_text, callTime);
                const auto customerMethod = customerPaymentMethod(customer);
                const bool containsPaymentTerms = customerAmount || customerDate || customerMethod ||
                    isPaymentCommitmentSegment(customer.normalized_text);
                const bool identityOnlyReply = i > 0 && segments[i - 1].speaker_role == "agent" &&
                    isIdentityVerificationPrompt(segments[i - 1]) && !containsPaymentTerms;
                if (identityOnlyReply) continue;
                const bool withdrawnAfter = std::any_of(segments.begin() + i + 1, segments.end(),
                    [](const Segment& later) {
                        return later.speaker_role == "customer" &&
                            (isNonExecutablePayment(later.normalized_text) || later.promise_strength == "weak");
                    });
                if (withdrawnAfter) continue;

                groundedCustomerModelCommitment = true;
                customerQuotedAmount |= customerAmount.has_value();
                if (customerAmount && modelAmount > 0.f && std::abs(*customerAmount - modelAmount) < .005f)
                    quotedModelAmount = true;
                if (customerAmount && !groundedCustomerPtpAmount)
                    groundedCustomerPtpAmount = customerAmount;
                if (!deadline && customerDate && (!modelDate || *customerDate == *modelDate))
                    deadline = customerDate;
            }
        }
    }
    hasStrongPromise = hasStrongPromise || modelCommitment || groundedCustomerModelCommitment;
    if (!rule.ptp.ptp_flag && !acceptedProposal &&
        evidenceLooksLikeAgentPaymentPrompt(llm["ptp"].value("evidence", nlohmann::json::array()))) {
        hasStrongPromise = false;
    }
    // 在融合输出中存储更强的 promise_strength
    f.ptp.promise_strength = hasStrongPromise ? "strong" : rule.ptp.promise_strength;
    static const std::vector<std::string> kVagueDeadlines = {
        "later", "soon", "maybe", "next week", "next_week", "unspecified", "unknown",
    };
    bool hasSpecificDeadline =
        deadline.has_value() && !deadline->empty() &&
        std::find(kVagueDeadlines.begin(), kVagueDeadlines.end(), *deadline) == kVagueDeadlines.end();
    // Grounded commitments may leave the numeric amount unknown.
    const bool fullBalance = (rule.ptp.ptp_flag && rule.ptp.full_balance_promised) ||
                             (quotedFullBalance && llm["ptp"].at("full_balance_promised") == true);
    // A customer can commit to the identified installment without stating its numeric value.
    bool hasAmtOrBal = rule.ptp.ptp_flag || hasValidPtpAmount(rule.ptp) || fullBalance || quotedModelAmount;
    const bool completeTerms = hasSpecificDeadline &&
        (hasAmtOrBal || (hasStrongPromise && directPaymentEvidence));
    const bool hasVerifiedCallAmount = buildConversationFeatures(segments).amount_due_php.has_value();
    const bool groundedLlmPromotion = !rule.ptp.ptp_flag && f.contact_effectiveness.valid_contact &&
        modelPtp.at("ptp_flag") == true && groundedCustomerModelCommitment &&
        ptpConf >= std::max(ptpTh, tuning.grounded_ptp_promotion_threshold) &&
        (completeTerms || (hasSpecificDeadline && (groundedCustomerPtpAmount || hasVerifiedCallAmount)));
    const bool ptpFlag = !groundedRejection &&
        (groundedLlmPromotion || (hasStrongPromise &&
            (rule.ptp.ptp_flag ? completeTerms && ptpConf >= ptpTh
                              : modelCommitment && completeTerms &&
                                ptpConf >= promotionThreshold)));
    if (ptpFlag && !rule.ptp.ptp_flag && !deadline && lastRefusal == segments.rend() &&
        rule.ptp.candidate_ptp_deadline)
        deadline = groundedPaymentDate(*rule.ptp.candidate_ptp_deadline, callTime);

    // 分歧
    const float ruleWillScore = rule.willingness.borrower_score.value_or(rule.willingness.willingness_score);
    const bool modelScoredWillingness = llmLabel.contains("willingness") &&
        llmLabel["willingness"].is_object() && llmLabel["willingness"].contains("willingness_score");
    const float lWillScore = modelScoredWillingness
        ? safeGetFloat(llm["willingness"], "willingness_score", ruleWillScore) : ruleWillScore;

    // Grounded semantics may correct either direction; severity is not a voting rule.
    const std::string emoLabel = groundedCustomerEvidence
        ? safeGetString(llm["emotion_compliance"], "emotion_label", rule.emotion_compliance.emotion_label)
        : rule.emotion_compliance.emotion_label;
    std::string complianceRisk = rule.emotion_compliance.compliance_risk_level;

    // Persist the same continuous score used by the decision; round only at serialization.
    f.ptp.ptp_flag = ptpFlag;
    f.ptp.ptp_confidence = ptpConf;

    std::optional<float> validRuleAmt =
        hasValidPtpAmount(rule.ptp)
            ? rule.ptp.ptp_amount_php
            : std::nullopt;
    const auto correctedAmount = realisticAmountForInflation(rule, segments, modelAmount);
    f.ptp.ptp_amount_php = validRuleAmt && *validRuleAmt < 100000.f ? validRuleAmt
        : correctedAmount ? correctedAmount : validRuleAmt ? validRuleAmt
        : quotedModelAmount ? std::optional<float>(modelAmount) : groundedCustomerPtpAmount;
    if (ptpFlag && !rule.ptp.ptp_flag && !f.ptp.ptp_amount_php && !customerQuotedAmount &&
        (acceptedProposal || fullBalance || groundedLlmPromotion))
        f.ptp.ptp_amount_php = acceptedAmount ? acceptedAmount : buildConversationFeatures(segments).amount_due_php;

    f.ptp.ptp_deadline = deadline;
    // Retain grounded candidate dates internally; they are never additional output keys.
    f.ptp.candidate_ptp_deadline =
        (deadline && !deadline->empty()) ? deadline : rule.ptp.candidate_ptp_deadline;

    f.ptp.ptp_method = rule.ptp.ptp_method;
    if (!f.ptp.ptp_method && llm["ptp"]["ptp_method"].is_string()) {
        const auto& modelMethod = modelPtp["ptp_method"].get_ref<const std::string&>();
        const auto method = inferPaymentMethod(modelMethod).value_or(modelMethod);
        const bool customerNamedMethod = std::any_of(lastRefusal.base(), segments.end(), [&](const Segment& turn) {
            return customerPaymentMethod(turn) == method;
        });
        if (customerNamedMethod) {
            f.ptp.ptp_method = method;
        } else if (acceptedProposal) {
            static const std::regex channel(R"(\b(?:via|through|using)\s+([^.!?]+))", std::regex::optimize);
            static const std::regex alternatives(R"(\bor\b|[,/])", std::regex::optimize);
            std::smatch offer;
            if (std::regex_search(acceptedProposal->normalized_text, offer, channel) &&
                !std::regex_search(offer[1].first, offer[1].second, alternatives) &&
                inferPaymentMethod(offer[1].str()) == method)
                f.ptp.ptp_method = method;
        }
    }
    auto paymentEvidence = transcriptQuotes(modelPtp["evidence"]);
    if (acceptedProposal && ptpFlag)
        paymentEvidence.push_back(acceptedProposal->raw_text);
    f.ptp.evidence = uniqueMerge(rule.ptp.evidence, paymentEvidence);

    // Evidence-backed model adjustments use the same configurable blend as PTP.
    const bool llmWillHasEvidence = hasNonEmptyStringEvidence(llm["willingness"]["key_evidence"]);
    const float effLWeight = llmWillHasEvidence ? tuning.llm_weight_willingness : 0.f;
    float finalWillScore = onlyIncidentalQuotes ? ruleWillScore :
        clamp01((1.f - effLWeight) * ruleWillScore + effLWeight * lWillScore);
    f.willingness.willingness_score = finalWillScore;
    f.willingness.explicit_payment_intent = rule.willingness.explicit_payment_intent;
    // A model may recognize a concrete plan expressed differently from the
    // rule patterns, but the supporting words must be in the customer's turn.
    if (!f.willingness.explicit_payment_intent && lWillScore >= tuning.explicit_intent_threshold && llmWillHasEvidence) {
        static const std::regex action(
            R"(\b(?:i(?:'m| am)?|we(?:'re| are)?)\s+(?:already\s+)?(?:on (?:my|our) way to|preparing to|arranging to|going to|intend to|plan to)\s+(?:\w+\s+){0,4}(?:repay|pay|settle|remit)\b|\bnakapila (?:na )?ako\b.{0,32}\b(?:magbayad|bayad)\b)",
            std::regex::icase | std::regex::optimize);
        static const std::regex conditional(R"(\b(?:if|unless|maybe|baka|kung|siguro)\b)",
                                            std::regex::icase | std::regex::optimize);
        for (const auto& quote : llm["willingness"]["key_evidence"]) {
            const auto words = quotationWords(quote.get<std::string>());
            if (std::any_of(lastRefusal.base(), segments.end(), [&](const Segment& s) {
                    return s.speaker_role == "customer" && quotationWords(s.raw_text) == words &&
                        !isNonExecutablePayment(s.normalized_text) && s.promise_strength != "weak" &&
                        std::regex_search(s.raw_text, action) && !std::regex_search(s.raw_text, conditional);
                })) {
                f.willingness.explicit_payment_intent = true;
                break;
            }
        }
    }
    {
        auto merged = uniqueMerge(rule.willingness.key_evidence, llm["willingness"]["key_evidence"]);
        f.willingness.key_evidence = merged;
    }

    // 情绪
    f.emotion_compliance.emotion_label = emoLabel;
    const bool ruleComplianceAuth =
        rule.emotion_compliance.compliance_violation || hasHighSeverityComplianceLabel(rule);
    std::vector<Segment> agentEvidence;
    for (const auto& turn : segments) {
        if (turn.speaker_role != "agent") continue;
        if (std::any_of(agentRiskQuotes.begin(), agentRiskQuotes.end(), [&](const auto& quote) {
                return stripWhisperArtifacts(turn.raw_text) == quote.template get<std::string>();
            })) agentEvidence.push_back(turn);
    }
    const bool modelCompliance = llm["emotion_compliance"]["compliance_violation"].get<bool>() &&
        !isNoHumanContact(contact) && supportsLlmCompliance(segments, agentEvidence, contact);
    f.emotion_compliance.compliance_violation = ruleComplianceAuth || modelCompliance;
    if (modelCompliance && complianceRisk != "critical") complianceRisk = "high";
    f.emotion_compliance.compliance_risk_level = complianceRisk;
    {
        auto merged =
            uniqueMerge(rule.emotion_compliance.risk_evidence, llm["emotion_compliance"]["risk_evidence"]);
        f.emotion_compliance.risk_evidence = merged;
    }

    // PRD §6: 将 A01-A10 合规标签传播到融合结果中
    f.compliance_labels = rule.compliance_labels;

    const auto modelTrend = safeGetString(llm["emotion_compliance"], "emotion_trend", "unclear");
    const auto observedTrend = computeEmotionTrendFromSegments(segments, "unclear", contact);
    f.emotion_compliance.emotion_trend = groundedCustomerEvidence && observedTrend != "unclear" &&
        !isNoHumanContact(contact) ? modelTrend : computeEmotionTrendFromSegments(segments, "unclear", contact);
    applyComplianceLabelOverrides(f);

    // PRD §7.1: 融合路径的文化回避检查
    bool ptpWasTrue = f.ptp.ptp_flag;
    if (hasUnresolvedPaymentDispute(segments)) f.ptp.ptp_flag = false;
    const bool confirmedRetry = std::any_of(segments.begin(), segments.end(), [](const Segment& s) {
        return s.speaker_role == "customer" && s.normalized_text == "retry";
    });
    // Approximate hours do not retract a separately confirmed same-day payment.
    applyCulturalEvasion(f.ptp, confirmedRetry, confirmedSameDay);
    if (!contact.valid_contact) {
        f.ptp.ptp_flag = false;
        f.ptp.ptp_confidence = 0.f;
    }
    clearNonExecutablePtpSlots(f.ptp, ptpWasTrue || rule.ptp.ptp_flag || !contact.valid_contact);
    f.ptp.full_balance_promised = f.ptp.ptp_flag && fullBalance;
    capUnconfirmedPtpConfidence(f.ptp);
    if (((ptpWasTrue || rule.ptp.ptp_flag) && !f.ptp.ptp_flag) ||
        (f.ptp.ptp_flag && !rule.ptp.ptp_flag) ||
        (f.willingness.explicit_payment_intent && !rule.willingness.explicit_payment_intent)) {
        const float rescuedSignal = scoreBorrowerWillingness(f.ptp, f.scoring_signals,
                                                            f.willingness.explicit_payment_intent);
        finalWillScore = (1.f - effLWeight) * rescuedSignal + effLWeight *
            (modelScoredWillingness && llmWillHasEvidence ? lWillScore : rescuedSignal);
    }
    // A confirmed promise sets a proportional willingness floor before risk scoring.
    if (f.ptp.ptp_flag && contact.valid_contact)
        finalWillScore = std::max(finalWillScore, f.ptp.ptp_confidence * 0.85f);
    f.willingness.borrower_score = finalWillScore;
    applyPtpWillingness(f);
    const float signalRisk = scoreSignalRisk(contact, f.emotion_compliance,
        f.willingness.willingness_score, f.scoring_signals);
    const float riskWeight = groundedRiskEvidence && !isNoHumanContact(contact) ? tuning.llm_weight_risk : 0.f;
    f.emotion_compliance.risk_score = clamp01((1.f - riskWeight) * signalRisk + riskWeight *
        llm["emotion_compliance"]["risk_score"].get<float>());
    if (f.emotion_compliance.compliance_violation) {
        const auto& levels = config->compliance_level;
        const float floor = std::max(levels.at("high"), levels.at(f.emotion_compliance.compliance_risk_level));
        f.emotion_compliance.risk_score = std::max(floor, f.emotion_compliance.risk_score);
    }
    return f;
}

// ── 从分段计算趋势 ────────────────────────────────────────────────────────────
std::string computeEmotionTrendFromSegments(const std::vector<Segment>& segments,
                                            const std::string& modelTrend, const ContactLabel& contact) {
    // The receiving track can contain several IVR prompts without a single human turn.
    if (isNoHumanContact(contact)) return "unclear";
    std::vector<const Segment*> frames;
    static const std::regex fragments(
        R"(^[ ,.!?]*(?:(?:hello|hi|thank you|thanks|salamat|opo|oo|o|apo|yes|yeah|okay|ok|sige|uh-uh|uh-oh|hmm|ang|saan|hindi ko|hindi ko lang|no|no ko)(?: po)?[ ,.!?]*)+$)",
        std::regex::icase | std::regex::optimize);
    static const auto meaningful = makeAC({"pay", "payment", "bayad", "magbabayad", "babayaran", "gcash",
        "balance", "amount", "loan", "record", "i-record", "salary", "sweldo", "sahod", "today", "tomorrow",
        "mamaya", "bukas", "because", "kasi", "understand", "explain", "charges", "money", "pera",
        "ai", "tell me", "what do you want", "pila"});
    const Segment* agent = nullptr;
    static const std::regex socialOnly(
        R"(^[\s,.!?]*(?:(?:hello|hi|thank you|thanks|salamat|good morning|good afternoon|good evening|bye)(?: (?:po|sir|ma'am))?[\s,.!?]*)+$)",
        std::regex::icase | std::regex::optimize);
    static const auto assistance = makeAC({"questions", "assist", "help", "customer service"});
    static const std::regex acknowledgesHelp(R"(^[ ,.]*okay(?: po)?[ .!]*$)", std::regex::icase);
    for (auto& s : segments) {
        if (s.speaker_role == "agent") agent = &s;
        if (s.speaker_role != "customer" || stripWhisperArtifacts(s.raw_text).empty()) continue;
        if (std::regex_match(s.raw_text, socialOnly)) continue;
        // Verified contact provides conversational context for short answers.
        // For an unverified callee, garbled words and courtesy alone cannot
        // establish two affect observations, irrespective of ASR segment count.
        if (contact.valid_contact || contact.contact_type == "third_party" ||
            (emotionSeverity(s.emotion_hint) > 0 ||
             (!std::regex_match(s.raw_text, fragments) && meaningful.hasAnyWholeWord(s.raw_text))) ||
            (!frames.empty() && agent && s.start_ms - agent->end_ms <= 15000 &&
             assistance.hasAnyWholeWord(agent->raw_text) && std::regex_match(s.raw_text, acknowledgesHelp)))
            frames.push_back(&s);
    }
    // A trend needs two observations, including when the model reports a direction.
    if (frames.size() < 2)
        return "unclear";
    // Most turns carry no emotional language. Neutral greetings, fragmented replies
    // and a polite goodbye should neither drown out a new objection nor imply recovery.
    size_t firstAdverse = frames.size(), lastAdverse = frames.size();
    size_t lastCooperation = frames.size();
    bool renewedObjection = false;
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& hint = frames[i]->emotion_hint;
        if (emotionSeverity(hint) > 0) {
            if (firstAdverse == frames.size())
                firstAdverse = i;
            else if (lastCooperation < i && lastCooperation > lastAdverse)
                renewedObjection = true;
            lastAdverse = i;
        } else if (hint == "cooperative") {
            lastCooperation = i;
        }
    }
    if (firstAdverse == frames.size()) return "stable";
    if (modelTrend == "volatile" && renewedObjection) return "volatile";
    if (lastCooperation < frames.size() && lastCooperation > lastAdverse &&
        (modelTrend == "de-escalating" || firstAdverse == 0)) return "de-escalating";
    if (firstAdverse > 0) return "escalating";
    return "stable";
}


} // namespace vr
