#include "rule_engine_internal.h"
#include "scoring.h"
#include "normalizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <regex>
#include <set>
#include <utility>

namespace vr {

using namespace rule_engine_internal;

static bool isEligibleCustomerPtpSegment(const Segment& seg);
static bool isLikelyAgentBillingStatement(const std::string& text);

static bool incompletePaymentAssent(const std::string& text) {
    static const std::regex unfinished(
        R"(^[ ,.!]*(?:yes|oo|opo|okay|sige)[ ,.]+(?:kasi|because|dahil)(?:[ ,]+(?:na|nga|po))?[ .,!-]*$)");
    return std::regex_match(text, unfinished);
}

static bool isPaymentPromptLike(const Segment& seg) {
    const auto& text = seg.normalized_text;
    if (seg.speaker_role == "customer") {
        return false;
    }
    return isAgentPaymentPrompt(text) || text.find("bayaran") != std::string::npos || text.find("pay") != std::string::npos ||
           text.find("settle") != std::string::npos || text.find("on or before") != std::string::npos ||
           text.find("mababayaran") != std::string::npos || text.find("makakapag") != std::string::npos ||
           text.find("makasakapayad") != std::string::npos;
}

static bool isDebtDueDateContext(const std::string& text) {
    return text.find("since ") != std::string::npos || text.find("overdue") != std::string::npos ||
           text.find("due date") != std::string::npos || text.find("due ko") != std::string::npos ||
           text.find("delayed payment") != std::string::npos ||
           text.find("late payment") != std::string::npos || text.find("lumagpas") != std::string::npos ||
           text.find("lumagpa") != std::string::npos;
}

static bool hasConcretePtpCue(const std::string& text) {
    return text.find("pwede ko") != std::string::npos || text.find("pwede na") != std::string::npos ||
           text.find("babayaran") != std::string::npos || text.find("na-bayaran") != std::string::npos ||
           text.find("i can pay") != std::string::npos || text.find("i will pay") != std::string::npos ||
           text.find("i'll pay") != std::string::npos || text.find("pwede ko naman") != std::string::npos ||
           text.find("ngayon sa gcash") != std::string::npos ||
           text.find("today via gcash") != std::string::npos || text.find("settle") != std::string::npos ||
           // 菲律宾语 PTP 关键词（统一自 hasFilipinoPtpKeyword，避免两套列表分裂）
           text.find("magbabayad ako") != std::string::npos ||
           text.find("babayaran ko") != std::string::npos ||
           text.find("magbabayad") != std::string::npos ||
           text.find("ibabayad ko") != std::string::npos ||
           text.find("babayaran namin") != std::string::npos ||
           text.find("magbabayad kami") != std::string::npos ||
           text.find("sige babayaran") != std::string::npos ||
           text.find("pangako ko") != std::string::npos ||
           text.find("mobayad ko") != std::string::npos ||
           text.find("magbayad ko") != std::string::npos ||
           text.find("bayad ko") != std::string::npos;
}

static std::vector<std::string> collectPtpEvidence(const std::vector<Segment>& allSegments,
                                                   const std::optional<std::string>& effectiveDeadline,
                                                   int limit = 3) {

    struct Candidate {
        int score{0};
        int index{0};
        const Segment* seg{nullptr};
    };
    std::vector<Candidate> candidates;

    for (int i = 0; i < static_cast<int>(allSegments.size()); ++i) {
        const auto& seg = allSegments[i];
        if (!isEligibleCustomerPtpSegment(seg))
            continue;

        int score = 0;
        bool commitment = isPaymentCommitmentSegment(seg.normalized_text);
        bool strong = detectPromiseStrength(seg.normalized_text) == "strong";
        if (isDebtDueDateContext(seg.normalized_text) && !hasConcretePtpCue(seg.normalized_text))
            continue;
        auto date = extractDatePhrase(seg.normalized_text);
        bool deadlineMatch = effectiveDeadline && date && *date == *effectiveDeadline;

        if (strong)
            score += 60;
        if (commitment)
            score += 40;
        if (deadlineMatch)
            score += 35;
        else if (date)
            score += 15;
        if (inferPaymentMethod(seg.normalized_text))
            score += 15;
        if (isShortAffirmativeEvidence(seg.normalized_text)) {
            score += 10;
            for (int j = i - 1; j >= 0 && j >= i - 4; --j) {
                if (allSegments[j].speaker_role == "agent" &&
                    (extractDatePhrase(allSegments[j].normalized_text) ||
                     isPaymentPromptLike(allSegments[j]))) {
                    score += 40;
                    break;
                }
            }
        }
        if (score < 40)
            continue;
        candidates.push_back({score, i, &seg});
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score)
            return a.score > b.score;
        return a.index < b.index;
    });

    std::vector<std::string> evidence;
    std::set<int> seen;
    for (const auto& c : candidates) {
        if (!seen.insert(c.seg->segment_id).second)
            continue;
        evidence.push_back(c.seg->raw_text);
        if (static_cast<int>(evidence.size()) >= limit)
            break;
    }
    return evidence;
}

bool rule_engine_internal::hasSpecificDeadline(const std::optional<std::string>& d) {
    if (!d)
        return false;
    auto& s = *d;
    if (s.empty())
        return false;
    for (auto& v : kVagueDeadlines)
        if (s == v)
            return false;
    return true;
}

static int ptpDeadlineRank(const std::optional<std::string>& d) {
    if (!d)
        return 0;
    const auto& s = *d;
    if (s.size() == 10 && s[4] == '-')
        return 5;
    if (s.size() == 7 && s.rfind("--", 0) == 0)
        return 4;
    if (s == "payroll_anchor")
        return 3;
    if (s == "today" || s == "tomorrow" || s == "next_week" ||
        s == "next_monday" || s == "next_tuesday" || s == "next_wednesday" || s == "next_thursday" ||
        s == "next_friday" || s == "next_saturday" || s == "next_sunday")
        return 2;
    if (s == "later")
        return 1;
    return 0;
}

static bool betterPtpDeadline(const std::optional<std::string>& candidate,
                              const std::optional<std::string>& current) {
    int candRank = ptpDeadlineRank(candidate);
    int curRank = ptpDeadlineRank(current);
    if (candRank != curRank)
        return candRank > curRank;
    return candidate && !current;
}

static bool isEligibleCustomerPtpSegment(const Segment& seg) {
    if (seg.speaker_role != "customer")
        return false;
    if (seg.raw_text.empty())
        return false;
    if (incompletePaymentAssent(seg.normalized_text))
        return false;
    if (automatedPaymentBroadcastCues().hasAnyWholeWord(seg.normalized_text) ||
        automatedPaymentBroadcastCues().hasAnyWholeWord(toLowerAsciiSafe(seg.raw_text)))
        return false;
    static const std::regex secondPersonDemand(
        R"(^[ ,.]*\b(?:(?:kayo|ikaw) ang magbabayad|you (?:will|must) pay)\b)",
        std::regex::icase | std::regex::optimize);
    if (std::regex_search(seg.normalized_text, secondPersonDemand)) return false;
    if (isLikelyAgentScriptLeak(seg.normalized_text) && !hasConcretePtpCue(seg.normalized_text) &&
        !extractDatePhrase(seg.normalized_text))
        return false;
    return true;
}

static bool isClosingAcknowledgment(const std::string& text);
static bool isLikelyCustomerPtpReply(const Segment& seg) {
    const auto& text = seg.normalized_text;
    if (seg.raw_text.empty())
        return false;
    return isEligibleCustomerPtpSegment(seg) && !isLikelyAgentBillingStatement(text) && !isClosingAcknowledgment(text);
}

static std::optional<float> extractCustomerPromisedAmount(const std::vector<const Segment*>& segs,
                                                          const std::vector<Segment>& allSegments) {
    float best = 0.f;
    bool found = false;
    for (auto* s : segs) {
        if (!isEligibleCustomerPtpSegment(*s)) continue;
        // Quoting the cash left in a wallet is not a promise of that amount.
        if (s->promise_strength != "strong" && !hasConcretePtpCue(s->normalized_text) &&
            wordCount(s->normalized_text) > 4) continue;
        auto amount = extractCurrency(currencySearchText(allSegments, s - allSegments.data()));
        if (amount && *amount > best) {
            best = *amount;
            found = true;
        }
    }
    return found ? std::optional<float>(best) : std::nullopt;
}

static bool hasAcceptedAgentBalanceContext(const std::vector<Segment>& segments,
                                           const std::optional<float>& amountDue) {
    if (!amountDue)
        return false;
    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
        const auto& seg = segments[i];
        if (!isLikelyCustomerPtpReply(seg))
            continue;
        bool customerAcceptedDateOrPromise =
            hasConcretePtpCue(seg.normalized_text) || isShortAffirmativeEvidence(seg.normalized_text);
        if (!customerAcceptedDateOrPromise)
            continue;

        const bool bareAssent = isShortAffirmativeEvidence(seg.normalized_text) && !hasConcretePtpCue(seg.normalized_text);
        if (bareAssent && (i == 0 || segments[i - 1].speaker_role != "agent" ||
                          !isAgentPaymentQuestion(segments[i - 1].normalized_text))) continue;
        for (int j = i - 1; j >= 0 && j >= i - 5; --j) {
            const auto& prev = segments[j];
            if (prev.speaker_role != "agent")
                continue;
            bool agentStatedBalance = extractCurrency(currencySearchText(segments, j)).has_value() ||
                                      kAcFullBalance.hasAny(prev.normalized_text) ||
                                      prev.normalized_text.find("due amount") != std::string::npos;
            if (agentStatedBalance &&
                (isPaymentPromptLike(prev) || prev.normalized_text.find("balance") != std::string::npos ||
                 prev.normalized_text.find("amount") != std::string::npos))
                return true;
        }
    }
    return false;
}

static bool hasFirstPersonPaymentCueForWillingness(const std::string& text) {
    static const AhoCorasick kAcFirstPersonPayment = makeAC({
        "i will pay",
        "i'll pay",
        "i can pay",
        "i will settle",
        "i'll settle",
        "i can settle",
        "babayaran ko",
        "magbabayad ako",
        "pwede ko",
        "kaya ko",
        "gcash ko",
        "sa gcash ko",
        "send ko",
        "transfer ko",
    });
    return kAcFirstPersonPayment.hasAny(text);
}

static bool isLikelyAgentBillingStatement(const std::string& text) {
    if (hasFirstPersonPaymentCueForWillingness(text))
        return false;
    static const AhoCorasick kAcBillingStatement = makeAC({
        "honor before",
        "on or before",
        "due amount",
        "total amount",
        "total balance",
        "outstanding balance",
        "late payment fee",
        "late payment fees",
        "regarding your gloan",
        "regarding your g loan",
        "we noticed",
        "to recommend",
        "recommended na",
        "settle ng maaga",
        "pay for today's",
        "today's installment",
        "quality assurance",
        "recorded for quality",
    });
    if (kAcBillingStatement.hasAny(text))
        return true;
    bool hasMoney = extractCurrency(text).has_value() || text.find("pesos") != std::string::npos ||
                    text.find("centavos") != std::string::npos;
    bool hasDeadlineNotice =
        text.find("before ") != std::string::npos || text.find("november") != std::string::npos ||
        text.find("december") != std::string::npos || text.find("january") != std::string::npos ||
        text.find("february") != std::string::npos || text.find("march") != std::string::npos ||
        text.find("april") != std::string::npos || text.find("may ") != std::string::npos ||
        text.find("june") != std::string::npos || text.find("july") != std::string::npos ||
        text.find("august") != std::string::npos || text.find("september") != std::string::npos ||
        text.find("october") != std::string::npos;
    return hasMoney && hasDeadlineNotice;
}

bool rule_engine_internal::isWillingnessEligibleCustomerSegment(const Segment& seg) {
    return !isLikelyAgentScriptLeak(seg.normalized_text) &&
           !isLikelyAgentBillingStatement(seg.normalized_text);
}

bool rule_engine_internal::asksForPayment(const std::string& text) {
    if (isPaymentRefusal(text)) return false; // Asking why someone cannot pay is not a payment offer.
    static const auto timing = makeAC({"can you pay", "can you settle", "mo bang pay", "bang bayaran",
        "itong bayaran", "ito mababayaran", "makakapagbayad", "makapagbayad", "magkakakapagbayad", "aayusin mo ito",
        "when should we expect the payment", "when should we expect the payments", "settle this soon",
        "masa-settle", "masesettle", "ma-settle", "makakabayad", "mababayaran"});
    return (text.find('?') != std::string::npos && timing.hasAnyWholeWord(text)) ||
           isAgentPaymentPrompt(text);
}

static bool hasCulturalEvasion(const std::string& text);
static std::vector<std::string> paymentIntentEvidence(const std::vector<Segment>& segments) {
    static const auto selfPayment = makeAC({"i will pay", "i'll pay", "i will settle", "i'll settle",
        "i will send the payment", "magbabayad ako", "magbabayaran ko", "bayaran ko", "ako magbabayad", "babayaran ko", "babayad ko",
        "ibabayad ko", "magbabayad kami", "babayaran namin", "mababayaran ako"});
    static const auto paymentTerms = makeAC({"pay", "payment", "bayad", "pagbabayad", "ibabayad"});
    static const auto remittance = makeAC({"send", "isend", "i-send", "isent", "i-sent", "padala",
                                            "ipapadala", "ipapasa", "deposit", "transfer"});
    static const auto location = makeAC({"where", "saan"});
    static const auto hesitation = makeAC({"maybe", "perhaps", "if possible", "if i can", "try", "siguro", "baka"});
    static const auto yes = makeAC({"yes", "oo", "opo"});
    static const auto assurance = makeAC({"maasahan mo", "masahan mo", "kaya sir later", "kaya ser later"});
    std::vector<std::string> evidence;
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& s = segments[i];
        if (!isEligibleCustomerPtpSegment(s) || !isWillingnessEligibleCustomerSegment(s) ||
            isClosingAcknowledgment(s.normalized_text)) continue;
        const auto& text = s.normalized_text;
        const bool answersPrompt = i && segments[i-1].speaker_role == "agent" &&
            asksForPayment(segments[i-1].normalized_text);
        if (isPaymentRefusal(text) || hasCulturalEvasion(text) || hesitation.hasAnyWholeWord(text)) {
            if (isPaymentRefusal(text) || answersPrompt || paymentTerms.hasAnyWholeWord(text) ||
                selfPayment.hasAnyWholeWord(text)) evidence.clear();
            continue;
        }
        // Asking where to send a payment identifies the intended action even if
        // the caller supplies neither an amount nor a deadline.
        const bool asksHowToPay = location.hasAnyWholeWord(text) &&
            remittance.hasAnyWholeWord(text) && paymentTerms.hasAnyWholeWord(text);
        const bool asksForTimeToPay = hasWholeWordIn(text, "ako magbabay") &&
            (hasWholeWordIn(text, "hintay") || hasWholeWordIn(text, "makapag-hintay"));
        if (selfPayment.hasAnyWholeWord(text) || asksHowToPay || asksForTimeToPay) {
            evidence = {s.raw_text};
            continue;
        }
        if (!answersPrompt) continue;
        const auto date = extractDatePhrase(text);
        bool datesReply = (date == "today" || date == "tomorrow" || date == "later" ||
                           hasWholeWordIn(text, "due date")) &&
                          (wordCount(text) <= 4 || hasWholeWordIn(text, "na lang") || yes.hasAnyWholeWord(text));
        // Listen for assent to the payment question, not just a yes buried in
        // an unrelated sentence that happened to follow it.
        const bool accepts = (wordCount(text) <= 4 || datesReply || hasWholeWordIn(text, "late lang")) &&
            yes.hasAnyWholeWord(text) && text.find('?') == std::string::npos;
        if (accepts || datesReply || assurance.hasAnyWholeWord(text))
            evidence = {segments[i-1].raw_text, s.raw_text};
    }
    return evidence;
}

bool isIncidentalWillingnessReply(const std::string& rawText) {
    // In Tagalog "saan ka?" asks where the listener is. In Ilocano "saan" can
    // negate a verb. Match only the complete location question or social courtesy.
    static const std::regex incidental(
        R"(^[\s.,!?]*(?:thank you(?: (?:very|so) much)?|thanks(?: a lot)?|(?:maraming )?salamat|(?:na)?saan (?:ka|kayo)(?: na)?|where are you)(?: po)?[\s.,!?]*$)",
        std::regex_constants::icase);
    return std::regex_match(rawText, incidental);
}

BorrowerSignals extractBorrowerSignals(const std::vector<Segment>& segments) {
    BorrowerSignals f;
    const auto config = scoringWeights();
    static const auto hardship = makeAC({"no money", "no income", "lost my job", "unemployed", "bankrupt",
        "wala akong pera", "walang trabaho", "hospital", "seriously ill", "family is sick"});
    static const auto hostile = makeAC({"kill you", "i will kill", "patayin", "putang", "tangina", "punyeta",
        "leche", "gago", "tanga", "bobo", "stop calling", "tumigil"});
    static const std::regex greeting(
        R"(^[\s.,!?]*(?:hello|hi|yes|okay|ok|oo|opo|apo|sige|um|uh)(?: po)?[\s.,!?]*$)",
        std::regex::icase);
    float totalTurns = 0.f, customerTurns = 0.f, words = 0.f;
    for (const auto& segment : segments) {
        const auto raw = stripWhisperArtifacts(segment.raw_text);
        const auto text = segment.normalized_text.empty() ? normalizeText(raw) : segment.normalized_text;
        if (text.empty()) continue;
        ++totalTurns;
        if (segment.speaker_role != "customer" || !isWillingnessEligibleCustomerSegment(segment) ||
            isIncidentalWillingnessReply(raw)) continue;
        ++customerTurns;
        f.has_customer_speech = true;
        const auto count = wordCount(text);
        words += count;
        const bool refusal = isPaymentRefusal(text);
        const bool hesitation = hasCulturalEvasion(text) || segment.promise_strength == "weak";
        const bool strong = !refusal && !hesitation &&
            (detectPromiseStrength(text) == "strong" || hasFirstPersonPaymentCueForWillingness(text));
        const bool positive = !extractFilteredHits(kAcPositiveWillingness, text, raw).empty();
        const bool difficult = hardship.hasAnyWholeWord(text) || hardship.hasAnyWholeWord(raw);
        const bool hostility = hostile.hasAnyWholeWord(text) || hostile.hasAnyWholeWord(raw);
        const auto date = extractDatePhrase(text);
        const bool specific = hasSpecificDeadline(date) && !isDebtDueDateContext(text);
        const bool amount = extractCurrency(text).has_value() && !isDebtDueDateContext(text);
        const bool evidence = strong || refusal || hesitation || difficult || hostility || specific ||
                              customerPaymentMethod(segment).has_value() || amount;
        f.has_substantive_speech |= !std::regex_match(raw, greeting) && count > 0;
        f.strong_commitment |= strong;
        f.customer_amount |= amount;
        f.specific_deadline |= specific;
        if (specific) {
            const auto& tuning = config->features;
            const bool calendar = date->starts_with("--") ||
                                  (date->size() == 10 && (*date)[4] == '-' && (*date)[7] == '-');
            const float specificity = calendar ? tuning.calendar_day_specificity
                : *date == "payroll_anchor" ? tuning.payroll_specificity : tuning.relative_day_specificity;
            f.deadline_specificity = std::max(f.deadline_specificity, specificity);
        }
        f.evidence_density += evidence;
        f.positive_density += positive;
        f.refusal_density += refusal;
        f.hardship_density += difficult;
        f.hesitation_density += hesitation;
        f.hostility_density += hostility;
        const auto emotion = detectEmotion(raw);
        if (const auto it = config->emotion_valence.find(emotion); it != config->emotion_valence.end())
            f.emotion_valence += it->second;
    }
    if (customerTurns > 0.f) {
        f.participation_ratio = customerTurns / totalTurns;
        f.engagement = words / (words + config->features.engagement_word_scale);
        for (auto* value : {&f.evidence_density, &f.positive_density, &f.refusal_density,
                           &f.hardship_density, &f.hesitation_density, &f.hostility_density, &f.emotion_valence})
            *value /= customerTurns;
    }
    return f;
}

std::pair<float, std::vector<std::string>> scoreWillingness(const std::vector<Segment>& segments,
                                                            const ConversationFeatures& conv, bool confirmedPtp) {
    if (isContactHardBlocked(segments)) return {0.f, {}};
    const auto signals = extractBorrowerSignals(segments);
    std::vector<std::string> evidence;
    for (const auto& turn : segments) {
        if (turn.speaker_role != "customer" || !isWillingnessEligibleCustomerSegment(turn) ||
            isIncidentalWillingnessReply(turn.raw_text)) continue;
        if ((!extractFilteredHits(kAcPositiveWillingness, turn.normalized_text, turn.raw_text).empty() ||
             !extractFilteredHits(kAcNegativeWillingness, turn.normalized_text, turn.raw_text).empty()) &&
            std::find(evidence.begin(), evidence.end(), turn.raw_text) == evidence.end())
            evidence.push_back(turn.raw_text);
    }
    PtpLabel terms;
    terms.ptp_flag = confirmedPtp;
    terms.promise_strength = conv.promise_strength;
    for (const auto& turn : segments) {
        if (turn.speaker_role != "customer" || !isWillingnessEligibleCustomerSegment(turn)) continue;
        if (auto amount = extractCurrency(turn.normalized_text)) terms.ptp_amount_php = amount;
        if (auto method = customerPaymentMethod(turn)) terms.ptp_method = method;
        if (auto date = extractDatePhrase(turn.normalized_text); hasSpecificDeadline(date)) terms.ptp_deadline = date;
    }
    return {scoreBorrowerWillingness(terms, signals, !paymentIntentEvidence(segments).empty()), evidence};
}

// ── PTP ───────────────────────────────────────────────────────────────────────

// 菲律宾文化逃避短语——听起来像承诺但实际上是拒绝。
// PRD §6: "I will try" 在菲律宾语境中 = 礼貌拒绝，而非承诺。
static bool hasCulturalEvasion(const std::string& text) {
    static const AhoCorasick kAcEvasion = makeAC({
        "i will try",
        "i'll try",
        "susubukan ko",
        "subukan ko",
        "try ko",
        "tingnan ko",
        "pakita-kita",
        "mag-aayos",
        "aayusin ko",
        "bahala na",
        "sana",
        "maybe",
        "may be",
        "try it",
        "baka",
        "siguro",
        "kung kaya",
        "depende",
        "i will see",
        "let me see",
        "i'll check",
        "i'll think about it",
        "kung pwede",
        "i hope",
        "sana kaya",
        "pag-iisipan ko",
        "next time",
        "pag may pera",
        "kapag may pera",
        "pag may budget",
        "kapag may budget",
        "when i have money",
        "if i have money",
        "when i get money",
        "wala akong pera",
        "wala pa akong pera",
        "no money yet",
    });
    return kAcEvasion.hasAnyWholeWord(text);
}

// 强他加禄语/Taglish PTP 承诺短语
static bool hasFilipinoPtpKeyword(const std::string& text) {
    static const AhoCorasick kAcFilPtp = makeAC({
        // 他加禄语强承诺
        "magbabayad ako",
        "babayaran ko",
        "ibabayad ko",
        "isasauli ko",
        "babayaran namin",
        "magbabayad kami",
        "sige babayaran",
        "pangako ko",
        "ipangako ko",
        "sigurado ko",
        "tiyak na babayaran",
        // 宿务语强承诺
        "mobayad ko",
        "mobayad ko ugma",
        "magbayad ko",
        "magbayad ko ugma",
        "bayad jud",
        "bayad gyud",
        "moabot ko ugma",
        "bayad ko",
        // 特定日期的 Taglish
        "bukas na",
        "sa friday",
        "sa saturday",
        "sa monday",
        "sa tuesday",
        "sa wednesday",
        "sa thursday",
        "sa sunday",
        "sa susunod na linggo",
        "next week na",
        "next month na",
        "sa ika-5",
        "sa ika-15",
        "sa ika-30",
        "sa katapusan ng buwan",
        "end of the month",
        "15th na",
        "5th na",
        "next payroll",
        "pag dating ng sweldo",
        "pag sweldo ko",
        "after salary",
        "pag natanggap ko",
        "pag may dating",
        "pag natanggap ng",
        // 特定渠道
        "gcash na lang",
        "sa gcash",
        "gcash ko",
        "i-gcash ko",
        "palawan ko",
        "ipapadala ko",
        "padala ko",
        "send ko",
        "bdo",
        "bpi",
        "maya",
        "paymaya",
        "seabank",
        // 英语强承诺
        "i will pay",
        "i'll pay",
        "i promise to pay",
        "i commit to pay",
        "i will settle",
        "i'll settle",
        "i will send",
        "i'll send",
        "i will transfer",
        "i'll transfer",
        "definitely pay",
        // ASR 错误变体
        "magbabayaran",
        "babayaran",
        "magbabayad",
        "bayaran ko",
        "magbabayad ako",
        "babayaran ko",
    });
    return kAcFilPtp.hasAny(text);
}

// Use indices into the ordered transcript so that assent, identity checks, and
// refusals stay attached to the right offer, including in historical transcripts.
struct Recap {
    size_t turn;
    std::string date;
    bool acknowledged;
    bool closing;
    std::optional<float> amount;
    std::optional<std::string> method;
};

static std::optional<float> rejectThousandFoldRecapArtifact(const std::vector<Segment>& turns,
                                                            size_t recapTurn,
                                                            std::optional<float> amount) {
    if (!amount || (*amount >= 100.f && *amount < 100000.f)) return amount;
    static const auto loanContext = makeAC({"loan", "balance", "installment", "overdue", "past due", "amount due", "over june"});
    static const auto nonLoanAmount = makeAC({"service fee", "processing fee", "penalty", "late fee", "surcharge"});
    for (size_t i = 0; i < recapTurn; ++i) {
        const auto& earlier = turns[i];
        if (earlier.speaker_role != "agent") continue;
        std::string contextText = earlier.raw_text + " " + earlier.normalized_text;
        if (i > 0 && turns[i - 1].speaker_role == "agent")
            contextText += " " + turns[i - 1].raw_text + " " + turns[i - 1].normalized_text;
        if (nonLoanAmount.hasAnyWholeWord(earlier.normalized_text) ||
            !loanContext.hasAnyWholeWord(contextText))
            continue;
        const auto earlierAmount = extractInstallmentAmount(currencySearchText(turns, i));
        if (!earlierAmount || *earlierAmount >= 100000.f) continue;
        if (*amount < 100.f && *earlierAmount >= 100.f &&
            std::abs(*earlierAmount - *amount * 100.f) < .05f) return earlierAmount;
        const float ratio = *amount / *earlierAmount;
        if (ratio >= 990.f && ratio <= 1010.f)
            return earlierAmount;
    }
    return amount;
}

static const auto paymentAcknowledgment = makeAC({
    "nabigyan nyo ng commitment", "thank you sa payment confirmation", "take note of your confirmation",
    "pag-confirm ng payment nyo", "natatanggap ko na ang inyong kumpirmasyon",
    "thank you sa pag-confirm", "salamat po sa pag-confirm", "hihintayin namin ang iyong pagbabayad",
    "hihintayin namin ang payment mo", "hinukomperma ko lang", "kinukomperma ko lang",
    "thank you for your payment"
});

static bool isClosingAcknowledgment(const std::string& text) {
    static const auto confirmingTerms = makeAC({"hinukomperma ko lang", "kinukomperma ko lang"});
    return paymentAcknowledgment.hasAnyWholeWord(text) && !confirmingTerms.hasAnyWholeWord(text);
}

static std::optional<Recap> paymentRecap(const std::vector<Segment>& turns, size_t i) {
    static const auto cues = makeAC({
        "confirm ko lang", "i-confirm ko lang", "ikonfirm ko lang", "hiconfirm ko lang", "hay confirm ko lang",
        "kinokomperma ko lang", "confirm lang", "i-confirm lang", "verify ko lang", "i verify ko lang",
        "finalize ko account mo", "you will settle on", "tama", "thank you sa payment confirmation",
        "thank you sa confirmation", "thank you sa iyong confirmation", "take note of your confirmation",
        "pag-confirm ng payment nyo", "nabigyan nyo ng commitment", "natatanggap ko na ang inyong kumpirmasyon",
        "hihihintayin namin ang inyong pagbabayad", "antahin namin ang pay niyo",
        "iconfirm ko lang", "just to confirm",
    });
    static const auto payment = makeAC({"magbabayad", "makakapagbayad", "babayaran", "pagbabayad", "settle", "payment", "pay"});
    const auto& turn = turns[i];
    bool acknowledgment = paymentAcknowledgment.hasAnyWholeWord(turn.normalized_text);
    if (isIdentityCheck(turn) || (!acknowledgment && !cues.hasAnyWholeWord(turn.raw_text) &&
                                   !cues.hasAnyWholeWord(turn.normalized_text)))
        return std::nullopt;
    auto terms = currencySearchText(turns, i);
    // Whisper may place a brief listener acknowledgment between "just to
    // confirm" and the agent's actual readback. Keep that bounded exchange
    // together without treating every later "you'll pay today" as a new offer.
    if (hasWholeWordIn(terms, "just to confirm") && !payment.hasAnyWholeWord(terms)) {
        static const auto readback = makeAC({"you'll pay", "you will pay"});
        for (size_t j = i + 1; j < turns.size() && j <= i + 3; ++j) {
            const auto& next = turns[j];
            if (next.start_ms - turn.end_ms > 15000) break;
            if (next.speaker_role == "agent") {
                if (next.speaker_id == turn.speaker_id && readback.hasAnyWholeWord(next.normalized_text))
                    terms += "\n" + currencySearchText(turns, j);
                break;
            }
            if (next.speaker_role != "customer" ||
                (!isShortAffirmativeEvidence(next.normalized_text) &&
                 !(wordCount(next.normalized_text) <= 3 && hasWholeWordIn(next.normalized_text, "thank you"))))
                break;
        }
    }
    // A separate sentence before the confirmation may contain a fee or a stray ASR amount.
    const auto confirmation = terms.find("confirm ko lang");
    if (confirmation != std::string::npos && terms.rfind(". ", confirmation) != std::string::npos)
        terms.erase(0, confirmation);
    if (i + 1 < turns.size() && turns[i+1].speaker_role == "agent" && turns[i+1].speaker_id == turn.speaker_id &&
        (!hasSpecificDeadline(extractDatePhrase(terms)) || !extractCurrency(terms) || !inferPaymentMethod(terms))) {
        const auto& next = turns[i+1].normalized_text;
        // Only the first sentence can continue the terms. A new question offers alternatives.
        const auto end = std::min(next.find(". "), next.find_first_of("!?"));
        const auto sentence = next.substr(0, end);
        const bool question = end != std::string::npos && next[end] == '?';
        if (!question || hasWholeWordIn(sentence, "tama") ||
            hasWholeWordIn(sentence, "correct"))
            terms += "\n" + sentence;
    }
    auto date = extractDatePhrase(terms);
    if (!acknowledgment && !payment.hasAnyWholeWord(terms) &&
        !(hasWholeWordIn(terms, "tama") && hasSpecificDeadline(date) && inferPaymentMethod(terms)))
        return std::nullopt;
    if (!hasSpecificDeadline(date)) {
        for (size_t j = i; j > 0 && i - j < 8; --j) {
            const auto& prev = turns[j - 1];
            if (isIdentityCheck(prev) || (prev.speaker_role == "customer" && isPaymentRefusal(prev.normalized_text)))
                break;
            date = extractDatePhrase(prev.normalized_text);
            if (hasSpecificDeadline(date)) break;
        }
    }
    if (!hasSpecificDeadline(date)) return std::nullopt;
    const bool acknowledged = paymentAcknowledgment.hasAnyWholeWord(terms) ||
        (i > 0 && turns[i-1].speaker_role == "agent" &&
         paymentAcknowledgment.hasAnyWholeWord(turns[i-1].normalized_text));
    auto amount = extractCurrency(terms);
    if (terms.find("service fee") != std::string::npos || terms.find("penalty") != std::string::npos)
        amount.reset();
    const bool listsPaymentOptions = hasWholeWordIn(terms, "pwede din") || hasWholeWordIn(terms, "gaya ng") ||
                                     hasWholeWordIn(terms, "through e-wallet");
    return Recap{i, *date, acknowledged, isClosingAcknowledgment(turn.normalized_text), amount, listsPaymentOptions ? std::nullopt : inferPaymentMethod(terms)};
}

static bool answersPaymentRecap(const std::vector<Segment>& turns, size_t i, const Recap& recap,
                                bool suppliedTerms) {
    const size_t begin = std::min(i, recap.turn), end = std::max(i, recap.turn);
    if (end - begin > 8) return false;
    // A closing acknowledgment cannot solicit a new promise from a later listener.
    if (i > recap.turn && recap.closing &&
        !hasSpecificDeadline(extractDatePhrase(turns[recap.turn].normalized_text))) return false;
    if (i < recap.turn && recap.closing &&
        (recap.turn != i + 1 || (!suppliedTerms &&
         (i == 0 || !isAgentPaymentPrompt(turns[i-1].normalized_text))))) return false;
    if (i < recap.turn && !suppliedTerms &&
        (i == 0 || turns[i-1].speaker_role != "agent" || !isPaymentPromptLike(turns[i-1])))
        return false;
    if (i < recap.turn && i > 0 && isIdentityCheck(turns[i-1]) && !suppliedTerms) return false;
    return std::none_of(turns.begin() + begin + 1, turns.begin() + end, isIdentityCheck);
}

static std::optional<std::string> proposedPaymentDate(const std::vector<Segment>& turns,
                                                       size_t i, size_t firstEligible) {
    auto terms = turns[i].normalized_text;
    auto date = extractDatePhrase(terms);
    if (!date && hasWholeWordIn(terms, "soon")) return std::nullopt;
    for (size_t j = i; !hasSpecificDeadline(date) && j > firstEligible && i - j < 4; --j) {
        const auto& prev = turns[j - 1];
        if (isIdentityCheck(prev)) break;
        if (prev.speaker_role == "agent") {
            terms = prev.normalized_text + " " + terms;
            date = extractDatePhrase(terms);
        }
    }
    return date;
}

// An anaphoric question can finish a dated offer after explaining its terms.
// Stop at another speaker or question and take the date from the payment
// clause itself, not the due date or the timing of a promotion.
static std::optional<std::string> referencedOfferDate(const std::vector<Segment>& turns, size_t i) {
    static const std::regex reference(
        R"(\b(?:kaya (?:niyo|nyo|ninyo|mo) (?:bang|ba) (?:ayusin|asikasuhin) (?:ang|yung) (?:bayad|pay|payment) na (?:yun|iyon|yan|that)|can you (?:make|arrange|handle) that payment)\b)");
    if (!std::regex_search(turns[i].normalized_text, reference)) return std::nullopt;
    static const std::regex datedPayment(
        R"(\b(?:mabayaran|bayaran|magbayad|makabayad|pay|settle)\b[^.!?;,]{0,28}\b(?:today|ngayon|tomorrow|bukas)\b)");
    for (size_t j = i; j > 0 && i - j < 4; --j) {
        const auto& earlier = turns[j - 1];
        if (earlier.speaker_role != "agent" || earlier.speaker_id != turns[i].speaker_id ||
            turns[i].start_ms - earlier.end_ms > 15000 || isIdentityCheck(earlier))
            break;
        std::smatch clause;
        if (std::regex_search(earlier.normalized_text, clause, datedPayment))
            return extractDatePhrase(clause.str());
        if (earlier.normalized_text.find('?') != std::string::npos) break;
    }
    return std::nullopt;
}

static bool isWeekdayMention(const std::optional<std::string>& date) {
    return date && date->starts_with("next_") && *date != "next_week";
}

static bool isFocusedWeekdayAnswer(const std::string& text) {
    static const std::regex answer(
        R"(^[ ,.]*((?:ah|yes|oo|opo|sige|ito ay|it is)[ ,]+)*(?:(?:sa|on|by|this|next)[ ,]+)*(?:lunes|monday|martes|tuesday|miyerkules|wednesday|huwebes|thursday|biyernes|friday|sabado|saturday|linggo|sunday)(?:[ ,]+(?:na|lang|po|sir|ma'am|naman))*[ .,!]*$)");
    return std::regex_match(text, answer);
}

// A bare ordinal is a payment date only in reply to a timing question. Resolve
// it to the next valid occurrence using the Philippines call date.
static std::optional<std::string> ordinalPaymentDate(const std::string& text, int64_t callTime) {
    static const std::regex ordinal(R"(^\s*(?:on |by )?(?:the )?(\d{1,2})(?:st|nd|rd|th)[.! ,]*$)");
    std::smatch match;
    if (!callTime || !std::regex_match(text, match, ordinal)) return std::nullopt;
    using namespace std::chrono;
    const auto today = floor<days>(sys_seconds{seconds{callTime}} + hours{8});
    auto month = year_month_day{today}.year() / year_month_day{today}.month();
    const day d{static_cast<unsigned>(std::stoi(match[1].str()))};
    for (unsigned n = 0; n < 2; ++n, month += months{1}) {
        auto date = month / d;
        if (date.ok() && sys_days{date} >= today) {
            const auto m = static_cast<unsigned>(month.month());
            return std::to_string(int(month.year())) + "-" + (m < 10 ? "0" : "") + std::to_string(m) +
                   "-" + (unsigned(d) < 10 ? "0" : "") + std::to_string(unsigned(d));
        }
    }
    return std::nullopt;
}

static std::optional<std::string> paymentDatePhrase(const std::string& text, const std::string& raw = {},
                                                   bool timingAnswer = false) {
    auto date = extractDatePhrase(text);
    if (date && *date != "later") return date;
    // Tagalog mamaya means later today; generic English later remains vague.
    if (hasWholeWordIn(raw, "mamaya") || hasWholeWordIn(text, "mamaya")) return "today";
    static const std::regex reduplicatedLater(R"(\b(?:mama ya|maya-?maya|mamaya-mayaya)\b)",
        std::regex::icase | std::regex::optimize);
    if (std::regex_search(raw, reduplicatedLater)) return "today";
    // Amaya is a reduced mamaya. "Maya po" needs an actual timing question;
    // otherwise it is a wallet selection and supplies no payment date.
    static const std::regex reducedMamaya(R"(\bamaya po\b)", std::regex::icase | std::regex::optimize);
    if (std::regex_search(raw, reducedMamaya) || std::regex_search(text, reducedMamaya)) return "today";
    if (timingAnswer && hasWholeWordIn(raw, "maya po")) return "today";
    static const std::regex splitToday(R"(^[ ,.]*[st]o[ ,.-]+day[ .!]*$)", std::regex::icase | std::regex::optimize);
    if (std::regex_match(raw, splitToday) || std::regex_match(text, splitToday)) return "today";
    return date;
}

std::optional<std::string> groundedPaymentDate(const std::string& text, int64_t callTime) {
    static const std::regex iso(R"(\b([0-9]{4})-(\d{2})-(\d{2})\b)");
    std::smatch match;
    if (std::regex_search(text, match, iso)) {
        using namespace std::chrono;
        const auto date = year{std::stoi(match[1])} / std::stoi(match[2]) / std::stoi(match[3]);
        if (date.ok()) return match[0].str();
        return std::nullopt;
    }
    if (const auto date = paymentDatePhrase(text); hasSpecificDeadline(date))
        return normalizeRelativeDate(*date, callTime).value_or(*date);
    if (auto date = ordinalPaymentDate(text, callTime)) return date;
    if (callTime <= 0) return std::nullopt;
    static const char* weekdays[] = {"sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"};
    using namespace std::chrono;
    const auto today = floor<days>(sys_seconds{seconds{callTime}} + hours{8});
    for (unsigned n = 0; n < 7; ++n) {
        if (!hasWholeWordIn(text, weekdays[n])) continue;
        auto delta = (7 + n - weekday{today}.c_encoding()) % 7;
        if (delta == 0 && hasWholeWordIn(text, "next")) delta = 7;
        return normalizeRelativeDate("today", callTime + static_cast<int64_t>(delta)*86400);
    }
    return std::nullopt;
}

std::optional<std::string> customerPaymentMethod(const Segment& turn) {
    static const auto unavailable = makeAC({"mabuksan", "can't open",
        "cannot open", "can't access", "cannot access", "not working", "na-exit", "nakalagay", "displayed"});
    if (turn.speaker_role != "customer" || unavailable.hasAnyWholeWord(turn.normalized_text))
        return std::nullopt;
    static const auto counter = makeAC({"over the counter", "over-the-counter", "magover the counter"});
    if (counter.hasAnyWholeWord(turn.normalized_text)) return "over_the_counter";
    static const std::regex negated(R"(\b(?:di|hindi|not|no)\s+(?:gcash|maya|bank_transfer|7_eleven)\b)");
    auto method = inferPaymentMethod(std::regex_replace(turn.normalized_text, negated, " "));
    if (!method && (hasWholeWordIn(turn.normalized_text, "e-wallet") ||
                    hasWholeWordIn(turn.normalized_text, "e wallet"))) return "e_wallet";
    if (method == "customer_service") return std::nullopt;
    if (method == "app" && !hasWholeWordIn(turn.normalized_text, "via app") &&
        !hasWholeWordIn(turn.normalized_text, "through the app") &&
        !hasWholeWordIn(turn.normalized_text, "sa app")) return std::nullopt;
    return method;
}

// Whisper sometimes emits "amounting to 284." and "Pesos and 81 centavos."
// in separate segments. A second peso amount after a six-digit figure is an
// ambiguous transcription and cannot supply a reliable numeric slot.
static std::optional<float> splitCentavoQuote(const NormalizedCall& nc) {
    static const std::regex whole(R"(\bamounting to\s+([0-9][0-9,]*)\.[ \t]*$)");
    static const std::regex fraction(R"(^\s*([0-9]{2})\s+pesos?\b)");
    const Segment* previous = nullptr;
    for (const auto& turn : nc.segments) {
        if (turn.speaker_role != "agent") continue;
        std::smatch pesos, cents;
        if (previous && turn.speaker_id == previous->speaker_id && turn.start_ms - previous->end_ms <= 10000 &&
            std::regex_search(previous->normalized_text, pesos, whole) &&
            std::regex_search(turn.normalized_text, cents, fraction)) {
            auto digits = pesos[1].str(); std::erase(digits, ',');
            // A complete thousands quote plus another denominated amount can
            // be two bills. Only a non-round peso decimal stem is recoverable.
            if (digits.size() <= 5 && std::stoul(digits) % 1000 != 0)
                return std::stof(digits) + std::stoi(cents[1].str())/100.f;
        }
        previous = &turn;
    }
    return std::nullopt;
}

static std::optional<float> quotedBillAmount(const NormalizedCall& nc) {
    if (auto split = splitCentavoQuote(nc)) return split;
    static const std::regex leading(R"(\b(?:amounting to|nagkakahalaga ng)\s*(?:\$|₱)?([0-9][0-9,]*)[., ]*$)");
    static const std::regex cents(R"(^\s*pesos? (?:and|at) ([0-9]{1,2}) centavos?\b)");
    static const std::regex secondAmount(R"(^\s*(?:p\s*)?[0-9][0-9,]* pesos?\b)");
    std::string previous;
    for (const auto& turn : nc.segments) {
        if (turn.speaker_role != "agent") continue;
        const auto& text = turn.normalized_text;
        std::smatch integer, decimal;
        if (std::regex_search(previous, integer, leading)) {
            auto digits = integer[1].str();
            std::erase(digits, ',');
            if (digits.size() <= 9 && std::regex_search(text, decimal, cents))
                return std::stof(digits) + std::stoi(decimal[1].str()) / 100.f;
            if (digits.size() >= 6 && std::regex_search(text, secondAmount)) return extractBillAmount(nc.segments);
        }
        previous = text;
    }
    return extractBillAmount(nc.segments);
}

static std::optional<PtpLabel> interactivePromise(const NormalizedCall& nc) {
    static const auto loan = makeAC({"loan", "balance", "installment", "overdue", "over due", "amount due"});
    static const auto firstPerson = makeAC({"magbabayad ako", "ako magbabayad", "magbabayad nga ako",
                                           "babayaran ko", "i will pay", "i'll pay",
                                           "maaari ko na today", "i will be sending it", "ma-settle ko", "masettle ko",
                                           "isa-settle ko", "i-settle ko", "magbabayad ko ako", "magbabayad na ako"});
    static const auto assent = makeAC({"yes", "oo", "opo", "opos", "sige", "okay", "confirmed", "before due date",
                                       "on or before", "sa due date", "sa doon date", "maasahan mo", "masahan mo"});
    static const auto paymentAssurance = makeAC({"maasahan mo", "masahan mo"});
    static const auto hour = makeAC({"one hour", "1 hour"});
    static const auto paymentTiming = makeAC({"preferred date", "makapagsettle", "masasettle",
                                             "bago mag-juday", "bago mag-due date", "settle this soon",
                                             "when should we expect the payment", "when should we expect the payments",
                                             "ito mababayaran", "itong bayaran", "aayusin mo ito today"});
    static const auto wholeAccount = makeAC({"settle your account", "settle this", "settle the balance",
        "bayaran ito", "itong bayaran", "ito mababayaran", "itong ma-settle", "aayusin mo ito"});
    static const auto uncertain = makeAC({"maybe", "perhaps", "siguro", "baka", "if i can", "if possible",
                                           "try", "may be", "try it", "will try", "try ko", "hindi sigurado", "not today"});
    static const auto qualification = makeAC({"but", "pero", "kaso"});

    const auto& turns = nc.segments;
    // A confirmed clock time refines an earlier firm promise; it does not
    // withdraw payment merely because the speaker says "maybe afternoon" first.
    static const std::regex affirmedClock(
        R"(^[ ,.]*(?:maybe|may be) (?:afternoon|morning|evening)[ ,]+([0-9]{1,2})\s*(am|pm)[ ,]+yes(?: po)?[ ,]+\1\s*\2[ .!]*$)");
    std::vector<bool> timeClarifications(turns.size(), false);
    size_t firstEligible = 0;
    bool tentative = false;
    std::vector<Recap> recaps;
    bool overdue = false, dueToday = false;
    bool firmPayment = false;
    std::optional<std::string> firmDate;
    std::optional<size_t> firmPrompt;
    for (size_t i = 0; i < turns.size(); ++i) {
        const auto& s = turns[i];
        const auto& text = s.normalized_text;
        if (s.speaker_role == "agent") {
            if (asksForPayment(text)) firmPrompt = i;
            else if (isIdentityCheck(s) || text.find('?') != std::string::npos) firmPrompt.reset();
            overdue |= text.find("overdue") != std::string::npos || text.find("over due") != std::string::npos ||
                       text.find("due date") != std::string::npos || text.find("commitment") != std::string::npos;
            dueToday |= loan.hasAnyWholeWord(text) && hasWholeWordIn(text, "today");
            if (auto recap = paymentRecap(turns, i)) {
                recap->amount = rejectThousandFoldRecapArtifact(turns, i, recap->amount);
                recaps.push_back(*recap);
            }
        } else if (s.speaker_role == "customer" && isEligibleCustomerPtpSegment(s)) {
            timeClarifications[i] = firmPayment && !isNonExecutablePayment(text) &&
                (std::regex_match(text, affirmedClock) ||
                 (firmDate == "today" && isApproximatePaymentTime(text)));
            if (timeClarifications[i]) continue;
            if (firstPerson.hasAnyWholeWord(text) && s.promise_strength == "strong" && !isNonExecutablePayment(text)) {
                firmPayment = true;
                firmDate = paymentDatePhrase(text, s.raw_text);
            }
            if (firmPrompt && i - *firmPrompt <= 3 && s.start_ms - turns[*firmPrompt].end_ms <= 15000 &&
                assent.hasAnyWholeWord(text) && text.find('?') == std::string::npos &&
                !isNonExecutablePayment(text) && !uncertain.hasAnyWholeWord(text) &&
                (hasSpecificDeadline(paymentDatePhrase(text, s.raw_text)) ||
                 hasSpecificDeadline(extractDatePhrase(turns[*firmPrompt].normalized_text)))) {
                firmPayment = true;
                firmDate = paymentDatePhrase(text, s.raw_text);
                if (!firmDate) firmDate = extractDatePhrase(turns[*firmPrompt].normalized_text);
            }
            if (isNonExecutablePayment(text) || hasCulturalEvasion(text) || s.promise_strength == "weak" ||
                uncertain.hasAnyWholeWord(text)) {
                tentative = !isNonExecutablePayment(text);
                firstEligible = i + 1;
                recaps.clear();
                firmPayment = false;
            }
        }
    }
    const auto agentAmount = quotedBillAmount(nc);
    std::optional<PtpLabel> agreement;
    const Segment* methodTurn = nullptr;
    std::optional<size_t> paymentQuestion, paymentAssent;
    std::optional<size_t> firstAcceptedOffer;
    std::optional<std::string> proposedDate;
    std::optional<size_t> agreementQuestion;
    bool customerQuotedAmount = false;
    bool customerSetPaymentDay = false;
    for (size_t i = firstEligible; i < turns.size(); ++i) {
        const auto& s = turns[i];
        if (timeClarifications[i]) continue;
        auto text = s.normalized_text;
        if (s.speaker_role == "agent") {
            const auto referencedDate = referencedOfferDate(turns, i);
            const bool followsPrompt = paymentQuestion && i - *paymentQuestion <= 3 &&
                                       turns[i-1].speaker_role == "agent";
            const bool continuation = followsPrompt &&
                (hasSpecificDeadline(extractDatePhrase(text)) ||
                 (!proposedDate && hasSpecificDeadline(proposedPaymentDate(turns, i, firstEligible))));
            if (isIdentityCheck(s) || isClosingAcknowledgment(text)) {
                paymentQuestion.reset();
                paymentAssent.reset();
                proposedDate.reset();
            } else if (!isPaymentRefusal(text) &&
                       (asksForPayment(text) || paymentTiming.hasAnyWholeWord(text) || continuation || referencedDate)) {
                paymentQuestion = i;
                proposedDate = referencedDate ? referencedDate : proposedPaymentDate(turns, i, firstEligible);
            } else if (text.find('?') != std::string::npos) {
                paymentQuestion.reset();
                paymentAssent.reset();
            }
            continue;
        }
        if (!isEligibleCustomerPtpSegment(s) || isClosingAcknowledgment(text)) continue;
        // A causal explanation of when salary arrives is not a revision of
        // the payment day already supplied in the preceding customer turn.
        if (agreement && (hasWholeWordIn(text, "kasi") || hasWholeWordIn(text, "because")) &&
            !firstPerson.hasAnyWholeWord(text)) continue;
        // Dates following an already-paid statement describe a past transaction.
        if (isNonExecutablePayment(text)) {
            paymentQuestion.reset();
            paymentAssent.reset();
            continue;
        }
        const bool answersQuestion = paymentQuestion && i - *paymentQuestion <= 3 &&
                                     s.start_ms - turns[*paymentQuestion].end_ms <= 15000;
        // A Tagalog confirmation can repeat only the day and end with "di ba?".
        // Interpret that tag as assent only when the day matches the nearby offer.
        static const std::regex affirmedDueDay(
            R"(^(?:yes|oo|opo)[ ,.]+(?:po[ ,.]+)?sa (\d{1,2})(?:st|nd|rd|th)?\b)");
        static const std::regex confirmationTag(R"([ ,.]+(?:di|diba|hindi|no)(?: ba)?\s*\?\s*$)");
        std::smatch dayReply;
        const bool repeatsDueDay = answersQuestion && std::regex_search(text, dayReply, affirmedDueDay);
        if (repeatsDueDay) {
            const auto offered = proposedDate
                ? normalizeRelativeDate(*proposedDate, nc.call_time).value_or(*proposedDate) : "";
            if (offered.size() != 10 || offered[4] != '-' || offered[7] != '-' ||
                std::stoi(offered.substr(8)) != std::stoi(dayReply[1]))
                continue;
            text = std::regex_replace(text, confirmationTag, "");
        }
        // ASR often gives a rising "Yes?" its own question mark. Only a
        // complete short affirmative in answer to a payment question qualifies.
        static const std::regex risingYes(R"(^[ ,.]*yes(?: po| ma'am| sir)?\s*\?\s*$)");
        if (answersQuestion && std::regex_match(text, risingYes)) text.erase(text.find('?'));
        const auto question = text.rfind('?');
        if (question != std::string::npos && !hasWholeWordIn(text.substr(question + 1), "confirmed") &&
            !(hasWholeWordIn(text, "due date") && hasWholeWordIn(text, "na lang"))) {
            // A request for help can follow a complete payment statement in the same turn.
            const auto end = text.find_last_of(".!", question);
            if (end == std::string::npos) continue;
            text.resize(end + 1);
            if ((!firstPerson.hasAnyWholeWord(text) &&
                 !(answersQuestion && hasSpecificDeadline(paymentDatePhrase(text, s.raw_text)))) ||
                text.find('?') != std::string::npos) continue;
        }
        const bool agrees = assent.hasAnyWholeWord(text);
        static const std::regex firmAssent(
            R"(^[ ,.!]*(?:(?:ah|oh|ay)[ ,]+)?(?:(?:yes|oo|opo|sige|okay|ok|sir|ma'am|wen)[ ,.!]+)*(?:yes|oo|opo|sige|okay|ok|wen)[ ,.!]*$)");
        const bool cleanAssent = agrees && std::regex_match(text, firmAssent);
        const bool confirmedAgain = answersQuestion && agrees && firstAcceptedOffer &&
                                    *firstAcceptedOffer != *paymentQuestion;
        if (answersQuestion && agrees && isShortAffirmativeEvidence(text) && !firstAcceptedOffer)
            firstAcceptedOffer = paymentQuestion;
        if (answersQuestion && agrees) paymentAssent = i;
        static const std::regex dayFirst(
            R"(^[ ,.]*((?:tomorrow|today|bukas|ngayon)(?:[ ,]+(?:na|lang|po|sir|ma'am|naman))*)[.!](?:\s|$))");
        std::smatch openingDay;
        const bool dayFirstReply = answersQuestion && std::regex_search(text, openingDay, dayFirst);
        auto date = dayFirstReply ? extractDatePhrase(openingDay[1].str()) : paymentDatePhrase(text, s.raw_text,
            answersQuestion && !inferPaymentMethod(turns[*paymentQuestion].normalized_text));
        if (!date && answersQuestion) date = ordinalPaymentDate(text, nc.call_time);
        if ((date == "later" && (answersQuestion || hasWholeWordIn(text, "lunch"))) ||
            (answersQuestion && hour.hasAnyWholeWord(text) && hour.hasAnyWholeWord(turns[*paymentQuestion].normalized_text)))
            date = "today";
        auto method = customerPaymentMethod(s);
        if (method) methodTurn = &s;
        const bool sameDayBankTrip = date == "today" && hasWholeWordIn(text, "pupunta ko sa banko") &&
                                     hasWholeWordIn(text, "hulog ko");
        const bool direct = firstPerson.hasAnyWholeWord(text) || sameDayBankTrip;
        if (isWeekdayMention(date) && !direct && !isFocusedWeekdayAnswer(text)) date.reset();
        // An overdue bill identifies the debt, not the promised payment day.
        // An explicit unqualified promise immediately responding to a bill
        // stated due today can adopt that day, preserving the same-day exchange.
        if (direct && !date && dueToday && s.promise_strength == "strong" && !isNonExecutablePayment(text) &&
            !qualification.hasAnyWholeWord(text) &&
            (!firstEligible || (answersQuestion && proposedDate == "today"))) date = "today";
        auto amount = agentAmount;
        const bool dateAnswer = dayFirstReply || (hasSpecificDeadline(date) &&
                                (wordCount(text) <= 12 || hasWholeWordIn(text, "pag-uwi")) &&
                                !isDebtDueDateContext(text) && !hasWholeWordIn(text, "thank you for today"));
        const bool dateReply = dateAnswer && paymentQuestion &&
                               (i - *paymentQuestion <= 4 || (paymentAssent && i - *paymentAssent <= 8));
        const bool acceptsProposal = answersQuestion && agrees && hasSpecificDeadline(proposedDate);
        const bool usedProposedDate = acceptsProposal && !hasSpecificDeadline(date);
        if (usedProposedDate) date = proposedDate;
        bool accepted = (direct && (amount || overdue || dueToday) && hasSpecificDeadline(date)) ||
                        dateReply || acceptsProposal;
        const Segment* context = (dateReply || acceptsProposal) ? &turns[*paymentQuestion] : nullptr;
        const Recap* matchedRecap = nullptr;
        if (agrees || direct || dateAnswer || (firstEligible == 0 && method)) {
            for (auto it = recaps.rbegin(); it != recaps.rend(); ++it) {
                if (accepted && it->closing) continue;
                if (!answersPaymentRecap(turns, i, *it, method || date || direct)) continue;
                amount = it->amount && (*it->amount >= 20.f || !agentAmount) ? it->amount : agentAmount;
                if (!amount && !overdue && !dueToday && !it->acknowledged && !dateReply) continue;
                // A verified calendar day refines an agent's earlier relative offer.
                // Keep dates supplied by the customer and ignore dates borrowed by lookback.
                if (!hasSpecificDeadline(date) || (usedProposedDate && it->turn > i &&
                    betterPtpDeadline(it->date, date) && extractDatePhrase(turns[it->turn].normalized_text) == it->date))
                    date = it->date;
                context = &turns[it->turn];
                matchedRecap = &*it;
                if (!method && ((i > it->turn && agrees) || (i < it->turn && dateAnswer)))
                    method = it->method;
                accepted = true;
                break;
            }
        }
        if (!accepted) continue;
        const Segment* dueTerms = nullptr;
        if (!method && repeatsDueDay) {
            std::string terms;
            for (size_t j = *paymentQuestion + 1; j > firstEligible && *paymentQuestion + 1 - j < 4; --j) {
                const auto& offer = turns[j-1];
                if (offer.speaker_role != "agent" || offer.speaker_id != turns[*paymentQuestion].speaker_id ||
                    turns[*paymentQuestion].start_ms - offer.end_ms > 15000 || isIdentityCheck(offer))
                    break;
                terms = currencySearchText(turns, j - 1) + "\n" + terms;
                if (extractDatePhrase(terms) == proposedDate && inferPaymentMethod(terms) == "maya") {
                    method = "maya";
                    if (auto quoted = extractInstallmentAmount(terms)) amount = quoted;
                    dueTerms = &offer;
                    break;
                }
            }
        }
        // "Can you take care of it?" by itself doesn't establish the entire
        // unpaid installment. A customer-supplied date or a second confirmation
        // resolves that reference when the amount isn't spoken.
        const bool answersWholeOffer = (dateReply || acceptsProposal) &&
            wholeAccount.hasAnyWholeWord(turns[*paymentQuestion].normalized_text);
        const bool exactDateReply = dateReply && (wordCount(text) <= 5 || hasWholeWordIn(text, "pag-uwi")) &&
            !hasWholeWordIn(text, "send mo") && !hasWholeWordIn(text, "send me");
        const bool explicitBalance = kAcFullBalance.hasAnyWholeWord(text) ||
            (context && kAcFullBalance.hasAnyWholeWord(context->normalized_text)) ||
            (answersWholeOffer && (exactDateReply || confirmedAgain)) ||
            (direct && dueToday) ||
            (direct && overdue && methodTurn) ||
            (context && hour.hasAnyWholeWord(context->normalized_text) &&
             hasWholeWordIn(context->normalized_text, "settle"));
        const auto customerAmount = extractCurrency(
            text == s.normalized_text ? currencySearchText(turns, i) : text);
        // A direct answer to a payment offer can bind the date while the
        // numeric amount remains unknown. Identity/callback answers cannot.
        static const auto instructions = makeAC({"send me", "send mo", "instructions", "instruction", "where", "saan"});
        const bool acknowledgedProposal = acceptsProposal && std::any_of(turns.begin()+i+1,
            turns.begin()+std::min(turns.size(),i+4), [](const Segment& later) {
                return later.speaker_role == "agent" && paymentAcknowledgment.hasAnyWholeWord(later.normalized_text);
            });
        const bool datedPaymentAnswer = answersQuestion && hasSpecificDeadline(date) &&
            (direct || acknowledgedProposal || paymentAssurance.hasAnyWholeWord(text) ||
             (dateAnswer && !instructions.hasAnyWholeWord(text)));
        if (!amount && !customerAmount && !explicitBalance && !datedPaymentAnswer) continue;
        // A bare acknowledgment of a different date after the customer has
        // already supplied one is weaker than an explicit revision.
        if (agreement && customerSetPaymentDay && usedProposedDate && !direct && cleanAssent &&
            date != agreement->ptp_deadline) continue;
        // A later acknowledgment of the same terms cannot replace a more specific customer date.
        if (agreement && !dateAnswer && !direct &&
            (!acceptsProposal || agreementQuestion == paymentQuestion)) {
            // A channel reply can lead to a priced recap well after initial assent.
            // Reject Whisper decimal-shift drops (e.g. 2043 -> 20.43) from overwriting a valid due amount.
            const bool decimalShiftDrop = matchedRecap && matchedRecap->amount && agreement->ptp_amount_php &&
                *agreement->ptp_amount_php >= 100.f &&
                std::abs(*agreement->ptp_amount_php - *matchedRecap->amount * 100.f) < 0.05f;
            if (matchedRecap && matchedRecap->turn > i && !matchedRecap->closing && !customerQuotedAmount &&
                matchedRecap->amount && !decimalShiftDrop && matchedRecap->date == agreement->ptp_deadline &&
                matchedRecap->amount != agreement->ptp_amount_php) {
                agreement->ptp_amount_php = matchedRecap->amount;
                agreement->evidence.push_back(context->raw_text);
            }
            continue;
        }
        agreementQuestion = paymentQuestion;
        PtpLabel p;
        p.ptp_flag = true;
        p.promise_strength = "strong";
        p.full_balance_promised = explicitBalance;
        p.ptp_deadline = p.candidate_ptp_deadline = date;
        p.ptp_amount_php = customerAmount ? customerAmount : amount;
        customerQuotedAmount = customerAmount.has_value();
        p.ptp_method = method;
        p.evidence = {s.raw_text};
        if (context) p.evidence.push_back(context->raw_text);
        if (dueTerms && dueTerms != context) p.evidence.push_back(dueTerms->raw_text);
        customerSetPaymentDay = dayFirstReply;
        agreement = std::move(p);
    }
    if (agreement) {
        if (methodTurn) {
            agreement->ptp_method = customerPaymentMethod(*methodTurn);
            auto& evidence = agreement->evidence;
            if (std::find(evidence.begin(), evidence.end(), methodTurn->raw_text) == evidence.end())
                evidence.push_back(methodTurn->raw_text);
        }
    }
    if (firstEligible && !agreement) {
        PtpLabel withdrawn;
        if (tentative) withdrawn.promise_strength = "weak";
        return withdrawn;
    }
    return agreement;
}

// A closing readback can supply the amount after a customer gives payment timing.
static std::optional<PtpLabel> settlementReadback(const NormalizedCall& nc,
                                                const std::optional<PtpLabel>& interactive) {
    static const std::regex acknowledgment(
        R"(\b(?:aasahan po namin ang iyong settlement|noted for that po)\b)");
    const auto& turns = nc.segments;
    std::optional<size_t> prompt, reply;
    std::optional<PtpLabel> agreement;
    for (size_t i = 0; i < turns.size(); ++i) {
        const auto& turn = turns[i];
        const auto& text = turn.normalized_text;
        if (turn.speaker_role == "customer") {
            if (isNonExecutablePayment(text) || hasCulturalEvasion(text) || turn.promise_strength == "weak") {
                prompt.reset();
                reply.reset();
                agreement.reset();
            } else if (prompt && i - *prompt <= 3 && turn.start_ms - turns[*prompt].end_ms <= 15000 &&
                       text.find('?') == std::string::npos && !isDebtDueDateContext(text) &&
                       hasSpecificDeadline(extractDatePhrase(text))) {
                reply = i;
            }
            continue;
        }
        if (turn.speaker_role != "agent") continue;
        std::smatch readback;
        if (reply && i - *reply <= 3 && turn.start_ms - turns[*reply].end_ms <= 15000 &&
            turn.speaker_id == turns[*prompt].speaker_id && std::regex_search(text, readback, acknowledgment)) {
            const auto& answer = turns[*reply];
            const auto date = extractDatePhrase(answer.normalized_text);
            if (interactive && interactive->ptp_flag && (interactive->ptp_deadline != date ||
                interactive->evidence.empty() || interactive->evidence.front() != answer.raw_text)) continue;

            // Amounts in the readback outrank an earlier balance or a misrecognized figure.
            auto amount = extractInstallmentAmount(currencySearchText(turns, *reply));
            if (!amount) amount = extractInstallmentAmount(readback.suffix().str());
            if (!amount && i + 1 < turns.size() && turns[i+1].speaker_role == "agent" &&
                turns[i+1].speaker_id == turn.speaker_id && turns[i+1].start_ms - turn.end_ms <= 5000 &&
                turns[i+1].normalized_text.find('?') == std::string::npos)
                amount = extractInstallmentAmount(currencySearchText(turns, i + 1));
            amount = rejectThousandFoldRecapArtifact(turns, i, amount);
            if (!amount) continue;

            PtpLabel p = interactive.value_or(PtpLabel{});
            p.ptp_flag = true;
            p.promise_strength = "strong";
            p.ptp_deadline = p.candidate_ptp_deadline = date;
            p.ptp_amount_php = amount;
            p.evidence = {answer.raw_text, turns[*prompt].raw_text, turn.raw_text};
            agreement = std::move(p);
        } else if (const bool paymentPrompt = asksForPayment(text);
                   paymentPrompt || isIdentityCheck(turn) || text.find('?') != std::string::npos) {
            prompt = paymentPrompt ? std::optional<size_t>{i} : std::nullopt;
            reply.reset();
        }
    }
    return agreement;
}

static std::optional<PtpLabel> acknowledgedPaymentConfirmation(const NormalizedCall& nc,
                                                               const std::optional<PtpLabel>& interactive) {
    if (auto readback = settlementReadback(nc, interactive)) return readback;
    if (interactive) return interactive;
    // Recover a lost reply only when a verified security exchange is followed
    // by both a separate recorded acceptance and a dated payment confirmation.
    if (!nc.conversation_features.identity_confirmed_by_customer) return std::nullopt;
    static const auto securityCheck = makeAC({"last four digits", "last four digit", "confirm your mobile number",
                                              "verify your mobile number"});
    if (std::none_of(nc.segments.begin(), nc.segments.end(), [](const Segment& s) {
            return s.speaker_role == "agent" && securityCheck.hasAnyWholeWord(s.normalized_text);
        })) return std::nullopt;
    static const auto identityReceipt = makeAC({"thank you for confirming", "thank you po for confirming",
                                               "thanks for confirming"});
    static const auto accepted = makeAC({"take note of your confirmation"});
    static const auto paymentReceipt = makeAC({"pag-confirm ng payment nyo", "thank you for confirming your payment"});
    bool verified = false;
    const Segment* receipt = nullptr;
    const Segment* proposal = nullptr;
    const Segment* acceptance = nullptr;
    std::optional<std::string> date;
    std::optional<float> amount;
    std::optional<std::string> method;
    for (size_t i = 0; i < nc.segments.size(); ++i) {
        const auto& s = nc.segments[i];
        const auto& text = s.normalized_text;
        if (s.speaker_role == "customer") {
            if (isNonExecutablePayment(text) || hasCulturalEvasion(text) || s.promise_strength == "weak")
                return std::nullopt;
            if (auto selected = customerPaymentMethod(s)) method = selected;
            continue;
        }
        if (s.speaker_role != "agent") continue;
        if (identityReceipt.hasAnyWholeWord(text)) { verified = true; receipt = &s; }
        // Retain the existing in-product Easy Credit repayment route. A bank
        // introduction alone does not choose a wallet for a different product.
        if (hasWholeWordIn(text, "maya easy credit")) method = "maya";
        if (!verified) continue;
        if (!acceptance) {
            if (auto d = extractDatePhrase(text); hasSpecificDeadline(d)) date = d;
            if (auto a = extractCurrency(currencySearchText(nc.segments, i));
                a && !hasWholeWordIn(text, "credit limit")) amount = a;
        }
        if (asksForPayment(text) || (hasWholeWordIn(text, "confirm ko lang") &&
            (hasWholeWordIn(text, "if you'll be able to settle") ||
             hasWholeWordIn(text, "if you will be able to settle")))) proposal = &s;
        if (proposal && s.speaker_id == proposal->speaker_id && accepted.hasAnyWholeWord(text) &&
            s.segment_id - proposal->segment_id <= 3 && s.start_ms - proposal->end_ms <= 15000)
            acceptance = &s;
        if (!proposal || !acceptance || !amount || !date || s.speaker_id != proposal->speaker_id ||
            s.start_ms - proposal->end_ms > 60000 ||
            !paymentReceipt.hasAnyWholeWord(text) || extractDatePhrase(text) != date) continue;
        PtpLabel p;
        p.ptp_flag = true;
        p.promise_strength = "strong";
        p.ptp_amount_php = splitCentavoQuote(nc).value_or(*amount);
        p.ptp_deadline = p.candidate_ptp_deadline = date;
        p.ptp_method = method;
        p.evidence = {receipt->raw_text, proposal->raw_text, acceptance->raw_text, s.raw_text};
        return p;
    }
    return std::nullopt;
}

// Selecting a payment option answers the preceding settlement question even
// without repeating "I will pay". Keep the selected amount separate from the
// full balance; an unselected binary offer supplies no numeric promise.
static std::optional<PtpLabel> selectedPaymentOption(const NormalizedCall& nc) {
    static const auto uncertain = makeAC({"maybe", "baka", "siguro", "try", "perhaps"});
    static const auto direct = makeAC({"ma-settle ko", "masettle ko", "i will settle"});
    static const std::regex minimumReply(R"(^[ ,.]*(?:minimum(?: (?:amount|you|due))?)(?: po)?[ .!]*$)");
    static const std::regex fullReply(R"(^[ ,.]*(?:full(?: amount)?)(?: po)?[ .!]*$)");
    static const std::regex minimumNumber(
        R"(minimum amount\s*(?:due\s*)?(?:of\s*)?(?:[\s,.]*\n\s*)?(?:of\s*)?(?:p|php|₱|\$)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?))");
    for (size_t i = 1; i < nc.segments.size(); ++i) {
        const auto& answer = nc.segments[i];
        if (answer.speaker_role != "customer" || isNonExecutablePayment(answer.normalized_text) ||
            uncertain.hasAnyWholeWord(answer.normalized_text)) continue;
        const bool minimum = std::regex_match(answer.normalized_text, minimumReply);
        const bool full = std::regex_match(answer.normalized_text, fullReply);
        const bool self = direct.hasAnyWholeWord(answer.normalized_text);
        if (!minimum && !full && !self) continue;
        std::string terms;
        const Segment* prompt = nullptr;
        for (size_t j = i; j > 0 && i-j < 12; --j) {
            const auto& previous = nc.segments[j-1];
            if (answer.start_ms - previous.end_ms > 60000 || isIdentityCheck(previous)) break;
            if (previous.speaker_role != "agent") continue;
            if (!prompt) prompt = &previous;
            terms = previous.normalized_text + "\n" + terms;
        }
        if (!prompt || prompt->segment_id + 3 < answer.segment_id ||
            !hasWholeWordIn(terms, "full amount") || !hasWholeWordIn(terms, "minimum amount") ||
            !(self || hasWholeWordIn(terms, "settle") || hasWholeWordIn(terms, "masa-settle") ||
              hasWholeWordIn(terms, "masesettle") || asksForPayment(prompt->normalized_text))) continue;
        const auto date = extractDatePhrase(terms);
        if (!hasSpecificDeadline(date)) continue;
        PtpLabel p;
        p.ptp_flag = true; p.promise_strength = "strong";
        p.ptp_deadline = p.candidate_ptp_deadline = date;
        p.full_balance_promised = full;
        if (minimum) {
            std::smatch number;
            if (std::regex_search(terms, number, minimumNumber)) {
                auto digits = number[1].str(); std::erase(digits, ',');
                const float amount = std::strtof(digits.c_str(), nullptr);
                if (std::isfinite(amount) && amount > 0.f) p.ptp_amount_php = amount;
            }
        } else if (full) p.ptp_amount_php = extractInstallmentAmount(terms);
        p.evidence = {answer.raw_text, prompt->raw_text};
        // Later tentative/refused payment withdraws this selection.
        if (std::any_of(nc.segments.begin()+i+1, nc.segments.end(), [&](const Segment& later) {
                return later.speaker_role == "customer" &&
                    (isNonExecutablePayment(later.normalized_text) || later.promise_strength == "weak" ||
                     (later.promise_strength == "strong" &&
                      hasSpecificDeadline(paymentDatePhrase(later.normalized_text,later.raw_text))));
            })) continue;
        return p;
    }
    return std::nullopt;
}

static PtpLabel detectPtpTerms(const NormalizedCall& nc) {
    if (hasUnresolvedPaymentDispute(nc.segments)) return {};
    if (auto selected = selectedPaymentOption(nc)) return *selected;
    if (auto confirmed = acknowledgedPaymentConfirmation(nc, interactivePromise(nc))) return *confirmed;
    auto customerSegs = filterCustomer(nc.segments);
    std::vector<const Segment*> ptpCustomerSegs;
    for (const auto& s : nc.segments) {
        if (isLikelyCustomerPtpReply(s))
            ptpCustomerSegs.push_back(&s);
    }

    // 构建仅客户文本用于 PTP 信号检测，防止坐席语音污染
    // （如坐席说 "you can pay via gcash"）。
    std::string customerText;
    for (auto* s : ptpCustomerSegs)
        customerText += s->normalized_text + " ";
    if (customerText.empty()) {
        for (auto* s : customerSegs)
            if (s && isEligibleCustomerPtpSegment(*s) && !isLikelyAgentScriptLeak(s->normalized_text))
                customerText += s->normalized_text + " ";
    }
    // Dates and figures quoted while disputing an account display do not form
    // an installment. interactivePromise already handled any separate agreement.
    static const auto accountDisplay = makeAC({"nakalagay", "my app says", "the app shows", "my bill shows"});
    static const auto amountDispute = makeAC({"walang choices", "wala sa choices", "wrong amount",
                                             "amount is wrong", "different amount", "amount is incorrect"});
    if (accountDisplay.hasAnyWholeWord(customerText) && amountDispute.hasAnyWholeWord(customerText))
        return {};
    std::optional<std::string> paymentMethod;
    for (const auto* segment : ptpCustomerSegs)
        if (auto selected = customerPaymentMethod(*segment)) paymentMethod = selected;
    auto& conv = nc.conversation_features;

    std::string customerPromiseStrength = detectPromiseStrength(customerText);
    bool strongPromise = customerPromiseStrength == "strong";
    bool filipinoPtp = hasFilipinoPtpKeyword(customerText);
    const bool vagueLater = std::any_of(ptpCustomerSegs.begin(), ptpCustomerSegs.end(), [](const Segment* turn) {
        return hasWholeWordIn(turn->normalized_text, "later") && !hasWholeWordIn(turn->raw_text, "mamaya");
    });
    bool culturalEvasion = hasCulturalEvasion(customerText) || vagueLater;
    std::optional<std::string> customerCommitmentDeadline;
    std::optional<std::string> customerCandidateDeadline;
    for (auto* s : ptpCustomerSegs) {
        auto d = paymentDatePhrase(s->normalized_text, s->raw_text);
        if (!d)
            continue;
        if (isWeekdayMention(d) && !hasConcretePtpCue(s->normalized_text) &&
            !isFocusedWeekdayAnswer(s->normalized_text)) continue;
        if (!isDebtDueDateContext(s->normalized_text) && betterPtpDeadline(d, customerCandidateDeadline)) {
            customerCandidateDeadline = d;
        }
        bool commitmentDate = isPaymentCommitmentSegment(s->normalized_text) ||
                              detectPromiseStrength(s->normalized_text) == "strong";
        if (commitmentDate && !isDebtDueDateContext(s->normalized_text) &&
            betterPtpDeadline(d, customerCommitmentDeadline))
            customerCommitmentDeadline = d;
    }
    std::optional<std::string> effectiveDeadline =
        customerCommitmentDeadline
            ? customerCommitmentDeadline
            : (customerCandidateDeadline ? customerCandidateDeadline : conv.promised_payment_date);
    if (!customerCommitmentDeadline && !customerCandidateDeadline &&
        std::any_of(customerSegs.begin(), customerSegs.end(), [](const Segment* turn) {
            return incompletePaymentAssent(turn->normalized_text);
        })) effectiveDeadline.reset();
    if (!customerCommitmentDeadline && !customerCandidateDeadline && isWeekdayMention(effectiveDeadline) &&
        std::none_of(nc.segments.begin(), nc.segments.end(), [&](const Segment& turn) {
            return turn.speaker_role == "agent" && asksForPayment(turn.normalized_text) &&
                extractDatePhrase(turn.normalized_text) == effectiveDeadline;
        })) effectiveDeadline.reset();

    bool deadlineSpec = hasSpecificDeadline(effectiveDeadline);
    auto customerPromisedAmount = extractCustomerPromisedAmount(ptpCustomerSegs, nc.segments);
    bool hasCustomerFullBalance =
        kAcFullBalance.hasAny(customerText) || customerText.find("full amount") != std::string::npos ||
        customerText.find("full na") != std::string::npos || customerText.find("buong") != std::string::npos;
    bool acceptedAgentBalance = hasAcceptedAgentBalanceContext(nc.segments, conv.amount_due_php);
    // acceptedAgentBalance 已过滤出对坐席付款提示的具体 PTP 提示或简短肯定回复——
    // 可安全地视为强承诺信号。
    if (acceptedAgentBalance)
        strongPromise = true;
    bool hasAmtOrBal = customerPromisedAmount.has_value() || hasCustomerFullBalance || acceptedAgentBalance;
    bool concreteNowCommitment =
        (customerText.find("pwede ko") != std::string::npos ||
         customerText.find("pwede na") != std::string::npos ||
         customerText.find("can pay") != std::string::npos ||
         customerText.find("i can pay") != std::string::npos) &&
        (customerText.find("today") != std::string::npos ||
         customerText.find("tomorrow") != std::string::npos ||
         customerText.find("ngayon") != std::string::npos || customerText.find("bukas") != std::string::npos);
    bool evasionBlocksPtp = culturalEvasion && !concreteNowCommitment;

    // An explicit borrower commitment with a grounded date is executable even
    // when the amount is unstated. Never manufacture an amount from the channel.
    const bool explicitCommitment = !paymentIntentEvidence(nc.segments).empty() &&
        (strongPromise || (deadlineSpec && paymentMethod.has_value())) &&
        !isNonExecutablePayment(customerText) && customerPromiseStrength != "weak";
    if (explicitCommitment) {
        strongPromise = true;
        customerPromiseStrength = "strong";
    }
    bool ptpFlag = (strongPromise || filipinoPtp) && !evasionBlocksPtp && deadlineSpec &&
        (hasAmtOrBal || explicitCommitment) && !isNonExecutablePayment(customerText) && customerPromiseStrength != "weak";
    auto evidence = collectPtpEvidence(nc.segments, effectiveDeadline);
    if (evidence.empty() && effectiveDeadline) {
        for (auto* s : ptpCustomerSegs) {
            if (!s || !isEligibleCustomerPtpSegment(*s))
                continue;
            auto d = extractDatePhrase(s->normalized_text);
            if (d && *d == *effectiveDeadline) {
                evidence.push_back(s->raw_text);
                break;
            }
        }
    }

    PtpLabel p;
    p.ptp_flag = ptpFlag;
    p.full_balance_promised = ptpFlag && hasCustomerFullBalance;
    if (ptpFlag && customerPromisedAmount) {
        p.ptp_amount_php = customerPromisedAmount;
    } else if (ptpFlag && (hasCustomerFullBalance || acceptedAgentBalance)) {
        p.ptp_amount_php = conv.amount_due_php;
    } else {
        p.ptp_amount_php = std::nullopt;
    }
    p.ptp_deadline = ptpFlag ? effectiveDeadline : std::nullopt;
    p.candidate_ptp_deadline = effectiveDeadline;
    p.ptp_method = ptpFlag ? paymentMethod : std::nullopt;
    p.promise_strength = customerPromiseStrength;
    if (evidence.empty() && ptpFlag) {
        evidence = collectEvidence(customerSegs,
                                   {"yes",   "okay",   "sige",    "opo",   "oo",    "today",
                                    "ngayon", "tomorrow", "bukas", "november", "gcash", "bayaran",
                                    "babayaran", "magbabayad"});
    }
    if (evidence.empty() && ptpFlag) {
        for (auto* s : ptpCustomerSegs) {
            if (!s)
                continue;
            if (isDebtDueDateContext(s->normalized_text) && !hasConcretePtpCue(s->normalized_text))
                continue;
            auto d = extractDatePhrase(s->normalized_text);
            const bool deadlineMatch = effectiveDeadline && d && *d == *effectiveDeadline;
            if (deadlineMatch || hasConcretePtpCue(s->normalized_text) ||
                isPaymentCommitmentSegment(s->normalized_text) || inferPaymentMethod(s->normalized_text)) {
                evidence.push_back(s->raw_text);
                break;
            }
        }
    }
    // A full-balance agreement can use terms outside the keyword evidence lists.
    if (ptpFlag && evidence.empty() && !customerSegs.empty())
        evidence.push_back(customerSegs.back()->raw_text);
    p.evidence = evidence;
    return p;
}

PtpLabel detectPtp(const NormalizedCall& nc) {
    auto p = detectPtpTerms(nc);
    p.ptp_confidence = scorePtpConfidence(p, extractBorrowerSignals(nc.segments));
    return p;
}

WillingnessLabel detectWillingness(const NormalizedCall& nc, bool confirmedPtp) {
    auto [score, evidence] = scoreWillingness(nc.segments, nc.conversation_features, confirmedPtp);
    auto intent = paymentIntentEvidence(nc.segments);
    WillingnessLabel w;
    w.willingness_score = score;
    w.explicit_payment_intent = !intent.empty();
    w.key_evidence = intent.empty() ? std::move(evidence) : std::move(intent);
    return w;
}

} // namespace vr
