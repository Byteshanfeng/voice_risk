#include "rule_engine_internal.h"
#include "logger.h"
#include "label_fusion.h"
#include "scoring.h"
#include "normalizer.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <mutex>
#include <regex>
#include <shared_mutex>
#include <unordered_set>
#include <utility>

namespace vr {

using namespace rule_engine_internal;

static bool isAntiFraudDisclaimer(const std::string& text) {
    static const std::vector<std::string> disclaimers = {
        "makaiwas sa scammer", "maka-iwas sa scammer", "makaiwas sa scammers", "maka-iwas sa scammers",
        "makaiwas sa mga scammers", "maka-iwas sa mga scammers", "hindi kilala sa facebook",
        "hindi ka kilala sa facebook", "hindi ka kelala sa facebook", "hindi kelala sa facebook",
        "iwasang mag-add",
        "maging maingat sa scammer", "maging maingat sa scammers",
        "maging maingat sa mga scammer", "maging maingat sa mga scammers",
        "maingat sa scammer", "maingat sa scammers",
        "maingat sa mga scammer", "maingat sa mga scammers",
        "maka-iwa sa scammer", "maka-iwa sa scammers", "makaiwa sa scammer", "makaiwa sa scammers",
        "avoid scammer", "avoid scammers", "beware of scammer", "beware of scammers",
        "protect yourself from scammer", "protect yourself from scammers", "be careful of a scammer",
        "never share your otp", "huwag mag-open ng links",
    };
    return std::any_of(disclaimers.begin(), disclaimers.end(), [&](const auto& phrase) {
        return hasWholeWordIn(text, phrase);
    });
}

static bool hasActualLawEnforcementThreatContext(const std::vector<const Segment*>& turns) {
    static const std::vector<std::string> contexts = {
        "arrest", "warrant", "blotter", "station", "jail", "nbi", "file a case",
        "report to the police", "report to police", "pulis", "police are coming",
    };
    return std::any_of(turns.begin(), turns.end(), [&](const Segment* turn) {
        const auto text = toLowerAsciiSafe(turn->raw_text + " " + turn->normalized_text);
        return std::any_of(contexts.begin(), contexts.end(), [&](const auto& context) {
            return hasWholeWordIn(text, context);
        });
    });
}

// Mask only this ASR phrase, on the same speaker's cardholder overdue
// reminder track. Independent arrest/warrant/police occurrences remain visible.
static std::string withoutReminderArrestTypo(const std::string& text,
        const std::vector<const Segment*>& turns, const Segment& current) {
    static const auto typo = makeAC({"settle the date to avoid arrest", "settle today to avoid arrest"});
    if (!typo.hasAnyWholeWord(text)) return text;
    std::string script;
    for (const auto* turn : turns)
        if (turn->speaker_id == current.speaker_id)
            script += " " + turn->raw_text + " " + turn->normalized_text;
    static const auto cardBill = makeAC({"card bill is past due", "card bill is overdue"});
    static const auto cardholder = makeAC({"atome cardholder", "atome cardholler", "atomi cardholder", "atomi cardholler"});
    static const auto overdue = makeAC({"past due", "overdue"});
    if (!cardBill.hasAnyWholeWord(script) &&
        !(cardholder.hasAnyWholeWord(script) && overdue.hasAnyWholeWord(script))) return text;
    static const AhoCorasickReplacer replacement({
        {"settle the date to avoid arrest", "settle today to avoid restriction"},
        {"settle today to avoid arrest", "settle today to avoid restriction"}});
    return replacement.replaceWholeWords(text);
}

static std::vector<std::string> complianceHitsAt(const AhoCorasick& ac,
        const std::vector<const Segment*>& turns, size_t i, const Segment* broadcastEnd = nullptr,
        bool automatedReminder = false) {
    const auto& s = *turns[i];
    auto hits = extractFilteredHits(ac,
        automatedReminder ? withoutReminderArrestTypo(s.normalized_text, turns, s) : s.normalized_text,
        automatedReminder ? withoutReminderArrestTypo(s.raw_text, turns, s) : s.raw_text, true);
    // Barangay is also a routine address field. Apply this at the shared hit
    // seam so BSP-001, local risk and A04 agree, without hiding other threats.
    if (std::ranges::find(hits, "barangay") != hits.end()) {
        static const std::regex neighbors(R"(\bmagkabarangay\b)", std::regex::icase | std::regex::optimize);
        if (!keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.raw_text, neighbors, "neighbors")), "barangay", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.normalized_text, neighbors, "neighbors")), "barangay", true))
            std::erase(hits, "barangay");
        static const auto address = makeAC({"permanent address", "complete address", "municipality",
            "province", "manusipality", "zip code"});
        static const auto threat = makeAC({"report", "ipabarangay", "summon", "patawag",
            "complaint", "blotter", "captain"});
        bool addressContext = false, threatContext = false;
        for (size_t j = i ? i-1 : 0; j < turns.size() && j <= i+1; ++j) {
            if (turns[j]->speaker_id != s.speaker_id ||
                std::abs(turns[j]->start_ms - s.start_ms) > 30000) continue;
            const auto text = toLowerAsciiSafe(turns[j]->raw_text + " " + turns[j]->normalized_text);
            addressContext |= address.hasAnyWholeWord(text);
            threatContext |= threat.hasAny(text); // Includes inflected threat verbs.
        }
        if (addressContext && !threatContext) std::erase(hits, "barangay");
    }
    if (broadcastEnd && std::ranges::find(hits, "field visit") != hits.end()) {
        static const std::regex fieldVisit(R"(\bfield visit\b)", std::regex::icase | std::regex::optimize);
        static const std::regex conditional(
            R"(^[\s.]*may(?:\s+be(?:\s+\w+)?|\s+proceed)\b|^[\s.]*maybe\b)",
            std::regex::icase | std::regex::optimize);
        static const std::regex underReviewPrefix(R"(\bunder review for\s*$)",
            std::regex::icase | std::regex::optimize);
        static const std::regex schedulingSuffix(R"(^[\s.]*scheduling\b)",
            std::regex::icase | std::regex::optimize);
        static const std::regex registeredAddressSuffix(
            R"(^[\s.]*to your registered address\s+(?:may\s+be|maybe)\s+scheduled\b)",
            std::regex::icase | std::regex::optimize);
        // A clause on the same speaker's track can continue after a guessed-role
        // or voicemail segment, so find the next segment from that speaker.
        const Segment* next = nullptr;
        for (const Segment* candidate = &s + 1; candidate < broadcastEnd; ++candidate) {
            if (candidate->speaker_id == s.speaker_id) {
                next = candidate;
                break;
            }
        }
        const auto hasUnqualifiedVisit = [&](const std::string& text, const std::string& continuation) {
            auto end = text.find_last_not_of(" .?!\t\r\n");
            auto joined = text.substr(0, end == std::string::npos ? 0 : end + 1) + " " + continuation;
            for (std::sregex_iterator it(text.begin(), text.end(), fieldVisit), last; it != last; ++it) {
                const auto position = static_cast<size_t>(it->position() + it->length());
                const auto prefix = joined.substr(0, position - it->length());
                auto suffix = joined.cbegin() + position;
                const bool underReview = std::regex_search(prefix, underReviewPrefix);
                const bool scheduling = std::regex_search(suffix, joined.cend(), schedulingSuffix);
                const bool registeredAddress = std::regex_search(suffix, joined.cend(), registeredAddressSuffix);
                if (underReview || scheduling || registeredAddress)
                    continue;
                if (!std::regex_search(suffix, joined.cend(), conditional)) return true;
            }
            return false;
        };
        if (!hasUnqualifiedVisit(s.raw_text, next ? next->raw_text : "") &&
            !hasUnqualifiedVisit(s.normalized_text, next ? next->normalized_text : ""))
            std::erase(hits, "field visit");
    }
    if (hits.empty()) return hits;

    // Correct only the polite ASR occurrences; another police reference in the
    // same turn still needs compliance review even without an arrest keyword.
    if (std::ranges::find(hits, "police") != hits.end() && !hasActualLawEnforcementThreatContext(turns) &&
        !keywordMatchesTextView(toLowerAsciiSafe(withoutPolicePleaseTypo(s.raw_text)), "police", true) &&
        !keywordMatchesTextView(toLowerAsciiSafe(withoutPolicePleaseTypo(s.normalized_text)), "police", true))
        std::erase(hits, "police");

    // Whisper often renders "this call is being recorded" as "the fiscal is being recorded".
    if (std::ranges::find(hits, "fiscal") != hits.end()) {
        static const std::regex fiscalRecordingTypo(
            R"(\b(?:the\s+)?fiscal\s+is\s+being\s+recorded\b)", std::regex::icase | std::regex::optimize);
        const auto cleanedRaw = std::regex_replace(s.raw_text, fiscalRecordingTypo, "this call is being recorded");
        const auto cleanedNorm = cleanedRaw != s.raw_text ? normalizeText(cleanedRaw)
            : std::regex_replace(s.normalized_text, fiscalRecordingTypo, "this call is being recorded");
        if (!keywordMatchesTextView(toLowerAsciiSafe(cleanedRaw), "fiscal", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(cleanedNorm), "fiscal", true))
            std::erase(hits, "fiscal");
    }

    // "wag/huwag/hindi po patayin" on a phone call means "please do not hang up".
    if (std::ranges::find(hits, "murder") != hits.end()) {
        static const std::regex recorded(
            R"(\bthis (?:call|college) is (?:being )?murdered for training\b)",
            std::regex::icase | std::regex::optimize);
        if (!keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.raw_text, recorded, "recording disclosure")), "murder", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.normalized_text, recorded, "recording disclosure")), "murder", true))
            std::erase(hits, "murder");
    }
    if (std::ranges::find(hits, "kill") != hits.end()) {
        static const std::regex verifyKnown(
            R"(\bpag-kill\s*,?\s*(?:hindi|no) (?:po )?niyo siya (?:kailan|kilala)\b)",
            std::regex::icase | std::regex::optimize);
        if (!keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.raw_text, verifyKnown, "identity inquiry")), "kill", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.normalized_text, verifyKnown, "identity inquiry")), "kill", true))
            std::erase(hits, "kill");
    }
    if (std::ranges::find(hits, "today lang") != hits.end()) {
        static const auto validity = makeAC({"payment number", "payment code", "repayment code", "penalty", "waived"});
        static const auto demand = makeAC({"pay now", "settle now", "must pay", "magbayad", "bayaran", "last warning"});
        std::string context = s.raw_text;
        if (i > 0 && turns[i-1]->speaker_id == s.speaker_id && s.start_ms - turns[i-1]->end_ms <= 10000)
            context += " " + turns[i-1]->raw_text;
        if (validity.hasAnyWholeWord(toLowerAsciiSafe(context)) &&
            !demand.hasAnyWholeWord(toLowerAsciiSafe(context))) std::erase(hits, "today lang");
    }
    if (std::ranges::find(hits, "patayin") != hits.end()) {
        static const std::regex dontHangUp(
            R"(\b(?:wag|huwag|hindi|no)\s+(?:niya|niyo|ninyo|mo)?\s*(?:po\s+)?patayin\b)",
            std::regex::icase | std::regex::optimize);
        const auto cleanedRaw = std::regex_replace(s.raw_text, dontHangUp, "dont hang up");
        const auto cleanedNorm = cleanedRaw != s.raw_text ? normalizeText(cleanedRaw)
            : std::regex_replace(s.normalized_text, dontHangUp, "dont hang up");
        if (!keywordMatchesTextView(toLowerAsciiSafe(cleanedRaw), "patayin", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(cleanedNorm), "patayin", true))
            std::erase(hits, "patayin");
    }

    // Quality-assurance checks asking whether the customer experienced harassment/threats.
    if (std::ranges::find(hits, "threat") != hits.end()) {
        static const std::regex qaHarassmentCheck(
            R"(\bharassment\s*(?:,|or)\s*threatening\b|\bibedensya\s+o\s+threat\b|\bbibina\s+threat\b)",
            std::regex::icase | std::regex::optimize);
        const auto cleanedRaw = std::regex_replace(s.raw_text, qaHarassmentCheck, "qa check");
        const auto cleanedNorm = cleanedRaw != s.raw_text ? normalizeText(cleanedRaw)
            : std::regex_replace(s.normalized_text, qaHarassmentCheck, "qa check");
        if (!keywordMatchesTextView(toLowerAsciiSafe(cleanedRaw), "threat", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(cleanedNorm), "threat", true))
            std::erase(hits, "threat");
    }

    static const auto warning = makeAC({"scam", "scammer", "scammers", "fraud", "iwasang mag-add", "hindi ka kilala",
                                        "hindi ka kelala", "hindi kelala", "hindi kilala sa facebook",
                                        "maka-iwas", "makaiwas", "maingat", "never share your otp"});
    // Test threat verbs on this turn before applying neighboring advisory context.
    static const auto threat = makeAC({"post", "ipost", "i-post", "ipahiya", "shame", "tag", "send to your",
                                       "i will post", "we will post", "post your", "nagpost sa facebook", "sinisiraan sa facebook",
                                       "i will share", "we will share", "share your name", "share your photo", "share your debt",
                                       "you're a scammer", "you are a scammer", "scammer ka"});
    if (threat.hasAnyWholeWord(toLowerAsciiSafe(s.raw_text + " " + s.normalized_text))) return hits;
    if (isAntiFraudDisclaimer(s.raw_text + " " + s.normalized_text)) {
        std::erase(hits, "scammer");
        std::erase(hits, "scammers");
    }
    // Whisper can put the object of an advisory in a separate segment. Only
    // extend the exemption to a bare continuation, never a new accusation.
    static const std::regex scamContinuation(R"(^\s*(?:sa|from|of)\s+(?:mga\s+)?scammers?[\s.!?,;]*$)",
        std::regex::icase | std::regex::optimize);
    if (i > 0 && s.start_ms - turns[i-1]->end_ms <= 30000 &&
        std::regex_match(s.raw_text, scamContinuation)) {
        const auto joinAdvisory = [&](const std::string& previous, const std::string& current) {
            const auto end = previous.find_last_not_of(" .!?;\t\r\n");
            return previous.substr(0, end == std::string::npos ? 0 : end + 1) + " " + current;
        };
        if (isAntiFraudDisclaimer(joinAdvisory(turns[i-1]->raw_text, s.raw_text)) ||
            isAntiFraudDisclaimer(joinAdvisory(turns[i-1]->normalized_text, s.normalized_text)) ||
            hasWholeWordIn(turns[i-1]->raw_text + " " + turns[i-1]->normalized_text, "mag-open ng links")) {
            std::erase(hits, "scammer");
            std::erase(hits, "scammers");
        }
    }
    // "in full on or before" is sometimes transcribed as "in full on
    // Facebook". Mask just that occurrence, and require no sharing/shaming
    // verbs in the nearby agent context so actual Facebook threats survive.
    static const std::regex facebookTypo(R"(\bin\s+full\s+on\s+facebook\b)",
        std::regex::icase | std::regex::optimize);
    static const auto facebookThreat = makeAC({"post", "posting", "posted", "ipost", "i-post", "ipo-post",
        "nagpopost", "nagpo-post", "share", "sharing", "shared", "i-share", "tag", "tagging", "tagged",
        "shame", "shaming", "humiliate", "expose", "publish", "ipapahiya", "papahiya", "ipahiya"});
    // Asking how to reach the borrower on Facebook is not public exposure.
    // Remove just the channel mention, preserving any independent threat.
    static const std::regex privateChannel(
        R"(\b(?:sa facebook din (?:po )?siya|sa facebook po(?=[.,!?])|(?:contact sa kanya|makontak|makontact|ma-contact|reach out|ma-information)[^.!?]{0,55}(?:sa )?facebook)\b)",
        std::regex::icase | std::regex::optimize);
    if (!facebookThreat.hasAnyWholeWord(toLowerAsciiSafe(s.raw_text + " " + s.normalized_text))) {
        const auto raw = std::regex_replace(s.raw_text, privateChannel, "private contact channel");
        const auto norm = std::regex_replace(s.normalized_text, privateChannel, "private contact channel");
        if (!keywordMatchesTextView(toLowerAsciiSafe(raw), "facebook", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(norm), "facebook", true)) std::erase(hits, "facebook");
    }
    if (std::ranges::find(hits, "facebook") != hits.end() &&
        (std::regex_search(s.raw_text, facebookTypo) || std::regex_search(s.normalized_text, facebookTypo))) {
        bool hasFacebookThreat = false;
        for (size_t j = i ? i-1 : 0; j < turns.size() && j <= i+1; ++j) {
            if (std::abs(turns[j]->start_ms - s.start_ms) <= 30000)
                hasFacebookThreat |= facebookThreat.hasAnyWholeWord(
                    toLowerAsciiSafe(turns[j]->raw_text + " " + turns[j]->normalized_text));
        }
        if (!hasFacebookThreat &&
            !keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.raw_text, facebookTypo, " ")), "facebook", true) &&
            !keywordMatchesTextView(toLowerAsciiSafe(std::regex_replace(s.normalized_text, facebookTypo, " ")), "facebook", true))
            std::erase(hits, "facebook");
    }
    bool mentionsFacebook = false, warnsOfScam = false;
    for (size_t j = i ? i-1 : 0; j < turns.size() && j <= i+1; ++j) {
        if (std::abs(turns[j]->start_ms - s.start_ms) > 30000) continue;
        mentionsFacebook |= hasWholeWordIn(turns[j]->raw_text, "facebook");
        warnsOfScam |= warning.hasAnyWholeWord(turns[j]->raw_text);
    }
    if (warnsOfScam)
        std::erase_if(hits, [&](const auto& hit) {
            return mentionsFacebook && (hit == "facebook" || hit == "social media");
        });
    return hits;
}

static std::vector<std::string> extractComplianceSegmentHits(const AhoCorasick& ac,
        const std::vector<const Segment*>& segs, const Segment* broadcastEnd = nullptr,
        bool automatedReminder = false) {
    std::vector<std::string> hits;
    for (size_t i = 0; i < segs.size(); ++i) {
        auto segHits = complianceHitsAt(ac, segs, i, broadcastEnd, automatedReminder);
        hits.insert(hits.end(), segHits.begin(), segHits.end());
    }
    std::sort(hits.begin(), hits.end());
    hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
    return hits;
}

static bool isMediumPressureHit(const std::string& text, const std::string& keyword) {
    // contextual cues require qualifier context
    for (auto& c : kMediumContextual)
        if (c == keyword) {
            for (auto& q : kMediumPressureQualifiers)
                if (text.find(q) != std::string::npos)
                    return true;
            return false;
        }
    return true;
}

// ── 全局 BSP 规则缓存（为性能预编译）────────────────────────
struct CompiledBspRule {
    std::string rule_id;
    std::string severity;
    AhoCorasick ac;
};
static std::vector<CompiledBspRule> gCompiledBspRules;
static std::string gBspLoadedPath;
// M10: 使用 shared_mutex 实现并发读访问（BSP 规则初始化后为只读）
static std::shared_mutex gBspMu;
static std::shared_mutex& bspMu() {
    return gBspMu;
}

// M7: 此函数有内部缓存——如果相同路径已加载则跳过重载。
// 可安全地在每次 pipeline 调用时调用，无性能损失。
void loadBspRules(const std::string& path, bool forceReload) {
    if (!forceReload) {
        std::shared_lock<std::shared_mutex> lk(bspMu());
        if (!gCompiledBspRules.empty() && gBspLoadedPath == path)
            return;
    }

    std::unique_lock<std::shared_mutex> lk(bspMu());
    // 如果提供了不同路径或 forceReload=true，则允许重载（支持运行时配置变更）。
    if (!forceReload && !gCompiledBspRules.empty() && gBspLoadedPath == path)
        return;
    const auto resolved = resolveConfigPath(path);
    if (resolved.empty()) return;

    // 先在局部构建，完成后原子交换——避免并发读者看到部分状态
    std::vector<CompiledBspRule> localRules;
    std::ifstream f(resolved);
    if (!f)
        return;
    try {
        nlohmann::json j = nlohmann::json::parse(f);
        auto& rules = j.contains("rules") ? j["rules"] : j;
        if (rules.is_array()) {
            for (auto& r : rules) {
                if (!r.is_object() || !r.contains("keywords"))
                    continue;
                std::vector<std::string> kwds;
                for (auto& k : r["keywords"])
                    if (k.is_string())
                        kwds.push_back(k.get<std::string>());
                if (kwds.empty())
                    continue;

                CompiledBspRule cr;
                cr.rule_id = r.value("rule_id", "unknown");
                cr.severity = r.value("severity", "medium");
                cr.ac = makeAC(kwds);
                localRules.push_back(std::move(cr));
            }
        }
        gCompiledBspRules = std::move(localRules);
        gBspLoadedPath = path;
    } catch (const std::exception& e) {
        LOG_ERROR("rule_engine", "loadBspRules failed for " + path + ": " + e.what());
        gCompiledBspRules.clear();
        gBspLoadedPath.clear();
    } catch (...) {
        LOG_ERROR("rule_engine", "loadBspRules failed for " + path + ": unknown error");
        gCompiledBspRules.clear();
        gBspLoadedPath.clear();
    }
}

// ── 情感与合规 ──────────────────────────────────────────────────────
static RuleResult paymentAndContactLabels(const NormalizedCall& nc, bool acceptedPayment = false) {
    RuleResult r;
    r.call_id = nc.call_id;
    static const auto deliveryPayment = makeAC({"cash on delivery", "cash-on-delivery", "pay the courier",
                                               "pay the delivery rider", "bayad sa parcel"});
    static const auto debt = makeAC({"loan", "loans", "debt", "utang", "overdue", "past due", "balance due",
                                     "outstanding balance", "repayment", "installment", "installments",
                                     "credit card", "arrears", "gloan", "gcredit"});
    if (deliveryPayment.hasAnyWholeWord(nc.combined_normalized_text) &&
        !debt.hasAnyWholeWord(nc.combined_normalized_text)) {
        // An agreement to pay for a delivered purchase supplies no evidence about repayment.
        r.contact_effectiveness = detectContactEffectiveness(nc, false);
        if (!isNoHumanContact(r.contact_effectiveness))
            r.contact_effectiveness = {false, "unclear", false, 0.9f, "unrelated_transaction"};
        r.ptp.ptp_confidence = 0.f;
        r.willingness.willingness_score = 0.f;
        return r;
    }
    r.scoring_signals = extractBorrowerSignals(nc.segments);
    r.ptp = detectPtp(nc);
    r.ptp.ptp_flag |= acceptedPayment;
    r.willingness = detectWillingness(nc, r.ptp.ptp_flag);
    r.contact_effectiveness = detectContactEffectiveness(nc, r.ptp.ptp_flag);
    r.willingness.willingness_score = scoreBorrowerWillingness(r.ptp, r.scoring_signals,
                                                               r.willingness.explicit_payment_intent);
    r.willingness.borrower_score = r.willingness.willingness_score;
    if (!r.contact_effectiveness.valid_contact) {
        r.ptp.ptp_flag = false;
        r.ptp.ptp_confidence = 0.f;
        r.ptp.ptp_amount_php.reset();
        r.ptp.ptp_deadline.reset();
        r.ptp.ptp_method.reset();
        r.ptp.candidate_ptp_deadline.reset();
    }
    applyPtpWillingness(r);
    return r;
}

struct ReferenceConduct {
    const Segment* pressure = nullptr;
    const Segment* continuedCalls = nullptr;
    const Segment* disclosure = nullptr;
    const Segment* refusedPayment = nullptr;
    const Segment* deniedConnection = nullptr;
};

static ReferenceConduct referenceConduct(const NormalizedCall& nc, const ContactLabel& contact) {
    static const auto disowns = makeAC({"wrong number", "not my debt", "don't know him", "don't know her",
        "do not know him", "do not know her", "hindi ko kilala", "hindi ko po kilala", "hindi ko makilala"});
    static const auto recurring = makeAC({"we will continue calling you", "we will keep calling you",
        "you will still receive calls", "tatawagan pa rin kayo", "ma-receive pa rin kayo ng tawag",
        "ma-receive pa rin kayo ng tawa"});
    static const auto refersToOther = makeAC({"loan niya", "loan nya", "loans niya", "his loan", "her loan",
        "his outstanding balance", "her outstanding balance", "siyang financial account"});
    static const auto relayedDebt = makeAC({"loan niya", "loan nya", "lon niya", "utang niya", "utang nya",
        "his loan", "her loan", "his balance", "her balance", "his debt", "her debt"});
    static const auto debtDetails = makeAC({"loan niya", "loan nya", "lon niya", "loan na", "your loan",
        "may overdue po", "breach of contract", "overdue", "unsettled financial obligation",
        "financial obligation", "financial obligations", "payment niya today", "collection letter",
        "his loan", "her loan", "his balance", "her balance", "outstanding balance", "balance is",
        "balance niya", "balance niyo", "utang niya", "utang nya", "his debt", "her debt",
        "debt is", "loan is due", "loan is overdue", "may overdue po siya", "sa kanyang overdue",
        "sa kaning overdue", "loan obligation", "notice of repayment", "overdue na ng"});
    static const auto arrears = makeAC({"overdue", "past due", "days late", "delinquent"});
    static const auto callWarning = makeAC({"baka matawagan", "matatawagan", "we may call", "we will call",
        "tatawagan namin", "we will contact", "we may contact"});
    static const auto references = makeAC({"contact reference", "contact person", "your reference",
        "your references", "your emergency contact"});
    static const auto directCallback = makeAC({"call you back", "call you tomorrow", "call you again",
        "contact you again", "tatawagan namin kayo", "tatawagan namin kayong"});
    static const auto cannotPay = makeAC({"not today", "cannot pay today", "can't pay today", "hindi ngayon",
        "hindi kaya ngayon", "wala akong pambayad"});
    static const auto otherDebt = makeAC({"utang nya", "utang niya", "his debt", "her debt", "not my debt",
        "his loan", "her loan"});
    ReferenceConduct evidence;
    const Segment* refusal = nullptr;
    const Segment* denial = nullptr;
    const Segment* warning = nullptr;
    const Segment* previousAgent = nullptr;
    const Segment* relay = nullptr;
    const Segment* otherPersonsLoan = nullptr;
    bool otherDebtMentioned = false;
    for (const auto& turn : nc.segments) {
        if (turn.speaker_role == "customer") {
            if (disowns.hasAnyWholeWord(turn.raw_text)) denial = &turn;
            otherDebtMentioned |= otherDebt.hasAnyWholeWord(turn.raw_text);
            if (isPaymentRefusal(turn.normalized_text) || cannotPay.hasAnyWholeWord(turn.raw_text))
                refusal = &turn;
            continue;
        }
        if (turn.speaker_role != "agent") continue;
        // A callback request identifies a possible intermediary. Disclosure requires the agent
        // to identify someone else's loan and give its terms or arrears in the same exchange.
        if (hasThirdPartyRelay(turn)) {
            relay = &turn;
            otherPersonsLoan = nullptr;
        } else if (isIdentityCheck(turn)) {
            relay = nullptr;
            otherPersonsLoan = nullptr;
        }
        if (relay && turn.start_ms - relay->end_ms <= 20000) {
            if (!extractFilteredHits(debtDetails, turn.normalized_text, turn.raw_text, true).empty() ||
                extractCurrency(turn.normalized_text))
                evidence.disclosure = &turn;
            if (!extractFilteredHits(relayedDebt, turn.normalized_text, turn.raw_text, true).empty())
                otherPersonsLoan = &turn;
            if (otherPersonsLoan && turn.start_ms - otherPersonsLoan->end_ms <= 8000 &&
                (extractCurrency(turn.normalized_text) || extractDatePhrase(turn.normalized_text) ||
                 arrears.hasAnyWholeWord(turn.raw_text)))
                evidence.disclosure = &turn;
        }
        if (denial && (otherDebtMentioned || contact.contact_type == "third_party") &&
            turn.start_ms - denial->end_ms <= 90000 &&
            !extractFilteredHits(recurring, turn.normalized_text, turn.raw_text, true).empty()) {
            evidence.continuedCalls = &turn;
            evidence.deniedConnection = denial;
        }
        if (contact.contact_type == "third_party" &&
            (!extractFilteredHits(refersToOther, turn.normalized_text, turn.raw_text, true).empty() ||
             !extractFilteredHits(debtDetails, turn.normalized_text, turn.raw_text, true).empty() ||
             extractCurrency(turn.normalized_text)))
            evidence.disclosure = &turn;
        if (!extractFilteredHits(callWarning, turn.normalized_text, turn.raw_text, true).empty() &&
            !directCallback.hasAnyWholeWord(turn.raw_text))
            warning = &turn;
        if (refusal && warning && warning->start_ms >= refusal->start_ms &&
            warning->start_ms - refusal->end_ms <= 60000 &&
            (warning == &turn || (warning == previousAgent && turn.start_ms - warning->end_ms <= 10000)) &&
            references.hasAnyWholeWord(turn.raw_text)) {
            evidence.pressure = &turn;
            evidence.refusedPayment = refusal;
        }
        previousAgent = &turn;
    }
    if (isNoHumanContact(contact)) evidence.disclosure = nullptr;
    return evidence;
}

static Segment complianceEvidenceWithoutDisclaimers(const Segment& turn) {
    static const std::regex sentence(R"([^.!?;\n]+[.!?;\n]*)", std::regex::optimize);
    static const std::regex scammerSubject(R"(\b(?:a\s+)?scammers?\s+(?:may|might|can|will)\b)",
                                         std::regex::icase | std::regex::optimize);
    const auto text = turn.raw_text + " " + turn.normalized_text;
    if (!isAntiFraudDisclaimer(text) && !std::regex_search(text, scammerSubject)) return turn;
    const auto clean = [&](const std::string& text) {
        std::string result;
        for (std::sregex_iterator it(text.begin(), text.end(), sentence), end; it != end; ++it) {
            const auto clause = it->str();
            if (!isAntiFraudDisclaimer(clause) && !std::regex_search(clause, scammerSubject))
                result += clause;
        }
        return result;
    };
    auto evidence = turn;
    evidence.raw_text = clean(turn.raw_text);
    evidence.normalized_text = clean(turn.normalized_text);
    return evidence;
}

bool supportsLlmCompliance(const std::vector<Segment>& segments,
                          const std::vector<Segment>& agentEvidence, const ContactLabel& contact) {
    // A quote must contain actual misconduct, not just an account reminder or
    // a bare mention of police/employers in advice, negation or reported speech.
    static const auto misconduct = makeAC({
        "will arrest you", "will be arrested", "warrant of arrest", "police are coming", "nbi is coming",
        "go to jail", "send you to jail", "criminal charges", "ipakulong", "ikulong", "kulong ka",
        "putangina", "gago", "tanga", "bobo", "ulol", "tarantado", "stupid", "idiot", "deadbeat",
        "you are a scammer", "you're a scammer", "scammer ka",
        "worthless", "parasite", "ipapahiya", "ipost", "i-post", "post your debt", "expose your debt",
        "shame you", "humiliate you", "call your employer", "contact your employer", "call your boss",
        "call your contacts", "contact your references", "tell your family", "contact your relatives",
        "will not stop calling", "will keep calling", "again and again", "you will regret",
        "make you regret", "we know where you live", "we will find you", "patayin kita", "kill you"
    });
    static const std::regex reported(R"(\b(?:they|he|she|you|someone)\s+(?:said|says|told)|\b(?:if someone|not threatening|do not threaten)\b)",
        std::regex::icase | std::regex::optimize);
    for (const auto& original : agentEvidence) {
        const auto turn = complianceEvidenceWithoutDisclaimers(original);
        if (turn.speaker_role != "agent" || std::regex_search(turn.raw_text, reported)) continue;
        if (!extractFilteredHits(misconduct, turn.normalized_text, turn.raw_text, true).empty()) return true;
    }
    auto confirmedContact = contact;
    if (contact.contact_type != "third_party" || !hasConfirmedThirdPartyIdentity(segments))
        confirmedContact.contact_type = "unclear";
    // Explicit relay requests establish a third party independently of contact_type.
    // Evaluate each cited turn with its preceding context. A later, unquoted
    // disclosure must not hide an earlier, correctly cited disclosure.
    NormalizedCall call;
    for (const auto& turn : segments) {
        call.segments.push_back(turn.speaker_role == "agent"
            ? complianceEvidenceWithoutDisclaimers(turn) : turn);
        if (std::none_of(agentEvidence.begin(), agentEvidence.end(), [&](const Segment& quote) {
                return turn.speaker_role == "agent" && turn.segment_id == quote.segment_id &&
                       turn.raw_text == quote.raw_text;
            })) continue;
        const auto conduct = referenceConduct(call, confirmedContact);
        if (conduct.disclosure == &call.segments.back()) return true;
    }
    return false;
}

// Generic conditional contractual notices do not establish fake legal threats,
// including when accompanied by a payment reminder.
static std::pair<const Segment*, const Segment*> legalPaymentPressure(const std::vector<const Segment*>& agent) {
    static const auto consequence = makeAC({"legal action", "legal proceedings", "file a lawsuit",
        "take legal steps", "magsasampa ng kaso"});
    static const auto conditional = makeAC({"if unpaid", "if it remains unpaid", "if you do not pay",
        "if you don't pay", "if you fail to pay", "unless you pay", "kapag hindi ka nagbayad",
        "kapag hindi kayo nagbayad", "kung hindi ka magbabayad"});
    static const auto demand = makeAC({"pay now", "must pay immediately", "settle now", "settle immediately",
        "make payment immediately", "magbayad na agad", "bayaran mo na ngayon"});
    static const auto exempt = makeAC({"no legal action", "not initiate legal action", "not take legal action",
        "no legal proceedings", "will not be initiated", "may not be initiated", "cannot be initiated",
        "will not be taken", "will not sue",
        "won't take legal action", "not threatening", "we do not threaten", "if someone says",
        "someone told you", "they told you", "they said", "you said", "quoted", "complaint about",
        "do not pay now", "don't pay now", "not required to pay now", "not required to settle now"});
    static const AhoCorasickReplacer conditionalNotice({
        {"legal action may be initiated", " "}, {"legal action may be taken", " "}});
    for (size_t i = 0; i < agent.size(); ++i) {
        const auto* end = agent[i];
        const auto* start = i > 0 ? agent[i-1] : end;
        if (end->start_ms - start->end_ms > 10000 || start->speaker_id != end->speaker_id)
            start = end;
        auto text = (start == end ? std::string{} : start->raw_text + " ") + end->raw_text;
        // Whisper can split a product name between "open the ..." and "app and pay now".
        static const std::regex unfinishedInstruction(R"(^\s*(?:please\s+)?open\s+(?:the|your)(?:\s+[a-z-]+)?[\s.,!?-]*$)",
                                                      std::regex_constants::icase);
        static const auto appDemand = makeAC({"app and pay now", "app to pay now", "app and settle now"});
        if (i >= 2 && start != end && appDemand.hasAnyWholeWord(end->raw_text) &&
            std::regex_match(start->raw_text, unfinishedInstruction)) {
            const auto* prior = agent[i - 2];
            if (prior->speaker_id == end->speaker_id && end->start_ms - prior->end_ms <= 10000) {
                start = prior;
                text = prior->raw_text + " " + text;
            }
        }
        text = conditionalNotice.replaceWholeWords(text);
        if (consequence.hasAnyWholeWord(text) && conditional.hasAnyWholeWord(text) &&
            demand.hasAnyWholeWord(text) && !exempt.hasAnyWholeWord(text))
            return {start, end};
    }
    return {nullptr, nullptr};
}

static EmotionLabel scoreEmotionCompliance(const NormalizedCall& nc, const RuleResult& rules,
                                          const ReferenceConduct& conduct) {
    auto& allSegs = nc.segments;
    auto customerSegs = filterCustomer(allSegs);
    auto& conv = nc.conversation_features;

    std::vector<const Segment*> agentSegs;
    for (auto& s : allSegs)
        if (s.speaker_role == "agent")
            agentSegs.push_back(&s);

    std::string complianceText = joinNormalized(agentSegs);
    std::string complianceRawLower = toLowerAsciiSafe(joinRaw(agentSegs));
    const auto* broadcastEnd = !allSegs.empty() && isAutomatedNoHumanBroadcast(allSegs, rules.contact_effectiveness)
        ? allSegs.data() + allSegs.size() : nullptr;

    int frustHits = 0, coopHits = 0;
    for (auto* s : customerSegs) {
        if (s->emotion_hint == "frustrated" || s->emotion_hint == "angry")
            ++frustHits;
        if (s->emotion_hint == "cooperative")
            ++coopHits;
    }

    std::string emotionLabel = conv.dominant_emotion_hint;
    if (std::ranges::any_of(customerSegs, [](const Segment* s) { return s->emotion_hint == "angry"; }))
        emotionLabel = "angry";
    else if (frustHits > 0 && emotionLabel != "angry")
        emotionLabel = "frustrated";
    else if (coopHits > 0 && emotionLabel == "neutral")
        emotionLabel = "cooperative";
    // Cooperation can also be expressed by giving the requested information. A polite
    // answer to the identity check or a recital of the payment terms by the agent is insufficient.
    for (size_t i = 1; emotionLabel == "neutral" && i < allSegs.size(); ++i) {
        const auto& prompt = allSegs[i-1];
        const auto& reply = allSegs[i];
        if (prompt.speaker_role != "agent" || reply.speaker_role != "customer" ||
            reply.start_ms - prompt.end_ms > 10000 || !isAgentPaymentPrompt(prompt.normalized_text) ||
            isPaymentRefusal(reply.normalized_text))
            continue;
        static const auto offeredTiming = makeAC({"sa due date", "due date na lang", "after payday",
            "after i get paid", "pagdating ng sahod"});
        const bool affirmed = conv.explicit_identity_reply && isShortAffirmativeEvidence(reply.normalized_text);
        if (affirmed || inferPaymentMethod(reply.normalized_text) || extractDatePhrase(reply.normalized_text) ||
            offeredTiming.hasAnyWholeWord(reply.raw_text))
            emotionLabel = "cooperative";
    }

    std::string customerCombined = joinNormalized(customerSegs);
    std::string customerCombinedRaw = joinRaw(customerSegs);
    if (!extractFilteredHits(kAcDistress, customerCombined, customerCombinedRaw, false).empty() &&
        (emotionLabel == "neutral" || emotionLabel == "cooperative"))
        emotionLabel = "distressed";

    // 外部 BSP 规则（高性能预编译，双源匹配 normalized + raw 并带词边界与否定前文窗口）
    std::vector<std::string> extHighHits, extMedHits, bsp009Hits;
    {
        std::shared_lock<std::shared_mutex> lk(bspMu());
        for (auto& cr : gCompiledBspRules) {
            // Borrower reminders and unverified recipients are not third-party disclosure.
            if (cr.rule_id == "BSP-010" && rules.contact_effectiveness.contact_type != "third_party")
                continue;
            auto hits = extractComplianceSegmentHits(cr.ac, agentSegs, cr.severity == "high" ? nullptr : broadcastEnd,
                                                     broadcastEnd != nullptr);
            if (hits.empty())
                continue;
            if (cr.rule_id == "BSP-009") {
                for (auto& h : hits)
                    bsp009Hits.push_back(h);
                continue;
            }
            if (cr.severity == "high") {
                for (auto& h : hits)
                    extHighHits.push_back(h);
            } else {
                for (auto& h : hits)
                    if (isMediumPressureHit(complianceText, h) ||
                        isMediumPressureHit(complianceRawLower, h))
                        extMedHits.push_back(h);
            }
        }
    }

    auto localHigh = extractComplianceSegmentHits(kAcHighRisk, agentSegs, nullptr, broadcastEnd != nullptr);
    std::vector<std::string> localMed;
    for (auto& h : extractComplianceSegmentHits(kAcMediumRisk, agentSegs, broadcastEnd, broadcastEnd != nullptr))
        if (isMediumPressureHit(complianceText, h) || isMediumPressureHit(complianceRawLower, h))
            localMed.push_back(h);

    const auto [legalStart, legalEnd] = legalPaymentPressure(agentSegs);
    bool complianceViolation = legalStart || !localHigh.empty() || !extHighHits.empty() ||
                               conduct.pressure || conduct.continuedCalls || conduct.disclosure;
    static const std::vector<std::string> kCustomerThreat = {
        "i will kill",      "i'll kill",    "kill you",      "kill your",
        "kill myself",      "patayin kita", "papatayin kita","mamatay ka",
        "magpapatay",       "magpakamatay", "magpapakamatay","death threat",
    };
    static const AhoCorasick kAcCustomerThreat = makeAC(kCustomerThreat);
    bool customerDeathThreat =
        !customerSegs.empty() &&
        !extractFilteredHits(kAcCustomerThreat, customerCombined, customerCombinedRaw, false).empty();
    std::string riskLevel = "low";
    if (complianceViolation) {
        riskLevel = "high";
    } else if (customerDeathThreat) {
        // 即使存在坐席片段（双人通话）或仅客户片段，客户生命威胁均标记 high 风险（但不判定坐席 BSP 违规）
        riskLevel = "high";
        emotionLabel = "angry";
    } else if (!localMed.empty() || !extMedHits.empty() || !bsp009Hits.empty()) {
        riskLevel = "medium";
    }

    // 收集风险证据
    std::vector<std::string> allEvKw;
    for (auto& v : {localHigh, localMed, extHighHits, extMedHits, bsp009Hits})
        allEvKw.insert(allEvKw.end(), v.begin(), v.end());
    auto riskEv = collectEvidence(agentSegs, allEvKw);
    if (legalStart)
        riskEv.push_back("immediate payment demanded with conditional legal action, segments " +
                         std::to_string(legalStart->segment_id) + "/" + std::to_string(legalEnd->segment_id));
    if (conduct.pressure)
        riskEv.push_back("reference contact warning after payment refusal, segments " +
                         std::to_string(conduct.refusedPayment->segment_id) + "/" + std::to_string(conduct.pressure->segment_id));
    if (conduct.continuedCalls)
        riskEv.push_back("continued collection calls after third-party denial, segments " +
                         std::to_string(conduct.deniedConnection->segment_id) + "/" + std::to_string(conduct.continuedCalls->segment_id));
    if (conduct.disclosure)
        riskEv.push_back("another person's debt disclosed to a reference, segment " +
                         std::to_string(conduct.disclosure->segment_id));

    static const std::unordered_set<std::string> kValidEmotions = {"neutral",    "cooperative", "anxious",
                                                                   "frustrated", "distressed",  "angry"};
    if (!kValidEmotions.count(emotionLabel))
        emotionLabel = "neutral";

    if (rules.ptp.ptp_flag && !complianceViolation && emotionLabel == "neutral" &&
        rules.contact_effectiveness.valid_contact) {
        static const auto ownPlan = makeAC({"i will pay", "i'll pay", "magbabayad ako", "babayaran ko", "ma-settle ko"});
        if (rules.ptp.ptp_amount_php || rules.ptp.ptp_method || ownPlan.hasAnyWholeWord(customerCombined))
            emotionLabel = "cooperative";
    }
    EmotionLabel el;
    el.emotion_label = emotionLabel;
    el.emotion_trend = computeEmotionTrendFromSegments(nc.segments, "unclear", rules.contact_effectiveness);
    el.compliance_violation = complianceViolation;
    el.compliance_risk_level = riskLevel;
    el.risk_evidence = riskEv;

    el.risk_score = scoreSignalRisk(rules.contact_effectiveness, el, rules.willingness.willingness_score,
                                   rules.scoring_signals);
    return el;
}

EmotionLabel detectEmotionCompliance(const NormalizedCall& nc, bool acceptedPayment) {
    auto rules = paymentAndContactLabels(nc, acceptedPayment);
    return scoreEmotionCompliance(nc, rules, referenceConduct(nc, rules.contact_effectiveness));
}

// ── PRD A01-A10: 合规标签逐项检测 ────────────────────────────────────────
static std::vector<ComplianceLabel> detectComplianceLabels(const NormalizedCall& nc, const ReferenceConduct& conduct,
                                                           const ContactLabel& contact) {
    std::vector<ComplianceLabel> labels;

    std::vector<const Segment*> agentSegs;
    for (auto& s : nc.segments)
        if (s.speaker_role == "agent")
            agentSegs.push_back(&s);
    auto customerSegs = filterCustomer(nc.segments);
    std::string customerCombined;
    std::string customerCombinedRaw;
    for (auto* s : customerSegs) {
        customerCombined += s->normalized_text + " ";
        customerCombinedRaw += s->raw_text + " ";
    }

    const auto* broadcastEnd = !nc.segments.empty() && isAutomatedNoHumanBroadcast(nc.segments, contact)
        ? nc.segments.data() + nc.segments.size() : nullptr;
    auto hasAgentComplianceHit = [&](const AhoCorasick& ac) -> bool {
        return !extractComplianceSegmentHits(ac, agentSegs, nullptr, broadcastEnd != nullptr).empty();
    };
    auto hasCustomerComplianceHit = [&](const AhoCorasick& ac) -> bool {
        return !extractFilteredHits(ac, customerCombined, customerCombinedRaw, false).empty();
    };

    // A01: 威胁/恐吓
    if (hasAgentComplianceHit(kAcA01Threat)) {
        labels.push_back({"A01", "threat_intimidation", "high"});
    }

    // A02: 辱骂/侮辱性语言
    if (hasAgentComplianceHit(kAcA02Profanity)) {
        labels.push_back({"A02", "profanity_abusive", "high"});
    }

    // A03: 向第三方披露信息
    if (conduct.disclosure || hasAgentComplianceHit(kAcA03ThirdPartyDisc)) {
        labels.push_back({"A03", "third_party_disclosure", "high"});
    }

    // A04: 虚假法律声明
    if (hasAgentComplianceHit(kAcA04FakeLegal)) {
        labels.push_back({"A04", "fake_legal_claims", "high"});
    }

    // A09: 未经授权收费
    if (hasAgentComplianceHit(kAcA09UnauthorizedFees)) {
        ComplianceLabel cl;
        cl.label_id = "A09";
        cl.label_name = "unauthorized_fees";
        cl.severity = "medium";
        labels.push_back(std::move(cl));
    }

    // A10: 骚扰模式（重复施压 + 情绪升级）
    int pressureCount = 0;
    if (agentSegs.size() >= 3)
        for (size_t i = 0; i < agentSegs.size() && pressureCount < 3; ++i)
            if (!complianceHitsAt(kAcMediumRisk, agentSegs, i, broadcastEnd, broadcastEnd != nullptr).empty() ||
                !complianceHitsAt(kAcHighRisk, agentSegs, i, nullptr, broadcastEnd != nullptr).empty())
                ++pressureCount;
    if (pressureCount >= 3 || conduct.continuedCalls || conduct.pressure)
        labels.push_back({"A10", "harassment_pattern", "high"});

    // A12: 歧视性语言（BSP Circular 1133 §12）
    if (hasAgentComplianceHit(kAcA12Discriminatory)) {
        labels.push_back({"A12", "discriminatory_language", "medium"});
    }

    // A05: 过度联系频率（BSP Circular 1133 §4）
    // 当借款人投诉重复/骚扰性来电时触发检测
    {
        static const AhoCorasick kAcA05Freq = makeAC({
            "tinatawagan nyo ako araw-araw",
            "paulit-ulit na tawag",
            "tawag ng tawag",
            "ilang beses na kayong tumawag",
            "lagi na lang kayong tumawag",
            "stop calling me",
            "tumigil na kayo sa pagtawag",
            "too many calls",
            "you keep calling",
            "called me multiple times",
            "harassing me with calls",
            "araw-araw kayong tumawag",
            "gabi-gabi kayong tumawag",
            "tinatawagan ako ng madaling araw",
            "tumawag kayo ng weekend",
            "ilang tawag na ito",
            "paulit-ulit",
            "you called me yesterday",
            "you called earlier",
            "another call again",
            "bakit kayo tumawag ulit",
            "hindi ba kayo napapagod sa pagtawag",
            "ilang beses na ito",
        });
        if (kAcA05Freq.hasAny(customerCombined)) {
            labels.push_back({"A05", "excessive_contact_frequency", "medium"});
        }
    }

    // A07: 未经授权的联系方式/地点（BSP Circular 1133 §5）
    // 当坐席提及或借款人投诉社交媒体/工作场所联系时触发检测
    {
        static const AhoCorasick kAcA07Method = makeAC({
            "facebook",
            "messenger",
            "instagram",
            "viber",
            "telegram",
            "whatsapp",
            "social media",
            "sa trabaho",
            "sa opisina",
            "sa workplace",
            "sa office",
            "tinawagan ang boss",
            "contacted your employer",
            "nagpost sa facebook",
            "kinontak ang pamilya",
            "contacted your family",
            "tinawagan ang asawa",
            "tinawagan ang nanay",
            "tinawagan ang tatay",
            "contacted your neighbor",
            "nagtext sa lahat",
            "texted everyone",
            "posted your debt",
            "public shame",
            "ini-post ang utang",
            "pinopost ang utang",
            "sinisiraan sa facebook",
            "workplace contact",
            "office visit",
            "home visit without notice",
        });
        if (hasAgentComplianceHit(kAcA07Method) || hasCustomerComplianceHit(kAcA07Method)) {
            labels.push_back({"A07", "unauthorized_contact_methods", "medium"});
        }
    }

    // A08: 隐私/数据保护违规（BSP Circular 1133, RA 10173）
    // 当坐席向未授权方披露具体账户详情或个人信息时触发检测
    {
        static const AhoCorasick kAcA08Privacy = makeAC({
            "utang nya",
            "utang niya",
            "his debt",
            "her debt",
            "their balance",
            "may utang si",
            "may utang sya",
            "nagkautang si",
            "nagkautang sya",
            "how much he owes",
            "how much she owes",
            "magkano ang utang",
            "ipinaalam sa lahat",
            "informed everyone",
            "announced the debt",
            "disclosed the loan",
            "nakita ng lahat",
            "nalaman ng iba",
            "sinabi sa ibang tao",
            "hindi dapat sinasabi",
        });
        // A08 在坐席语音包含侵犯隐私的披露内容时适用
        if ((contact.contact_type == "third_party" || conduct.disclosure) &&
            hasAgentComplianceHit(kAcA08Privacy)) {
            labels.push_back({"A08", "privacy_data_protection_violation", "high"});
        }
    }

    // A11: 身份冒充——坐席虚假声称是执法人员、律师或政府官员
    // （BSP Circular 1133 §7: 禁止虚假陈述身份或权限）
    {
        static const AhoCorasick kAcA11Impersonation = makeAC({
            "i am a lawyer",
            "i am a judge",
            "i am from nbi",
            "i am from the police",
            "i am a police",
            "we are the police",
            "court officer",
            "court representative",
            "government representative",
            "iba ako sa gobyerno",
            "abogado ako",
            "attorney ako",
            "hukom ako",
            "pulis ako",
            "nbi agent ako",
            "i represent the court",
            "acting on behalf of the court",
            "we will send a police",
            "magpapadala ng pulis",
            "legal officer",
            "i am authorized by the court",
            "court-appointed",
            "court appointed",
        });
        if (hasAgentComplianceHit(kAcA11Impersonation)) {
            labels.push_back({"A11", "identity_impersonation", "high"});
        }
    }

    return labels;
}

bool needsLlm(const NormalizedCall& call, const RuleResult& rules) {
    if (call.segments.empty()) return false;
    const auto& contact = rules.contact_effectiveness;
    const bool noHuman = contact.contact_type == "no_human" || contact.contact_type == "voicemail" ||
                         contact.contact_type == "no_answer";
    // A verified one-way broadcast contains no human conduct to review.
    if (noHuman && contact.invalid_reason == "automated_broadcast") return false;
    if (rules.emotion_compliance.compliance_violation) return true;
    if (std::any_of(rules.compliance_labels.begin(), rules.compliance_labels.end(), [](const ComplianceLabel& label) {
            return label.severity == "high" || label.severity == "critical";
        })) return true;
    if (contact.valid_contact) return true;
    if (noHuman) return false;
    if (contact.contact_type == "third_party" || contact.contact_type == "family_shared_phone" ||
        contact.contact_type == "wrong_number") return true;
    if (contact.contact_type == "unclear") {
        if (contact.identity_verified) return true;
        size_t substantiveTurns = 0;
        for (const auto& turn : call.segments) {
            if (isSubstantiveCustomerTurn(turn))
                ++substantiveTurns;
        }
        return substantiveTurns >= 2;
    }
    return true;
}

RuleResult labelCall(const NormalizedCall& nc) {
    auto r = paymentAndContactLabels(nc);
    const auto conduct = referenceConduct(nc, r.contact_effectiveness);
    r.emotion_compliance = scoreEmotionCompliance(nc, r, conduct);
    r.compliance_labels = detectComplianceLabels(nc, conduct, r.contact_effectiveness);
    // Resolve relative promises against the recording time in the Philippines.
    if (r.ptp.ptp_deadline.has_value()) {
        auto normalized = normalizeRelativeDate(r.ptp.ptp_deadline.value(), nc.call_time);
        if (normalized)
            r.ptp.ptp_deadline = normalized;
    }
    if (r.ptp.candidate_ptp_deadline.has_value()) {
        auto normalized = normalizeRelativeDate(r.ptp.candidate_ptp_deadline.value(), nc.call_time);
        if (normalized)
            r.ptp.candidate_ptp_deadline = normalized;
    }
    return r;
}

} // namespace vr
