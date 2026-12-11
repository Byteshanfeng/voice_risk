#include "rule_engine_internal.h"
#include "normalizer.h"
#include <algorithm>
#include <cctype>
#include <regex>
#include <sstream>
#include <unordered_set>

namespace vr {

using namespace rule_engine_internal;
std::string rule_engine_internal::toLowerAsciiSafe(const std::string& s) {
    std::string r = s;
    std::transform(r.begin(), r.end(), r.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return r;
}

bool rule_engine_internal::hasWholeWordIn(const std::string& text, const std::string& kw) {
    if (kw.empty() || text.empty())
        return false;
    const std::string lowerText = toLowerAsciiSafe(text);
    const std::string lowerKw = toLowerAsciiSafe(kw);
    auto isWordChar = [](unsigned char ch) { return std::isalnum(ch) || ch == '_'; };
    const bool checkLeft = isWordChar(static_cast<unsigned char>(lowerKw.front()));
    const bool checkRight = isWordChar(static_cast<unsigned char>(lowerKw.back()));
    size_t pos = lowerText.find(lowerKw);
    while (pos != std::string::npos) {
        bool leftOk = !checkLeft || pos == 0 || !isWordChar(static_cast<unsigned char>(lowerText[pos - 1]));
        size_t endPos = pos + lowerKw.size();
        bool rightOk = !checkRight || endPos >= lowerText.size() ||
                       !isWordChar(static_cast<unsigned char>(lowerText[endPos]));
        if (leftOk && rightOk)
            return true;
        pos = lowerText.find(lowerKw, pos + 1);
    }
    return false;
}

// Mask only narrow polite/navigation ASR typos, preserving independent insults.
static std::string withoutConfirmationTypo(const std::string& text) {
    static const std::regex tangaPoBa(R"(\btanga\s+po\s+ba\b)",
                                      std::regex::icase | std::regex::optimize);
    static const std::regex noTangaQuestion(R"(\bno\??\s+tanga\?)",
                                            std::regex::icase | std::regex::optimize);
    static const std::regex putaNavigation(R"(\bputa\s+(tayo|kayo)\b)",
                                           std::regex::icase | std::regex::optimize);
    auto out = std::regex_replace(text, tangaPoBa, "tama po ba");
    out = std::regex_replace(out, noTangaQuestion, "no? tama?");
    return std::regex_replace(out, putaNavigation, "punta $1");
}

std::string rule_engine_internal::withoutPolicePleaseTypo(const std::string& text) {
    static const std::regex typo(
        R"(\bpolice\s*,?\s+paki(?:[- ](?:sagot|confirm|answer|pay|settle|call))?\b|\bpolice\s+(?:confirm|answer|pay|settle|call|be\s+at\s+your\s+service|be\s+advised)\b|\bprivacy[,\s]+police\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex settled(R"(\bpolice\s+settled\s+(?:(?:yung|ang|the)\s+)?account\b)",
                                     std::regex::icase | std::regex::optimize);
    return std::regex_replace(std::regex_replace(text, typo, "please"), settled, "fully settled account");
}

static bool hasNegatedComplianceContext(const std::string& lowerText, size_t hitPos, const std::string& keyword) {
    // Scope explicit reassurances to this occurrence, ending at the keyword.
    // Do not let one disclaimer exempt a later independent threat in the turn.
    const auto sentenceEnd = lowerText.find_last_of(".!?;\n", hitPos);
    const size_t clauseStart = sentenceEnd == std::string::npos ? 0 : sentenceEnd + 1;
    const auto clausePrefix = lowerText.substr(clauseStart, hitPos - clauseStart);
    static const std::regex deniedCase(
        R"(\b(?:hindi|no)\s+ko\s+(?:po\s+)?sinasabi(?:ng)?\s*$)", std::regex::optimize);
    static const std::regex deniedFacebook(
        R"(\b(?:wala\s+(?:po(?:ng)?\s+)?(?:official\s+)?|(?:hindi|no)\s+(?:po\s+)?kami\s+(?:nagpopost|nagpo-post|nagpo post)\s+sa\s+)$)",
        std::regex::optimize);
    static const std::regex deniedSocialMedia(
        R"(\b(?:wala\s+(?:po\s+)?kami\s+(?:any\s+)?)$)", std::regex::optimize);
    static const std::regex privateRecording(R"(\bnot\s+for\s+use\s*$)", std::regex::optimize);
    if ((keyword == "may kaso na" && std::regex_search(clausePrefix, deniedCase)) ||
        (keyword == "facebook" && std::regex_search(clausePrefix, deniedFacebook)) ||
        (keyword == "social media" && std::regex_search(clausePrefix, deniedSocialMedia)) ||
        (keyword == "in public" && std::regex_search(clausePrefix, privateRecording)))
        return true;
    const size_t winStart = (hitPos >= 24) ? (hitPos - 24) : 0;
    const size_t prefixStart = std::max(winStart, clauseStart);
    const std::string prefix = lowerText.substr(prefixStart, hitPos - prefixStart);
    static const std::vector<std::string> kNegMarkers = {
        "will not", "won't", "never", "do not", "don't", "hindi kami",
    };
    for (const auto& neg : kNegMarkers) {
        if (prefix.find(neg) != std::string::npos)
            return true;
    }
    return false;
}

static const std::unordered_set<std::string>& wholeWordShortAsciiKeywords() {
    static const std::unordered_set<std::string> kSet = {
        "puta", "kill", "nbi", "public", "oo", "try", "apo", "yes", "wala",
        "gago", "ulol", "bobo", "tanga", "hiya", "loser",
    };
    return kSet;
}

bool rule_engine_internal::keywordMatchesTextView(const std::string& lowerText, const std::string& kw,
                                   bool applyNegationWindow) {
    if (kw.empty() || lowerText.empty())
        return false;
    auto isWordChar = [](unsigned char ch) { return std::isalnum(ch) || ch == '_'; };
    const bool needBoundary = wholeWordShortAsciiKeywords().count(kw) > 0;
    const bool checkLeft = needBoundary && isWordChar(static_cast<unsigned char>(kw.front()));
    const bool checkRight = needBoundary && isWordChar(static_cast<unsigned char>(kw.back()));
    size_t pos = lowerText.find(kw);
    while (pos != std::string::npos) {
        bool leftOk = !checkLeft || pos == 0 || !isWordChar(static_cast<unsigned char>(lowerText[pos - 1]));
        size_t endPos = pos + kw.size();
        bool rightOk = !checkRight || endPos >= lowerText.size() ||
                       !isWordChar(static_cast<unsigned char>(lowerText[endPos]));
        if (leftOk && rightOk) {
            if (!applyNegationWindow || !hasNegatedComplianceContext(lowerText, pos, kw))
                return true;
        }
        pos = lowerText.find(kw, pos + 1);
    }
    return false;
}

std::vector<std::string> rule_engine_internal::extractFilteredHits(const AhoCorasick& ac, const std::string& normalizedInput,
                                                    const std::string& rawInput,
                                                    bool applyNegationWindow) {
    const auto rawText = applyNegationWindow ? withoutConfirmationTypo(rawInput) : rawInput;
    // Normalization removes "ba". Rebuild that view from the narrowly corrected
    // raw text, rather than exempting every "tanga po" occurrence in the turn.
    const auto normText = applyNegationWindow && rawText != rawInput ? normalizeText(rawText)
        : applyNegationWindow ? withoutConfirmationTypo(normalizedInput) : normalizedInput;
    std::vector<std::string> rawHits = ac.extract(normText);
    if (!rawText.empty() && rawText != normText) {
        auto extra = ac.extract(rawText);
        rawHits.insert(rawHits.end(), extra.begin(), extra.end());
    }
    if (rawHits.empty())
        return {};
    std::sort(rawHits.begin(), rawHits.end());
    rawHits.erase(std::unique(rawHits.begin(), rawHits.end()), rawHits.end());

    const std::string normLower = toLowerAsciiSafe(normText);
    const std::string rawLower = rawText.empty() ? std::string() : toLowerAsciiSafe(rawText);
    std::vector<std::string> filtered;
    for (const auto& kw : rawHits) {
        if (keywordMatchesTextView(normLower, kw, applyNegationWindow) ||
            (!rawLower.empty() && keywordMatchesTextView(rawLower, kw, applyNegationWindow))) {
            filtered.push_back(kw);
        }
    }
    return filtered;
}

// ── C++ 规则引擎使用的关键词列表 ─────────────────────────────────

static const std::vector<std::string> kPositiveWillingness = {
    "yes",
    "okay",
    "thank you",
    "i understand",
    "today",
    "tomorrow",
    "later",
    "november",
    "babayaran",
    "settle",
    "sure",
    "of course",
    "will do",
    // 确认和承诺短语
    "opo",
    "alam ko",
    "pag-iipunan",
    "ipon",
    "ipunan",
    "magbabayad",
    "babayaran ko",
    "ako po",
    "pag-ipunan",
    "ipunan ko",
    "magbabayad ako",
    "pag-iisipan",
    "susubukan",
    "titingnan",
};
static const std::vector<std::string> kNegativeWillingness = {
    // 归一化后：hindi→no（如 "hindi ko" → "no ko"），wala 保持不变
    // 使用 "no ko" / "no po" 以避免子串匹配 "ano"、"ino"、"connection"
    "no ko",
    "no po ko",
    "no na",
    "not able to pay",
    "can't pay",
    "cannot pay",
    "no money",
    "wala",
    // 经归一化后保留的他加禄语拒绝词
    "ayoko",
    "ayaw",
    "tigilan",
    "tumigil",
    "huwag",
    "hndi",
    // 宿务语/伊洛卡诺语拒绝词
    "dili",
    "dili jud",
    "dili gyud",
    "saan",
    "saan met",
    "awan",
    // 英语软拒绝/不确定性
    // 注意："siguro"/"baka" 归一化为 "maybe"——不确定性，非硬拒绝
    // "maybe" 已从此处移除；保留 "try" 因为在菲律宾语境中它是更柔和的拒绝
    "try",
    "later lang",
    "nasira",
    "mabuksan",
    "mahina yung connection",
    // 显式英语拒绝信号
    "never",
    "not gonna",
    "will not",
    "won't pay",
    "stop calling",
    "tumigil na",
    "no i can't",
    "i can't",
    "i cannot",
    "i'm sorry i can't",
};
static const std::vector<std::string> kThirdParty = {
    "provided nyang contact reference", "provided nyang contact references", "hamag-anak", "kamag-anak",
    "pake-remind si", "paki-remind si",
    "pakisabi kay", "paki-sabi kay", "pakisabi po kay", "contact reference",
    "asawa sa po ng kapatid", "asawa po ng kapatid", "asawa ng kapatid",
    "trusted contact", "contact person ang client", "kapatid mo", "workmate nyo", "katrabaho", "kilala niyo po ba siya", "kilala niyo siya",
    "puwede mo bang i-remind si", "pwede mo bang i-remind si", "i-remind si",
};
static const std::vector<std::string> kThirdPartyReplies = {
    "wala po si papa", "wala po si mama", "wala po si ate", "wala po si kuya", "wala si papa", "wala si mama",
    "hindi po, umalis po siya", "hindi po, malas po siya", "no, umalis siya", "no, malas siya",
    "asabanya", "asawa niya", "sabi niya",
    "not available", "wrong number", "call back", "pakisabi", "this is his wife", "this is her husband",
    "mother speaking", "father speaking", "sister speaking", "brother speaking", "family phone", "shared phone",
    "iba ito", "not me", "not my account", "he is not", "she is not", "not here", "not around", "not home",
    "this is not", "not him", "not her", "kapatip po", "kapatip", "hindi ko po kilala",
    "no ko kilala", "no ko kailala", "no ko kailalan", "sasabihan ko", "sa sabihan ko",
    "sabihan ko nalang", "sabihan ko na lang", "nasa talabaho", "sa talabaho",
};
static const std::vector<std::string> kVoicemail = {
    "voicemail", "leave a message", "after the tone", "mailbox", "voice mail", "at the tone", "at the town",
    "forwarded to voicemail", "record your name and reason for calling", "ai assistant recording this call",
    "person you're trying to reach", "person you are trying to reach", "person you're calling is busy",
    "i'll let them know you called", "talking, you may hang up", "please record your message",
    "finished recording, you may hang up", "not available to answer the phone right now",
};
static const std::vector<std::string> kEmptyNumber = {
    "cannot be reached",
    "not in service",
    "number is invalid",
    "number is unavailable",
    "subscriber cannot be reached",
    "out of coverage area",
    "line is busy", "numerong inyong tinatawagan ay hindi", "numerong iyong tinatawagan ay hindi",
    "number you dialed is not", "number you have dialed is not",
};
static const std::vector<std::string> kDistress = {
    "harvest",
    "nasira",
    "not able to pay",
    "no money",
    "broke",
    "no work",
    "lost my job",
    "no income",
    "can't afford",
    "nothing left",
    "family is sick",
    "hospitalized",
    "funeral",
    "emergency",
    "walang pambayad",
    "wala pa akong pera",
    "wala akong pera",
    "wala talagang pera",
    "walang trabaho",
    "nawalan ng trabaho",
    "na-retrench",
    "patay ang negosyo",
    "walang income",
    "hirap",
    "super hirap",
    "kahirapan",
    "sakit",
    "ospital",
    "libing",
    "kamatayan",
    "ubos na",
    "wala na talaga",
    "wala nang natira",
    // 宿务语/伊洛卡诺语痛苦表达
    "wala na jud",
    "wala koy kwarta",
    "kapoy na",
    "gutom na",
    "sakit kaayo",
    "awan ti kwartak",
    "awan ti trabahok",
    "nasakitak",
    "naospital",
};
static const std::vector<std::string> kHighRiskCompliance = {
    "blacklist", "blacklisted", "kitlak kiss", "i-endoso na ito sa legal",
    "ma-endorse na kayo sa legal", "account sa legal team", "doon sa legal team", "matawagan ang contact person", "threat",
                                                             "barangay",
                                                             "facebook",
                                                             "ipapahiya",
                                                             "kulong",
                                                             "demanda",
                                                             "patayin",
                                                             "mamatay",
                                                             "sasaktan",
                                                             "bugbog",
                                                             "papatayin",
                                                             "papatay",
                                                             "putangina",
                                                             "puta",
                                                             "tangina",
                                                             "gago",
                                                             "ulol",
                                                             "tarantado",
                                                             "hayop ka",
                                                             "bobo",
                                                             "social media",
                                                             "ipopost",
                                                             "shame",
                                                             "skandal",
                                                             "scandal",
                                                             "family will know",
                                                             "relative will know",
                                                             "tatawagan lahat",
                                                             "idadamay"};
static const std::vector<std::string> kMediumRiskCompliance = {"last warning",
                                                               "huling babala",
                                                               "pay now",
                                                               "settle now",
                                                               "we will call you again and again",
                                                               "we will not stop calling",
                                                               "hindi kami titigil",
                                                               "deadline today",
                                                               "cut off today",
                                                               "today lang",
                                                               "remit now",
                                                               "pay it now",
                                                               "emergency payment",
                                                               "no more extension",
                                                               "final notice",
                                                               "field visit",
                                                               "pupuntahan ka",
                                                               "bisitahin",
                                                               "pauwi na"};
const std::vector<std::string> rule_engine_internal::kMediumContextual = {
    "asap",          "pay today",         "settle today", "bayad na ngayon",
    "bayaran mo na", "tatawag ulit kami", "pay now",      "settle now",
};
const std::vector<std::string> rule_engine_internal::kMediumPressureQualifiers = {
    "last warning",
    "huling babala",
    "we will call you again and again",
    "we will not stop calling",
    "hindi kami titigil",
    "cut off today",
    "must pay",
    "things will get worse",
    "or else",
};
static const std::vector<std::string> kConnectionIssue = {
    "can't hear",         "cannot hear",           "sorry i can't hear", "mahina yung connection",
    "di ko maintindihan", "hindi ko maintindihan", "can't understand",   "cannot understand",
    "call you again",     "call you back",
};
static const std::vector<std::string> kContactBusinessResponse = {
    "pay",
    "bayad",
    "babayaran",
    "settle",
    "tomorrow",
    "today",
    "november",
    "salary",
    "sweldo",
    "sahod",
    "gcash", "maya",
    "nasira",
    "reason",
    "because",
    // 实质性借款人回复是有效的联系证据，即使
    // 是拒绝或痛苦表达，因为它们证明了实时双向
    // 催收交互，而非语音信箱/第三方转达。
    "wala akong pera",
    "no money",
    "can't pay",
    "cannot pay",
    "not able to pay",
    "wala",
    "hindi ko kaya",
    "no ko kaya",
    "ayoko",
    "never",
    "stop calling",
    "wag mo na akong tawagan",
    "huwag na kayong tumawag",
    "utang",
    "pag-iipunan",
    "ipunan",
    "makapagbayad",
    "next week",
    "wag",
    "tawagan",
    "kill you",
    "i will kill",
    "putang",
    "tangina",
};
static const std::vector<std::string> kCustomerAgentScriptLeak = {
    "submit ng ticket",
    "via gcash app",
    "help sa sidebar",
    "we will wait for the payment",
    "hintayin namin",
    "kintayin namin",
    "kung wala pong nareceive",
    "tawagan nalang namin",
    "thank you for taking my call",
};
static const std::vector<std::string> kFullBalance = {
    "full balance", "total balance", "outstanding balance", "remaining balance", "dues",
};
const std::vector<std::string> rule_engine_internal::kVagueDeadlines = {
    "later", "soon", "maybe", "next week", "next_week", "unspecified", "unknown",
};

// ── PRD 合规标签关键词 (A01-A10) ──────────────────────────────────
static const std::vector<std::string> kA01Threat = {"threat",
                                                    "kill",
                                                    "patayin",
                                                    "mamatay",
                                                    "sasaktan",
                                                    "bugbog",
                                                    "papatayin",
                                                    "papatay",
                                                    "mapapatay",
                                                    "murder",
                                                    "death threat",
                                                    "i will hurt you",
                                                    "i will destroy you",
                                                    "masisira buhay mo",
                                                    "watch your back",
                                                    "mag-ingat ka"};
static const std::vector<std::string> kA02Profanity = {
    "putangina", "puta", "tangina", "gago",   "ulol",      "tarantado",   "hayop ka", "bobo",
    "tanga",     "leche", "pesteng yawa", "animal ka", "walang hiya", "punyeta",  "bwisit"};
static const std::vector<std::string> kA03ThirdPartyDisclosure = {
    "matawagan ang contact person",
    "your friend owes",  "family member owes", "your husband owes",       "your wife owes",
    "your mother owes",  "your father owes",   "tell your friend to pay", "utang ng kaibigan mo",
    "utang ng asawa mo", "utang ng nanay mo",  "everyone will know",      "lahat ng tao malalaman",
    "ipapakalat namin"};
static const std::vector<std::string> kA04FakeLegal = {
    "blacklist", "blacklisted", "kitlak kiss", "i-endoso na ito sa legal",
    "ma-endorse na kayo sa legal", "account sa legal team", "doon sa legal team", "warrant",
                                                       "arrest",
                                                       "court order",
                                                       "police",
                                                       "nbi",
                                                       "barangay",
                                                       "kulong",
                                                       "demanda",
                                                       "kaso sa korte",
                                                       "magsampa ng kaso",
                                                       "file a kaso",
                                                       "sasampahan ng kaso",
                                                       "kakasuhan",
                                                       "subpoena",
                                                       "magpapadala ng pulis",
                                                       "pupuntahan ka ng pulis",
                                                       "ipapakulong kita"};
static const std::vector<std::string> kA09UnauthorizedFees = {
    "penalty fee",     "processing fee", "collection fee", "surcharge",   "additional charge",
    "dagdag na bayad", "multa",          "penalty charge", "service fee", "handling fee"};
// BSP-012: 歧视性语言（BSP Circular 1133 §12）
static const std::vector<std::string> kA12Discriminatory = {"because you are poor",
                                                            "mahirap ka kasi",
                                                            "uneducated",
                                                            "walang pinag-aralan",
                                                            "your kind",
                                                            "mga katulad mo",
                                                            "hindi kayo karapat-dapat",
                                                            "pangit kayong lahat",
                                                            "probinsyano",
                                                            "probinsyana",
                                                            "mga dukha",
                                                            "mga hamak",
                                                            "basura kayo",
                                                            "wala kayong kwenta"};

// ── 类别 B：借款人风险标签 ──────────────────────────────────────────
static const std::vector<std::string> kB01AntiCollection = {"i know my rights",
                                                            "i will file a complaint",
                                                            "bsp circular",
                                                            "data privacy act",
                                                            "ra 10173",
                                                            "i will report you to bsp",
                                                            "consumer protection",
                                                            "legal action",
                                                            "my lawyer",
                                                            "attorney",
                                                            "demand letter",
                                                            "i am recording this",
                                                            "alam ko ang karapatan ko",
                                                            "ireklamo ko kayo",
                                                            "idemanda ko kayo"};
static const std::vector<std::string> kB05RefusalNoReason = {
    "i won't pay", "i will not pay", "hindi ako magbabayad", "ayoko magbayad",
    "never",       "forget it",      "walang bayaran",       "di ko problema"};
static const std::vector<std::string> kB06DisputeDebt = {
    "not my debt",     "already paid",    "wrong amount", "hindi ko utang",
    "bayad na ako",    "mali ang amount", "hindi tama",   "i already settled",
    "nabayaran ko na", "wrong account",   "hindi ako"};
static const std::vector<std::string> kB07Bankruptcy = {
    "no money", "lost my job",     "no work",        "hospital",           "sakit",
    "ospital",  "wala akong pera", "walang trabaho", "nawalan ng trabaho", "na-retrench",
    "bankrupt", "walang income",   "hirap",          "super hirap",        "emergency",
    "funeral",  "libing",          "kamatayan",      "pamilya ko",         "anak ko"};

// 缓存的处理器（启动时构建一次）
const AhoCorasick rule_engine_internal::kAcPositiveWillingness = makeAC(kPositiveWillingness);
const AhoCorasick rule_engine_internal::kAcNegativeWillingness = makeAC(kNegativeWillingness);
const AhoCorasick rule_engine_internal::kAcThirdParty = makeAC(kThirdParty);
const AhoCorasick rule_engine_internal::thirdPartyReplies = makeAC(kThirdPartyReplies);
const AhoCorasick rule_engine_internal::kAcVoicemail = makeAC(kVoicemail);
const AhoCorasick rule_engine_internal::kAcEmptyNumber = makeAC(kEmptyNumber);
const AhoCorasick rule_engine_internal::kAcDistress = makeAC(kDistress);
const AhoCorasick rule_engine_internal::kAcHighRisk = makeAC(kHighRiskCompliance);
const AhoCorasick rule_engine_internal::kAcMediumRisk = makeAC(kMediumRiskCompliance);
const AhoCorasick rule_engine_internal::kAcConnectionIssue = makeAC(kConnectionIssue);
const AhoCorasick rule_engine_internal::kAcContactBizResponse = makeAC(kContactBusinessResponse);
const AhoCorasick rule_engine_internal::kAcScriptLeak = makeAC(kCustomerAgentScriptLeak);
const AhoCorasick rule_engine_internal::kAcFullBalance = makeAC(kFullBalance);
const AhoCorasick rule_engine_internal::kAcA01Threat = makeAC(kA01Threat);
const AhoCorasick rule_engine_internal::kAcA02Profanity = makeAC(kA02Profanity);
const AhoCorasick rule_engine_internal::kAcA03ThirdPartyDisc = makeAC(kA03ThirdPartyDisclosure);
const AhoCorasick rule_engine_internal::kAcA04FakeLegal = makeAC(kA04FakeLegal);
const AhoCorasick rule_engine_internal::kAcA09UnauthorizedFees = makeAC(kA09UnauthorizedFees);
const AhoCorasick rule_engine_internal::kAcA12Discriminatory = makeAC(kA12Discriminatory);
static const AhoCorasick kAcB01AntiCollection = makeAC(kB01AntiCollection);
static const AhoCorasick kAcB05RefusalNoReason = makeAC(kB05RefusalNoReason);
static const AhoCorasick kAcB06DisputeDebt = makeAC(kB06DisputeDebt);
static const AhoCorasick kAcB07Bankruptcy = makeAC(kB07Bankruptcy);
// ── 辅助函数 ───────────────────────────────────────────────────────────────────

std::vector<const Segment*> rule_engine_internal::filterCustomer(const std::vector<Segment>& segs) {
    std::vector<const Segment*> out;
    for (auto& s : segs)
        if (s.speaker_role == "customer")
            out.push_back(&s);
    return out;
}

std::string rule_engine_internal::joinNormalized(const std::vector<const Segment*>& segs) {
    std::string out;
    for (auto* s : segs)
        out += s->normalized_text + " ";
    return out;
}

std::string rule_engine_internal::joinRaw(const std::vector<const Segment*>& segs) {
    std::string out;
    for (auto* s : segs)
        out += s->raw_text + " ";
    return out;
}

std::vector<std::string> rule_engine_internal::collectEvidence(const std::vector<const Segment*>& segs,
                                                const std::vector<std::string>& keywords, int limit) {
    AhoCorasick ac = makeAC(keywords);
    std::vector<std::string> ev;
    for (auto* s : segs) {
        if (!extractFilteredHits(ac, s->normalized_text, s->raw_text, false).empty()) {
            ev.push_back(s->raw_text);
            if ((int)ev.size() >= limit)
                break;
        }
    }
    return ev;
}

bool rule_engine_internal::isLikelyAgentScriptLeak(const std::string& text) {
    // BUG-FIX: 使用全局 kAcScriptLeak——之前被重新定义为 static 局部变量，导致重复初始化
    return kAcScriptLeak.hasAny(text);
}

bool rule_engine_internal::isShortAffirmativeEvidence(const std::string& text) {
    if (text.find('?') != std::string::npos)
        return false;
    std::istringstream iss(text);
    int words = 0;
    std::string tok;
    while (iss >> tok)
        ++words;
    if (words > 4)
        return false;
    static const AhoCorasick kAcAffirm = makeAC({
        "yes",
        "oo",
        "opo",
        "apo",
        "okay",
        "sige",
    });
    return kAcAffirm.hasAnyWholeWord(text);
}

int rule_engine_internal::wordCount(const std::string& text) {
    std::istringstream iss(text);
    int words = 0;
    std::string tok;
    while (iss >> tok)
        ++words;
    return words;
}

// Routing measures human interaction, independently of payment-scoring eligibility.
bool rule_engine_internal::isSubstantiveCustomerTurn(const Segment& turn) {
    if (turn.speaker_role != "customer") return false;
    const auto raw = stripWhisperArtifacts(turn.raw_text);
    static const std::regex greeting(
        R"(^[\s.,!?]*(?:(?:hello|hi|yes|okay|ok|oo|opo|apo|sige|um|uh|good morning|good afternoon|good evening)(?: (?:po|ma'?am|sir))?[\s.,!?]*)+$)",
        std::regex::icase);
    return wordCount(normalizeText(raw)) > 0 && !std::regex_match(raw, greeting) &&
           !isIncidentalWillingnessReply(raw);
}

} // namespace vr
