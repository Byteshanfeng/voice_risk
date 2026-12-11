#include "normalizer.h"
#include "aho_corasick.h"
#include "ordered_replacements.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <ctime>
#include <cstdlib>
#include <limits>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vr {

// 文件作用域的正则表达式以保证线程安全（函数局部 static 在 libc++ 上可能不安全）
static const std::regex kWhitespaceRegex(R"(\s+)", std::regex::optimize);

// ── 语言/方言检测（宿务语、伊洛卡诺语、他加禄语）──────────────────────────────
struct LanguageScores {
    int tagalog{0};
    int cebuano{0};
    int ilocano{0};
    int english{0};
};

static void scoreToken(const std::string& word, LanguageScores& scores) {
    // 高辨识度的宿务语标记 — 在 Taglish 中很少出现
    static const std::unordered_set<std::string> kCebuanoExclusive = {
        "dili",  "unsa",  "ngano",     "maayo",    "dako",     "gamay",  "ugma",        "karon",
        "sugod", "balik",     "palihug",  "bitaw",    "gud",    "gyud",        "jud",
        "pod",   "pud",   "kaayo",     "magbayad", "nagbayad", "mahimo", "kinahanglan", "kayat",
        "pwede", "buot",  "atubangan", "sulod",    "gawas",    "dayon",  "dayun",       "adlaw",
        "gabii", "bag-o", "nau",       "pag",      "og",       "ug",
    };
    // 高辨识度的伊洛卡诺语标记（移除高频他加禄词 "saan"，改在短语级匹配 "saan nak"/"saan nga"）
    static const std::unordered_set<std::string> kIlocanoExclusive = {
        "wen",   "apay",    "naimbag", "dakkel",   "bassit", "baro",   "bigat", "rabii",
        "ngarud",        "kuma",  "agyaman", "sika",    "isuna",    "datayo", "dakayo", "isuda", "ngem",
        "ket",           "tapno", "kaasi",   "agbayad", "maki",     "naki",   "awan",   "adda",  "mabalin",
        "kinabanglayan", "ayat",  "ruar",    "uneg",    "sangaili", "baet",   "gapu",   "iti",
    };
    // 高辨识度的他加禄语标记
    static const std::unordered_set<std::string> kTagalogExclusive = {
        "hindi",     "opo",    "ang",   "ng",      "ay",        "at",     "namin",   "natin",   "ninyo",
        "nila",      "pero",   "kasi",  "dahil",   "kapag",     "habang", "kahit",   "bagaman", "ngunit",
        "para",      "upang",  "po",    "ho",      "naman",     "nga",    "lang",    "din",     "rin",
        "mabuti",    "maaari", "meron", "may",     "kailangan", "alam",   "malaman", "sabihin", "tanong",
        "sagot",     "pera",   "araw",  "buwan",   "taon",      "ngayon", "bukas",   "kahapon", "magbabayad",
        "babayaran", "siguro", "baka",  "depende", "pwede",     "sige",   "salamat", "wala",    "gusto",
    };
    // 英语标记
    static const std::unordered_set<std::string> kEnglish = {
        "the",    "is",      "are",     "was",     "were",    "have",     "has",   "had",   "will", "would",
        "can",    "could",   "should",  "may",     "might",   "must",     "shall", "i",     "you",  "he",
        "she",    "we",      "they",    "it",      "my",      "your",     "his",   "her",   "pay",  "paid",
        "settle", "payment", "balance", "overdue", "account", "tomorrow", "today", "later", "now",  "here",
        "there",  "yes",     "okay",    "sorry",   "thank",   "please",   "how",   "what",  "when", "where",
        "why",    "who",     "which",   "because", "but",     "and",      "or",    "if",    "then", "so",
        "not",    "this",    "that",    "about",   "very",    "much",     "also",  "just",  "been",
    };

    // 独占标记获得 3 倍权重，避免共享功能词主导
    if (kCebuanoExclusive.count(word))
        scores.cebuano += 3;
    if (kIlocanoExclusive.count(word))
        scores.ilocano += 3;
    if (kTagalogExclusive.count(word))
        scores.tagalog += 3;
    if (kEnglish.count(word))
        scores.english += 1;
}

// 从文本检测主要语言/方言。返回 BCP-47 标签。
static std::string detectLanguage(const std::string& text) {
    LanguageScores scores;
    std::istringstream iss(text);
    std::string token;
    while (iss >> token) {
        // 去除标点，转小写
        std::string clean;
        for (char c : token) {
            if (!std::ispunct(static_cast<unsigned char>(c)))
                clean += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (clean.size() <= 1)
            continue;
        scoreToken(clean, scores);
    }
    {
        std::string lowerFull;
        lowerFull.reserve(text.size());
        for (unsigned char c : text)
            lowerFull += static_cast<char>(std::tolower(c));
        static const std::regex kIlocanoSaan(R"(\bsaan\s+(?:nak|nga|met)\b)", std::regex::optimize);
        for (std::sregex_iterator it(lowerFull.begin(), lowerFull.end(), kIlocanoSaan), end; it != end; ++it)
            scores.ilocano += 3;
    }

    int cebScore = scores.cebuano;
    int iloScore = scores.ilocano;
    int tglScore = scores.tagalog;

    // 需要明显领先（不仅仅是 +1）以避免共享词导致的误报
    if (cebScore > tglScore + 1 && cebScore > iloScore && cebScore >= 3)
        return "ceb-PH";
    if (iloScore > tglScore + 1 && iloScore > cebScore && iloScore >= 3)
        return "ilo-PH";
    if (scores.english >= 2 && tglScore == 0)
        return "en";
    if (scores.english >= 2 && tglScore >= 3)
        return "tl-en";
    return "tl-PH"; // 默认为他加禄语
}

// ── 宿务语短语/词替换表 ───────────────────────────────────────────────────────
static const OrderedReplacements kCebuanoReplacements = {
    {ReplacementPattern(R"(\bdili\b)", std::regex::icase | std::regex::optimize), "no"},
    {ReplacementPattern(R"(\bunsa\b)", std::regex::icase | std::regex::optimize), "what"},
    {ReplacementPattern(R"(\bngano\b)", std::regex::icase | std::regex::optimize), "why"},
    {ReplacementPattern(R"(\bmaayo\b)", std::regex::icase | std::regex::optimize), "good"},
    {ReplacementPattern(R"(\bdako\b)", std::regex::icase | std::regex::optimize), "big"},
    {ReplacementPattern(R"(\bgamay\b)", std::regex::icase | std::regex::optimize), "small"},
    {ReplacementPattern(R"(\bbag[\-\s]?o\b)", std::regex::icase | std::regex::optimize), "new"},
    {ReplacementPattern(R"(\bdaan\b)", std::regex::icase | std::regex::optimize), "old"},
    {ReplacementPattern(R"(\badlaw\b)", std::regex::icase | std::regex::optimize), "day"},
    {ReplacementPattern(R"(\bgabii\b)", std::regex::icase | std::regex::optimize), "night"},
    {ReplacementPattern(R"(\bugma\b)", std::regex::icase | std::regex::optimize), "tomorrow"},
    {ReplacementPattern(R"(\bkaron\b)", std::regex::icase | std::regex::optimize), "now"},
    {ReplacementPattern(R"(\bhuman\b)", std::regex::icase | std::regex::optimize), "after"},
    {ReplacementPattern(R"(\bsugod\b)", std::regex::icase | std::regex::optimize), "start"},
    {ReplacementPattern(R"(\bbalik\b)", std::regex::icase | std::regex::optimize), "return"},
    {ReplacementPattern(R"(\bkwarta\b)", std::regex::icase | std::regex::optimize), "money"},
    {ReplacementPattern(R"(\bpalihug\b)", std::regex::icase | std::regex::optimize), "please"},
    {ReplacementPattern(R"(\bbitaw\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bgud\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bgyud\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bjud\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bpod\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bpud\b)", std::regex::icase | std::regex::optimize), ""},
    // 注意：\bman\b 已移除 — 范围太广，会匹配 Taglish 中的英语 "man"。
    // 宿务语语气词 "man"（如 "unsa man"）已由周围的词翻译处理。
    {ReplacementPattern(R"(\blagi\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bkaayo\b)", std::regex::icase | std::regex::optimize), "very"},
    {ReplacementPattern(R"(\bnau\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bmagbayad\b)", std::regex::icase | std::regex::optimize), "pay"},
    {ReplacementPattern(R"(\bmobayad\b)", std::regex::icase | std::regex::optimize), "pay"},
    {ReplacementPattern(R"(\bnagbayad\b)", std::regex::icase | std::regex::optimize), "paid"},
    {ReplacementPattern(R"(\bmahimo\b)", std::regex::icase | std::regex::optimize), "can"},
    {ReplacementPattern(R"(\bkinahanglan\b)", std::regex::icase | std::regex::optimize), "need"},
    {ReplacementPattern(R"(\bkayat\b)", std::regex::icase | std::regex::optimize), "want"},
};

// ── 伊洛卡诺语短语/词替换表 ───────────────────────────────────────────────────
static const OrderedReplacements kIlocanoReplacements = {
    {ReplacementPattern(R"(\bsaan\b)", std::regex::icase | std::regex::optimize), "no"},
    {ReplacementPattern(R"(\bano\b)", std::regex::icase | std::regex::optimize), "what"},
    {ReplacementPattern(R"(\bapay\b)", std::regex::icase | std::regex::optimize), "why"},
    {ReplacementPattern(R"(\bnaimbag\b)", std::regex::icase | std::regex::optimize), "good"},
    {ReplacementPattern(R"(\bdakkel\b)", std::regex::icase | std::regex::optimize), "big"},
    {ReplacementPattern(R"(\bbassit\b)", std::regex::icase | std::regex::optimize), "small"},
    {ReplacementPattern(R"(\bbaro\b)", std::regex::icase | std::regex::optimize), "new"},
    {ReplacementPattern(R"(\bdaan\b)", std::regex::icase | std::regex::optimize), "old"},
    {ReplacementPattern(R"(\baldaw\b)", std::regex::icase | std::regex::optimize), "day"},
    {ReplacementPattern(R"(\brabii\b)", std::regex::icase | std::regex::optimize), "night"},
    {ReplacementPattern(R"(\bbigat\b)", std::regex::icase | std::regex::optimize), "tomorrow"},
    {ReplacementPattern(R"(\bagyaman\b)", std::regex::icase | std::regex::optimize), "thank you"},
    {ReplacementPattern(R"(\bngarud\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bkuma\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bkaasi\b)", std::regex::icase | std::regex::optimize), "please"},
    {ReplacementPattern(R"(\bkwarta\b)", std::regex::icase | std::regex::optimize), "money"},
    {ReplacementPattern(R"(\bagbayad\b)", std::regex::icase | std::regex::optimize), "pay"},
    {ReplacementPattern(R"(\bnagbayad\b)", std::regex::icase | std::regex::optimize), "paid"},
    {ReplacementPattern(R"(\bmabalin\b)", std::regex::icase | std::regex::optimize), "can"},
    {ReplacementPattern(R"(\bkinabanglayan\b)", std::regex::icase | std::regex::optimize), "need"},
    {ReplacementPattern(R"(\bkayat\b)", std::regex::icase | std::regex::optimize), "want"},
    {ReplacementPattern(R"(\bngem\b)", std::regex::icase | std::regex::optimize), "but"},
    {ReplacementPattern(R"(\bket\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\btapno\b)", std::regex::icase | std::regex::optimize), "so that"},
    {ReplacementPattern(R"(\bawan\b)", std::regex::icase | std::regex::optimize), "none"},
    {ReplacementPattern(R"(\badda\b)", std::regex::icase | std::regex::optimize), "there is"},
};

struct PaymentChannel {
    const char* name;
    ReplacementPattern spoken;
    PaymentChannel(const char* name, const char* pattern) :
        name(name), spoken(pattern, std::regex::icase | std::regex::optimize) {}
};
static const PaymentChannel paymentChannels[] = {
    {"gcash", R"(\b(?:ggash|pygash|gcashpoban|g[\s-]*cash)\b)"},
    {"maya", R"(\b(?:(?:pay|pi)[\s-]*)?maya\b)"},
    {"bdo", R"(\bb[\s-]*d[\s-]*o\b)"},
    {"bpi", R"(\bb[\s-]*p[\s-]*i\b)"},
    {"palawan_express", R"(\bpala\s*wan(?:[\s_-]*express)?\b)"},
    {"cebuana_lhuillier", R"(\bcebuana(?:[\s_-]*lhuillier)?\b)"},
    {"m_lhuillier", R"(\bm[\s._-]*lhuillier\b)"},
    {"western_union", R"(\bwestern[\s_-]*union\b)"},
    {"unionbank", R"(\bunion[\s_-]*bank\b)"},
    {"metrobank", R"(\bmetro[\s_-]*bank\b)"},
    {"landbank", R"(\bland[\s_-]*bank\b)"},
    {"security_bank", R"(\bsecurity[\s_-]*bank\b)"},
    {"chinabank", R"(\bchina[\s_-]*bank\b)"},
    {"rcbc", R"(\brcbc\b)"},
    {"pnb", R"(\bpnb\b)"},
    {"bayad_center", R"(\bbayad[\s_-]*cent(?:er|re)\b)"},
    {"7_eleven", R"(\b(?:7|seven)[\s_-]*eleven\b)"},
    {"coins_ph", R"(\bcoins[\s._-]*ph\b)"},
    {"shopeepay", R"(\bshopee[\s_-]*pay\b)"},
    {"instapay", R"(\binsta[\s_-]*pay\b)"},
    {"pesonet", R"(\bpeso[\s_-]*net\b)"},
    {"qrph", R"(\bqr[\s_-]*[pb]h\b)"},
    {"bank_transfer", R"(\b(?:bank[\s_-]+transfer|via bank)\b)"},
};

std::optional<std::string> inferPaymentMethod(const std::string& text) {
    for (const auto& channel : paymentChannels)
        if (std::regex_search(text,channel.spoken.regex)) return channel.name;
    static const std::regex app(R"(\bapp\b)",std::regex::icase);
    static const std::regex ticket(R"(\bticket\b)",std::regex::icase);
    if (std::regex_search(text,app)) return "app";
    if (std::regex_search(text,ticket)) return "customer_service";
    return std::nullopt;
}

// These also clean the local transcript excerpts used for evidence.
static const std::regex kPromptEcho(
    R"(\b(?:may\s+natitirang\s+utang(?:\s+po)?\s+si\s+ana\b[^.?!]*|)"
    R"(may\s+natiti(?:r|y)?ang(?:\s+po)?(?:\s+sa\s+(?:ito|lunes|pag[-\w]+))?|)"
    R"(may\s+nati\s+nang\s+magbabayad|opo,\s*ito\s+naman\s+po(?:\s+si\s+juan(?:\s+dela\s+cruz)?)?|)"
    R"(pag-a-(?:bag|sign|pag(?:-a-pag)*|blog|gagay|fek))\b[.?!]*)",
    std::regex::icase | std::regex::optimize);
// Start at a sentence boundary. Searching [^.?!]* from every character is quadratic on long noisy turns.
// Capture the previous sentence's terminator so a genuine question keeps its punctuation.
static const std::regex kVideoSentence(
    R"((^|[.?!])(?:[^.?!]*\b(?:youtube\s+video|second\s+episode)\b[^.?!]*(?:\.\s*may hapag\b)?[.?!]*)+)",
    std::regex::icase | std::regex::optimize);
static const std::regex kVideoOutro(
    R"(\b(?:tomorrow on the gaggy news|(?:and\s+)?thank you for (?:watching|listening)|(?:so[, ]+)?thank you (?:so|very) much for watching(?=\s*(?:[.!?]|$)))\b[.?!]*)",
    std::regex::icase | std::regex::optimize);

std::string stripWhisperArtifacts(const std::string& raw) {
    auto text = std::regex_replace(raw, kVideoSentence, "$1");
    text = std::regex_replace(text, kPromptEcho, "");
    return std::regex_replace(text, kVideoOutro, "");
}

// ── Taglish 短语/词替换表 ─────────────────────────────────────────────────────
// 顺序很重要：多词短语在单个词之前。
static const OrderedReplacements kPhraseReplacements = {
    {kVideoSentence, "$1"}, {kPromptEcho, ""}, {kVideoOutro, ""},
    {ReplacementPattern(R"(\bmay\s+be\b)"), "maybe"},
    {ReplacementPattern(R"(\bayaw\s+mag-?send\b)"), "send failed"},
    {ReplacementPattern(R"(\bg[\s\-]*loan[s]?\b)", std::regex::icase | std::regex::optimize), "gloan"},
    {ReplacementPattern(R"(\bg[\s\-]+loan[\w\-]*\b)", std::regex::icase | std::regex::optimize), "gloan"},
    // ── Whisper 对菲律宾语支付动词的误识别 ───────────────────────────────────
    {ReplacementPattern(R"(\b(?:babay[ae]r[ae]?n?|babayan)\b)", std::regex::icase | std::regex::optimize), "babayaran"},
    {ReplacementPattern(R"(\bbabayaran(?: naman)?(?: po)? ba (?:tayo|kayo|ninyo|niyo|nyo)\b)"), "can you pay"},
    {ReplacementPattern(R"(\bmagba\s*bayad\b)", std::regex::icase | std::regex::optimize), "magbabayad"},
    {ReplacementPattern(R"(\bpagbayad\b)", std::regex::icase | std::regex::optimize), "magbabayad"},
    {ReplacementPattern(R"(\bi\s*bayad\b)", std::regex::icase | std::regex::optimize), "ibayad"},
    {ReplacementPattern(R"(\bma\s*bayad\b)", std::regex::icase | std::regex::optimize), "mabayad"},
    {ReplacementPattern(R"(\butang\s*ko\b)", std::regex::icase | std::regex::optimize), "utang ko"},
    {ReplacementPattern(R"(\bmagbababa\b)", std::regex::icase | std::regex::optimize), "magbabayad"},
    {ReplacementPattern(R"(\bnabayarong\b)", std::regex::icase | std::regex::optimize), "nabayaran"},
    {ReplacementPattern(R"(\b(?:mahatapagbayad|masakapagbayad|mahapagbayad|mahahapagbayad|makakabayad|makakapayad)\b)", std::regex::icase | std::regex::optimize), "makakapagbayad"},
    {ReplacementPattern(R"(\b(?:magbabayaad|binabayaran ko)\b)"), "magbabayad"},
    {ReplacementPattern(R"(\b(?:babaayaran|mababaya ran)\b)"), "babayaran"},
    {ReplacementPattern(R"(\bmababayaan\b)"), "mababayaran"},
    {ReplacementPattern(R"(\bmakakapagbayap\b)"), "makakapagbayad"},
    {ReplacementPattern(R"(\b(?:mama ya|maya-maya|mayamaya|mamaya-mayaya)\b)"), "mamaya"},
    {ReplacementPattern(R"(\b(?:ma-asahan|masahan)\b)"), "maasahan"},
    {ReplacementPattern(R"(\bpwede in the day\b)"), "pwede within the day"},
    {ReplacementPattern(R"(\b(?:(?:ngayong|nayong|mayong|ngayon na|today na) araw|ngayong (?:umaga|hapon)|mamayang hapon|sa hapon)\b)"), "today"},
    {ReplacementPattern(R"(\bma-?mayak\b)"), "today"},
    {ReplacementPattern(R"(\b(pwede lang(?: po)?\s*,?\s*)mayon\b)"), "$1today"},
    {ReplacementPattern(R"(\b(?:ako|eko),?\s+magbabaya\b)"), "magbabayad ako"},
    // ── 录音披露（坐席话术 — 多种表面形式）─────────────────────────────────
    {ReplacementPattern(R"(\bthis call (is |will be )?record(ed|ing)\b)", std::regex::icase | std::regex::optimize),
     "this call is recorded"},
    {ReplacementPattern(R"(\brecorded for (quality|training)\b)", std::regex::icase | std::regex::optimize),
     "this call is recorded"},
    {ReplacementPattern(R"(\bna\s*i\s*-?\s*record\b)", std::regex::icase | std::regex::optimize),
     "this call is recorded"},
    {ReplacementPattern(R"(\bna\s*rerecord\b)", std::regex::icase | std::regex::optimize), "this call is recorded"},
    // ── 现有多词短语 ────────────────────────────────────────────────────────
    {ReplacementPattern(R"(\blate payment piece\b)", std::regex::icase | std::regex::optimize), "late payment fees"},
    {ReplacementPattern(R"(\blate payment fee[s]?\b)", std::regex::icase | std::regex::optimize),
     "late payment fees"},
    {ReplacementPattern(R"(\boutstanding balance\b)", std::regex::icase | std::regex::optimize),
     "outstanding balance"},
    {ReplacementPattern(R"(\breminder lang po\b)", std::regex::icase | std::regex::optimize), "reminder"},
    {ReplacementPattern(R"(\bpwede ko (po bang|bang) malaman\b)", std::regex::icase | std::regex::optimize),
     "may i know"},
    {ReplacementPattern(R"(\bpwede ko bang nalaman\b)", std::regex::icase | std::regex::optimize), "may i know"},
    {ReplacementPattern(R"(\bpakibayaran na lang po asap\b)", std::regex::icase | std::regex::optimize),
     "please settle the payment asap"},
    {ReplacementPattern(R"(\bhintayin po namin yung payment\b)", std::regex::icase | std::regex::optimize),
     "we will wait for the payment"},
    // ── 他加禄语缩写展开（代词 + 'y → 代词 + ay）────────────────────────────
    {ReplacementPattern(R"(\bako'y\b)", std::regex::icase | std::regex::optimize), "ako ay"},
    {ReplacementPattern(R"(\bikaw'y\b)", std::regex::icase | std::regex::optimize), "ikaw ay"},
    {ReplacementPattern(R"(\bsiya'y\b)", std::regex::icase | std::regex::optimize), "siya ay"},
    {ReplacementPattern(R"(\bkami'y\b)", std::regex::icase | std::regex::optimize), "kami ay"},
    {ReplacementPattern(R"(\btayo'y\b)", std::regex::icase | std::regex::optimize), "tayo ay"},
    {ReplacementPattern(R"(\bkayo'y\b)", std::regex::icase | std::regex::optimize), "kayo ay"},
    {ReplacementPattern(R"(\bsila'y\b)", std::regex::icase | std::regex::optimize), "sila ay"},
    // ── 身份/礼貌标记 ───────────────────────────────────────────────────────
    {ReplacementPattern(R"(\bpo\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bopo\b)", std::regex::icase | std::regex::optimize), "yes"},
    {ReplacementPattern(R"(\boo\b)", std::regex::icase | std::regex::optimize), "yes"},
    {ReplacementPattern(R"(\bhindi\b)", std::regex::icase | std::regex::optimize), "no"},
    {ReplacementPattern(R"(\bsalamas\b)", std::regex::icase | std::regex::optimize), "thank you"},
    {ReplacementPattern(R"(\bsalamat\b)", std::regex::icase | std::regex::optimize), "thank you"},
    {ReplacementPattern(R"(\bsige\b)", std::regex::icase | std::regex::optimize), "okay"},
    {ReplacementPattern(R"(\bok\s*lang\b)", std::regex::icase | std::regex::optimize), "okay"},
    // ── 时间表达 ────────────────────────────────────────────────────────────
    {ReplacementPattern(R"(\b(?:bukas|bokat|mokas|abokas)\b)", std::regex::icase | std::regex::optimize), "tomorrow"},
    {ReplacementPattern(R"(\bmamaya\b)", std::regex::icase | std::regex::optimize), "later"},
    {ReplacementPattern(R"(\bngayon\b)", std::regex::icase | std::regex::optimize), "today"},
    {ReplacementPattern(R"(\bsusunod\s*na\s*(linggo|week)\b)", std::regex::icase | std::regex::optimize),
     "next week"},
    {ReplacementPattern(R"(\bsusunod\s*na\s*(buwan|month)\b)", std::regex::icase | std::regex::optimize),
     "next month"},
    {ReplacementPattern(R"(\bpag\s*dating\s*ng\s*sweldo\b)", std::regex::icase | std::regex::optimize), "on payday"},
    {ReplacementPattern(R"(\bpag\s*sweldo\b)", std::regex::icase | std::regex::optimize), "on payday"},
    {ReplacementPattern(R"(\bpayroll\s*(day|date)?\b)", std::regex::icase | std::regex::optimize), "payday"},
    // ── 他加禄语数字词 → 数字（对 PTP 金额/截止日期解析至关重要）──────────
    {ReplacementPattern(R"(\bsampung\s*libo\b)", std::regex::icase | std::regex::optimize), "10000"},
    {ReplacementPattern(R"(\blimang\s*libo\b)", std::regex::icase | std::regex::optimize), "5000"},
    {ReplacementPattern(R"(\biisang\s*libo\b)", std::regex::icase | std::regex::optimize), "1000"},
    {ReplacementPattern(R"(\bisang\s*libo\b)", std::regex::icase | std::regex::optimize), "1000"},
    {ReplacementPattern(R"(\bisang\s*daan\b)", std::regex::icase | std::regex::optimize), "100"},
    {ReplacementPattern(R"(\blimang\s*daan\b)", std::regex::icase | std::regex::optimize), "500"},
    {ReplacementPattern(R"(\btatlong\s*daan\b)", std::regex::icase | std::regex::optimize), "300"},
    {ReplacementPattern(R"(\bdaan\b)", std::regex::icase | std::regex::optimize), "hundred"},
    {ReplacementPattern(R"(\blibo\b)", std::regex::icase | std::regex::optimize), "thousand"},
    {ReplacementPattern(R"(\bisa\b)", std::regex::icase | std::regex::optimize), "1"},
    {ReplacementPattern(R"(\bdalawa\b)", std::regex::icase | std::regex::optimize), "2"},
    {ReplacementPattern(R"(\btatlo\b)", std::regex::icase | std::regex::optimize), "3"},
    {ReplacementPattern(R"(\bapat\b)", std::regex::icase | std::regex::optimize), "4"},
    {ReplacementPattern(R"(\blima\b)", std::regex::icase | std::regex::optimize), "5"},
    {ReplacementPattern(R"(\banim\b)", std::regex::icase | std::regex::optimize), "6"},
    {ReplacementPattern(R"(\bpito\b)", std::regex::icase | std::regex::optimize), "7"},
    {ReplacementPattern(R"(\bwalo\b)", std::regex::icase | std::regex::optimize), "8"},
    {ReplacementPattern(R"(\bsiyam\b)", std::regex::icase | std::regex::optimize), "9"},
    {ReplacementPattern(R"(\bsampu\b)", std::regex::icase | std::regex::optimize), "10"},
    {ReplacementPattern(R"(\blabing\s*isa\b)", std::regex::icase | std::regex::optimize), "11"},
    {ReplacementPattern(R"(\blabing\s*dalawa\b)", std::regex::icase | std::regex::optimize), "12"},
    {ReplacementPattern(R"(\blabing\s*tatlo\b)", std::regex::icase | std::regex::optimize), "13"},
    {ReplacementPattern(R"(\bdalawampu\b)", std::regex::icase | std::regex::optimize), "20"},
    {ReplacementPattern(R"(\btatlumpu\b)", std::regex::icase | std::regex::optimize), "30"},
    // ── 职业/金融术语 ───────────────────────────────────────────────────────
    {ReplacementPattern(R"(\bpamilya\b)", std::regex::icase | std::regex::optimize), "family"},
    {ReplacementPattern(R"(\btrabaho\b)", std::regex::icase | std::regex::optimize), "work"},
    {ReplacementPattern(R"(\bsweldo\b)", std::regex::icase | std::regex::optimize), "salary"},
    {ReplacementPattern(R"(\bsahod\b)", std::regex::icase | std::regex::optimize), "salary"},
    {ReplacementPattern(R"(\bbayad\b)", std::regex::icase | std::regex::optimize), "pay"},
    {ReplacementPattern(R"(\bmagbayad\b)", std::regex::icase | std::regex::optimize), "pay"},
    {ReplacementPattern(R"(\butang\b)", std::regex::icase | std::regex::optimize), "debt"},
    {ReplacementPattern(R"(\bkwenta\b)", std::regex::icase | std::regex::optimize), "account"},
    {ReplacementPattern(R"(\bbalanse\b)", std::regex::icase | std::regex::optimize), "balance"},
    // ── 菲律宾语填充词/语气词移除 ───────────────────────────────────────────
    {ReplacementPattern(R"(\bnga\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bnaman\b)", std::regex::icase | std::regex::optimize), ""},
    // 注意：\blang\b 不会被去除 — 它对部分付款检测具有语义权重
    // （"babayaran lang" = 只会付一部分，不是全额）。
    // 与下面的 \bna\b 类似。
    {ReplacementPattern(R"(\bkasi\b)", std::regex::icase | std::regex::optimize), "because"},
    {ReplacementPattern(R"(\bpero\b)", std::regex::icase | std::regex::optimize), "but"},
    {ReplacementPattern(R"(\bnang\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bdaw\b)", std::regex::icase | std::regex::optimize), ""},
    // 注意：\bna\b 不会被去除 — 它出现在关键的 PTP 短语中，如
    // "bayad na"（已付款）、"sige na"（好的/同意）、"hindi na"（不再）。
    // 去除它会破坏 PTP 和意愿度检测。
    {ReplacementPattern(R"(\bba\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\beh\b)", std::regex::icase | std::regex::optimize), ""},
    // Kaya also expresses ability to pay; preserve it for contextual assent/refusal.
    {ReplacementPattern(R"(\byung\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\byong\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\biyon\b)", std::regex::icase | std::regex::optimize), "that"},
    // NOTE: "ito" is NOT replaced — it's a critical Filipino identity confirmation
    // word ("ako ito" = "I am this/it's me"). Replacing it with "this" breaks
    // detectIdentityFeatures. The rule engine checks raw_text for "ito" patterns.
    // ── Whisper 幻觉短语（静音/噪声伪影）───────────────────────────────────
    {ReplacementPattern(R"(\bplease (like|subscribe)\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\b(music|musika)\s*plays?\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bmahidolalan\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\blampe sa nang tina\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\blet the harvest in this palace\b)", std::regex::icase | std::regex::optimize), ""},
    // YouTube/social media 幻觉（低 SNR 噪声触发）
    {ReplacementPattern(R"(\b(subscribe and|don't forget to|hit the bell)\b)",
                std::regex::icase | std::regex::optimize),
     ""},
    {ReplacementPattern(R"(\b(check the|link in the) description\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bfollow us on (instagram|facebook|twitter|tiktok)\b)",
                std::regex::icase | std::regex::optimize),
     ""},
    {ReplacementPattern(R"(\b(the next video|previous video|part \d+)\b)", std::regex::icase | std::regex::optimize),
     ""},
    // 低 SNR 触发的英文幻觉短语（从实际坏转录中观察到）
    {ReplacementPattern(R"(\bi'?m sick of being\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bi'?m just a bit of a weirdo\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bthat'?s all for today\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bsee you (next|in the) (time|week|video)\b)", std::regex::icase | std::regex::optimize),
     ""},
    {ReplacementPattern(R"(\bif you (like|enjoyed) this\b)", std::regex::icase | std::regex::optimize), ""},
    {ReplacementPattern(R"(\bleave a comment\b)", std::regex::icase | std::regex::optimize), ""},
};

static const std::regex kMultiSpace(R"(\s{2,})", std::regex::optimize);

// 带方言特定替换的核心规范化
static std::string
normalizeTextCore(const std::string& text,
                  const OrderedReplacements* dialectReplacements, bool reference = false) {
    // 转小写
    std::string v;
    v.reserve(text.size());
    for (unsigned char c : text)
        v += static_cast<char>(std::tolower(c));
    // 规范化撇号
    {
        std::string tmp;
        tmp.reserve(v.size());
        for (size_t i = 0; i < v.size();) {
            if (i + 2 < v.size() && (unsigned char)v[i] == 0xe2 && (unsigned char)v[i + 1] == 0x80 &&
                (unsigned char)v[i + 2] == 0x99) {
                tmp += '\'';
                i += 3;
            } else {
                tmp += v[i++];
            }
        }
        v = std::move(tmp);
    }
    // 合并空白字符
    v = std::regex_replace(v, kWhitespaceRegex, " ");
    // 先应用方言特定替换（如有）
    auto apply = [&](const OrderedReplacements& table) {
#ifdef VR_TEST_NORMALIZER_REFERENCE
        if (reference) return table.applyReference(v);
#endif
        return table.apply(v);
    };
    if (dialectReplacements) v = apply(*dialectReplacements);
    for (const auto& channel : paymentChannels)
        if (reference || channel.spoken.mayMatchLower(v))
            v = std::regex_replace(v, channel.spoken.regex, channel.name);
    // 应用 Taglish 基础替换
    v = apply(kPhraseReplacements);
    // 可能的空替换后再次合并
    v = std::regex_replace(v, kMultiSpace, " ");
    // 去除首尾空格
    size_t start = v.find_first_not_of(' ');
    if (start == std::string::npos || std::none_of(v.begin(), v.end(), [](unsigned char c) {
            return std::isalnum(c) || c >= 128;
        }))
        return "";
    size_t end = v.find_last_not_of(' ');
    return v.substr(start, end - start + 1);
}

std::string normalizeText(const std::string& text) {
    return normalizeTextCore(text, nullptr);
}

// 方言感知规范化：在 Taglish 基础替换之前应用宿务语/伊洛卡诺语替换。
std::string normalizeText(const std::string& text, const std::string& dialect) {
    const OrderedReplacements* dialectTable = nullptr;
    if (dialect == "ceb-PH" || dialect == "ceb")
        dialectTable = &kCebuanoReplacements;
    else if (dialect == "ilo-PH" || dialect == "ilo")
        dialectTable = &kIlocanoReplacements;
    return normalizeTextCore(text, dialectTable);
}

#ifdef VR_TEST_NORMALIZER_REFERENCE
// Test-only oracle: the original sequential regex algorithm and unchanged tables.
std::vector<std::string> normalizationLiteralCases() {
    auto cases = kPhraseReplacements.literalCases();
    for (const auto* table : {&kCebuanoReplacements, &kIlocanoReplacements}) {
        auto dialect = table->literalCases();
        cases.insert(cases.end(), dialect.begin(), dialect.end());
    }
    return cases;
}
std::string normalizeTextReference(const std::string& text, const std::string& dialect) {
    const auto* table = dialect == "ceb-PH" ? &kCebuanoReplacements :
                        dialect == "ilo-PH" ? &kIlocanoReplacements : nullptr;
    return normalizeTextCore(text, table, true);
}
#endif

static std::optional<int64_t> parseEnglishNumberWords(const std::string& phrase) {
    static const std::unordered_map<std::string, int> kUnits = {
        {"zero", 0},     {"one", 1},      {"two", 2},        {"three", 3},     {"four", 4},
        {"five", 5},     {"six", 6},      {"seven", 7},      {"eight", 8},     {"nine", 9},
        {"ten", 10},     {"eleven", 11},  {"twelve", 12},    {"thirteen", 13}, {"fourteen", 14},
        {"fifteen", 15}, {"sixteen", 16}, {"seventeen", 17}, {"eighteen", 18}, {"nineteen", 19},
    };
    static const std::unordered_map<std::string, int> kTens = {
        {"twenty", 20}, {"thirty", 30},  {"forty", 40},  {"fifty", 50},
        {"sixty", 60},  {"seventy", 70}, {"eighty", 80}, {"ninety", 90},
    };

    constexpr int64_t maxAmount = 100000000;
    int64_t total = 0;
    int64_t current = 0;
    bool sawNumber = false;
    std::istringstream iss(phrase);
    std::string tok;
    while (iss >> tok) {
        tok.erase(std::remove_if(tok.begin(), tok.end(),
                                 [](unsigned char c) { return !std::isalpha(c) && c != '-'; }),
                  tok.end());
        if (tok.empty() || tok == "and")
            continue;
        std::replace(tok.begin(), tok.end(), '-', ' ');
        std::istringstream parts(tok);
        std::string part;
        while (parts >> part) {
            auto unit = kUnits.find(part);
            if (unit != kUnits.end()) {
                current += unit->second;
                if (total + current > maxAmount) return std::nullopt;
                sawNumber = true;
                continue;
            }
            auto tens = kTens.find(part);
            if (tens != kTens.end()) {
                current += tens->second;
                if (total + current > maxAmount) return std::nullopt;
                sawNumber = true;
                continue;
            }
            if (part == "hundred") {
                if (current == 0)
                    current = 1;
                current *= 100;
                if (total + current > maxAmount) return std::nullopt;
                sawNumber = true;
                continue;
            }
            if (part == "thousand") {
                if (current == 0)
                    current = 1;
                total += current * 1000;
                if (total > maxAmount) return std::nullopt;
                current = 0;
                sawNumber = true;
                continue;
            }
            return std::nullopt;
        }
    }
    if (!sawNumber)
        return std::nullopt;
    return total + current;
}

static const std::regex kLeadingMeridiem(R"(^\s*[ap]\.?\s*m\b\.?)",
                                         std::regex::icase | std::regex::optimize);

std::string currencySearchText(const std::vector<Segment>& segments, size_t i) {
    const auto& turn = segments[i];
    if (i + 1 < segments.size()) {
        const auto& next = segments[i + 1];
        std::smatch marker;
        if (next.speaker_id == turn.speaker_id &&
            (next.speaker_role == turn.speaker_role || next.speaker_role == "unknown") &&
            std::regex_search(next.normalized_text, marker, kLeadingMeridiem))
            return turn.normalized_text + "\n" + marker.str();
    }
    return turn.normalized_text;
}

static std::optional<float> firstCurrency(const std::string& text, float minimum, float maximum) {
    // Prefer the earliest peso amount. At the same position keep the reading with centavos.
    size_t first = std::string::npos;
    std::optional<float> amount;
    auto consider = [&](size_t pos, float value) {
        if (value > minimum && value < maximum &&
            (pos < first || (pos == first && value > *amount))) {
            first = pos;
            amount = value;
        }
    };

    // Repair spaces inside a marked decimal, but preserve sentence boundaries
    // before a separately denominated amount ("$430,000. 78 pesos").
    static const std::regex spacedCents(
        R"(((?:\$|₱|php|\bp)\s*\d[\d,]*\.)[ \t]+(\d{1,2})\b(?!\s*(?:pesos?|php|centavos?)))",
        std::regex::icase | std::regex::optimize);
    // Repair Whisper splitting a spoken thousand + hundred peso amount across segments
    // (e.g., "23,000.\n, P820 pesos" -> "php 23,820 pesos").
    static const std::regex splitThousandsPesos(
        R"(\b(\d{1,3}),000\.?[ \t]*\n[ \t]*,?[ \t]*(?:php\.?\s*|₱\s*|p)?([1-9]\d{2})(?=\s*(?:pesos?|php)\b))",
        std::regex::icase | std::regex::optimize);
    const auto norm = std::regex_replace(
        std::regex_replace(text, splitThousandsPesos, "php $1,$2"),
        spacedCents, "$1$2");
    // Whisper can render 12:00 PM as "$1,200 P.M.", including across a newline.
    static const std::regex segmentPunctuation(R"(^[ \t]*[.?!,;:]+[ \t]*\n)",
                                                std::regex::optimize);
    auto isTime = [&](const std::smatch& match) {
        auto suffix = norm.cbegin() + match.position() + match.length();
        std::match_results<std::string::const_iterator> punctuation;
        if (std::regex_search(suffix, norm.cend(), punctuation, segmentPunctuation))
            suffix = punctuation[0].second;
        return std::regex_search(suffix, norm.cend(), kLeadingMeridiem);
    };

    // 支持 ₱1,500、PHP 1500、php1500、P1,500 与 1500 PHP
    // "p" 前的 (?:^|[^a-zA-Z0-9]) 防止单词中间匹配如 "step100"
    static const std::regex kPhpPrefix(
        R"((?:\bphp\.?\s*|₱\s*|(?:^|[^a-zA-Z0-9])p)([\d,]+(?:\.\d{1,2})?))",
        std::regex::icase | std::regex::optimize);
    static const std::regex kPhpSuffix(
        R"((\d[\d,]*(?:\.\d{1,2})?)(?:\.\s+|\s*)(?:php\b|pesos?\b)(?:\s+(?:and|at)\s+(\d{1,2})\s+centavos?)?)",
        std::regex::icase | std::regex::optimize);
    static const std::regex amounting(R"(\bamounting (?:of|to)\s+(\d[\d,]*(?:\.\d{1,2})?)\b)",
                                      std::regex::icase | std::regex::optimize);
    static const std::regex pastDueAmount(
        R"(\b(\d[\d,]*(?:\.\d{1,2})?) is (?:currently )?past due\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex numericMoney(R"((?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]{1,2})?)",
                                         std::regex::optimize);
    for (const auto* pattern : {&kPhpPrefix, &kPhpSuffix, &amounting, &pastDueAmount}) {
        for (std::sregex_iterator it(norm.begin(), norm.end(), *pattern), end; it != end; ++it) {
            if (isTime(*it)) continue;
            auto digits = (*it)[1].str();
            if (!std::regex_match(digits, numericMoney)) continue;
            digits.erase(std::remove(digits.begin(), digits.end(), ','), digits.end());
            float value = std::strtof(digits.c_str(), nullptr);
            if ((*it)[2].matched)
                value += std::stof((*it)[2].str()) / 100.f;
            consider(it->position(1), value);
        }
    }

    // ASR often renders amounts as words: "five hundred twenty nine pesos
    // and ninety five centavos". Keep this parser deliberately conservative:
    // it only activates when the phrase is immediately followed by pesos/php.
    static const std::regex kWordPesos(
        R"(\b((?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and)[ -]+){1,12})(?:pesos?|php)(?:\s+and\s+((?:(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|and)[ -]+){1,4})centavos?)?)",
        std::regex::icase | std::regex::optimize);
    for (std::sregex_iterator it(norm.begin(), norm.end(), kWordPesos), end; it != end; ++it) {
        if (isTime(*it)) continue;
        std::string pesosPhrase = (*it)[1].str();
        std::transform(pesosPhrase.begin(), pesosPhrase.end(), pesosPhrase.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        auto pesos = parseEnglishNumberWords(pesosPhrase);
        if (!pesos || *pesos <= 0)
            continue;
        float val = static_cast<float>(*pesos);
        if ((*it)[2].matched) {
            std::string centsPhrase = (*it)[2].str();
            std::transform(centsPhrase.begin(), centsPhrase.end(), centsPhrase.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            auto cents = parseEnglishNumberWords(centsPhrase);
            if (cents && *cents >= 0 && *cents < 100)
                val += static_cast<float>(*cents) / 100.f;
        }
        consider(it->position(1), val);
    }
    // Prefer explicitly denominated pesos across turns. Whisper often prefixes
    // stray six-digit numbers with a dollar sign before the actual installment.
    if (amount) return amount;
    static const std::regex dollar(R"(\$\s*(\d[\d,]*(?:\.\d{1,2})?))");
    for (std::sregex_iterator it(norm.begin(), norm.end(), dollar), end; it != end; ++it) {
        if (isTime(*it)) continue;
        auto digits = (*it)[1].str();
        if (!std::regex_match(digits, numericMoney)) continue;
        digits.erase(std::remove(digits.begin(), digits.end(), ','), digits.end());
        const double value = std::strtod(digits.c_str(), nullptr);
        if (value < 100000) consider(it->position(1), static_cast<float>(value));
    }
    return amount;
}

std::optional<float> extractCurrency(const std::string& text) {
    return firstCurrency(text, 0.f, std::numeric_limits<float>::infinity());
}

std::optional<float> extractInstallmentAmount(const std::string& text) {
    return firstCurrency(text, 10.f, 500000.f);
}

std::optional<float> extractBillAmount(const std::vector<Segment>& segments) {
    static const auto debt = makeAC({"balance", "loan", "bill", "amounting", "overdue", "amount is",
        "total amount", "outstanding", "full payment", "amount due", "nagkakahalaga"});
    static const auto otherAmount = makeAC({"credit limit", "service fee", "processing fee", "charges",
        "penalty", "late fee", "partial", "minimum", "discount", "voucher"});
    static const auto nonBalance = makeAC({"credit limit", "higher limit", "up to ", "penalty", "service fee", "dagdagan"});
    static const std::regex stem(R"((?:\$|₱|php\s*|\bp)?([0-9][0-9,]*)\.?[ ]*$)",
                                  std::regex::icase | std::regex::optimize);
    static const std::regex fragment(R"(^[ ,]*(?:php\s*|₱\s*|p)?([0-9]{1,2})(?:\.([0-9]{1,3}))?(?:\s*(?:pesos?|centavos?)\b|\s+(?:and|at)\b|[ .]*$))",
                                      std::regex::icase | std::regex::optimize);
    static const std::regex centavos(R"(\bcentavos?\b)", std::regex::icase | std::regex::optimize);
    static const std::regex groupedInteger(R"((?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))", std::regex::optimize);
    std::vector<bool> detached(segments.size(), false);
    std::optional<float> reconstructed;
    bool ambiguous = false;
    for (size_t i = 1; i < segments.size(); ++i) {
        const auto& previous = segments[i-1];
        const auto& next = segments[i];
        if (previous.speaker_role != "agent" || next.speaker_role != "agent" ||
            previous.speaker_id != next.speaker_id || next.start_ms - previous.end_ms > 5000) continue;
        auto context = previous.normalized_text;
        if (i >= 2 && segments[i-2].speaker_role == "agent" &&
            segments[i-2].speaker_id == previous.speaker_id) context += " " + segments[i-2].normalized_text;
        if (!debt.hasAnyWholeWord(context) || otherAmount.hasAnyWholeWord(previous.normalized_text)) continue;
        std::smatch whole, cents;
        if (!std::regex_search(previous.normalized_text, whole, stem) ||
            !std::regex_search(next.normalized_text, cents, fragment)) continue;
        auto digits = whole[1].str();
        std::erase(digits, ',');
        if (digits.size() > 9) continue;
        const float base = std::stof(digits);
        if (base < 100.f) continue;
        detached[i-1] = detached[i] = true;
        // Non-round decimal stems plus exactly two spoken cents are recoverable.
        // Rounded/inflated stems and a second centavo denomination are ambiguous.
        if (base < 100000.f && static_cast<int>(base) % 1000 != 0 && cents[1].length() == 2 &&
            std::regex_match(whole[1].str(), groupedInteger) &&
            !cents[2].matched && !std::regex_search(next.normalized_text, centavos) &&
            !otherAmount.hasAnyWholeWord(next.normalized_text)) {
            if (!reconstructed) reconstructed = base + std::stoi(cents[1].str()) / 100.f;
        } else if (std::stof(cents[1].str()) < 50.f) {
            // Conservative anomaly gate for the audited sub-50 PHP fragments;
            // preserve the established treatment of larger denominated amounts.
            ambiguous = true;
        } else detached[i-1] = detached[i] = false;
    }
    if (reconstructed) return reconstructed;
    std::string script;
    std::optional<float> reliableReadback;
    std::optional<size_t> previousAdded;
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& turn = segments[i];
        if (turn.speaker_role != "agent" || detached[i] || nonBalance.hasAny(turn.normalized_text) ||
            (ambiguous && otherAmount.hasAnyWholeWord(turn.normalized_text))) continue;
        if (previousAdded && (*previousAdded + 1 != i || segments[*previousAdded].speaker_id != turn.speaker_id))
            script += "|\n";
        script += currencySearchText(segments, i) + "\n";
        previousAdded = i;
        auto context = turn.normalized_text;
        if (i > 0 && segments[i-1].speaker_role == "agent" && segments[i-1].speaker_id == turn.speaker_id)
            context += " " + segments[i-1].normalized_text;
        if (debt.hasAnyWholeWord(context)) {
            const auto amount = extractInstallmentAmount(currencySearchText(segments, i));
            if (amount && *amount >= 100.f && *amount < 100000.f) reliableReadback = amount;
        }
    }
    // Do not invent missing leading digits. An independent intact loan quote can rescue them.
    return ambiguous ? reliableReadback : extractInstallmentAmount(script);
}

// ── 日期短语提取 ──────────────────────────────────────────────────────────────
// 按长度降序排列，使较长的月份名先于较短的匹配
// （例如 "mayo" 在 "may" 之前，以避免不正确的部分匹配）
static const std::vector<std::pair<std::string, std::string>> kMonthsSorted = {
    {"september", "09"}, {"february", "02"},  {"november", "11"},  {"december", "12"}, {"setyembre", "09"},
    {"oktubre", "10"},   {"nobyembre", "11"}, {"disyembre", "12"}, {"october", "10"},  {"january", "01"},
    {"august", "08"},    {"pebrero", "02"},   {"hunyo", "06"},     {"hulyo", "07"},    {"agosto", "08"},
    {"mayo", "05"},      {"abril", "04"},     {"marso", "03"},     {"enero", "01"},    {"march", "03"},
    {"april", "04"},     {"june", "06"},      {"july", "07"},      {"may", "05"},
};

static const std::unordered_map<std::string, std::string> kMonths = {
    {"january", "01"},   {"february", "02"}, {"march", "03"},     {"april", "04"},     {"may", "05"},
    {"june", "06"},      {"july", "07"},     {"august", "08"},    {"september", "09"}, {"october", "10"},
    {"november", "11"},  {"december", "12"}, {"enero", "01"},     {"pebrero", "02"},   {"marso", "03"},
    {"abril", "04"},     {"mayo", "05"},     {"hunyo", "06"},     {"hulyo", "07"},     {"agosto", "08"},
    {"setyembre", "09"}, {"oktubre", "10"},  {"nobyembre", "11"}, {"disyembre", "12"}};

static bool isLeapYear(int year) {
    return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
}

static int maxDaysInMonth(int mon, int year) {
    static const int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (mon < 1 || mon > 12)
        return 0;
    if (mon == 2 && isLeapYear(year))
        return 29;
    return kDays[mon - 1];
}

// Sunday is zero, matching tm_wday. These are internal date tokens, not output keys.
static const std::vector<std::pair<std::string, std::string>> kWeekdays = {
    {"linggo", "sunday"}, {"lunes", "monday"}, {"martes", "tuesday"},
    {"miyerkules", "wednesday"}, {"huwebes", "thursday"},
    {"biyernes", "friday"}, {"sabado", "saturday"},
};

static const std::vector<std::regex> kPayrollPatterns = {
    std::regex(R"(\b(?:after|on|by|this)\s+(?:payday|payroll|sweldo|sahod|salary)\b)",
               std::regex::icase | std::regex::optimize),
    std::regex(R"(\bpag\s+(?:natanggap|sweldo|sahod|salary)\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bsa\s+(?:5th|15th|ika[\-\s]?5|ika[\-\s]?15)\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\b(?:on|by)\s+the\s+(?:5th|15th)\b)", std::regex::icase | std::regex::optimize),
};

std::optional<std::string> extractDatePhrase(const std::string& text) {
    std::string t = text;
    std::transform(t.begin(), t.end(), t.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // 构建月份交替（来自预排序的向量，最长名称优先）
    static std::string monthAlt = []() {
        std::string a;
        for (auto& [m, _] : kMonthsSorted) {
            if (!a.empty())
                a += "|";
            a += m;
        }
        return a;
    }();
    static std::regex kMonthDate("\\b(" + monthAlt + R"()\s+(\d{1,2})(?:st|nd|rd|th)?(?:,)?(\s+\d{4})?\b)",
                                 std::regex::icase | std::regex::optimize);
    static const std::regex kTagalogMaySuffix(
        R"(^\s+(?:pa|pang|na|nang|po|pesos?|php|araw|buwan|oras|utang|debt|pera|money|ka|akong|ako|kaming|kami|tayong|tayo)\b)",
        std::regex::icase | std::regex::optimize);
    for (std::sregex_iterator it(t.begin(), t.end(), kMonthDate), end; it != end; ++it) {
        const auto& m = *it;
        auto mit = kMonths.find(m[1].str());
        if (mit == kMonths.end())
            continue;
        if (m[1].str() == "may") {
            std::string suffix = t.substr(static_cast<size_t>(m.position() + m.length()));
            if (std::regex_search(suffix, kTagalogMaySuffix))
                continue;
        }
        int monInt = std::stoi(mit->second);
        int dayInt = std::stoi(m[2].str());
        std::string yearStr;
        if (m[3].matched) {
            yearStr = m[3].str();
            yearStr.erase(0, yearStr.find_first_not_of(' '));
        }
        int yearInt = !yearStr.empty() ? std::stoi(yearStr) : 2024; // 无年份时按闰年上限校验 02-29
        if (dayInt < 1 || dayInt > maxDaysInMonth(monInt, yearInt))
            continue;
        std::string day = (dayInt < 10 ? "0" : "") + std::to_string(dayInt);
        if (!yearStr.empty())
            return yearStr + "-" + mit->second + "-" + day;
        return "--" + mit->second + "-" + day;
    }
    static const auto tomorrow = makeAC({"tomorrow", "bukas"});
    static const auto today = makeAC({"today", "ngayon", "ngayong", "within the day"});
    if (tomorrow.hasAnyWholeWord(t))
        return "tomorrow";
    if (today.hasAnyWholeWord(t))
        return "today";
    for (auto& pat : kPayrollPatterns)
        if (std::regex_search(t, pat))
            return "payroll_anchor";
    static const std::regex weekday(
        R"(\b(linggo|sunday|lunes|monday|martes|tuesday|miyerkules|wednesday|huwebes|thursday|biyernes|friday|sabado|saturday)\b)",
        std::regex::optimize);
    std::smatch weekdayMatch;
    if (std::regex_search(t, weekdayMatch, weekday)) {
        for (const auto& [tagalog, english] : kWeekdays)
            if (weekdayMatch[1] == tagalog || weekdayMatch[1] == english)
                return "next_" + english;
    }
    if (t.find("next week") != std::string::npos)
        return "next_week";
    if (t.find("later") != std::string::npos)
        return "later";
    return std::nullopt;
}

std::optional<std::string> normalizeRelativeDate(const std::string& phrase, int64_t baseTime) {
    constexpr int64_t phOffset = 8 * 3600;
    if (baseTime <= 0 || baseTime > std::numeric_limits<int64_t>::max() - phOffset ||
        baseTime + phOffset > std::numeric_limits<time_t>::max())
        return std::nullopt;
    // baseTime 是 Unix 秒；转换为菲律宾时间 (UTC+8) 进行日期计算
    time_t t = static_cast<time_t>(baseTime + phOffset);
    struct tm tm_buf = {};
    if (!gmtime_r(&t, &tm_buf) || tm_buf.tm_year < 70 || tm_buf.tm_year > 8099)
        return std::nullopt;

    auto formatDate = [](time_t ts) -> std::optional<std::string> {
        struct tm tb = {};
        if (!gmtime_r(&ts, &tb) || tb.tm_year < 70 || tb.tm_year > 8099)
            return std::nullopt;
        char buf[32] = {};
        if (strftime(buf, sizeof(buf), "%Y-%m-%d", &tb) == 0)
            return std::nullopt;
        return std::string(buf);
    };

    if (phrase == "today") {
        return formatDate(t);
    }
    if (phrase == "tomorrow") {
        return formatDate(t + 86400);
    }
    std::string weekdayPhrase = phrase;
    std::transform(weekdayPhrase.begin(), weekdayPhrase.end(), weekdayPhrase.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (size_t day = 0; day < kWeekdays.size(); ++day) {
        const auto& [tagalog, english] = kWeekdays[day];
        if (weekdayPhrase == "next_" + english || weekdayPhrase == tagalog || weekdayPhrase == english) {
            int daysForward = (static_cast<int>(day) - tm_buf.tm_wday + 7) % 7;
            if (daysForward == 0) daysForward = 7;
            return formatDate(t + daysForward * 86400);
        }
    }
    if (phrase == "next_week") {
        return formatDate(t + 7 * 86400);
    }

    // 处理 "--MM-DD"（无年份的月-日，来自 extractDatePhrase 如 "November 7" 等）。
    // 从通话时间推断年份：使用当前菲律宾时间年份，如果日期已过则使用下一年。
    if (phrase.size() == 7 && phrase[0] == '-' && phrase[1] == '-' &&
        std::isdigit(static_cast<unsigned char>(phrase[2])) &&
        std::isdigit(static_cast<unsigned char>(phrase[3])) && phrase[4] == '-' &&
        std::isdigit(static_cast<unsigned char>(phrase[5])) &&
        std::isdigit(static_cast<unsigned char>(phrase[6]))) {
        int mon = (phrase[2] - '0') * 10 + (phrase[3] - '0');
        int day = (phrase[5] - '0') * 10 + (phrase[6] - '0');
        if (mon >= 1 && mon <= 12 && day >= 1 && day <= maxDaysInMonth(mon, 2024)) {
            // makePhDate: 构建 "PHT-伪-UTC" 时间戳（与 t 相同的坐标空间）
            auto makePhDate = [](int year, int m, int d) -> time_t {
                struct tm td = {};
                td.tm_year = year - 1900;
                td.tm_mon = m - 1;
                td.tm_mday = d;
                return timegm(&td);
            };
            int year = tm_buf.tm_year + 1900;
            if (mon == 2 && day == 29) {
                while (!isLeapYear(year) || makePhDate(year, mon, day) < t - 14 * 86400)
                    ++year;
                return formatDate(makePhDate(year, mon, day));
            }
            time_t candidate = makePhDate(year, mon, day);
            // 如果日期在菲律宾时间中已过去超过 14 天，则滚动到下一年
            if (candidate < t - 14 * 86400)
                candidate = makePhDate(year + 1, mon, day);
            return formatDate(candidate);
        }
    }

    // 处理 "payroll_anchor" → 下一个菲律宾发薪日（当月/下月的 5 号或 15 号）。
    // 菲律宾公司通常在每月 5 号和 15 号发薪。
    if (phrase == "payroll_anchor") {
        int year = tm_buf.tm_year + 1900;
        int mon = tm_buf.tm_mon + 1; // 1-based
        int today = tm_buf.tm_mday;
        int payDay, payMon = mon, payYear = year;
        if (today < 5) {
            payDay = 5;
        } else if (today < 15) {
            payDay = 15;
        } else {
            // 15 号之后，下一个发薪日是下月的 5 号
            payDay = 5;
            payMon++;
            if (payMon > 12) {
                payMon = 1;
                payYear++;
            }
        }
        struct tm td = {};
        td.tm_year = payYear - 1900;
        td.tm_mon = payMon - 1;
        td.tm_mday = payDay;
        return formatDate(timegm(&td));
    }

    return std::nullopt;
}

// ── 承诺强度 ──────────────────────────────────────────────────────────────────
static const std::vector<std::string> kStrongPromise = {
    // 英语
    "i will pay",
    "i'll pay",
    "i will be sending it",
    "i can pay",
    "can pay today",
    "pay today",
    "i can send",
    "can send via",
    "i'll fill it",
    "settle today",
    "pay tomorrow",
    "settle tomorrow",
    "bayaran today",
    "after salary",
    "after payroll",
    // 他加禄语
    "babayaran",
    "magbabayad",
    "magbabayad ako",
    "magbabayaran ko",
    "bayaran ko",
    "after sweldo",
    "after sahod",
    "pag sweldo",
    "pag sahod",
    "babayaran ko",
    "pwede na ngayon",
    "pwede na po ngayon",
    "pwede ko bayaran",
    "pwede ko na-bayaran",
    "kaya na po ngayon",
    "kaya ko ngayon",
    "kaya sir mamaya", "kaya ser mamaya", "kaya sir later", "kaya ser later",
    // 宿务语
    "magbayad",
    "magbayad ko",
    "mobayad ko",
    "bayad jud",
    "bayad gyud",
    "ugma bayad",
    "karon bayad",
    "human sweldo",
    // 伊洛卡诺语
    "agbayad",
    "agbayad ak",
    "bayad wen",
    "bigat bayad",
    "uray bigat",
};
static const std::vector<std::string> kWeakPromise = {
    // 英语
    "i will try",
    "maybe",
    "may be",
    "try it",
    "try ko",
    // 注意：独立的 "try" 已移除 — 子串匹配 "entry"、"country" 等。
    // "i will try" 和 "i'll try" 覆盖主要情况；"try lang" 在宿务语列表中。
    // 他加禄语
    "siguro",
    "baka",
    "depende",
    "i'll try",
    // 宿务语
    "pwede ra",
    "try lang",
    "basin",
    "tingali",
    // 伊洛卡诺语
    "mabalin",
    "try la",
    "apay saan",
};

static std::string lowerAndCollapseSpaces(const std::string& text) {
    std::string v;
    v.reserve(text.size());
    for (unsigned char c : text)
        v += static_cast<char>(std::tolower(c));
    v = std::regex_replace(v, kWhitespaceRegex, " ");
    size_t start = v.find_first_not_of(' ');
    if (start == std::string::npos)
        return "";
    size_t end = v.find_last_not_of(' ');
    return v.substr(start, end - start + 1);
}

std::string detectPromiseStrength(const std::string& text) {
    std::string raw = lowerAndCollapseSpaces(text);
    std::string norm = normalizeText(text);
    std::string dialectNorm = normalizeText(text, detectLanguage(text));
    // PRD: 弱承诺（软拒绝）必须先检查
    // "I will try tomorrow" 应为 "weak"，而非 "strong"
    static const auto weak = makeAC(kWeakPromise);
    if (weak.hasAnyWholeWord(raw) || weak.hasAnyWholeWord(norm) || weak.hasAnyWholeWord(dialectNorm))
        return "weak";
    // 否定前缀（规范化后：hindi→no, dili→no）
    static const std::vector<std::string> kNegPrefixes = {
        "no ",    "not ",   "won't ", "wont ", "cannot ", "can't ", "cant ",
        "never ", "hindi ", "di ",    "dili ", "saan ",   "wala ",
    };
    const std::vector<std::string> views = {raw, norm, dialectNorm};
    for (const auto& view : views) {
        for (auto& cue : kStrongPromise) {
            size_t pos = view.find(cue);
            if (pos == std::string::npos)
                continue;
            // 检查较宽的前置窗口；Taglish 否定词通常出现在支付动词前几个词处
            // （如 "hindi ko kaya magbayad"）。
            size_t windowStart = (pos >= 32) ? pos - 32 : 0;
            std::string prefix = view.substr(windowStart, pos - windowStart);
            bool negated = false;
            for (auto& neg : kNegPrefixes) {
                if (prefix.rfind(neg) != std::string::npos) {
                    negated = true;
                    break;
                }
            }
            if (!negated)
                return "strong";
        }
    }
    return "none";
}

// ── 情绪提示 ──────────────────────────────────────────────────────────────────
static const std::vector<std::string> kFrustrated = {
    // 英语
    "what do you mean",
    "i already told you",
    "why are you still calling", "why was my number", "why did you use my number",
    "i already asked", "you keep calling me",
    "leave me alone",
    "stop calling",
    "how many times",
    "this is harassment",
    "i will report you",
    "i will file a complaint",
    "enough",
    "i don't want to talk",
    // 他加禄语
    "nakakaasar",
    "nakakainis",
    "badtrip",
    "ayoko na",
    "sawa na ako",
    "wag na kayo tumawag",
    "huwag na kayong tumawag",
    "tumigil na kayo",
    "ilang beses na",
    "sinabi ko na magbabayad ako", "sinabi ko na po na magbabayad ako",
    "nakakaabala kayo", "nakakaabarga kayo", "nakiusap lang ako",
    "ewan ko bakit nakonnect ako", "ginamit niya ng number ko",
    "ganun pa rin ang apps ko", "ganun pa rin ang app ko",
    "ayaw mag-send", "bakit hindi siya magsend", "bakit no siya magsend",
    "hay nako",
    "kaloka",
    "grabe naman",
    "ayoko na kayong kausapin",
    "wala na akong pakialam",
    "bakit ang laki",
    "hindi naman po ako nag-apply",
    "hindi ako nag-apply",
    "hindi yan ang amount",
    "hindi yan ang amaw",
    "you are ai",
    "paano naging ngayon",
    // 宿务语
    "undang na",
    "wala na ko",
    "sakit na",
    "grabe na kaayo",
    "palihug undang",
    "dili na ko",
    "wala nay labot",
    "kapoy na",
    // 伊洛卡诺语
    "awan ti labas",
    "saan nak",
    "madanagan",
    "umay kayo",
    "saan la",
    "awan ti kayat ko",
};
static const std::vector<std::string> kCooperative = {
    // 英语
    "i understand",
    "i promise",
    "no problem",
    "noted",
    "sorry for the delay",
    "my apologies",
    "i appreciate",
    "i'll call you back",
    "where should i send the payment", "where can i send the payment",
    "saan isent ang bayad", "saan ko isesend ang bayad", "saan ko ipapadala ang bayad",
    "maghahanap ng paraan para makabayad",
    "once i get paid",
    "after salary",
    // 他加禄语
    "maraming salamat",
    "pasensya na",
    "intindihan ko",
    "maayos ko",
    "tiwala kayo",
    "okay lang",
    "sige sige",
    // 宿务语
    "salamat kaayo",
    "intindihan ko",
    "okay ra",
    "sige sige",
    "pasaylo",
    "pasensya na",
    "maayo ra",
    "ako bayad",
    // 伊洛卡诺语
    "agyaman",
    "agyamanak",
    "maawatan",
    "naimbag",
    "pasensya",
    "okay la",
    "sige sige",
    "intindiem",
};

static const std::vector<std::string> kAngry = {
    "galit na galit", "galit ako", "angry", "furious",  "mad at you", "putang",  "tangina",
    "bwisit",         "fuck",      "shit",  "bullshit", "asshole",    "bastard", "damn you",
    "ang inang",      "kira ulo",  "sira ulo",
};

std::string detectEmotion(const std::string& text) {
    std::string raw = lowerAndCollapseSpaces(text);
    std::string norm = normalizeText(text);
    std::string dialectNorm = normalizeText(text, detectLanguage(text));
    const std::vector<std::string> views = {raw, norm, dialectNorm};
    for (auto& cue : kAngry)
        for (const auto& view : views)
            if (view.find(cue) != std::string::npos)
                return "angry";
    static const auto distress = makeAC({"i am panicking", "i'm panicking", "i am terrified",
        "i'm terrified", "i am desperate", "i'm desperate", "takot na takot ako",
        "hindi ko na kaya ang stress"});
    if (distress.hasAnyWholeWord(raw) || distress.hasAnyWholeWord(norm))
        return "distressed";
    for (auto& cue : kFrustrated)
        for (const auto& view : views)
            if (view.find(cue) != std::string::npos)
                return "frustrated";
    // A greeting, identity answer or polite acknowledgment alone says little about affect.
    static const auto cooperative = makeAC(kCooperative);
    for (const auto& view : views)
        if (cooperative.hasAnyWholeWord(view))
            return "cooperative";
    return "neutral";
}

// ── 坐席支付提问模式 ──
static const std::vector<std::regex> kAgentPaymentPromptPatterns = {
    std::regex(R"(\bpaki[- ]?bayaran\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bma-?asahan\b[^?!.]*\bpayment\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bwithin the day\b[^?]*\bkaya\b[^?]*\?)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bcan you (?:make|arrange) (?:your |the |a )?payment\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\b(?:i-?)?confirm ko lang(?: po)? kung ma-?(?:sa-?)?settle\b)", std::regex::optimize),
    std::regex(R"(\b(?:possible (?:kayo )?natin itong|ma-?settle on or before|aayusin mo ito today|bago mag-(?:juday|due date)|makakapagbayad kayo|30 minutes, hanggang 1 hour|(?:(?:on )?or )?before the due date)\b)"),
    std::regex(R"(\b(?:bang bayaran|kailan (?:niyo|nyo|mo) (?:ito )?babayaran|pwede para din na madagdagan nyo ang outstanding balance)\b)"),
    std::regex(R"(\bkaya\s+(?:\w+\s+){0,3}bayaran\b)", std::regex::icase | std::regex::optimize),
    // A dated declarative answer ("bukas ... mababayaran") is a customer promise.
    std::regex(R"(\bmababayaran(?:\s+(?:nyo|niyo|ninyo|mo|n'yo)\b|[^.!?]*\?))", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bmakakapag[\-\s]?bayad\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bmaka\w*payad\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bnaka[\-\s]?pag[\-\s]?bayad\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bnakakapag[\-\s]?g?ayad\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bnakakapag[\-\s]?payad\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\b(?:bayaran|pay|settle)\s+(?:today|ngayon)\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bcan you\s+(?:pay|settle)\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bare you able to\s+(?:pay|settle)\b)", std::regex::icase | std::regex::optimize),
};
static const std::vector<std::regex> kAgentReasonPatterns = {
    std::regex(R"(\bmay i know\b)", std::regex::icase | std::regex::optimize),
    std::regex(R"(\bwhy (?:are )?(?:you|kayo).*(?:delay|delayed|pay)\b)",
               std::regex::icase | std::regex::optimize),
};

bool isAgentPaymentPrompt(const std::string& text) {
    // Case-insensitive negative filter: lowercase the text for find operations
    std::string lowerText = text;
    std::transform(lowerText.begin(), lowerText.end(), lowerText.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if ((lowerText.find("hindi") != std::string::npos || lowerText.find("no kayo") != std::string::npos ||
         lowerText.find("not able") != std::string::npos) &&
        (lowerText.find("on time") != std::string::npos || lowerText.find("reason") != std::string::npos))
        return false;
    static const std::regex kFirstPersonCustomer(
        R"(\b(?:i|i'll|i'm|ako|ko|kami|namin|tayo|will\s+pay|can\s+pay|magbabayad|babayaran\s+ko)\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex kSecondPersonAgent(
        R"(\b(?:you|your|nyo|niyo|ninyo|mo|kayo)\b)",
        std::regex::icase | std::regex::optimize);
    if (isNonExecutablePayment(lowerText) && std::regex_search(lowerText, kFirstPersonCustomer) &&
        !std::regex_search(lowerText, kSecondPersonAgent)) return false;
    if (lowerText.find('?') == std::string::npos && std::regex_search(lowerText, kFirstPersonCustomer) &&
        !std::regex_search(lowerText, kSecondPersonAgent)) {
        return false;
    }
    for (auto& p : kAgentPaymentPromptPatterns)
        if (std::regex_search(text, p))
            return true;
    return false;
}

bool isAgentPaymentQuestion(const std::string& text) {
    if (isAgentPaymentPrompt(text))
        return true;
    for (auto& p : kAgentReasonPatterns)
        if (std::regex_search(text, p))
            return true;
    return false;
}

bool isPaymentRefusal(const std::string& text) {
    static const std::regex inability(
        R"(\b(?:hindi|no|di)\s+(?:po\s+)?(?:(?:ko|ako|namin|kami)\s+)?(?:po\s+)?kaya\b)",
        std::regex::icase | std::regex::optimize);
    static const auto refusal = makeAC({
        "no ko ka pay", "no ako makaano", "cannot pay", "can't pay", "will not pay", "won't pay",
        "not today", "i refuse", "ayoko", "no ako magbabayad", "no ako makakapagbayad", "no magbabayad",
        "no kaya", "hindi kaya", "hindi po kaya",
        "no yan ang amaw", "hindi yan ang amaw", "no yan ang amount", "hindi yan ang amount",
        "no naman ako nag-apply", "hindi naman po ako nag-apply", "no ako nag-apply", "hindi ako nag-apply",
        "ang inang ai", "paano naging ngayon",
    });
    // Bound negation to grammatical payment predicates, not an arbitrary window.
    // "hindi ... ba" is a question; "hindi po, mamayang hapon" corrects a time.
    static const std::regex negatedPayment(
        R"(\b(?:hindi|no|di)\s+(?:(?:po|ko|ako|kayo|niyo|ninyo|siya|ito|kami|namin|pa|nga|kasi|because|talaga|naman|ngayon|today)\s+){0,7}(?:kaya|kayang|magbabayad|makakabayad|nakapagbayad|makakapag-?(?:bayad|pay|settle)|makapag-?(?:bayad|pay)|mababayaran|masesettle|masasettle|ma-?settle|ma-?setter|ma-?settlement)\b)",
        std::regex::icase | std::regex::optimize);
    return refusal.hasAnyWholeWord(text) || std::regex_search(text, inability) ||
           std::regex_search(text, negatedPayment);
}

bool isNonExecutablePayment(const std::string& text) {
    static const auto past = makeAC({"already paid", "i have paid", "i paid", "nagbayad ako", "nagbayad na",
        "paid ako", "nakapagbayad na", "binayaran ko", "nabayaran ko na", "bayad na",
        "bayad po lahat", "pay lahat", "tapos na ako nagbayad"});
    static const std::regex conditional(
        R"(\b(?:if ever|if i (?:can|have)|kung (?:may|meron)|depende|not sure|(?:hindi|no|di)\s+(?:(?:po|ko|ako|pa|nga|talaga)\s+){0,4}sure)\b|\bparang\b[^.!?]{0,50}\b(?:or|o kaya)\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex renewed(
        R"((?:\bbut\b|\bpero\b|[.!])\s*((?:i will pay|i'll pay|magbabayad (?:na )?ako|babayaran ko)\b[^!?]*))",
        std::regex::icase | std::regex::optimize);
    static const std::regex completedPayment(R"(^[ ,.]*pay na(?: (?:ako|kami|lahat))?[ .!]*$)",
        std::regex::icase | std::regex::optimize);
    std::smatch fresh;
    if (past.hasAnyWholeWord(text) && std::regex_search(text, fresh, renewed) && extractDatePhrase(fresh[1].str())) {
        const auto suffix = fresh[1].str();
        return isPaymentRefusal(suffix) || std::regex_search(suffix, conditional);
    }
    return isPaymentRefusal(text) || past.hasAnyWholeWord(text) || std::regex_search(text, conditional) ||
           std::regex_match(text, completedPayment);
}

bool isPaymentRetryPhrase(const std::string& text) {
    static const std::regex retry(R"(try ko ulit[.! ]*)");
    return std::regex_match(text, retry);
}

bool hasUnresolvedPaymentDispute(const std::vector<Segment>& segments) {
    static const auto dispute = makeAC({"no yan ang amaw", "hindi yan ang amaw", "no yan ang amount",
        "hindi yan ang amount", "wrong amount", "amount is wrong", "mali record", "mali ang record",
        "wrong record", "incorrect record", "wala akong utang", "wala akong account",
        "wala akong alam na may utang", "wala akong debt", "wala akong alam na may debt",
        "no ko ni-loan", "no ko naman ni-loan", "no ko inutang", "no ko nga inutang"});
    static const auto commitment = makeAC({"i will pay", "i'll pay", "babayaran ko", "magbabayad ako",
                                            "ma-settle ko", "i will settle"});
    static const auto verification = makeAC({"verify", "i-verify", "beripika", "verification", "check the record"});
    bool unresolved = false;
    for (const auto& turn : segments) {
        if (turn.speaker_role != "customer") continue;
        const auto text = turn.normalized_text;
        if (dispute.hasAnyWholeWord(text)) unresolved = true;
        else if (unresolved && commitment.hasAnyWholeWord(text) && extractDatePhrase(text) &&
                 detectPromiseStrength(text) != "weak" && !isPaymentRefusal(text) &&
                 !verification.hasAnyWholeWord(text)) unresolved = false;
    }
    return unresolved;
}

bool isApproximatePaymentTime(const std::string& text) {
    static const std::regex clock(
        R"(^\s*give me\s+(?:(?:until|hanggang|angang|around|about|siguro|maybe)\s+)*(?:1[0-2]|[1-9])(?:\s+or\s+(?:1[0-2]|[1-9]))?\s*[ap]\.?\s*m\.?\s+today[ .!]*$)",
        std::regex::icase | std::regex::optimize);
    return !isPaymentRefusal(text) && std::regex_match(text, clock);
}

bool isPaymentCommitmentSegment(const std::string& text) {
    if (isAgentPaymentQuestion(text))
        return false;
    static const std::vector<std::string> kMarkers = {
        "i will",  "i'll",      "i can pay", "i can send", "i will try", "maybe later", "maybe tomorrow",
        "siguro",  "babayaran", "bayad",     "bayaran",    "pwede ko",   "pwede na",    "settle",
        "fill it", "payroll",   "sweldo",    "sahod",      "salary",     "5th",         "15th",
    };
    for (auto& m : kMarkers)
        if (text.find(m) != std::string::npos)
            return true;
    auto datePhrase = extractDatePhrase(text);
    if (datePhrase) {
        // Short date-only response (<= 8 words, no ?)
        std::istringstream iss(text);
        int wc = 0;
        std::string w;
        while (iss >> w)
            ++wc;
        if (wc <= 8 && text.find('?') == std::string::npos)
            return true;
    }
    return false;
}

// ── 身份检测辅助函数 ──────────────────────────────────────────────────────────
static const std::vector<std::string> kIdentityPromptCues = {
    "can i speak to",   "may i speak to", "may i speak with", "am i speaking with",
    "am i speaking to", "speaking with", "is this",        "is this the",      "ito po ba si", "ito ba si", "ito na po ba si", "eto ba si", "kayo po ba si", "kayo na po ba",
    "account holder",   "makausap si", "makausip", "makausap ang",     "po ba ito", "last four digits",
    "ba ito", "uba ito", "ubay to", "pubay to", "kausap ko", "makausap", "pobaito", "baito",
    "ba'to", "ito na si", "i-verify ko lang", "ikaw ba si", "pupaito",
    "na po ba to", "kung kayo po si", "kung kayo si", "ano po ba si", "ano ba si",
    "kayo na po ito", "kayo na ito", "ba ang kausap ko", "ba ang kaosap ko", "na po ba ito",
};
static bool isAgentIdentityPrompt(const std::string& text) {
    static const auto identityQuestions = makeAC(kIdentityPromptCues);
    // “ba ito?” can ask who answered; “ba itong bayaran?” asks about payment.
    return identityQuestions.hasAnyWholeWord(text);
}

bool identifiesAsRelative(const std::string& text) {
    static const auto absentRelative = makeAC({"wala po si papa", "wala po si mama", "wala po si ate",
        "wala po si kuya", "wala si papa", "wala si mama", "wala po si tita", "wala si tita",
        "wala po si tito", "wala si tito"});
    static const std::regex relative(
        R"(\b(?:(?:this is|i am|i'm) (?:his|her|their) (?:wife|husband|mother|mom|father|dad|sister|brother|daughter|son|aunt|uncle|cousin)|asawa (?:sa (?:po )?|po )?ng kapatid)\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex selfRelative(
        R"(\b(?:mother|father|anak|kapatid|asawa|sister|brother)(?: po)? (?:niya|nya)(?: po)? (?:ito|to|ako)\b)",
        std::regex::icase | std::regex::optimize);
    return absentRelative.hasAnyWholeWord(lowerAndCollapseSpaces(text)) || std::regex_search(text, relative) ||
           std::regex_search(text, selfRelative);
}

static bool isCustomerIdentityConfirmation(const std::string& raw, bool answeringIdentityPrompt) {
    if (identifiesAsRelative(raw)) return false;
    static const std::regex deniesSelf(R"(\b(?:hindi|di|no)\s+(?:po\s+)?ako\s+(?:po\s+)?(?:yun|iyon|ito)\b)");
    if (std::regex_search(raw, deniesSelf)) return false;
    static const auto explicitIdentity = makeAC({
        "yes this is me", "this is me", "ako po ito",
        "ako nga ito", "ako yun", "ako iyon", "yes that's me", "yes it's me", "i am the account holder",
        "ako na po ito", "ito nga po", "oho ito nga po"
    });
    static const std::regex selfPronoun(R"(^[ ,]*(?:yes[ ,.]+)?this is (?:him|her)[ .!]*$)");
    static const std::regex selfTagalog(R"(^[ ,.]*oh[ ,]+ako po[ .!]*$)");
    if (explicitIdentity.hasAnyWholeWord(raw) || std::regex_match(raw, selfPronoun) ||
        std::regex_match(raw, selfTagalog)) return true;
    if (!answeringIdentityPrompt) return false;
    // Whisper's "Uh-oh" can be Tagalog oo, but only an adjacent KYC answer
    // can establish identity; it must never become payment assent.
    static const std::regex asrOo(R"(^[ ,.]*uh[- ](?:oh|uh)[ .!?]*$)", std::regex::optimize);
    if (std::regex_match(raw, asrOo)) return true;
    // Whisper frequently punctuates a direct yes as a question or appends a few words.
    // Only the immediate reply to the identity question can use this weaker evidence.
    static const std::regex directReply(
        R"(^[ ,]*(?:hello[ ,]+)?(?:(?:ah|ay|oh)[ ,]+)?(?:yes|yeah|yep|oo|opo|o po|oho|apo|appa|is po|ako po|oh,? ako po|speaking|correct)\b(?:[ ,.?!]+[^ ,.!?]+){0,6}[,.!? ]*$)");
    static const std::regex itoReply(R"(^[ ,.]*ito(?: (?:nga )?po)?[ .!?]*$)");
    static const std::regex akoReply(R"(^[ ,.]*ako[ .!]*$)");
    static const auto contradicts = makeAC({"no", "not me", "wrong", "hindi", "who", "sino"});
    if (contradicts.hasAnyWholeWord(raw)) return false;
    if (std::regex_match(raw, directReply) || std::regex_match(raw, itoReply) || std::regex_match(raw, akoReply)) return true;
    // A single ASR turn can contain two complete affirmative replies. Neither
    // half may be an unrelated question, a denial or a third-party explanation.
    const auto split = raw.find_first_of(".!");
    if (split == std::string::npos) return false;
    return std::regex_match(raw.substr(0, split), directReply) &&
           std::regex_match(raw.substr(split + 1), directReply);
}

static int wordCount(const std::string& text);

static void detectIdentityFeatures(const std::vector<Segment>& segments, ConversationFeatures& out) {
    bool answeringIdentityPrompt = false;
    bool extendedName = false;
    bool securityPrompt = false;
    bool bridgedCourtesy = false;
    int securityContinuations = 0;
    static const std::regex securityContinuation(
        R"(^[ ,.]*(?:of your mobile number(?: is)?|[0-9]{1,4})[ ,.?!]*$)");
    static const auto otherQuestion = makeAC({"hear", "marinig", "naririnig", "pay", "balance", "loan", "due",
                                             "hello", "confirming", "confirmation", "salamat", "remind"});
    static const std::regex hesitation(
        R"(^[ .,!-]*(?:u+h+|u+m+|h+m+|m{2,}|ah+|wait(?: (?:po|lang|a moment|a second))?|one moment(?: please)?|sandali(?: lang| po)?|teka(?: lang| po)?|\[noise\]|\[silence\])?[ .,!-]*$)");
    auto closeInTime = [](const Segment& from, const Segment& to) {
        const auto gap = to.start_ms - from.end_ms;
        return from.end_ms > from.start_ms && to.end_ms > to.start_ms && gap >= -200 && gap <= 1500;
    };
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& seg = segments[i];
        const auto raw = lowerAndCollapseSpaces(seg.raw_text);
        if (seg.speaker_role == "agent") {
            if (isAgentIdentityPrompt(raw) || isAgentIdentityPrompt(seg.normalized_text)) {
                answeringIdentityPrompt = true;
                bridgedCourtesy = false;
                extendedName = false;
                securityPrompt = raw.find("last four digits") != std::string::npos;
                securityContinuations = 0;
            } else if (answeringIdentityPrompt && securityPrompt && securityContinuations < 2 &&
                       std::regex_match(raw, securityContinuation) && i > 0 &&
                       seg.speaker_id == segments[i-1].speaker_id &&
                       seg.start_ms - segments[i-1].end_ms <= 10000) {
                ++securityContinuations;
            } else if (answeringIdentityPrompt && !extendedName && raw.size() <= 55 &&
                       !otherQuestion.hasAny(seg.normalized_text)) {
                extendedName = true; // The name can span a separate ASR segment.
            } else {
                answeringIdentityPrompt = false;
            }
        } else if (seg.speaker_role == "customer") {
            if (isCustomerIdentityConfirmation(raw, answeringIdentityPrompt)) {
                out.explicit_identity_reply = true;
                break;
            }
            // One listener greeting/thanks can precede the actual answer on
            // the same independent track. Never bridge a denial or new question.
            static const std::regex courtesyReply(R"(^[ ,.?!]*(?:hello|hi|thank you|salamat)(?: po)?[ ,.?!]*$)");
            if (answeringIdentityPrompt && !bridgedCourtesy && std::regex_match(raw, courtesyReply) &&
                i + 1 < segments.size() && segments[i+1].speaker_role == "customer" &&
                segments[i+1].speaker_id == seg.speaker_id &&
                segments[i+1].start_ms - seg.end_ms <= 10000) {
                bridgedCourtesy = true;
                continue;
            }
            // ASR can split "Hmm ... yes" into two segments. Only bridge one
            // short hesitation on the same track immediately after the identity prompt.
            if (answeringIdentityPrompt && i > 0 && i + 1 < segments.size() &&
                !seg.speaker_id.empty() && seg.speaker_id != "unknown" && std::regex_match(raw, hesitation)) {
                const auto& previous = segments[i - 1];
                const auto& next = segments[i + 1];
                if (previous.speaker_role == "agent" && closeInTime(previous, seg) &&
                    seg.end_ms - seg.start_ms <= 2500 && next.speaker_role == "customer" &&
                    next.speaker_id == seg.speaker_id && closeInTime(seg, next) &&
                    isCustomerIdentityConfirmation(lowerAndCollapseSpaces(next.raw_text), true)) {
                    out.explicit_identity_reply = true;
                    break;
                }
            }
            answeringIdentityPrompt = false;
        }
    }
    out.identity_confirmed_by_customer = out.explicit_identity_reply;
    // Acknowledgments can retain identity when Whisper lost the actual reply.
    // Require a recent customer turn in an identity exchange, never an agent monologue.
    static const auto receipt = makeAC({"salamat po sa kumpirmasyon", "salamat po sa pagkongperma",
        "thank you for answering", "thank you for confirming"});
    static const auto kycContext = makeAC({"verification", "verify", "loan", "credit"});
    static const auto namePrompt = makeAC({"sino po ito", "full name"});
    static const auto birthPrompt = makeAC({"birthday", "date of birth"});
    static const auto addressPrompt = makeAC({"permanent address"});
    static const auto courtesy = makeAC({"hello", "thank you", "okay", "yes", "no", "hmm"});
    const Segment* customer = nullptr;
    bool identityExchange = false, verificationContext = false;
    unsigned pendingKyc = 0, answeredKyc = 0;
    for (const auto& s : segments) {
        const auto raw = lowerAndCollapseSpaces(s.raw_text);
        if (s.speaker_role == "agent") {
            identityExchange |= isAgentIdentityPrompt(raw);
            verificationContext |= kycContext.hasAnyWholeWord(raw);
            if (identityExchange && customer && s.segment_id - customer->segment_id <= 4 &&
                s.start_ms - customer->end_ms <= 30000 && receipt.hasAnyWholeWord(raw) &&
                !identifiesAsRelative(customer->raw_text))
                out.identity_confirmed_by_customer = true;
            if (namePrompt.hasAnyWholeWord(raw)) pendingKyc = 1;
            else if (birthPrompt.hasAnyWholeWord(raw)) pendingKyc = 2;
            else if (addressPrompt.hasAnyWholeWord(raw)) pendingKyc = 4;
            else if (s.raw_text.find('?') != std::string::npos) pendingKyc = 0;
        } else if (s.speaker_role == "customer") {
            customer = &s;
            if (pendingKyc && wordCount(raw) >= 2 && !courtesy.hasAnyWholeWord(raw) &&
                !identifiesAsRelative(raw)) answeredKyc |= pendingKyc;
            pendingKyc = 0;
        }
    }
    if (verificationContext && (answeredKyc == 3 || answeredKyc == 5 || answeredKyc == 6 || answeredKyc == 7))
        out.identity_confirmed_by_customer = true;
}

// ── 承诺特征提取 ──────────────────────────────────────────────────────────────
static int deadlineRank(const std::optional<std::string>& d) {
    if (!d)
        return 0;
    auto& s = *d;
    if (s.size() == 10 && s[4] == '-')
        return 5; // YYYY-MM-DD
    if (s.size() == 7 && s[0] == '-')
        return 4; // --MM-DD
    if (s == "payroll_anchor")
        return 3;
    if (s == "tomorrow")
        return 2;
    if (s == "today")
        return 2;
    for (const auto& weekday : kWeekdays)
        if (s == "next_" + weekday.second) return 2;
    if (s == "later")
        return 1;
    return 0;
}
static int strengthRank(const std::string& s) {
    if (s == "strong")
        return 2;
    if (s == "weak")
        return 1;
    return 0;
}

static int wordCount(const std::string& text) {
    std::istringstream iss(text);
    int wc = 0;
    std::string w;
    while (iss >> w)
        ++wc;
    return wc;
}

static bool containsAny(const std::string& text, const std::vector<std::string>& cues) {
    for (const auto& cue : cues)
        if (text.find(cue) != std::string::npos)
            return true;
    return false;
}

static const AhoCorasick agentTrackCues = makeAC({
    "maagang pagbabayad", "makakatulong sa iyong credit score", "pakisettle na sa app", "paki-settle na sa app",
    "sa lalong madaling panahon", "due tomorrow at ang amount", "do tomorrow at ang amount",
    "bayad niyo sa lalong madaling panahon",
    "pakivali wala ang mensahing ito", "pakiwalang bahala ang mensaheng ito",
    "pakitundaan na due date mo", "maayos ang credit record mo", "mag-login sa tiktok",
    "ito si mayumi mula sa",
    "notice of repayment letter", "speaking na po below", "wala akong nare-receive na",
    "valid response sa kabilang linya",
    "can i speak", "may i speak", "am i speaking with the account holder", "am i speaking to the account holder",
    "ito na po ba si", "ito po ba si", "kayo po ba si", "kayo na po ba si", "kausap ko po ba si", "kausap ko na po ba si",
    "do you intend to settle", "do you intend to pay", "makausap", "kausap ko", "po ba ito", "pobaito", "baito", "ba ito",
    "na po ba to", "po bayto", "hindi ko po kayo marinig ng maayos", "tatawag na lang po ako sa'yo",
    "ba'to", "i-verify ko lang", "this call is recorded", "recorded for quality", "recorded line",
    "recording live", "ina-record", "on behalf of", "from gcash", "xyz loan", "uloan", "gloan", "g loan",
    "skyro", "skyrrow", "skydo", "skyrail", "skyrook", "sky rover", "skyrober", "ispyro", "cairo",
    "salamat po sa pag-confirm", "thank you sa pag-confirm", "update ko lang kayo sa balance",
    "ako ay mula sa loan platform", "possible po kaya natin itong", "possible po kayo natin itong",
    "moco moco", "lending company", "higher department", "under monitoring na po",
    "mocha mocha", "moka moka", "okamoka", "mukha-mukha", "pesa house", "peso house", "special house",
    "pesako", "fido.ph", "fido app", "loadcash", "maya bank", "maya easy credit", "viva lend",
    "vivcleaned", "techcash", "tome card", "tomi card", "toeme card", "atome", "thank you for confirming",
    "thank you po for confirming", "salamat po sa confirmation", "salamat sa iyong confirmation",
    "salamat po sa pagbigay ng kumpirma", "salamat po sa pagtugon", "saramat sa pagtubun",
    "thanks for confirming", "nakomperma ko na", "outstanding balance", "total balance", "overdue",
    "over due", "over junas", "over duna", "late payment", "penalty", "penalties", "principal amount",
    "repayment code", "limited time", "makakabayad", "masakapagbayad", "mahatapagbayad", "mahapagbayad",
    "mahahapagbayad", "mababayaran niyo", "mababayaran ninyo", "mababayaran mo", "mababayaran nyo",
    "kailan niyo", "saan po kayo magbabayad", "saan po kayong magbabayad",
    "saan mo ito babayaran", "confirm ko lang", "i-confirm ko lang", "ikonfirm ko lang",
    "hiconfirm ko lang", "hay confirm ko lang", "kinokomperma ko lang", "thank you for taking my call",
    "thank you for answering my call", "tatawag na lang kami ulit", "tawagan na lang namin",
    "hihintayin namin", "hihihintayin", "antahin po namin", "hintayin lang po natin",
    "your code is", "please stay on the line", "valued customer", "gantim pala", "ganting pala", "ganteng pala",
    "credit limit mo", "friendly reminder", "repay your money on time", "just to remind again",
    "contact reference", "workmate nyo", "kilala niyo po ba siya", "puwede mo bang i-remind si",
    "am i speaking to", "calling from atomi", "mayumi calling", "following up on your",
    "would you be able to make the payment", "can you try to settle", "ta-tawag na lang po kami",
    "mukhang hindi po tayo makaintindihan", "naririnig niyo po ba", "pupaito", "ikaw ba si",
    "pakisabi kay", "paki-sabi kay", "pakisabi po kay", "pakainform", "paki-inform", "paki inform",
    "pakia-advice na lang po si", "paki-advice na lang po si", "paki-advise na lang po si",
    "paki advice na lang po si", "pakia-advise na lang po si", "paki-advice si", "paki-advise si",
    "this call is being recorded", "ensure quality services", "your loan on time", "good credit standing",
    "add yun pa po kayo", "andiyan pa po kayo", "kung seto na po ito",
    "pakisabi na lang po", "paki sabi na lang po", "pakisabi nang po", "paki sabi nang po",
    "pasabi na lang", "pwede pong pasabi", "pasabi na may overdue",
    "makikisuyo na lang po", "hindi po kami makaka-disclose", "di po kami makaka-disclose",
    "nanjan po ba si", "nandiyan po ba si",
    "please disregard this message", "kung settled na", "mukhang mahina po ang signal",
    "mukhang mahina ang signal", "tatawag po ulit ako", "tatawag ulit ako",
    "kapag naayos na niyo", "pag naayos na niyo", "importanting paalala mula sa",
    "importanteng paalala mula sa", "hindi na madadagdagan ang late fee",
    "aasahan po namin ang iyong settlement", "sino po ito", "full name", "birthday", "permanent address",
});

bool isDirectNamedGreeting(const std::string& text) {
    static const std::regex greeting(
        R"(\b(?:hello|hi|good (?:morning|afternoon|evening))(?:\s+po)?[ ,.]+(?:sir|ma(?:'|’)?am|madam|mr\.?|ms\.?|mrs\.?)\s+(?!(?:po|ba|yes|okay|thank|good|hello|this|can|are)\b)[a-z][a-z'-]*\b)",
        std::regex::icase | std::regex::optimize);
    return std::regex_search(text, greeting);
}

static int cueOccurrences(const AhoCorasick& cues, const std::string& text) {
    int count = 0;
    for (const auto& cue : cues.extract(text)) {
        for (auto pos = text.find(cue); pos != std::string::npos; pos = text.find(cue, pos+cue.size()))
            ++count;
    }
    return count;
}

static bool correctInvertedSpeakerRoles(std::vector<Segment>& segments) {
    static const auto collector = makeAC({"am i speaking to", "calling from atom", "mayumi calling",
        "following up on your", "would you be able to make the payment", "can you try to settle",
        "ta-tawag na lang po kami", "mukhang hindi po tayo makaintindihan", "naririnig niyo po ba",
        "pupaito"});
    static const std::regex identity(R"(\bsi\b.{1,80}\bpo ba ito\b)");
    static const auto reply = makeAC({"ito po", "oho, ito nga po", "yes, ma'am", "hindi pa, ma'am"});
    int agentScore = 0, customerScore = 0, customerReplies = 0;
    bool agent = false, customer = false;
    for (const auto& s : segments) {
        const auto raw = lowerAndCollapseSpaces(s.raw_text);
        const int score = cueOccurrences(collector, raw) + (std::regex_search(raw, identity) ? 1 : 0);
        if (s.speaker_role == "agent") {
            agent = true;
            agentScore += score;
            customerReplies += reply.hasAnyWholeWord(raw);
        } else if (s.speaker_role == "customer") {
            customer = true;
            customerScore += score;
        }
    }
    if (!agent || !customer || agentScore || customerScore < 2 || !customerReplies) return false;
    for (auto& s : segments) {
        if (s.speaker_role == "agent") s.speaker_role = "customer";
        else if (s.speaker_role == "customer") s.speaker_role = "agent";
        else continue;
        s.speaker_role_confidence = std::max(s.speaker_role_confidence, .90f);
    }
    return true;
}

static bool pinSpeakerRolesByContext(std::vector<Segment>& segments) {
    struct Track {
        int score = 0, pronouns = 0, words = 0;
    };
    static const AhoCorasick screen = makeAC({
        "forwarded to voicemail", "record your name and reason for calling", "ai assistant recording this call",
        "person you're trying to reach", "person you are trying to reach", "person you're calling is busy",
        "leave a message", "after the tone", "at the tone",
        "huwag ka nang tawag", "huwag ka nang tumawag", "wag ka nang tawag", "wag ka nang tumawag",
        "stop calling",
    });
    static const std::regex collectionPronoun(R"(\b(?:kayo|niyo|ninyo|inyong)\b)");
    std::map<std::string, Track> tracks;
    static const std::regex firstPerson(R"(\b(?:ako|ko|kami|namin|i|my)\b)", std::regex::icase | std::regex::optimize);
    for (const auto& seg : segments) {
        auto& track = tracks[seg.speaker_id];
        const bool negativeCustomer = isNonExecutablePayment(seg.normalized_text) &&
                                      std::regex_search(seg.normalized_text, firstPerson);
        track.score += negativeCustomer ? -3 : 3 * (cueOccurrences(agentTrackCues, lowerAndCollapseSpaces(seg.raw_text)) +
                           isDirectNamedGreeting(seg.raw_text) + isAgentPaymentPrompt(seg.raw_text)) -
                       4 * cueOccurrences(screen, seg.normalized_text);
        track.pronouns += std::distance(std::sregex_iterator(seg.normalized_text.begin(), seg.normalized_text.end(),
                                                            collectionPronoun), std::sregex_iterator());
        track.words += wordCount(seg.normalized_text);
    }
    if (tracks.size() < 2 || tracks.count("")) return false;
    auto rank = [](const Track& t) {
        return std::make_tuple(t.score, t.pronouns, t.words);
    };
    auto agent = std::max_element(tracks.begin(), tracks.end(), [&](const auto& a, const auto& b) {
        return rank(a.second) < rank(b.second);
    });
    // A longer explicit borrower promise cannot identify an agent when both
    // tracks lack agent cues. Retain the established fallback for other speech.
    static const auto ownPromise = makeAC({"i will pay", "i'll pay", "magbabayad ako", "babayaran ko"});
    if (agent->second.score <= 0 && std::any_of(segments.begin(), segments.end(), [](const Segment& turn) {
            return ownPromise.hasAnyWholeWord(turn.normalized_text) && !isNonExecutablePayment(turn.normalized_text);
        })) return false;
    for (auto it = tracks.begin(); it != tracks.end(); ++it)
        if (it != agent && rank(it->second) == rank(agent->second)) return false;
    for (auto& seg : segments) {
        seg.speaker_role = seg.speaker_id == agent->first ? "agent" : "customer";
        seg.speaker_role_confidence = 0.90f;
    }
    return true;
}

static bool isStrongAgentScript(const std::string& text) {
    static const std::vector<std::string> kAgentScriptCues = {
        "this call is recorded",
        "from gcash",
        "i'm gina",
        "this is gina",
        "this is dina",
        "reminder lang",
        "overdue",
        "your total balance",
        "the final amount",
        "due amount",
        "interest at late fees",
        "late payment fee",
        "outstanding balance",
        "customer service",
        "submit ng ticket",
        "submit a ticket",
        "help.gcash",
        "profile then help",
        "gcash help center",
        "gcash app",
        "feel free to contact",
        "for other faqs",
        "visit our website",
        "thank you for taking my call",
        "have a nice day",
        "tawagan na lang",
        "hintayin po namin",
        "we will call",
        "we will wait",
        "payment posting",
        "accredited payment partners",
        "recorded call",
    };
    static const std::regex identityIntro(R"(\bsi\b.{1,60}\bito\b)");
    static const std::regex cardServiceIntro(
        R"(^\s*(?:hi|hello)[\s,.!]+this is (?:[a-z]+[ -]){1,4}card[\s,.!]+your (?:account|balance)\b)");
    return isAgentIdentityPrompt(text) || isDirectNamedGreeting(text) ||
           isAgentPaymentQuestion(text) || containsAny(text, kAgentScriptCues) ||
           containsAny(text, {"good morning", "representative", "ito na si"}) ||
           std::regex_search(text, identityIntro) || std::regex_search(text, cardServiceIntro);
}

static bool isShortAffirmativeResponse(const std::string& text) {
    if (text.find('?') != std::string::npos || wordCount(text) > 10)
        return false;
    static const std::vector<std::string> kAffirmativeCues = {
        "yes",    "yes po", "oo",   "oo po", "opo", "opo po", "apo",
        "apo po", "okay",   "sige", "this",  "ito", "ako po", "speaking",
    };
    static const auto affirmative = makeAC(kAffirmativeCues);
    return affirmative.hasAnyWholeWord(text);
}

static bool isCustomerAnswerAfterPrompt(const std::string& text) {
    if (text.find('?') != std::string::npos)
        return false;
    static const std::vector<std::string> kAgentBillingCues = {
        "honor before",
        "on or before",
        "amounting to",
        "due amount",
        "total balance",
        "outstanding balance",
        "late payment fee",
        "late payment fees",
        "pay for today's",
        "today's installment",
        "quality assurance",
        "recorded for quality",
        "this call is recorded",
        "from gcash",
        "regarding your gloan",
        "regarding your g loan",
        "we noticed",
        "we recommend",
        "i-recommend",
        "recommend na",
        "recommended na",
        "reminder",
        "overdue",
        "account",
        "loan account",
    };
    static const std::vector<std::string> kFirstPersonPaymentCues = {
        "i will pay", "i'll pay", "i can pay", "babayaran ko", "magbabayad ako",
        "pwede ko",   "kaya ko",  "gcash ko",  "send ko",      "transfer ko",
        "can i",      "can pay",  "na-bayaran", "bayaran ngayon",
    };
    bool firstPersonPayment = containsAny(text, kFirstPersonPaymentCues);
    if (!firstPersonPayment && containsAny(text, kAgentBillingCues))
        return false;
    if (!firstPersonPayment &&
        (text.find("pesos") != std::string::npos || text.find("centavos") != std::string::npos) &&
        (text.find("before ") != std::string::npos || text.find("november") != std::string::npos ||
         text.find("december") != std::string::npos || text.find("january") != std::string::npos ||
         text.find("february") != std::string::npos || text.find("march") != std::string::npos ||
         text.find("april") != std::string::npos || text.find("may ") != std::string::npos ||
         text.find("june") != std::string::npos || text.find("july") != std::string::npos ||
         text.find("august") != std::string::npos || text.find("september") != std::string::npos ||
         text.find("october") != std::string::npos)) {
        return false;
    }
    static const std::vector<std::string> kCustomerAnswerCues = {
        "yes",      "oo",     "opo",   "apo",      "okay",  "sige",      "pwede",
        "kaya",     "ngayon", "today", "tomorrow", "bukas", "november",  "gcash ko",
        "sa gcash", "gcash",  "sweldo", "sahod",   "payroll", "bayad", "babayaran",
        "na-bayaran",
    };
    static const auto answers = makeAC(kCustomerAnswerCues);
    if (answers.hasAnyWholeWord(text))
        return wordCount(text) <= 24;
    return isPaymentCommitmentSegment(text);
}

static bool isAgentContinuationAfterScript(const std::string& text) {
    static const std::vector<std::string> kContinuationCues = {
        "pesos",        "centavos",     "insurance",  "interest",     "late fees",
        "place fees",   "balance",      "due amount", "total amount", "outstanding",
        "honor before", "on or before", "november",   "october",      "premier previous installments",
    };
    if (!containsAny(text, kContinuationCues))
        return false;
    if (containsAny(text, {
                              "i will pay",
                              "i'll pay",
                              "i can pay",
                              "babayaran ko",
                              "magbabayad ako",
                              "pwede ko",
                              "gcash ko",
                              "send ko",
                          })) {
        return false;
    }
    return true;
}

static void markRole(Segment& seg, const std::string& role) {
    seg.speaker_role = role;
    seg.speaker_role_confidence = std::max(seg.speaker_role_confidence, 0.9f);
}

static void repairSpeakerRolesByContext(std::vector<Segment>& segments) {
    std::optional<int> lastIdentityPromptIdx;
    std::optional<int> lastPaymentPromptIdx;
    std::optional<int> lastAgentPromptIdx;
    std::optional<int> lastAgentScriptIdx;

    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
        auto& seg = segments[i];
        const std::string& text = seg.normalized_text;
        const auto raw = lowerAndCollapseSpaces(seg.raw_text);
        bool agentCue = isStrongAgentScript(raw) || isStrongAgentScript(text) || agentTrackCues.hasAny(raw);
        bool afterIdentity =
            lastIdentityPromptIdx && (i - *lastIdentityPromptIdx) > 0 && (i - *lastIdentityPromptIdx) <= 6;
        bool afterPayment =
            lastPaymentPromptIdx && (i - *lastPaymentPromptIdx) > 0 && (i - *lastPaymentPromptIdx) <= 6;
        bool afterAgentPrompt =
            lastAgentPromptIdx && (i - *lastAgentPromptIdx) > 0 && (i - *lastAgentPromptIdx) <= 3;
        bool afterAgentScript =
            lastAgentScriptIdx && (i - *lastAgentScriptIdx) > 0 && (i - *lastAgentScriptIdx) <= 4;
        const bool customerAnswerAfterPrompt =
            (afterPayment || afterAgentPrompt) && isCustomerAnswerAfterPrompt(text);
        if (!agentCue && afterAgentScript && !customerAnswerAfterPrompt &&
            isAgentContinuationAfterScript(text)) {
            agentCue = true;
        }
        bool customerCue =
            !agentCue && raw.find('?') == std::string::npos &&
            ((afterIdentity && isShortAffirmativeResponse(text)) ||
                          customerAnswerAfterPrompt);

        if (customerCue && seg.speaker_role != "customer") {
            markRole(seg, "customer");
        } else if (agentCue && seg.speaker_role != "agent") {
            markRole(seg, "agent");
        }

        if (seg.speaker_role == "agent") {
            if (agentCue)
                lastAgentScriptIdx = i;
            if (isAgentIdentityPrompt(text) || isAgentIdentityPrompt(raw))
                lastIdentityPromptIdx = i;
            if (isAgentPaymentQuestion(text) || (agentCue && raw.find('?') != std::string::npos &&
                                                (text.find("bayad") != std::string::npos ||
                                                 text.find("pay") != std::string::npos))) {
                lastPaymentPromptIdx = i;
                lastAgentPromptIdx = i;
            } else if (extractDatePhrase(text) || (agentCue && raw.find('?') != std::string::npos)) {
                lastAgentPromptIdx = i;
            }
        }
    }
    if (lastAgentScriptIdx && !segments.empty() &&
        std::all_of(segments.begin(), segments.end(), [&](const auto& s) { return s.speaker_id == segments.front().speaker_id; }) &&
        std::none_of(segments.begin(), segments.end(),
            [](const auto& s) { return s.speaker_role == "customer"; })) {
        for (auto& seg : segments)
            if (seg.speaker_role == "unknown") markRole(seg, "agent");
    }
}

static std::pair<std::optional<std::string>, std::string>
extractPromiseFeatures(const std::vector<Segment>& segments) {
    std::string promiseStrength = "none";
    std::optional<std::string> bestDeadline;
    std::tuple<int, int, int> bestScore{0, 0, -1};
    std::optional<int> lastPaymentPromptId;
    std::optional<std::string> lastAgentProposedDate;
    std::optional<int> lastAgentDateProposalId;

    for (auto& seg : segments) {
        auto& text = seg.normalized_text;
        int segId = seg.segment_id;
        if (seg.speaker_role == "agent") {
            auto agentDate = extractDatePhrase(text);
            if (isAgentPaymentPrompt(text) || isAgentPaymentQuestion(text)) {
                lastPaymentPromptId = segId;
                if (agentDate) {
                    lastAgentProposedDate = agentDate;
                    lastAgentDateProposalId = segId;
                }
                continue;
            }
            if (agentDate) {
                lastAgentProposedDate = agentDate;
                lastAgentDateProposalId = segId;
            }
            continue;
        }
        if (seg.speaker_role != "customer")
            continue;

        bool recentPrompt =
            lastPaymentPromptId && (segId - *lastPaymentPromptId) > 0 && (segId - *lastPaymentPromptId) <= 8;
        auto datePhrase = extractDatePhrase(text);
        std::istringstream iss(text);
        int wc = 0;
        std::string w;
        while (iss >> w)
            ++wc;
        bool shortDateResp = datePhrase && wc <= 8 && text.find('?') == std::string::npos;
        bool recentDateProposal = lastAgentDateProposalId && (segId - *lastAgentDateProposalId) > 0 &&
                                  (segId - *lastAgentDateProposalId) <= 5;
        bool affirmativeToDatedPrompt =
            recentPrompt && lastAgentProposedDate && isShortAffirmativeResponse(text);
        if (!affirmativeToDatedPrompt && recentDateProposal && lastAgentProposedDate)
            affirmativeToDatedPrompt = isShortAffirmativeResponse(text);
        if (!datePhrase && affirmativeToDatedPrompt)
            datePhrase = lastAgentProposedDate;

        if (!isPaymentCommitmentSegment(text) && !(recentPrompt && shortDateResp) &&
            !affirmativeToDatedPrompt)
            continue;

        std::string segStrength = detectPromiseStrength(text);
        if (segStrength == "none" && recentPrompt && (shortDateResp || affirmativeToDatedPrompt))
            segStrength = "strong";
        if (strengthRank(segStrength) > strengthRank(promiseStrength))
            promiseStrength = segStrength;

        if (!datePhrase)
            continue;
        auto score = std::make_tuple(strengthRank(segStrength), deadlineRank(datePhrase), segId);
        if (score >= bestScore) {
            bestScore = score;
            bestDeadline = datePhrase;
        }
    }
    if (bestDeadline && promiseStrength == "none")
        promiseStrength = "weak";
    return {bestDeadline, promiseStrength};
}

// ── ConversationFeatures 构建器 ───────────────────────────────────────────────
ConversationFeatures buildConversationFeatures(const std::vector<Segment>& segments) {
    ConversationFeatures f;
    std::string customerText;
    for (const auto& seg : segments) {
        if (seg.speaker_role == "customer") customerText += seg.normalized_text + " ";
    }
    f.amount_due_php = extractBillAmount(segments);

    auto [promisedDate, promiseStrength] = extractPromiseFeatures(segments);
    f.promised_payment_date = promisedDate;
    f.promise_strength = promiseStrength;

    static const std::vector<std::string> kRefusal = {
        // 规范化后的形式（hindi→no, magbabayad→pay）
        "cannot pay",
        "can't pay",
        "wala akong",
        "wala pang",
        "not able to pay",
        "not able",
        "no money",
        "no i will not",
        "not gonna pay",
        "will not pay",
        // 规范化后存活的他加禄语拒绝标记
        "ayoko",
        "ayaw",
        "tigilan",
        "huwag tumawag",
        "i refuse",
    };
    f.has_refusal_signal = isPaymentRefusal(customerText);
    for (auto& cue : kRefusal)
        if (customerText.find(cue) != std::string::npos) {
            f.has_refusal_signal = true;
            break;
        }

    detectIdentityFeatures(segments, f);

    f.dominant_emotion_hint = detectEmotion(customerText);
    return f;
}

NormalizedCall normalizeCall(const std::string& callId, const std::string& language, int64_t callTime,
                             const std::vector<Segment>& segments) {
    NormalizedCall nc;
    nc.call_id = callId;
    nc.call_time = callTime;
    std::string raw;
    for (const auto& segment : segments)
        raw += segment.raw_text + " ";
    nc.detected_language = raw.empty() && !language.empty() ? language : detectLanguage(raw);
    for (auto segment : segments) {
        segment.normalized_text = normalizeText(segment.raw_text, nc.detected_language);
        if (segment.normalized_text.empty())
            continue;
        segment.segment_id = static_cast<int>(nc.segments.size()) + 1;
        segment.promise_strength = detectPromiseStrength(segment.normalized_text);
        segment.emotion_hint = detectEmotion(segment.raw_text);
        nc.segments.push_back(std::move(segment));
    }
    if (!correctInvertedSpeakerRoles(nc.segments) && !pinSpeakerRolesByContext(nc.segments))
        repairSpeakerRolesByContext(nc.segments);
    // After an explicit customer commitment, a standalone "try ko ulit" means
    // retrying the transaction. An intervening withdrawal ends that context.
    static const auto firstPersonPayment = makeAC({"magbabayad ako", "babayaran ko", "i will pay", "i'll pay"});
    bool committed = false;
    for (auto& s : nc.segments) {
        if (s.speaker_role == "customer") {
            auto& text = s.normalized_text;
            if (isPaymentRefusal(text)) committed = false;
            else if (committed && isPaymentRetryPhrase(text)) {
                text = "retry";
                s.promise_strength = "none";
            } else if (s.promise_strength == "weak") committed = false;
            else if (s.promise_strength == "strong" && firstPersonPayment.hasAnyWholeWord(text) &&
                     !isAgentPaymentQuestion(text)) committed = true;
        }
        if (!nc.combined_normalized_text.empty()) nc.combined_normalized_text += ' ';
        nc.combined_normalized_text += s.normalized_text;
    }
    // Mono diarization can label the tail of an agent's requested name as
    // customer. A name-only continuation has no affirmative/first-person answer.
    for (size_t i = 1; i < nc.segments.size(); ++i) {
        auto& turn = nc.segments[i];
        const auto& previous = nc.segments[i-1];
        static const std::regex nameTail(R"(^[ ,.]*[a-z'-]+(?:[ ,]+[a-z'-]+){0,4}[ .]*$)");
        static const auto notName = makeAC({"i", "am", "my", "ako", "ko", "kami", "can", "you", "hello",
                                             "saan", "bakit", "thank", "hindi", "no", "please", "yes"});
        if (turn.speaker_role == "customer" && previous.speaker_role == "agent" &&
            turn.speaker_id == previous.speaker_id && isAgentIdentityPrompt(lowerAndCollapseSpaces(previous.raw_text)) &&
            !notName.hasAnyWholeWord(turn.normalized_text) &&
            std::regex_match(lowerAndCollapseSpaces(turn.raw_text), nameTail) &&
            !isCustomerIdentityConfirmation(lowerAndCollapseSpaces(turn.raw_text), true) &&
            !isPaymentCommitmentSegment(turn.normalized_text) && !identifiesAsRelative(turn.raw_text))
            markRole(turn, "agent");
    }
    nc.conversation_features = buildConversationFeatures(nc.segments);
    return nc;
}

} // namespace vr
