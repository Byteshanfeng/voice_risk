#include "rule_engine_internal.h"
#include "label_fusion.h"
#include "normalizer.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <regex>

namespace vr {

using namespace rule_engine_internal;

// ── 意愿度 ───────────────────────────────────────────────────────────────
// 检查是否为硬阻塞联系人（第三方、语音信箱等），
// 此时没有借款人的交互信号，意愿度为零。
bool rule_engine_internal::isContactHardBlocked(const std::vector<Segment>& segments) {
    auto customerSegs = filterCustomer(segments);
    std::string combined;
    for (auto* s : customerSegs)
        combined += s->normalized_text + " ";
    // BUG-FIX: 使用全局 kAcThirdParty/kAcVoicemail——之前被重新定义为 static 局部变量
    return thirdPartyReplies.hasAnyWholeWord(combined) || kAcThirdParty.hasAny(combined) || kAcVoicemail.hasAny(combined);
}

bool rule_engine_internal::isIdentityCheck(const Segment& turn) {
    static const auto identity = makeAC({"makausap", "makausip", "kausap ko", "ba ito", "is this", "can i speak",
        "may i speak", "am i speaking", "verify your identity", "ang identity", "last four digits",
        "date of birth", "ikaw ba si", "sino po ito", "full name", "birthday", "permanent address"});
    return turn.speaker_role == "agent" && !asksForPayment(turn.normalized_text) &&
           identity.hasAnyWholeWord(turn.raw_text);
}

// ── 联系有效性 ─────────────────────────────────────────────────────

// 菲律宾家庭/共享手机短语——借款人并非通话方。
static bool hasFamilySharedPhone(const std::string& text) {
    static const AhoCorasick kAcFamily = makeAC({
        "this is his wife",
        "this is her husband",
        "mother speaking",
        "father speaking",
        "sister speaking",
        "brother speaking",
        "family phone",
        "shared phone",
        "asawa ko siya",
        "nanay ko siya",
        "tatay ko siya",
        "kapatid ko siya",
        "anak ko siya",
        "lolo ko siya",
        "lola ko siya",
        "pinsan ko siya",
        "hindi siya nandito",
        "wala siya",
        "nasa labas siya",
        "nasa trabaho siya",
        "hindi siya available",
        "he is not here",
        "she is not here",
        "he is out",
        "she is out",
        "he will call",
        "she will call",
        "hindi ito siya",
        "hindi siya ito",
        "iba ako",
        "ibang tao",
        "pasabihin ko sa kanya",
        "pakisabi sa kanya",
        "tell him",
        "tell her",
        "speaking on behalf",
    });
    return kAcFamily.hasAnyWholeWord(text) || identifiesAsRelative(text);
}

// 强自我身份确认短语
static bool hasSelfConfirmation(const std::string& text) {
    static const AhoCorasick kAcSelf = makeAC({
        "yes this is",
        "yes speaking",
        "yes that's me",
        "yes it's me",
        "oo ako ito",
        "oo ako nga",
        "ako nga ito",
        "ako po ito",
        "ako po nga",
        "i am the account holder",
        "ako ang account holder",
        "utang ko",
        "loan ko",
        "account ko",
        "gloan ko",
    });
    return kAcSelf.hasAnyWholeWord(text);
}

static const auto thirdPartyRelay = makeAC({"pake-remind si", "paki-remind si", "i-remind si",
    "pasabi na lang", "pwede pong pasabi", "pasabi na may overdue",
    "sabihan nyo po", "sabihan niyo po", "sabihan lang po", "pakisabihan na lang po",
    "magpaparelay lang po", "kikisuyo lang po",
    "makikisuyo lang naman po", "magparililang po ng message",
    "magpa-relay lang po ng message", "magparelay lang po ng message",
    "pakisabi nilang po", "makikisuyo lang sana", "makikisuyo na lang po sana",
    "pakisabi kay", "paki-sabi kay", "pakisabi po kay", "paki sabi kay",
    "pakisabi na lang po", "paki sabi na lang po", "pakisabi nang po", "paki sabi nang po",
    "makikisuyo na lang po", "hindi po kami makaka-disclose", "di po kami makaka-disclose",
    "nanjan po ba si", "nandiyan po ba si",
    "pakainform na lang po si", "paki-inform na lang po si", "paki inform na lang po si",
    "paki-inform si", "pakainform si", "paki inform si",
    "pakia-advice na lang po si", "paki-advice na lang po si", "paki-advise na lang po si",
    "paka-advice na lang po si", "paka-advise na lang po si", "akin sabihan nalang", "paki sabi po",
    "paki advice na lang po si", "pakia-advise na lang po si", "paki-advice si", "paki-advise si",
    "please remind him", "please remind her", "please tell him", "please tell her",
    "please ask him", "please ask her"});

bool rule_engine_internal::hasThirdPartyRelay(const Segment& turn) {
    if (!extractFilteredHits(thirdPartyRelay, turn.normalized_text, turn.raw_text, true).empty()) return true;
    // Whisper can insert pauses/ellipses inside a relay request, not just after it.
    static const std::regex pause(R"([,.!?;:]+|…)", std::regex::optimize);
    static const std::regex whitespace(R"(\s+)", std::regex::optimize);
    const auto text = std::regex_replace(std::regex_replace(turn.raw_text, pause, " "), whitespace, " ");
    return !extractFilteredHits(thirdPartyRelay, turn.normalized_text, text, true).empty();
}

bool hasConfirmedThirdPartyIdentity(const std::vector<Segment>& segments) {
    static const auto reference = makeAC({"you are a trusted contact", "as a contact reference",
        "recommended contact person", "ano-ano po natin si", "anu-ano niyo po siya",
        "kaano ninyo po si", "kaano ano niyo po si",
        "reference po kayo ni", "reference kayo ni", "kaano ana mo siya", "kaano-ano mo siya",
        "provided nyang contact reference", "provided nyang contact references", "hamag-anak", "kamag-anak",
        "nilagay na emergency contact", "nilagay na contact reference",
        "you are the emergency contact", "you are an emergency contact", "you are the reference"});
    static const std::regex addressedReferences(
        R"(\b(?:isa (?:po )?kayo|kayo (?:po )?(?:kasi )?ang|you are)\b[^.!?]*\b(?:contact references?|emergency contact|contact person|trusted person)\b)",
        std::regex::icase | std::regex::optimize);
    static const auto disownsBorrower = makeAC({"not the borrower", "not the account holder",
        "don't know him", "don't know her", "do not know him", "do not know her", "hindi ko kilala",
        "hindi ko po kilala", "hindi ako si", "hindi po ito si", "hindi po iba po", "not me"});
    static const std::regex deniesKnowing(
        R"(\b(?:hindi|no|di)\s+ko\s+(?:(?:po|talaga|siya)\s+){0,3}(?:kilala|kilalayan)\b)",
        std::regex::icase | std::regex::optimize);
    static const auto intermediary = makeAC({"kaibigan lang po", "sasabihin ko po sa kanya",
        "sasabihin ko sa kanya", "sasabihan ko po", "hiram ko ang cellphone niya",
        "hiniram ko ang cellphone niya", "wala akong contact sa kanya", "wala na akong contact sa kanya",
        "sasabihin ko na lang sa kanya"});
    static const std::regex referenceIdentity(
        R"(\b(?:this is|i am|i'm) (?:just |only )?(?:(?:his|her|their|the|a) )?(?:contact reference|reference)\b)",
        std::regex::icase | std::regex::optimize);
    static const std::regex addressedRelative(R"(\bas (?:his|her|their) (?:sister|brother|wife|husband|mother|father|relative)\b)",
        std::regex::icase | std::regex::optimize);
    static const auto atWork = makeAC({"nasa trabaho na po", "nasa trabaho na", "nasa work na",
        "nasa-work siya", "nasa work siya", "wala na siya rito", "wala na siya dito", "wala pa siya dito"});
    static const auto firstPerson = makeAC({"ako", "i am", "i'm"});
    const Segment* lookup = nullptr;
    for (const auto& turn : segments) {
        const auto text = toLowerAsciiSafe(turn.raw_text + " " + turn.normalized_text);
        if (turn.speaker_role == "customer") {
            if (hasWholeWordIn(text, "since the last call was silent") || hasWholeWordIn(text, "call was silent"))
                continue;
            if (identifiesAsRelative(turn.raw_text) || hasFamilySharedPhone(turn.normalized_text) ||
                std::regex_search(turn.raw_text, referenceIdentity) ||
                disownsBorrower.hasAnyWholeWord(text) || thirdPartyReplies.hasAnyWholeWord(text) ||
                std::regex_search(text, deniesKnowing) || intermediary.hasAnyWholeWord(text))
                return true;
            // This is an answer about the person being sought, never "I am at work".
            if (lookup && turn.segment_id - lookup->segment_id <= 3 &&
                turn.start_ms - lookup->end_ms <= 15000 && atWork.hasAnyWholeWord(text) &&
                !firstPerson.hasAnyWholeWord(text))
                return true;
            lookup = nullptr;
        } else if (turn.speaker_role == "agent") {
            if (hasThirdPartyRelay(turn) ||
                !extractFilteredHits(reference, turn.normalized_text, turn.raw_text, true).empty() ||
                std::regex_search(turn.raw_text, addressedReferences) ||
                std::regex_search(turn.raw_text, addressedRelative))
                return true;
            if (isIdentityCheck(turn)) lookup = &turn;
            else if (turn.raw_text.find('?') != std::string::npos) lookup = nullptr;
        }
    }
    return false;
}

const AhoCorasick& rule_engine_internal::automatedPaymentBroadcastCues() {
    static const auto automatedPaymentBroadcast = makeAC({
        "maagang pagbabayad", "makakatulong sa iyong credit score", "pakisettle na sa app", "paki-settle na sa app",
        "ang pagbabayad ngayon ay makakatulong", "kindly disregard this message",
        "baliwalain ang mensahing ito", "reminder po ito mula sa", "reminder mula sa",
        "ang iyong utang", "upcoming due date mo in", "your approved loan limit",
        "sa lalong madaling panahon", "due tomorrow at ang amount", "do tomorrow at ang amount",
        "bayad niyo sa lalong madaling panahon",
        "pakivali wala ang mensahing ito", "pakiwalang bahala ang mensaheng ito",
        "pakitundaan na due date mo", "maayos ang credit record mo", "mag-login sa tiktok",
        "ito si mayumi mula sa",
        "open the atome app and pay now", "open the atomi app and pay now",
        "open the dome app and pay now", "dome app and pay now", "pag-sign up sa domi app at pay now",
        "your balance is overdue. please pay today to keep your", "your account is critically overdue",
        "your balance of card bill is past", "open your atomi-f",
        "please pay today to keep your account", "please pay to date to keep your account",
        "please stay to date to keep your account", "two days overdue. please pay today to restore normalcy",
        "friendly reminder mula sa", "pakitandaan na due date mo na ngayon", "magyaring magbayad sa oras",
        "mangyaring ayusin at confirmahin ang repayment", "ang magandang payment record ay makakatulong",
        "ang pagbabayad ngayon ay makakatulong",
        "tiktok paylater page sa loob ng tiktok app", "third-party lender na licenciado",
        "pwede mong bayaran ang utang mo sa tiktok",
        "at ang kailangan mong bayaran", "tiktok paylater bill", "tiktok paylator bill",
        "tiktok pay later", "tiktok pay late", "tiktok paylates", "tiktok trash loan",
        "pay later bill mo", "pay later, bill mo", "inter bill mo", "third bill mo",
        "mangyaring magbayad agad", "card bill is due today", "please settle now in the app",
        "your card bill ay due today", "reminder po ito from atom", "check the bill on your app",
        "your sp later bill", "your spaylater bill", "avoid your shopee account be frozen",
        "kindly disregard this message if payment has already been made",
        "kindly disregard this call", "payment of card bill is past due", "payment of card bill is overdue",
        "atomi cardholler", "atomikard holler", "atomicardholler", "atomicard holler",
        "open your atomi app", "and tap pay now", "atome cardholder", "card bill is overdue",
        "your loan on time", "good credit standing",
        "add yun pa po kayo", "andiyan pa po kayo", "kung seto na po ito",
        "please disregard this message", "kung settled na", "importanting paalala mula sa",
        "importanteng paalala mula sa", "hindi na madadagdagan ang late fee",
        "paalala na ang iyong utang ay kailangan ng bayaran", "paalala na ang iyong utan ay kailangan ng bayaran",
        "tumatawag ako upang ipaalala", "inirerecommenda namin na bayaran mo ito",
        "tatawag kaming muli upang kumpermahin ang iyong pagbabayad"
    });
    return automatedPaymentBroadcast;
}

bool rule_engine_internal::isAutomatedNoHumanBroadcast(const std::vector<Segment>& segments, const ContactLabel& contact) {
    if (!isNoHumanContact(contact)) return false;
    if (contact.invalid_reason == "automated_broadcast") return true;
    std::map<std::string, std::string> scripts;
    for (const auto& turn : segments)
        scripts[turn.speaker_id] += " " + toLowerAsciiSafe(turn.raw_text) + " " + turn.normalized_text;
    static const std::regex whitespace(R"(\s+)", std::regex::optimize);
    for (const auto& [speaker, script] : scripts)
        if (automatedPaymentBroadcastCues().hasAny(std::regex_replace(script, whitespace, " ")))
            return true;
    return false;
}

ContactLabel detectContactEffectiveness(const NormalizedCall& nc, bool acceptedPayment) {
    if (nc.segments.empty()) {
        ContactLabel contact;
        contact.contact_type = "no_human";
        contact.confidence = 1.0f;
        contact.invalid_reason = "no_speech";
        return contact;
    }
    auto& conv = nc.conversation_features;
    auto& combined = nc.combined_normalized_text;
    auto customerSegs = filterCustomer(nc.segments);

    static const auto broadcast = makeAC({
        "your code is", "friendly reminder mula sa", "dumating na ang gantim", "tumating na ang gantim",
        "dumating na ang ganting", "ganting pala", "ganteng pala", "may nakaabang pa para sa iyo",
        "pwede mo lang kunin ang next loan mo", "cash reward kayo na pwedeng",
        "malapit ng mag-expire ang approved", "credit limit mo. kung mag-a-apply ka ulit",
        "please ignore this message"
    });
    const auto& automatedPaymentBroadcast = automatedPaymentBroadcastCues();

    static const auto brokenLine = makeAC({
        "hindi ko marinig ng maayos", "no ko marinig", "no ko marini", "no namin kayong marinig",
        "sorry no kita marinig", "i can't hear you", "mukhang no tayo magkaintindihan",
        "mukhang no tayo makaimtindihan", "mukhang no po tayo magkaintingbihan",
        "mukhang no tayo magkaintingbihan", "muhang no po malinaw ang", "muhang no malinaw ang",
        "no ko po masyadong naintindihan", "no ko masyadong naintindihan", "mukhang mahina ang signal",
        "wala akong nare-receive na", "valid response sa kabilang linya",
        "since the last call was silent", "call was silent"
    });
    static const auto nonCollectionBroadcast = makeAC({"dumating na ang gantimpala", "dumating na ang ganting pala",
        "tumating na ang gantim pala", "may nakaabang pa para sa iyo",
        "nabigyan ka ng exclusive new customer credit limit", "may naka-reserve po kayong loan limit",
        "may boost voucher hanggang", "mag-apply sa mopeso", "mag-register at i-check kung may loan options",
        "hello po this is mopeso customer service", "hello po, this is mopeso, customer service",
        "this is mopeso customer service", "this is mopeso, customer service",
        "qualified ka na", "aprove na ang", "approved na ang", "free bonus sa account mo",
        "available loan amount mo", "mag-withdraw today", "mag withdraw today",
        "withdraw para maklame", "verification code is"});
    static const auto holdQueue = makeAC({"please stay on the line as our team is currently",
        "experiencing a higher volume of calls"});
    static const std::regex otp(
        R"(\b(?:your code is|verification code is)\b(?:(?:[\s,.:;-]|…)*(?:[0-9]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine)\b)){4,}\b)",
        std::regex::icase | std::regex::optimize);
    static const auto referenceWarning = makeAC({
        "matawagan na po ni company", "matawagan ang", "matawagan po", "matatawagan",
        "tatawagan namin ang", "tatawagan po", "tatawagan din", "baka matawagan"
    });
    static const auto addressedReference = makeAC({"isa po kasi kayo", "you are", "kayo po ang", "kayo ang"});
    bool previousWarning = false, previousAddress = false, speakingToReference = false;
    bool agentCannotHear = false;
    const auto& firstSpeaker = nc.segments.front().speaker_id;
    const bool singleTrack = std::all_of(nc.segments.begin(), nc.segments.end(), [&](const auto& seg) {
        return seg.speaker_id == firstSpeaker;
    });
    std::optional<std::string> broadcastTrack;
    std::map<std::string, std::string> broadcastScripts;
    bool recordedPaymentNotice = singleTrack && automatedPaymentBroadcast.hasAny(combined);
    if (singleTrack && broadcast.hasAny(combined))
        broadcastTrack = firstSpeaker;
    bool heardDebtContext = false, directedPaymentQuestion = false;
    bool contextualBusinessReply = false, repliedWithMethod = false;
    bool substantiveCustomerDialogue = false;
    bool namedGreeting = false, namedSubstantiveReply = false;
    unsigned namedReplies = 0;
    bool agentAskedInteractive = false, agentThankedConfirmation = false;
    bool queriedIdentity = false;
    unsigned stereoCustomerTurns = 0;
    const Segment* lastAgent = nullptr;
    const Segment* lastNamedPaymentPrompt = nullptr;
    const Segment* lastNamedCallback = nullptr;
    int methodDiscussion = -10;
    static const auto methodPrompts = makeAC({"payment method", "payment channel", "through", "via", "over the counter",
                                            "saan po kayo magbabayad", "saan mo ito babayaran"});
    static const auto substantivePayment = makeAC({
        "i will pay", "i can pay", "cannot pay", "can't pay", "i already paid", "i have paid",
        "i will be sending it",
        "magbabayad ako", "magbabayaran ko", "bayaran ko", "nagbabayad ako", "nagbayad ako", "ako magbabayad", "i paid", "babayaran ko", "ibabayad ko", "nakapagbayad na",
        "walang pambayad", "wala akong pera", "wala pa akong pera", "hindi makabayad", "walang pera"
    });
    // A borrower can acknowledge their own debt without making a dated
    // promise. Whisper sometimes joins the enclitic to the payment verb.
    static const std::regex directedBorrowerPayment(
        R"(\bmagbabaya[dg](?:\s*(?:naman|man)|\s+(?:ako|kami))?(?:\s+po)?\s+sa\s+(?:inyo|iyo)\b)",
        std::regex::optimize);
    static const auto businessTopic = makeAC({"balance", "loan", "pay", "repayment", "settle", "bayad", "utang",
        "installment", "your bill", "bill is", "card statement", "credit card", "collections",
        "over june", "inquiry", "quote"});
    static const auto specificReply = makeAC({"gcash", "bank transfer", "e-wallet", "salary", "sweldo", "sahod",
                                             "tomorrow", "today", "next week", "bukas", "mamaya"});
    static const auto partialPayment = makeAC({"partial payment", "partial na tayo", "payment plan",
                                               "makakapag-partial", "makakapag partial"});
    static const auto paymentReflection = makeAC({"nabawas na", "na-bawas na", "nag-reflect",
        "nagreflect", "payment reflected", "payment was deducted"});
    static const std::regex duration(R"(\b(?:\d+|one|two|three|four|five|six|seven)\s+(?:days?|weeks?)\b)",
                                     std::regex::icase | std::regex::optimize);
    static const auto balanceTiming = makeAC({"remaining balance", "ilang days", "how many days", "kailan"});
    static const std::regex confirmation(R"(\btama(?: po)?\s*\?\s*$)", std::regex::icase | std::regex::optimize);
    static const auto callback = makeAC({"call you back", "call you again", "tawagan ulit",
                                         "tawagan kita", "tawagan kayo", "tawag ulit", "callback"});
    static const std::regex assent(R"(^[ .,!]*(?:(?:ay|ai|ah)[ ,.!]+)?(?:yes|oo|opo|sige|okay)\b)");
    static const std::regex clock(R"(\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:1[0-2]|[1-9])\s*[ap]\.?\s*m\b)");
    static const auto referenceAttribution = makeAC({"bilang isa sa kanya reference", "bilang contact reference",
                                                    "bilang reference", "as a contact reference", "as his reference",
                                                    "as her reference", "hindi niyo po kelala", "hindi niyo po kilala"});
    static const auto firstPerson = makeAC({"ako", "ko", "akong", "akin", "kami", "i", "my", "cannot", "can't"});
    static const auto money = makeAC({"bayad", "magbabay", "pambayad", "sweldo", "sahod", "pera", "pay", "transfer",
                                      "repayment", "hiniram", "utang", "principal", "receivable", "nag-cash in"});
    static const auto whereToPay = makeAC({"saan", "how do i", "where do i"});
    static const std::regex nonlexical(R"(^[ .,!?]*(o{3,}|u+h+|h+m+|m{2,}|a+h+|uh-huh|uh-uh)[ .,! ?]*$)");
    auto hasWords = [&](const Segment& turn) {
        return !turn.normalized_text.empty() && !std::regex_match(turn.normalized_text, nonlexical);
    };
    for (const auto& seg : nc.segments) {
        // A mono robot can be split across guessed roles. Its entire physical
        // track is still the broadcast script, including the verbatim ASR cues.
        if (seg.speaker_role == "agent" || singleTrack) {
            broadcastScripts[seg.speaker_id] += " " + toLowerAsciiSafe(seg.raw_text);
            if (automatedPaymentBroadcast.hasAny(seg.normalized_text) ||
                automatedPaymentBroadcast.hasAny(toLowerAsciiSafe(seg.raw_text)))
                recordedPaymentNotice = true;
        }
        if (seg.speaker_role == "customer") {
            const auto raw = toLowerAsciiSafe(seg.raw_text);
            if (singleTrack && (brokenLine.hasAny(seg.normalized_text) || brokenLine.hasAny(raw))) {
                agentCannotHear = true;
                continue;
            }
            if (automatedPaymentBroadcast.hasAny(raw) || automatedPaymentBroadcast.hasAny(seg.normalized_text)) {
                recordedPaymentNotice = true;
                continue; // A guessed robot sentence is not borrower negotiation.
            }
            if (!singleTrack && hasWords(seg) && !isLikelyAgentScriptLeak(seg.normalized_text))
                ++stereoCustomerTurns;
            // Require a reply to a real agent question, rather than treating
            // unrelated listener speech over a one-way script as interaction.
            if (!singleTrack && lastAgent && lastAgent->raw_text.find('?') != std::string::npos &&
                !isIdentityCheck(*lastAgent) && seg.segment_id - lastAgent->segment_id <= 2 &&
                seg.start_ms - lastAgent->end_ms <= 15000 && isSubstantiveCustomerTurn(seg) &&
                !isLikelyAgentScriptLeak(seg.normalized_text))
                substantiveCustomerDialogue = true;
            if (agentCannotHear && heardDebtContext && seg.segment_id - methodDiscussion <= 4 && wordCount(raw) <= 3) {
                const auto spoken = inferPaymentMethod(raw);
                if (spoken && *spoken != "app" && *spoken != "customer_service" && customerPaymentMethod(seg) == spoken)
                    repliedWithMethod = true;
            }
            if (substantivePayment.hasAnyWholeWord(raw) ||
                (!singleTrack && heardDebtContext && std::regex_search(raw, directedBorrowerPayment)) ||
                (heardDebtContext && (hasUnresolvedPaymentDispute({seg}) ||
                    (firstPerson.hasAnyWholeWord(raw) && hasWholeWordIn(raw, "nasa")))) ||
                (heardDebtContext && money.hasAny(raw) &&
                 (firstPerson.hasAnyWholeWord(raw) || whereToPay.hasAnyWholeWord(raw)) &&
                 !isLikelyAgentScriptLeak(seg.normalized_text)))
                contextualBusinessReply = true;
            if (lastAgent && directedPaymentQuestion && seg.segment_id - lastAgent->segment_id <= 2 &&
                (specificReply.hasAnyWholeWord(seg.normalized_text) || money.hasAny(raw) ||
                 (queriedIdentity && (hasSpecificDeadline(extractDatePhrase(seg.normalized_text)) ||
                                      std::regex_search(raw, duration))) ||
                 hasWholeWordIn(raw, "late") || hasWholeWordIn(raw, "delayed"))) contextualBusinessReply = true;
            auto answersRecent = [&](const Segment* prompt) {
                return prompt && seg.segment_id - prompt->segment_id <= 3 && seg.start_ms - prompt->end_ms <= 15000;
            };
            const bool answersPayment = answersRecent(lastNamedPaymentPrompt);
            const bool answersCallback = answersRecent(lastNamedCallback);
            if ((answersPayment || answersCallback) && isWillingnessEligibleCustomerSegment(seg)) {
                const bool substantive = (answersPayment &&
                    (specificReply.hasAnyWholeWord(seg.normalized_text) || partialPayment.hasAnyWholeWord(raw) ||
                     paymentReflection.hasAnyWholeWord(raw) || std::regex_search(raw, duration) ||
                     hasSpecificDeadline(extractDatePhrase(seg.normalized_text)) ||
                     (firstPerson.hasAnyWholeWord(raw) && money.hasAny(raw)))) ||
                    (answersCallback && std::regex_search(raw, clock));
                namedSubstantiveReply |= substantive;
                if (substantive || (raw.find('?') == std::string::npos && std::regex_search(raw, assent)))
                    ++namedReplies;
            }
            continue;
        }
        // On a mono recording a statement that the agent cannot hear the callee can
        // itself be left unassigned. An unknown turn on a separate track is ambiguous.
        if (singleTrack && seg.speaker_role == "unknown")
            agentCannotHear |= brokenLine.hasAny(seg.normalized_text) ||
                               brokenLine.hasAny(toLowerAsciiSafe(seg.raw_text));
        if (seg.speaker_role != "agent") continue;
        lastAgent = &seg;
        queriedIdentity |= isIdentityCheck(seg);
        const auto rawLower = toLowerAsciiSafe(seg.raw_text);
        agentAskedInteractive |= isIdentityCheck(seg) || isAgentPaymentQuestion(seg.normalized_text) ||
                                 hasWholeWordIn(rawLower, "last four digits") ||
                                 hasWholeWordIn(rawLower, "mobile number na naka-register");
        agentThankedConfirmation |= hasWholeWordIn(rawLower, "thank you for the confirmation") ||
                                    hasWholeWordIn(rawLower, "thank you sa pag-confirm") ||
                                    hasWholeWordIn(rawLower, "salamat po sa pag-confirm") ||
                                    hasWholeWordIn(rawLower, "thank you po for confirming") ||
                                    hasWholeWordIn(rawLower, "thank you for confirming") ||
                                    hasWholeWordIn(rawLower, "take note of your confirmation") ||
                                    hasWholeWordIn(rawLower, "payment confirmation");
        if (methodPrompts.hasAnyWholeWord(seg.normalized_text) ||
            (hasWholeWordIn(seg.raw_text, "or") && inferPaymentMethod(seg.raw_text)))
            methodDiscussion = seg.segment_id;
        heardDebtContext |= businessTopic.hasAny(seg.normalized_text);
        directedPaymentQuestion = isAgentPaymentQuestion(seg.normalized_text) ||
                                  (heardDebtContext && hasWholeWordIn(rawLower, "kailan") && rawLower.find('?') != std::string::npos) ||
                                  (seg.raw_text.find('?') != std::string::npos && businessTopic.hasAny(seg.normalized_text));
        namedGreeting |= isDirectNamedGreeting(seg.raw_text);
        if (namedGreeting) {
            if (directedPaymentQuestion || partialPayment.hasAnyWholeWord(seg.normalized_text) ||
                (namedReplies > 0 && balanceTiming.hasAnyWholeWord(seg.normalized_text)))
                lastNamedPaymentPrompt = &seg;
            else if (isIdentityCheck(seg) || (seg.raw_text.find('?') != std::string::npos &&
                     !(lastNamedPaymentPrompt && std::regex_search(seg.raw_text, confirmation))))
                lastNamedPaymentPrompt = nullptr;
            lastNamedCallback = (lastNamedPaymentPrompt || namedReplies > 0) &&
                callback.hasAnyWholeWord(seg.normalized_text) ? &seg : nullptr;
        }
        if (broadcast.hasAny(seg.normalized_text) || broadcast.hasAny(toLowerAsciiSafe(seg.raw_text)))
            broadcastTrack = seg.speaker_id;
        bool warning = referenceWarning.hasAnyWholeWord(seg.raw_text) ||
                       referenceWarning.hasAnyWholeWord(seg.normalized_text);
        bool address = addressedReference.hasAnyWholeWord(seg.raw_text);
        if (!warning && !previousWarning) {
            speakingToReference |= referenceAttribution.hasAnyWholeWord(toLowerAsciiSafe(seg.raw_text)) ||
                                   kAcThirdParty.hasAnyWholeWord(seg.raw_text) ||
                                   kAcThirdParty.hasAnyWholeWord(seg.normalized_text) ||
                                   ((address || previousAddress) && hasWholeWordIn(seg.raw_text, "contact reference"));
        }
        previousWarning = warning;
        previousAddress = address;
        if (brokenLine.hasAny(seg.normalized_text) || brokenLine.hasAny(seg.raw_text)) {
            agentCannotHear = true;
            repliedWithMethod = false;
        }
    }

    std::string rawScript;
    for (const auto& turn : nc.segments) rawScript += " " + toLowerAsciiSafe(turn.raw_text);
    static const std::regex scriptWhitespace(R"(\s+)", std::regex::optimize);
    rawScript = std::regex_replace(rawScript, scriptWhitespace, " ");
    // A relay alone remains third-party evidence for mono recordings. Only an
    // explicit absence of response, without a later human reply, contradicts it.
    static const std::regex unanswered(
        R"(\b(?:wala|not|no)\b[^.!?]{0,70}\b(?:response|tugon|sumasagot)\b|\b(?:wala akong naririnig|i'm not hearing anything|i am not hearing anything)\b)",
        std::regex::icase | std::regex::optimize);
    const bool customerAnswered = std::any_of(customerSegs.begin(), customerSegs.end(), [&](const Segment* s) {
        return isSubstantiveCustomerTurn(*s) && hasWords(*s) &&
            !isLikelyAgentScriptLeak(s->normalized_text) && !std::regex_search(s->raw_text, unanswered) &&
            !kAcVoicemail.hasAny(toLowerAsciiSafe(s->raw_text)) &&
            !kAcEmptyNumber.hasAny(toLowerAsciiSafe(s->raw_text));
    });
    const bool unknownListener = !singleTrack && std::any_of(nc.segments.begin(), nc.segments.end(), [&](const Segment& s) {
        return s.speaker_role == "unknown" && hasWords(s) && !std::regex_search(s.raw_text, unanswered) &&
               !isLikelyAgentScriptLeak(s.normalized_text);
    });
    if (!customerAnswered && !unknownListener && !contextualBusinessReply && std::regex_search(rawScript, unanswered))
        return {false, "no_human", false, .95f, "no_customer_speech"};

    if (!customerAnswered && (kAcEmptyNumber.hasAny(combined) || kAcEmptyNumber.hasAny(rawScript))) {
        ContactLabel cl;
        cl.valid_contact = false;
        cl.contact_type = "no_human";
        cl.identity_verified = false;
        cl.confidence = 0.95f;
        cl.invalid_reason = "empty_or_unreachable_number";
        return cl;
    }

    // Voicemail prompts are often several customer-role fragments. Generic
    // words in their continuation do not establish a live listener.
    if (kAcVoicemail.hasAny(combined)) {
        ContactLabel cl;
        cl.valid_contact = false;
        cl.contact_type = "voicemail";
        cl.identity_verified = false;
        cl.confidence = 0.95f;
        cl.invalid_reason = "voicemail";
        return cl;
    }

    static const std::regex reminderSeparator(R"(\bfriendly reminder[\s,.!?:;-]+mula sa\b)", std::regex::optimize);
    static const std::regex appPaymentInstruction(
        R"(\bopen (?:the|your) (?:[a-z-]+ ){0,3}app and pay now\b)", std::regex::icase | std::regex::optimize);
    static const std::regex productAnnouncement(
        R"(\btik\s*tok[ ,.:-]+(?:pay[ -]?later|(?:cash|trust|thrust|trash|tress) loan)\b.{0,32}\b(?:mo|bill|due|page)\b)",
        std::regex::optimize);
    std::optional<std::string> productTrack;
    for (const auto& [speaker, script] : broadcastScripts) {
        const auto collapsed = std::regex_replace(script, scriptWhitespace, " ");
        recordedPaymentNotice |= automatedPaymentBroadcast.hasAny(
            std::regex_replace(collapsed, reminderSeparator, "friendly reminder mula sa"));
        recordedPaymentNotice |= std::regex_search(collapsed, appPaymentInstruction);
        if (std::regex_search(collapsed, productAnnouncement)) productTrack = speaker;
    }
    recordedPaymentNotice |= productTrack.has_value();
    // Truncated second-person bill announcements often have no role assignment.
    // Require a single physical track without an actual customer answer.
    static const std::regex billAnnouncement(
        R"(\bbill mo (?:ay|is)\b|\b(?:yung|your|inyong) balance\b|\bang inyong (?:cash )?bill\b)");
    if (singleTrack && customerSegs.empty() && (std::regex_search(rawScript, billAnnouncement) ||
        hasWholeWordIn(rawScript, "third party lender na licenciado")))
        return {false, "no_human", false, .90f, "automated_broadcast"};
    static const std::regex closingOnly(R"(^[ ,.?!]*(?:salamat|thank you)(?: po)?[ ,.?!]*$)");
    if (nc.segments.size() == 1 && nc.segments.front().speaker_role == "unknown" &&
        std::regex_match(rawScript, closingOnly))
        return {false, "no_human", false, .80f, "no_customer_speech"};
    const bool namedBorrower = namedReplies >= 2 && namedSubstantiveReply;
    const bool livePaymentReply = contextualBusinessReply || namedBorrower || acceptedPayment;
    const bool thirdPartyIdentity = hasConfirmedThirdPartyIdentity(nc.segments);
    const bool unknownHumanReply = std::any_of(nc.segments.begin(), nc.segments.end(), [&](const Segment& s) {
        static const auto lineCheck = makeAC({"naririnig", "can you hear me", "do you hear me"});
        return s.speaker_role == "unknown" && hasWords(s) &&
            !automatedPaymentBroadcast.hasAny(toLowerAsciiSafe(s.raw_text)) &&
            !(singleTrack && s.raw_text.find('?') != std::string::npos && lineCheck.hasAnyWholeWord(s.raw_text)) &&
            !isLikelyAgentScriptLeak(s.normalized_text);
    });
    // A reminder script can be spoken by an interactive bot. Identity replies
    // on an independent customer track are human evidence; guessed mono roles
    // can mistake a recorded introduction for an identity answer.
    const bool liveExchange = livePaymentReply || thirdPartyIdentity || substantiveCustomerDialogue ||
                              (!singleTrack && conv.identity_confirmed_by_customer);
    static const auto authBroadcast = makeAC({"welcome to duo", "press any key on your phone to log in"});
    if (!liveExchange && (nonCollectionBroadcast.hasAny(rawScript) || std::regex_search(rawScript, otp) ||
        authBroadcast.hasAnyWholeWord(rawScript)))
        return {false, "no_human", false, 0.95f, "automated_broadcast"};
    if (!liveExchange && holdQueue.hasAny(rawScript) &&
        std::none_of(nc.segments.begin(), nc.segments.end(), [](const Segment& turn) {
            static const auto introduction = makeAC({"this is", "calling from", "my name is", "ako si"});
            return turn.speaker_role == "agent" &&
                (isIdentityCheck(turn) || introduction.hasAnyWholeWord(toLowerAsciiSafe(turn.raw_text)));
        }))
        return {false, "no_human", false, 0.95f, "automated_hold"};
    const bool interactiveStereoCall = !singleTrack && agentAskedInteractive && agentThankedConfirmation &&
                                       stereoCustomerTurns >= 2;
    if (productTrack && !liveExchange && !interactiveStereoCall &&
        std::any_of(customerSegs.begin(), customerSegs.end(), [&](const Segment* turn) {
            return turn->speaker_id != *productTrack && hasWords(*turn) &&
                !isLikelyAgentScriptLeak(turn->normalized_text);
        }))
        return {false, "unclear", false, 0.90f, "unverified_broadcast_reply"};
    if (recordedPaymentNotice && !liveExchange && !interactiveStereoCall)
        return {false, "no_human", false, 0.90f, "automated_broadcast"};
    // A short, single-track introduction may have no assigned roles. Named
    // greetings or a caller introducing their organization distinguish it
    // from a recording with only an anonymous "hello".
    static const std::regex callerIntroduction(
        R"(\b(?:this is|ako(?: po)? si)\s+[a-z][a-z'-]*(?:[ ,]+[a-z][a-z'-]*){0,4}[ ,]+(?:from|mula sa)\s+[a-z])",
        std::regex::optimize);
    if (singleTrack && !liveExchange && customerSegs.empty() && !speakingToReference &&
        nc.segments.size() <= 4 &&
        (std::regex_search(rawScript, callerIntroduction) ||
         std::any_of(nc.segments.begin(), nc.segments.end(), [](const Segment& s) {
             return isDirectNamedGreeting(s.raw_text);
         })))
        return {false, "no_human", false, 0.90f, "no_customer_speech"};
    if (customerSegs.empty() && unknownHumanReply && !recordedPaymentNotice && !(singleTrack && agentCannotHear))
        return {false, "unclear", false, 0.f, "insufficient_customer_response"};
    if (broadcastTrack && (!recordedPaymentNotice || !liveExchange) && !thirdPartyIdentity) {
        const bool heardListener = std::any_of(customerSegs.begin(), customerSegs.end(), [&](const auto* turn) {
            return turn->speaker_id != *broadcastTrack && hasWords(*turn);
        });
        return heardListener ? ContactLabel{false, "unclear", false, 0.90f, "unverified_broadcast_reply"}
                             : ContactLabel{false, "no_human", false, 0.90f, "automated_broadcast"};
    }
    // An explicit relay establishes the addressee even when mono diarization
    // captures only the agent's side. Keep it out of the no-customer shortcut.
    if (!speakingToReference && !thirdPartyIdentity &&
        std::none_of(customerSegs.begin(), customerSegs.end(), [&](const auto* turn) { return hasWords(*turn); })) {
        static const std::regex greeting(R"(^[ ,.!?]*(?:hello|hi|good (?:morning|afternoon|evening))(?: po)?[ ,.!?]*$)");
        const bool otherTrackGreets = lastAgent && std::any_of(nc.segments.begin(), nc.segments.end(), [&](const Segment& s) {
            return s.speaker_id != lastAgent->speaker_id && s.speaker_role == "unknown" &&
                   std::regex_match(toLowerAsciiSafe(s.raw_text), greeting);
        });
        const bool justGreetings = nc.segments.size() > 1 &&
            std::all_of(nc.segments.begin(), nc.segments.end(), [&](const Segment& s) {
                return std::regex_match(toLowerAsciiSafe(s.raw_text), greeting);
            });
        if (justGreetings || otherTrackGreets)
            return {false, "unclear", false, 0.70f, "insufficient_customer_response"};
        ContactLabel cl;
        cl.contact_type = "no_human";
        cl.confidence = 0.90f;
        cl.invalid_reason = "no_customer_speech";
        return cl;
    }

    const auto customerText = joinNormalized(customerSegs);
    int bizResponseTurns = 0, scriptLeakTurns = 0;
    float totalConf = 0.f;
    for (auto* s : customerSegs) {
        bool scriptLeak = kAcScriptLeak.hasAny(s->normalized_text);
        if (!scriptLeak &&
            !extractFilteredHits(kAcContactBizResponse, s->normalized_text, s->raw_text, false).empty())
            ++bizResponseTurns;
        if (scriptLeak)
            ++scriptLeakTurns;
        totalConf += s->speaker_role_confidence;
    }
    // 家庭共享手机——菲律宾特有：家庭共用一个手机号码。
    if (hasFamilySharedPhone(customerText)) {
        ContactLabel cl;
        cl.valid_contact = false;
        cl.contact_type = "third_party";
        cl.identity_verified = false;
        cl.confidence = 0.93f;
        cl.invalid_reason = "family_shared_phone";
        return cl;
    }

    // Pronoun ambiguity alone cannot override borrower confirmation.
    if (speakingToReference || thirdPartyIdentity)
        return {false, "third_party", false, 0.92f, "third_party_or_shared_phone"};

    // 短通话硬阻塞：仅 5 秒以下的近乎空通话是确定性的无效联系。
    // 较长通话必须根据响应内容判断。
    if (nc.recording_duration_ms && *nc.recording_duration_ms > 0 && *nc.recording_duration_ms < 5000) {
        ContactLabel cl;
        cl.valid_contact = false;
        cl.contact_type = "unclear";
        cl.identity_verified = false;
        cl.confidence = 0.9f;
        cl.invalid_reason = "short_call_lt_5s";
        return cl;
    }

    float avgConf = totalConf / customerSegs.size();
    bool connIssue = kAcConnectionIssue.hasAny(customerText);
    bool selfConfirmed = hasSelfConfirmation(customerText);
    bool identityVerified = conv.identity_confirmed_by_customer || selfConfirmed ||
                                  acceptedPayment || contextualBusinessReply || interactiveStereoCall;
    // A lost connection can prevent a useful conversation even after a clear identity reply.
    const bool resumedContact = identityVerified && (repliedWithMethod || interactiveStereoCall);
    const bool poorConnection = (connIssue || agentCannotHear) && !livePaymentReply && !resumedContact;
    const bool scriptOnly = scriptLeakTurns >= 2 && conv.promise_strength == "none" && bizResponseTurns < 4;
    if (poorConnection && singleTrack && !identityVerified)
        return {false, "no_human", false, 0.90f, "no_customer_speech"};
    bool continuedAfterVerification = false, agentProceeded = false;
    static const auto proceed = makeAC({"tuloy natin", "let's proceed", "let us continue"});
    if (conv.explicit_identity_reply) {
        for (const auto& turn : nc.segments) {
            if (turn.speaker_role == "agent" && proceed.hasAnyWholeWord(turn.normalized_text)) agentProceeded = true;
            if (agentProceeded && isSubstantiveCustomerTurn(turn)) continuedAfterVerification = true;
        }
    }
    const bool businessContact = livePaymentReply || heardDebtContext || continuedAfterVerification ||
                                 bizResponseTurns > 0 || kAcDistress.hasAnyWholeWord(customerText);
    const bool validContact = (identityVerified || namedBorrower) && businessContact &&
                              avgConf >= 0.45f && !poorConnection && !scriptOnly;
    if (poorConnection) identityVerified = false;
    std::string contactType = validContact ? (namedBorrower ? "borrower" : "self") : "unclear";
    std::optional<std::string> invalidReason;
    if (poorConnection) invalidReason = "poor_connection_insufficient_response";
    else if (!validContact) invalidReason = "insufficient_customer_response";

    float conf = 0.40f;
    if (validContact)
        conf += 0.35f;
    if (identityVerified)
        conf += 0.15f;
    if (selfConfirmed)
        conf += 0.05f;
    if (!validContact)
        conf -= 0.20f;
    if (avgConf < 0.50f)
        conf -= 0.10f;
    conf = std::max(0.f, std::min(1.f, std::round(conf * 100.f) / 100.f));

    ContactLabel cl;
    cl.valid_contact = validContact;
    cl.contact_type = contactType;
    cl.identity_verified = identityVerified;
    cl.confidence = conf;
    cl.invalid_reason = invalidReason;
    return cl;
}

} // namespace vr
