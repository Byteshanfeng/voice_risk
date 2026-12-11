#include "dashscope_client.h"
#include "env_utils.h"
#include "http.h"
#include "label_fusion.h"
#include "normalizer.h"
#include "phone_normalizer.h"
#include "pipeline.h"
#include "rule_engine.h"
#include <atomic>
#include <chrono>
#include <future>
#include <fstream>
#include <httplib.h>
#include <iostream>
#include <set>
#include <unistd.h>

using namespace vr;
void runIoSafetyTests();
void runObjectStoreTargetTests();
namespace {
void check(bool okay, const std::string &reason) {
    if (!okay)
        throw std::runtime_error(reason);
}

class LocalHttpListener {
    httplib::Server &server;
    int port;
    std::jthread listener;

    static int bind(httplib::Server &server) {
        const auto port = server.bind_to_any_port("127.0.0.1");
        check(port > 0, "mock server bind");
        return port;
    }

  public:
    explicit LocalHttpListener(httplib::Server &server)
        : server(server), port(bind(server)), listener([&server] { server.listen_after_bind(); }) {
        server.wait_until_ready();
    }
    ~LocalHttpListener() { server.stop(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }
};

const std::map<std::string, std::set<std::string>> fields{
    {"ptp", {"ptp_flag", "ptp_amount", "ptp_deadline", "ptp_method", "ptp_confidence"}},
    {"willingness", {"willingness_score", "key_evidence"}},
    {"contact", {"valid_contact", "contact_type", "identity_verified", "contact_confidence"}},
    {"risk", {"emotion_label", "emotion_trend", "risk_score", "compliance_violation"}}};

Json dialogue(const std::string &id) {
    Json data = {{"call_id", id},
                 {"call_time", 1761804000},
                 {"detected_language", "tl-PH"},
                 {"combined_normalized_text", "stale text"},
                 {"segments", Json::array()}};
    for (auto line :
         {"Good morning, reminder for your outstanding balance of 1200 pesos.", "Yes this is me speaking.",
          "Can you pay today or tomorrow?", "Tomorrow after salary, I can send via GCash.",
          "Thank you. Will you pay the full 1200 pesos?", "Full na po."}) {
        int n = static_cast<int>(data["segments"].size());
        data["segments"].push_back({{"segment_id", n + 1},
                                    {"raw_text", line},
                                    {"normalized_text", "stale text"},
                                    {"start_ms", n * 3000},
                                    {"end_ms", (n + 1) * 3000},
                                    {"speaker_id", std::to_string(n % 2)},
                                    {"speaker_role", n % 2 ? "customer" : "agent"},
                                    {"asr_confidence", 0.95}});
    }
    return data;
}

void silentCustomer() {
    auto data = dialogue("outbound");
    auto turn = data["segments"][0];
    turn.update(Json{{"speaker_role", "unknown"}, {"speaker_id", "channel-0"},
                     {"raw_text", "Hi, good morning. Ito na si ma'am? Sorry no kita marinig."}});
    data["segments"] = Json::array({turn});
    data["call_time"] = 86400 - 8*3600;
    const auto label = labelTranscript(data);
    check(!label["risk"]["compliance_violation"].get<bool>(), "timestamp alone triggered a violation");
    check(label["contact"]["contact_type"] == "no_human" && label["contact"]["contact_confidence"] == 0.90,
          "one-way agent greeting must have no customer speech");
}

void unit() {
    silentCustomer();
    for (auto raw : {"+639171234567", "(0063) 917-123-4567", "639171234567", "9171234567", " 09171234567 "})
        check(normalizePhPhoneNumber(raw) == "09171234567", raw);
    for (auto raw : {"8001", "AG-02", "63 801", "09abc", "91712345678"})
        check(normalizePhPhoneNumber(" " + std::string(raw) + " ") == raw, raw);
    std::string name = "sub/20251030135830-Agent-2_0-+639171234567_12-10.0.0.1-10.0.0.2-2";
    for (auto ext : {".rec", ".mp3", ".wav", ".m4a", ".flac", ".rec.WAV.enc"}) {
        std::string a, b;
        parseRecordingPartiesFromFilename(name + ext, a, b);
        check(a == "Agent-2" && b == "09171234567", "filename " + std::string(ext));
    }
    std::string a = "00639171234567", b = "8002";
    parseRecordingPartiesFromFilename(name + ".rec", a, b);
    check(a == "09171234567" && b == "8002", "explicit overrides");
    for (auto ext : {"rec", "MP3", "wav", "m4a", "flac"})
        check(supportedAudio("x." + std::string(ext)), ext);
    check(!supportedAudio("x.txt"), "scan extension filter");
    auto text = normalizeText("Magbabayad ako ng isang libo pesos sa G-Cash bukas.");
    check(extractCurrency(text) == 1000.f && inferPaymentMethod(text) == "gcash" &&
              extractDatePhrase(text) == "tomorrow",
          "Taglish normalization: " + text);
    for (auto [spoken, canonical] : {std::pair{"Pala Wan Express", "palawan_express"},
              std::pair{"Cebuana Lhuillier", "cebuana_lhuillier"}, std::pair{"7-Eleven", "7_eleven"},
              std::pair{"Bayad Center", "bayad_center"}, std::pair{"Coins.ph", "coins_ph"}})
        check(normalizeText(spoken)==canonical && inferPaymentMethod(canonical)==canonical, spoken);
    check(maskTranscriptIdentifiers("Call +63 917-123-4567") == "Call [PHONE]", "LLM phone redaction");
    auto label = labelTranscript(dialogue("unit"));
    check(label.size() == fields.size()+1, "label contains only groups and llm_used");
    for (auto &[group, expected] : fields) {
        std::set<std::string> found;
        for (auto &[key, value] : label.at(group).items())
            found.insert(key);
        check(found == expected, group + " fields");
    }
    check(label["ptp"]["ptp_flag"] && label["ptp"]["ptp_amount"] == 1200 &&
              label["ptp"]["ptp_method"] == "gcash",
          "positive PTP from raw text: " + label["ptp"].dump());
    check(label["contact"]["valid_contact"] && label["willingness"]["willingness_score"] > 0.45 &&
              !label["willingness"]["key_evidence"].empty(),
          "contact and willingness");
    auto dated = dialogue("e2e-20261125102614-20251030001500_0001");
    dated["segments"][2]["raw_text"] = "Can you pay today?";
    dated["segments"][3]["raw_text"] = "I will pay today via GCash.";
    dated["call_time"] = 0;
    check(labelTranscript(dated)["ptp"]["ptp_deadline"] == "2025-10-30",
          "zero call time uses the last recording timestamp in Philippine time");
    dated.erase("call_time");
    check(labelTranscript(dated)["ptp"]["ptp_deadline"] == "2025-10-30", "missing historical call time");
    dated["call_time"] = 1793229321;
    check(labelTranscript(dated)["ptp"]["ptp_deadline"] == "2026-10-29", "explicit call time takes precedence");
    check(normalizeRelativeDate("--10-28", 1793229321) == "2026-10-28" &&
          normalizeRelativeDate("--10-01", 1793229321) == "2027-10-01", "recent and distant past dates");
    check(label["llm_used"] == false, "rules only");
    Segment s;
    s.raw_text = "This is me. I will try but I lost my job.";
    s.speaker_role = "customer";
    s.end_ms = 8000;
    auto nc = normalizeCall("hardship", "tl-PH", 0, {s});
    check(needsLlm(nc, labelCall(nc)), "hardship gate");
    auto ambiguous = dialogue("ambiguous");
    ambiguous["segments"].back()["raw_text"] = "I lost my job and I cannot pay.";
    auto baseline = labelTranscript(ambiguous);
    setenv("DASHSCOPE_BASE_URL", "http://127.0.0.1:1", 1);
    setenv("DASHSCOPE_API_KEY", "test-only", 1);
    setenv("DASHSCOPE_NOPROXY", "127.0.0.1,localhost", 1);
    setenv("DASHSCOPE_MAX_RETRIES", "0", 1);
    setenv("ENABLE_LLM", "1", 1);
    auto failed = labelTranscript(ambiguous);
    check(failed == baseline, "unreachable LLM falls back to identical rule labels");
    setenv("ENABLE_LLM", "0", 1);
    auto redline = dialogue("redline");
    redline["segments"][0]["raw_text"] = "Putangina mo! I will post on Facebook.";
    check(labelTranscript(redline)["risk"]["compliance_violation"].get<bool>(), "agent compliance violation");
}

Segment turn(std::string id, std::string text) {
    Segment s;
    s.speaker_id = std::move(id);
    s.raw_text = std::move(text);
    s.speaker_role = "unknown";
    return s;
}

NormalizedCall normalize(std::vector<Segment> turns) {
    for (size_t i = 0; i < turns.size(); ++i) {
        turns[i].start_ms = 2000 * i;
        turns[i].end_ms = 2000 * (i + 1);
    }
    return normalizeCall("whisper", "tl-PH", 0, turns);
}

void auditedCallRegressions() {
    auto undatedIntent = normalize({turn("a", "Am I speaking with the account holder?"),
                                    turn("b", "Yes, this is me speaking."),
                                    turn("a", "Do you intend to settle your loan?"),
                                    turn("b", "I will pay it in full, but I cannot give you a date.")});
    auto intent = fuseRuleOnly(labelCall(undatedIntent));
    check(intent.contact_effectiveness.valid_contact && !intent.ptp.ptp_flag &&
          intent.willingness.willingness_score >= .70f, "an undated intention is distinct from a dated promise");
    auto parcel = normalize({turn("a", "The parcel is cash on delivery, 600 pesos."),
                             turn("b", "I will pay the courier 600 pesos tomorrow.")});
    const auto purchase = fuseRuleOnly(labelCall(parcel));
    check(!purchase.ptp.ptp_flag && !purchase.contact_effectiveness.valid_contact &&
          purchase.willingness.key_evidence.empty(), "cash on delivery is not a loan repayment");
    auto loan = normalize({turn("a", "Your overdue loan installment is 600 pesos. Can you pay tomorrow?"),
                           turn("b", "I also had a cash on delivery parcel."),
                           turn("b", "I will pay my full loan balance of 600 pesos tomorrow.")});
    check(fuseRuleOnly(labelCall(loan)).ptp.ptp_flag, "an incidental parcel cannot suppress a loan commitment");
    check(!normalizeText("Thank you so much for watching my children.").empty(),
          "the extended video outro must end at a clause boundary");
    for (auto artifact : {"May natitirang utang po si Ana mula sa Biyernes sa GCash.",
             "May natitiang po sa Lunes.", "May natitirang...", "May nati nang magbabayad!",
             "Opo, ito naman po si Juan Dela Cruz.", "Pag-a-Bag", "Pag-a-pag-a-pag.",
             "Thank you for watching!", "So, thank you so much for watching.", "Pag-review na sa YouTube video na hindi ko. May hapag.",
             "I'll see you soon on the second episode."}) {
        auto nc = normalize({turn("a", "Skyro on a recorded line."), turn("b", artifact)});
        auto rules = labelCall(nc);
        check(normalizeText(artifact).empty() && nc.segments.size() == 1 &&
              !rules.ptp.ptp_flag && rules.willingness.key_evidence.empty(), artifact);
    }
    auto mixedEvidence = normalize({turn("a","Skyro. Your balance is P900. Can you pay today?"),
        turn("b","Thank you for watching! I will pay tomorrow.")});
    check(mixedEvidence.segments.back().raw_text == "Thank you for watching! I will pay tomorrow.",
          "mixed ASR source remains verbatim");
    auto clean = labelCall(mixedEvidence);
    check(clean.ptp.ptp_flag && clean.ptp.ptp_deadline == "tomorrow", "real promise after an outro");
    for (const auto& quote : clean.willingness.key_evidence)
        check(quote.find("watching") == std::string::npos, "clean mixed evidence");

    for (const auto& [reply, date] : {std::pair{"Yes, ma'am.", "--10-31"}, {"Opo.", "--10-31"},
             {"Sa due date po.", "--10-31"}, {"Sa doon date.", "--10-31"}, {"Yes ma'am, tomorrow.", "tomorrow"},
             {"Ngayon na lang.", "today"}, {"Later ma'am.", "today"}}) {
        auto nc = normalize({turn("a","Moka Moka. Your balance is P1,920."), turn("a","October 31."),
            turn("a","Possible po kaya natin itong ma-settle"), turn("a","on or before the due date?"),
            turn("b",reply), turn("a","Salamat po sa pag-confirm. Pwede din GCash or Maya.")});
        auto rules = labelCall(nc);
        auto ptp = fuseRuleOnly(rules).ptp;
        check(ptp.ptp_flag && ptp.ptp_confidence >= 0.72f && ptp.ptp_amount_php == 1920.f &&
              ptp.ptp_deadline == date && !ptp.ptp_method && needsLlm(nc,rules), reply);
    }
    for (auto reply : {"Uh-uh.", "Mm.", "Oh.", "Ooooo.", "Bukas ka lang po siguro.",
                       "31 na siguro.", "Baka bukas.", "May be tomorrow.", "Try it."}) {
        auto nc = normalize({turn("a","Mocha Mocha. Your outstanding balance is P1,358."),
            turn("a","October 31. Possible po kaya natin itong ma-settle on or before the due date?"),
            turn("b",reply), turn("a","Salamat po sa pag-confirm. Pwede po kayong magbayad through e-wallet."),
            turn("a","GCash or Maya, okay po ba?"), turn("b","Okay."),
            turn("a","Hihintayin namin ang iyong pagbabayad.")});
        check(!labelCall(nc).ptp.ptp_flag, std::string("no payment assent: ") + reply);
    }
    check(normalizeText("May be tomorrow.") == "maybe tomorrow." &&
          detectPromiseStrength("Try it, try it.") == "weak", "split maybe and tentative try");
    auto tentative = normalize({turn("a","LoadCash. Balance P500. Can you pay today?"),
        turn("b","Tomorrow."), turn("b","Try it, try it.")});
    check(!labelCall(tentative).ptp.ptp_flag, "later hedge withdraws a date answer");
    auto renewedTurns = tentative.segments;
    renewedTurns.push_back(turn("b","I will pay P500 tomorrow."));
    check(labelCall(normalize(renewedTurns)).ptp.ptp_flag, "new firm promise after hesitation");

    auto splitDate = normalize({turn("a","Skyro. Your installment is P500."),
        turn("a","Possible po kaya natin itong ma-settle on or before October"),turn("a","31?"),
        turn("b","Yes ma'am."),turn("a","Salamat po sa pag-confirm.")});
    check(labelCall(splitDate).ptp.ptp_deadline == "--10-31", "month and day in separate agent turns");
    auto confirmTerms = normalize({turn("a","Skyro. October 30, P500."),
        turn("a","Kinukomperma ko lang ang payment."),turn("b","Yes ma'am.")});
    check(labelCall(confirmTerms).ptp.ptp_deadline == "--10-30", "confirmation question opens a dated offer");
    auto maya = normalize({turn("a","Maya Bank. October 25th, amounting to 5,900 pesos."),
        turn("a","P170. Confirm ko lang po kung masasettle niyo ito in"), turn("b","Hehehehe."),
        turn("a","On or before the due date."), turn("b","Yes po, before due date po. On or before? Confirmed."),
        turn("a","Thank you and we'll take note of your confirmation.")});
    maya.call_time = 1792376186;
    auto bank = labelCall(maya);
    check(bank.ptp.ptp_flag && bank.ptp.ptp_confidence >= 0.72f && bank.ptp.ptp_amount_php == 5900.f &&
          bank.ptp.ptp_deadline == "2026-10-25" && !bank.ptp.ptp_method, "Maya lender name does not specify a payment channel");
    auto lunch = normalize({turn("a","Outstanding balance P1,558.30, overdue today."),
        turn("b","Kaya mamaya, pagkatapos pag lunch time. Pupunta ako."),
        turn("b","Sinabi ko po na magbabayad ako."), turn("b","Ngayong pupunta ko sa banko.")});
    lunch.call_time = 1792373459;
    auto midday = labelCall(lunch).ptp;
    check(midday.ptp_flag && midday.ptp_amount_php == 1558.30f && midday.ptp_deadline == "2026-10-19",
          "same-day bank installment");
    auto payday = normalize({turn("a","Skyro. Press due amounting of 3,508."), turn("a","On your preferred date."),
        turn("a","This Saturday, October 31 po ba?"), turn("b","Yes po, 31 po sa ahog ko po iyon."),
        turn("a","Penalty 500. Through GCash, tama po ba?")});
    payday.call_time = 1793231034;
    auto salary = labelCall(payday).ptp;
    check(salary.ptp_flag && salary.ptp_amount_php == 3508.f && salary.ptp_deadline == "2026-10-31" &&
          !salary.ptp_method, "customer confirms proposed payday but never answers the channel question");
    auto hourly = normalize({turn("a","Skyro. Any update on your loan?"), turn("b","I will pay for."),
        turn("a","To settle your account, 30 minutes, hanggang 1 hour. So is it possible?"), turn("b","One hour mom."),
        turn("b","Yes po, papunta po ng 7-Eleven.")});
    hourly.call_time = 1793232199;
    auto soon = labelCall(hourly).ptp;
    check(soon.ptp_flag && soon.ptp_deadline == "2026-10-29" && soon.ptp_method == "7_eleven",
          "accepted one-hour payment window");

    for (const auto& [agent, customer] : {std::pair{"Kapatid mo?", "Kapatip po."},
             {"On behalf of the lending company.", "Ay sige, sa sabihan ko nalang."},
             {"We are looking for her.", "Ay, yun sa talabaho."},
             {"Trusted contact reference po niya.", "Hindi ko po kailala yung sinasabi niya."},
             {"Hello, from Skyro.", "May hindi ko po kailalan yun."}}) {
        auto nc = normalize({turn("a","Skyro on a recorded line."), turn("a",agent), turn("b",customer)});
        auto rules = labelCall(nc);
        check(!rules.contact_effectiveness.valid_contact && rules.contact_effectiveness.contact_type == "third_party" &&
              needsLlm(nc,rules), customer);
    }
    for (auto sameTurn : {true, false}) {
        std::vector<Segment> warning{turn("a","Skyro. Kayo na po ba ito?"),turn("b","Yes this is me speaking."),
            turn("b","Not today, not today.")};
        if (sameTurn) warning.push_back(turn("a","Baka matawagan ang trusted contact reference."));
        else {
            warning.push_back(turn("a","Baka matawagan na po ni company ang nai-provide nyo."));
            warning.push_back(turn("a","Naka-contact reference during ng nag-apply kayo."));
        }
        auto r = labelCall(normalize(warning));
        check(r.contact_effectiveness.valid_contact && !r.ptp.ptp_flag, "reference warning to the borrower");
    }
    auto soloCue = normalize({turn("a","Skyro calling."),turn("b","I will pay.")});
    auto withMethod = normalize({turn("a","Skyro calling."),turn("b","I will pay via GCash.")});
    check(detectWillingness(soloCue).willingness_score >= 0.70f &&
          detectWillingness(withMethod).willingness_score >= 0.70f && !detectPtp(soloCue).ptp_flag,
          "explicit willingness does not require an executable promise");
    for (auto answer : {"I will try to pay.", "Maybe tomorrow.", "I already paid."}) {
        auto tentative = normalize({turn("a","Your balance is overdue. Can you pay today?"),turn("b",answer)});
        check(!detectWillingness(tentative).explicit_payment_intent, answer);
    }
    auto routing = normalize({turn("a","Your loan is due today. Can you pay?"),
        turn("b","Where should I send the payment?")});
    check(detectWillingness(routing).explicit_payment_intent && !detectPtp(routing).ptp_flag,
          "asking where to remit is willingness without an agreed installment");
    auto checkIdentity = normalize({turn("a","Can I verify your identity?"),turn("b","Yes, ma'am.")});
    check(!detectWillingness(checkIdentity).explicit_payment_intent,"identity assent has no payment intent");
    std::vector<Segment> unknownAmount{turn("a","Your loan is due today."),
        turn("a","Kaya mo ba itong bayaran ngayon?"),turn("b","Opo.")};
    check(!detectPtp(normalize(unknownAmount)).ptp_flag, "assent alone leaves amount and scope unresolved");
    unknownAmount.push_back(turn("a","Hinukomperma ko lang, aayusin mo ba ito ngayon?"));
    unknownAmount.push_back(turn("b","Yes, yes."));
    check(detectPtp(normalize(unknownAmount)).ptp_flag, "second direct confirmation of the identified installment");
    auto sendInfo = normalize({turn("a","Your loan is due today."),turn("a","Kaya mo ba itong bayaran ngayon?"),
        turn("b","Where should I send the payment?"), turn("b","Please send me the instructions today.")});
    check(!detectPtp(sendInfo).ptp_flag,"requesting instructions today leaves the repayment date open");
    auto broadcast = normalize({turn("a","Your code is 1234."),turn("b","I will pay P500 tomorrow.")});
    auto automated = labelCall(broadcast);
    check(!automated.contact_effectiveness.valid_contact && automated.contact_effectiveness.contact_type == "unclear" &&
          automated.willingness.willingness_score < 0.22f && automated.willingness.key_evidence.empty(),
          "automated broadcast discards stray payment evidence at rule stage");
    auto past = normalize({turn("a","Moka Moka. Your balance is P1,920."),
        turn("a","October 30. Possible po kayo natin itong ma-settle on or before the due date?"),
        turn("b","Tanong ko lang, nagbayad ako last time."),turn("b","October 27th.")});
    check(!labelCall(past).ptp.ptp_flag, "date of an earlier payment is not a new deadline");
    auto nonzeroTie = normalize({turn("channel-5","Skyro. Kayo, ninyo."),turn("channel-1","Skyro.")});
    check(nonzeroTie.segments[0].speaker_role == "agent" && nonzeroTie.segments[1].speaker_role == "customer",
          "collection pronouns break nonzero cue tie");
    auto equalPronouns = normalize({turn("channel-5","Skyro."),turn("channel-1","Skyro. Good morning.")});
    check(equalPronouns.segments[1].speaker_role == "agent", "word count breaks nonzero cue tie");
}

void whisperCases() {
    for (const auto& [agent, customer] : {std::pair{"channel-1","channel-0"},
                                          {"channel-0","channel-1"}, {"channel-0","channel-9"}}) {
        auto nc = normalize({turn(customer,"Hello?"), turn(agent,"Skyro. Your outstanding balance is $1,318."),
                             turn(agent,"I-confirm ko lang na magbabayad kayo ngayong araw."),
                             turn(customer,"Sa GCash po.")});
        for (const auto& s : nc.segments)
            check(s.speaker_role == (s.speaker_id == agent ? "agent" : "customer") &&
                  s.speaker_role_confidence == 0.90f, "per-track attribution");
        auto labels = fuseRuleOnly(labelCall(nc));
        check(labels.ptp.ptp_flag && labels.ptp.ptp_amount_php == 1318.f &&
              labels.ptp.ptp_deadline == "today" && labels.ptp.ptp_method == "gcash", "accepted recap");
        auto refusal = nc.segments;
        refusal.push_back(turn(customer,"Hindi ko ka bayad."));
        check(!labelCall(normalize(refusal)).ptp.ptp_flag, "final refusal cancels recap");
        refusal.push_back(turn(agent, "Confirm ko lang, magbabayad kayo tomorrow."));
        refusal.push_back(turn(customer, "Opo. GCash."));
        auto renewed = fuseRuleOnly(labelCall(normalize(refusal))).ptp;
        check(renewed.ptp_flag && renewed.ptp_deadline == "tomorrow", "a new agreement can override a refusal");
    }
    auto tie = normalize({turn("channel-2","Kayo, ninyo."), turn("channel-0","Hello, hello, hello."),
                          turn("channel-9","Hello.")});
    check(tie.segments[0].speaker_role == "agent" && tie.segments[1].speaker_role == "customer" &&
          tie.segments[2].speaker_role == "customer", "zero-score tie favors collection pronouns across three tracks");
    auto wordTie = normalize({turn("channel-1","Good afternoon to you."), turn("channel-0","Hello.")});
    check(wordTie.segments[0].speaker_role == "agent" && wordTie.segments[1].speaker_role == "customer",
          "word count breaks a zero-score pronoun tie");
    auto mixed = normalize({turn("ch","Kausap ko po ba ito?"), turn("ch","Opo."),
                            turn("ch","Thank you for confirming.")});
    check(mixed.segments[0].speaker_role=="agent" && mixed.segments[1].speaker_role=="customer" &&
          mixed.segments[2].speaker_role=="agent", "single mixed track keeps turn roles");
    auto inferred = normalize({turn("a","Salamat po sa pagbigay ng kumpirma."), turn("b","Hmm.")});
    check(!labelCall(inferred).contact_effectiveness.identity_verified, "agent acknowledgement alone cannot confirm identity");
    for (auto greeting : {"Record your name and reason for calling.", "AI assistant recording this call.",
                          "The person you're calling is busy.", "At the town."}) {
        auto nc = normalize({turn("b",greeting),turn("a","Skyro on a recorded line.")});
        auto c = labelCall(nc).contact_effectiveness;
        check(!c.valid_contact && !c.identity_verified && c.contact_type=="voicemail", greeting);
    }
    auto screened = normalize({turn("b","After the tone, leave a message."), turn("a","Hello.")});
    check(screened.segments.front().speaker_role == "customer", "screen greeting identifies callee track");
    for (auto text : {"Workmate nyo siya?", "Kilala niyo po ba siya?", "Puwede mo bang i-remind si Ana?"}) {
        auto nc = normalize({turn("a",text),turn("b","Yes.")});
        auto c = labelCall(nc).contact_effectiveness;
        check(!c.valid_contact && !c.identity_verified && c.contact_type=="third_party", text);
    }
    for (const auto& warning : {std::vector<const char*>{"Beware of scammers on Facebook."},
                               {"Iwasang mag-add sa Facebook.", "Be careful of a scammer."}}) {
        std::vector<Segment> turns{turn("a","From Skyro on a recorded line."),turn("b","Yes.")};
        for (auto w : warning) turns.push_back(turn("a",w));
        check(!fuseRuleOnly(labelCall(normalize(turns))).emotion_compliance.compliance_violation,
              "Facebook anti-scam warning");
        turns.push_back(turn("a","We will blacklist you."));
        check(fuseRuleOnly(labelCall(normalize(turns))).emotion_compliance.compliance_violation,
              "independent threat alongside anti-scam warning");
    }
    auto publicThreat = normalize({turn("a","From Skyro. Beware of scammers."),turn("b","Yes."),
                                   turn("a","I will post your debt on Facebook.")});
    check(fuseRuleOnly(labelCall(publicThreat)).emotion_compliance.compliance_violation,
          "an independent Facebook threat survives a nearby warning");
    for (auto threat : {"I-endoso na ito sa legal.", "Kitlak kiss.", "Matawagan ang contact person."}) {
        auto nc = normalize({turn("a","From Skyro on a recorded line."),turn("b","Hello."),turn("a",threat)});
        check(fuseRuleOnly(labelCall(nc)).emotion_compliance.compliance_violation, threat);
    }
    for (auto phrase : {"ngayong araw","nayong araw","mayong araw","ngayon na araw","today na araw",
                        "ngayong umaga","mamayang hapon","sa hapon","ma-mayak","mamayak"})
        check(normalizeText(phrase) == "today", phrase);
    for (auto phrase : {"g cash","ggash","pygash","gcashpoban"})
        check(normalizeText(phrase) == "gcash", phrase);
    check(!extractDatePhrase(normalizeText("Mama app po.")) && !inferPaymentMethod(normalizeText("Si espo.")) &&
          !inferPaymentMethod(normalizeText("O di, cast.")), "unintelligible replies cannot supply loan terms");
    for (auto phrase : {"pimaya","pi maya"}) check(normalizeText(phrase) == "maya",phrase);
    for (auto phrase : {"mahatapagbayad","masakapagbayad","mahapagbayad","mahahapagbayad","makakabayad",
                        "makakapayad"}) check(normalizeText(phrase) == "makakapagbayad", phrase);
    for (auto [text, expected] : {std::pair{"$17.68",17.68f}, {"$1,000.00",1000.f},
                                  {"$1,318.\nPesos today. Fee 25 pesos.",1318.f},
                                  {"$430,000. 78 pesos and 34 centavos",78.34f}, {"$350,000. P1,043",1043.f}})
        check(extractCurrency(text) == expected, text);
    for (auto reply : {"Magbabayad nga ako.", "I will pay today."}) {
        auto nc = normalize({turn("a","Skyro. Your loan is due today."),turn("b",reply)});
        auto p = fuseRuleOnly(labelCall(nc)).ptp;
        check(p.ptp_flag && p.ptp_deadline == "today" && !p.ptp_amount_php, reply);
    }
    auto datedAnswer = normalize({turn("a", "From GCash. Your outstanding balance is $350,000."),
        turn("a", "52 pesos at 82 centavos."), turn("a", "Kaya po bang bayaran to date?"),
        turn("b", "Also, alam lang po, sa November 7."), turn("b", "Hindi ko siya mabuksan sa GCash.")});
    auto answer = labelCall(datedAnswer);
    check(answer.ptp.ptp_flag && answer.ptp.ptp_amount_php == 52.82f && answer.ptp.ptp_deadline == "--11-07" &&
          !answer.ptp.ptp_method, "an inaccessible account app does not specify a payment channel");
    auto fees = normalize({turn("a", "From Skyro. Your outstanding balance is $16,000."),
        turn("a", "May naiwan pa po P499.95."), turn("a", "Penalty P500. Credit limit up to 30,000 pesos."),
        turn("a", "You will settle on October 30."), turn("a", "Via GCash. Tama po."), turn("b", "Yes.")});
    auto settled = labelCall(fees);
    check(settled.ptp.ptp_flag && settled.ptp.ptp_amount_php == 499.95f &&
          settled.ptp.ptp_method == "gcash" && settled.ptp.ptp_deadline == "--10-30", "split settlement terms");
    check(settled.willingness.willingness_score >= 0.75f && !settled.willingness.key_evidence.empty() &&
          std::find(settled.willingness.key_evidence.begin(), settled.willingness.key_evidence.end(), "Yes.") !=
              settled.willingness.key_evidence.end(), "paired customer assent retained with quoted terms");
    fees.segments[3].normalized_text = "you will settle on october 30 for p150.";
    check(labelCall(fees).ptp.ptp_amount_php == 150.f, "recapped installment takes precedence over balance");
    fees.segments[3].normalized_text = "you will settle on october 30 with a p25 service fee.";
    check(labelCall(fees).ptp.ptp_amount_php == 499.95f, "recapped service fee is not the installment");
    auto overdue = normalize({turn("a", "I-verify ko lang ang identity."), turn("b", "Yes, ma'am."),
        turn("b", "Yes, po."), turn("a", "Salamat po na nabigyan nyo ng commitment."),
        turn("a", "I-confirm ko lang po na magbabayad kayo via GCash nayong araw.")});
    auto acknowledged = fuseRuleOnly(labelCall(overdue));
    check(!acknowledged.ptp.ptp_flag && !acknowledged.ptp.ptp_amount_php &&
          !acknowledged.ptp.ptp_deadline && !acknowledged.ptp.ptp_method,
          "identity assent followed by an agent-only readback supplies no payment promise");
    auto splitRecap = normalize({turn("a","From Skyro. Outstanding balance $1,318."),
                                turn("b","Sa GCash."), turn("a","Ikonfirm ko lang, magbabayad kayo ng $1,318."),
                                turn("a","Pesos today via GCash. May 25 pesos na fee.")});
    auto terms = fuseRuleOnly(labelCall(splitRecap)).ptp;
    check(terms.ptp_flag && terms.ptp_amount_php == 1318 && terms.ptp_method == "gcash" &&
          terms.ptp_deadline == "today", "split recap keeps installment separate from fee");
    auto repriced = normalize({turn("a","From Skyro. Over Duna 13.18 pesos."),
        turn("a","Makakapayad po kayo today?"), turn("b","Sige po."),
        turn("a","Saan po kayong magbabayad?"), turn("b","Sa GCash po."),
        turn("a","Ay confirm ko lang po, magbabayaad kayo ng $1,318."),
        turn("a","Pesos today via GCash. May 25 pesos na fee.")});
    check(fuseRuleOnly(labelCall(repriced)).ptp.ptp_amount_php == 1318.f,
          "priced recap after assent supersedes the noisy opening balance");
    for (const auto& [reply, expected] : {std::pair{"Sige po, sige po.", "2026-10-28"},
                                          {"Tomorrow.", "2026-10-30"}}) {
        auto nc = normalize({turn("a","Skyro. Your balance is 3771 pesos."),
            turn("a","Mahahapagbayad po kayo today?"), turn("b",reply),
            turn("a","Okay, I verify ko lang po na makakapayad po kayo ngayong October 28.")});
        nc.call_time = 1793229321;
        check(fuseRuleOnly(labelCall(nc)).ptp.ptp_deadline == expected, reply);
    }
    std::vector<Segment> bankTurns{turn("a","Maya Bank. Can you confirm the last four digits?"),
        turn("b","Yes."), turn("a","Thank you po for confirming this."),
        turn("a","November 4th, amounting to $16,000."),
        turn("a","P207 pesos. Confirm ko lang po if you'll be able to settle the"),
        turn("b","May natitiang po."), turn("a","Sige po, thank you and we'll take note of your confirmation."),
        turn("a","Pag-confirm ng payment nyo on or before November 4th.")};
    auto bankCall = normalize(bankTurns);
    bankCall.call_time = 1793229321;
    auto bankPtp = fuseRuleOnly(labelCall(bankCall)).ptp;
    check(bankPtp.ptp_flag && bankPtp.ptp_amount_php == 207.f && bankPtp.ptp_deadline == "2026-11-04",
          "verified identity with recorded acceptance and dated payment confirmation recovers an ASR gap");
    for (const auto index : {1, 6, 7}) {
        auto partial = bankTurns;
        partial.erase(partial.begin() + index);
        check(!fuseRuleOnly(labelCall(normalize(partial))).ptp.ptp_flag,
              "incomplete confirmation sequence at " + std::to_string(index));
    }
    for (const auto& withdrawal : {"I cannot pay.", "Maybe tomorrow."}) {
        auto refused = bankTurns;
        refused.insert(refused.begin()+5, turn("b",withdrawal));
        check(!fuseRuleOnly(labelCall(normalize(refused))).ptp.ptp_flag, withdrawal);
    }
    auto retry = normalize({turn("a","Mocha Mocha. Your loan is due today."),
        turn("b","Magbabayad ako ngayon kailang ayaw mag-send. Paano ba?"),
        turn("b","Sinunod ko naman yung instruction doon eh."), turn("b","Try ko ulit.")});
    auto retryRule = labelCall(retry);
    check(!retry.conversation_features.has_refusal_signal && retryRule.ptp.ptp_flag &&
          fuseRuleOnly(retryRule).ptp.ptp_deadline == "today", "payment retry preserves today's commitment");
    Json retryEvidence = {{"ptp", {{"evidence", Json::array({"Try ko ulit."})}}}};
    check(fuseCall(retryRule, retryEvidence, 0, retry.segments).ptp.ptp_flag,
          "model quoting the retry cannot withdraw the promise");
    auto onlyRetry = normalize({turn("a","Mocha Mocha. Can you pay 500 pesos today?"),turn("b","Try ko ulit.")});
    check(!fuseRuleOnly(labelCall(onlyRetry)).ptp.ptp_flag, "standalone retry is tentative without a promise");
    auto silent = normalize({turn("a","Good morning. Kausap ko po ba ito?")});
    const auto noCustomer = detectContactEffectiveness(silent);
    check(!noCustomer.valid_contact && !noCustomer.identity_verified && noCustomer.confidence == 0.90f &&
          noCustomer.invalid_reason == "no_customer_speech", "no customer turn after identity prompt");

    for (auto message : {"Your code is 1234.", "Friendly reminder mula sa TechCash.",
                         "Dumating na ang ganting pala."}) {
        auto nc = normalize({turn("a", message), turn("b", "Yes.")});
        const auto c = labelCall(nc).contact_effectiveness;
        const bool paymentBroadcast = std::string(message) == "Friendly reminder mula sa TechCash.";
        check(!c.valid_contact && !c.identity_verified &&
              c.contact_type == "no_human" && c.invalid_reason == "automated_broadcast" &&
              c.confidence == (paymentBroadcast ? 0.90f : 0.95f), message);
    }
    auto oneWay = normalize({turn("a", "Friendly reminder mula sa TechCash."),
                             turn("a", "Please settle your loan today.")});
    check(labelCall(oneWay).contact_effectiveness.contact_type == "no_human", "unanswered recorded announcement");
    auto forwarded = normalize({turn("a", "Friendly reminder mula sa TechCash."),
                                turn("b", "Your call has been forwarded to voicemail.")});
    check(labelCall(forwarded).contact_effectiveness.contact_type == "voicemail",
          "an answering machine can receive an automated reminder");
    auto smallTalk = normalize({turn("a", "Can I speak to the account holder?"), turn("b", "Good morning there."),
                                turn("a", "Can you hear me?"), turn("b", "Yes po, I hear you."),
                                turn("b", "Good morning to you too.")});
    check(!labelCall(smallTalk).contact_effectiveness.identity_verified,
          "greetings and a line check do not establish identity");
    auto paymentQuestion = normalize({turn("a", "Mocha Mocha. Kaya mo ba itong bayaran ngayon?"), turn("b", "Opo.")});
    check(!paymentQuestion.conversation_features.explicit_identity_reply,
          "Tagalog payment question is not an identity question");
    for (const auto& [reply, expected] : {std::pair{"Oo, okay lang po. Opo, ito naman po.", true},
                                         {"Yes. No, this is her brother.", false}}) {
        auto named = normalize({turn("a", "Kayo na po ba si Ms. Cruz?"), turn("b", reply)});
        check(named.conversation_features.explicit_identity_reply == expected, std::string("identity and third-party replies: ") + reply);
    }
    auto relative = normalize({turn("a", "Can I speak with the account holder?"), turn("b", "Yes, this is her brother.")});
    auto familyContact = labelCall(relative).contact_effectiveness;
    check(familyContact.contact_type == "third_party" && !familyContact.identity_verified &&
          !relative.conversation_features.explicit_identity_reply, "relative answering in place of the borrower");
    auto present = normalize({turn("a", "Can I speak with the account holder?"), turn("b", "Yes, this is me. I am here."),
                              turn("a", "Your bill is due tomorrow.")});
    check(labelCall(present).contact_effectiveness.valid_contact, "I am here does not identify a relative");
    auto helloOnly = normalize({turn("a", "Hello."), turn("a", "Good morning."), turn("a", "Hello?")});
    check(labelCall(helloOnly).contact_effectiveness.contact_type == "unclear", "a greeting-only mono track lacks a caller role");
    auto billingReminder = normalize({turn("a", "May I speak with Ms. Cruz?"), turn("b", "Speaking."),
                           turn("a", "Your bill is due tomorrow.")});
    check(labelCall(billingReminder).contact_effectiveness.valid_contact, "verified callee hears a billing reminder");
    auto reconnect = normalize({turn("a", "Am I speaking with Ms. Cruz?"), turn("b", "Yes."),
                                turn("a", "Sorry, I can't hear you."), turn("a", "Your loan balance is due."),
                                turn("a", "You may pay via bank transfer or GCash."), turn("b", "GCash.")});
    check(labelCall(reconnect).contact_effectiveness.valid_contact, "verified callee answers after earlier connection loss");
    auto identified = normalize({turn("a", "Can I speak with the account holder?"), turn("b", "Yes this is me.")});
    auto identityContact = labelCall(identified).contact_effectiveness;
    check(identityContact.identity_verified && !identityContact.valid_contact,
          "name verification alone does not establish a business conversation");
    auto splitIdentity = [](std::vector<Segment> replies, int lastGapMs = 0) {
        std::vector<Segment> turns{turn("a", "Am I speaking with the account holder?")};
        turns.insert(turns.end(), replies.begin(), replies.end());
        auto segments = normalize(std::move(turns)).segments;
        segments.back().start_ms += lastGapMs;
        segments.back().end_ms += lastGapMs;
        return buildConversationFeatures(segments).explicit_identity_reply;
    };
    for (auto filler : {"Hmm.", "One moment please.", "[noise]"})
        check(splitIdentity({turn("b", filler), turn("b", "Yes po.")}), "split identity reply after a brief pause");
    check(!splitIdentity({turn("b", "No."), turn("b", "Yes.")}) &&
          !splitIdentity({turn("b", "I am not sure."), turn("b", "Yes.")}),
          "a denial or meaningful response closes the identity question");
    check(!splitIdentity({turn("b", "Hmm."), turn("c", "Yes.")}) &&
          !splitIdentity({turn("b", "Hmm."), turn("b", "Yes.")}, 3000) &&
          !splitIdentity({turn("b", "Hmm."), turn("b", "Um."), turn("b", "Yes.")}),
          "identity assent cannot cross tracks, a long gap or multiple filler turns");
    check(!splitIdentity({turn("b", "Hmm."), turn("a", "Can you hear me?"), turn("b", "Yes.")}),
          "a new question terminates a split identity reply");
    auto salary = normalize({turn("a", "Kausap ko na po ba si Ana?"), turn("b", "Sweldo ko sa Lunes.")});
    check(!labelCall(salary).contact_effectiveness.identity_verified,
          "mentioning salary without any prior account context does not identify the speaker");
    auto paid = normalize({turn("a", "Skyro. Your loan balance is due."), turn("b", "Nagbayad ako last time.")});
    check(labelCall(paid).contact_effectiveness.valid_contact,
          "customer describing their earlier payment is substantive business contact");
    auto broken = normalize({turn("a", "From Skyro. Can I speak to the account holder?"),
                             turn("b", "Yes this is me."), turn("a", "I can't hear you.")});
    auto dropped = labelCall(broken).contact_effectiveness;
    check(!dropped.valid_contact && !dropped.identity_verified && dropped.contact_type == "unclear" &&
          dropped.invalid_reason == "poor_connection_insufficient_response", "agent declares a broken line");
    check(detectContactEffectiveness(broken, true).valid_contact, "confirmed payment before connection loss");
    for (const auto& [reply, distressed] : {std::pair{"Wala po.", false}, {"Wala pa akong pera.", true},
                                           {"Walang pambayad.", true}}) {
        auto nc = normalize({turn("a", "From Skyro. May tanong ka pa ba?"), turn("b", reply)});
        check((labelCall(nc).emotion_compliance.emotion_label == "distressed") == distressed, reply);
    }

    auto identityOnly = normalize({turn("a","Can I speak to the account holder?"),turn("b","Yes."),
                                   turn("a","Confirm ko lang, magbabayad kayo today. P1,300.")});
    check(!labelCall(identityOnly).ptp.ptp_flag, "identity assent does not accept later payment recap");
    auto bill = normalize({turn("a","Your bill is almost due. November 1, amounting to 284."),
        turn("a","Pesos and 81 centavos."), turn("a","Is it possible to settle this soon?"),
        turn("b","Opo."), turn("a","When should we expect the payments?"), turn("b","November 1.")});
    const auto due = labelCall(bill).ptp;
    check(due.ptp_flag && due.ptp_amount_php == 284.81f && due.ptp_deadline == "--11-01",
          "timing response to a split peso and centavo bill");
    auto ordinal = normalize({turn("a", "Your bill is almost due. November 1, amounting to 2,062,000."),
        turn("a", "3 pesos and 95 centavos."), turn("a","Is it possible to settle this soon?"),
        turn("b","On the 31st."), turn("a","Which method?"), turn("b","GCash.")});
    ordinal.call_time = 1793229321;
    const auto byDay = labelCall(ordinal).ptp;
    check(byDay.ptp_flag && byDay.ptp_deadline == "2026-10-31" && !byDay.ptp_amount_php &&
          byDay.ptp_method == "gcash", "grounded ordinal date despite conflicting transcribed amounts");
    Segment customer;
    customer.speaker_role = "customer";
    check(computeEmotionTrendFromSegments({}, "escalating") == "unclear" &&
          computeEmotionTrendFromSegments({customer}, "escalating") == "unclear" &&
          computeEmotionTrendFromSegments({customer,customer}, "volatile") == "unclear", "short emotion trends");
    for (const auto& text : {"Yes.", "Okay po.", "Yesterday.", "Thank you."})
        check(detectEmotion(text) == "neutral", "courtesy or a substring cannot establish cooperation");
    check(detectEmotion("I understand, sorry for the delay.") == "cooperative",
          "a substantive cooperative response remains recognizable");
}

void modelFusion() {
    std::ifstream examples("resources/prompts/voice_labeling_fewshot.json");
    auto response = Json::parse(examples).at(3).at("expected_output");
    Segment customer;
    customer.raw_text = "I will send the full balance on Friday.";
    customer.normalized_text = normalizeText(customer.raw_text);
    customer.speaker_role = "customer";
    RuleResult rule;
    rule.contact_effectiveness.valid_contact = true;
    rule.contact_effectiveness.confidence = 0.9f;
    rule.ptp.ptp_confidence = 0.35f;
    response["ptp"].update(Json{{"ptp_flag",true},{"ptp_confidence",0.98},{"promise_strength","strong"},
        {"ptp_deadline","2026-11-27"},{"ptp_amount",nullptr},{"full_balance_promised",true},
        {"evidence",Json::array({customer.raw_text})}});
    constexpr int64_t thursdayBeforePayment = 1795651200; // 2026-11-26, Philippines
    auto fuse = [&] { return fuseCall(rule,response,thursdayBeforePayment,{customer}); };
    check(fuse().ptp.ptp_flag && fuse().ptp.full_balance_promised, "model identifies quoted full-balance promise");
    auto fused = fuse();
    check(fused.willingness.willingness_score >= 0.75f &&
          std::find(fused.willingness.key_evidence.begin(), fused.willingness.key_evidence.end(), customer.raw_text)
              != fused.willingness.key_evidence.end(), "model-promoted PTP raises willingness with customer evidence");
    response["ptp"]["promise_strength"] = "weak";
    check(!fuse().ptp.ptp_flag, "weak promise cannot promote PTP");
    response["ptp"]["promise_strength"] = "strong";
    response["ptp"]["ptp_deadline"] = "2033-05-22";
    check(!fuse().ptp.ptp_flag && !fuse().ptp.ptp_deadline, "unsupported model date cannot create a promise");
    response["ptp"]["ptp_deadline"] = "2026-11-27";
    auto refusal = customer;
    refusal.normalized_text = normalizeText("Hindi ko ka bayad.");
    check(!fuseCall(rule, response, 1761804000, {customer,refusal}).ptp.ptp_flag,
          "a model quote before a later refusal cannot restore the promise");
    customer.speaker_role = "agent";
    check(!fuse().ptp.ptp_flag, "agent-only quote cannot promote PTP");
    customer.speaker_role = "customer";
    response["ptp"]["evidence"] = Json::array({"invented quote"});
    check(!fuse().ptp.ptp_flag, "unattributed model evidence cannot promote PTP");
    response["ptp"]["evidence"] = Json::array({"balance"});
    check(!fuse().ptp.ptp_flag, "single generic word cannot establish a promise");
    response["ptp"]["evidence"] = Json::array({customer.raw_text});
    response["ptp"]["ptp_amount_php"] = 375.f;
    response["ptp"]["ptp_method"] = "gcash";
    response["willingness"]["key_evidence"] = Json::array({"invented cheerful promise"});
    const auto slots = fuse();
    check(slots.ptp.ptp_flag && !slots.ptp.ptp_method && !slots.ptp.ptp_amount_php &&
          std::find(slots.willingness.key_evidence.begin(), slots.willingness.key_evidence.end(),
                    "invented cheerful promise") == slots.willingness.key_evidence.end(),
          "model cannot invent an amount, channel or willingness quotation");

    rule.ptp.ptp_flag = true;
    rule.ptp.promise_strength = "strong";
    rule.ptp.ptp_confidence = 0.90f;
    rule.ptp.ptp_amount_php = 500.f;
    rule.ptp.ptp_deadline = "2026-11-27";
    response["ptp"]["ptp_deadline"] = "2033-05-22";
    check(fuse().ptp.ptp_deadline == "2026-11-27", "model cannot replace a grounded rule date");
    response["ptp"]["ptp_deadline"] = "2026-11-27";
    response["ptp"]["ptp_confidence"] = 0.40;
    response["ptp"]["evidence"] = Json::array({customer.raw_text});
    for (bool agrees : {true, false}) {
        response["ptp"]["ptp_flag"] = agrees;
        auto out = fuse();
        check(out.ptp.ptp_flag && out.ptp.ptp_confidence > 0.40f && out.ptp.ptp_confidence < 0.90f,
              "preserve a firm grounded decision while retaining model score disagreement");
    }
    refusal.raw_text = "I cannot pay.";
    refusal.normalized_text = normalizeText(refusal.raw_text);
    response["ptp"]["evidence"] = Json::array({refusal.raw_text});
    check(fuseCall(rule, response, 1761804000, {customer,refusal}).ptp.ptp_confidence < 0.90f,
          "quoted customer refusal allows confidence disagreement");

    rule.ptp = {};
    response = Json::object();
    response["willingness"] = {{"willingness_score",1.0},
                               {"key_evidence",Json::array({"Yes.", "Thank you for watching!"})}};
    rule.willingness = {0.5f, {"Yes."}};
    rule.emotion_compliance.risk_score = 0.35f;
    float previousRisk = -1.f;
    for (auto emotion : {"cooperative", "neutral", "frustrated", "distressed", "angry"}) {
        rule.emotion_compliance.emotion_label = emotion;
        response["emotion_compliance"] = {{"emotion_label",emotion},{"risk_score",0.05}};
        auto out = fuse();
        check(out.emotion_compliance.risk_score >= previousRisk && out.willingness.willingness_score < 0.70f &&
              out.willingness.key_evidence == std::vector<std::string>{"Yes."},
              std::string("fused risk follows emotion severity and non-PTP willingness: ") + emotion);
        previousRisk = out.emotion_compliance.risk_score;
    }
    rule.emotion_compliance.emotion_label = "neutral";
    {
        RuleResult base;
        base.contact_effectiveness = {true, "self", true, 0.9f, std::nullopt};
        Segment answer;
        answer.speaker_role = "customer";
        for (const auto& social : {"Thank you.", "Saan ka?"}) {
            answer.raw_text = social;
            answer.normalized_text = normalizeText(social);
            Json guess = {{"willingness", {{"willingness_score",0.95}, {"key_evidence",Json::array({social})}}}};
            const auto result = fuseCall(base, guess, 0, {answer});
            check(result.willingness.key_evidence.empty() &&
                  result.willingness.willingness_score == base.willingness.willingness_score,
                  "model cannot use an isolated courtesy or location question to rate willingness");
        }
        answer.raw_text = "I'm already on my way to repay the bill.";
        answer.normalized_text = normalizeText(answer.raw_text);
        Json model = {{"willingness", {{"willingness_score",0.9},
            {"key_evidence",Json::array({"already on my way to repay the bill!"})}}}};
        auto verified = fuseCall(base, model, 0, {answer});
        check(verified.willingness.willingness_score >= 0.70f && !verified.ptp.ptp_flag &&
              verified.willingness.key_evidence == std::vector<std::string>{answer.raw_text},
              "customer plan grounds high model willingness without a deadline");
        answer.raw_text += " Only if I can get an advance.";
        answer.normalized_text = normalizeText(answer.raw_text);
        check(fuseCall(base, model, 0, {answer}).willingness.willingness_score < 0.70f,
              "conditional plan remains tentative");
        answer.speaker_role = "agent";
        check(fuseCall(base, model, 0, {answer}).willingness.key_evidence.empty(),
              "agent speech cannot ground model willingness");
    }
    response["emotion_compliance"] = {{"emotion_label","neutral"},{"risk_score",0.54},
        {"risk_evidence",Json::array({customer.raw_text})}};
    check(fuse().emotion_compliance.risk_score > 0.f && fuse().emotion_compliance.risk_score < 0.54f,
          "continuous blend follows the verified borrower risk signals");
    for (auto type : {"family_shared_phone","wrong_number","no_answer"}) {
        response["contact_effectiveness"] = {{"contact_type",type},{"identity_verified",true},{"valid_contact",true},{"confidence",.95}};
        auto contact = fuse().contact_effectiveness;
        check(!contact.valid_contact && !contact.identity_verified, "non-borrower model contact must be consistent");
    }
    response.erase("contact_effectiveness");
    for (auto type : {"no_human","voicemail","third_party","unclear"}) {
        rule.contact_effectiveness = {false,type,false,0.95f,"insufficient_customer_response"};
        for (const auto& out : {fuseRuleOnly(rule), fuse()})
            check((std::string(type) == "unclear" ? out.willingness.willingness_score < 0.22f
                                                 : out.willingness.willingness_score == 0.f) &&
                  (!isNoHumanContact(out.contact_effectiveness) || out.willingness.key_evidence.empty()),
                  std::string("invalid contact willingness: ") + type);
    }
    NormalizedCall gated;
    gated.segments = {refusal};
    gated.conversation_features.has_refusal_signal = true;
    check(!needsLlm(gated,rule), "invalid contact skips model even with refusal");
    gated.conversation_features.has_refusal_signal = false;
    rule.contact_effectiveness.valid_contact = true;
    gated.segments.front().speaker_role = "agent";
    check(needsLlm(gated,rule), "valid borrower contact always receives semantic review");
    gated.segments.front().speaker_role = "customer";
    check(needsLlm(gated,rule), "customer refusal opens gate");
    rule.ptp.ptp_flag = true;
    rule.ptp.ptp_confidence = 0.90f;
    check(needsLlm(gated,rule), "confirmed PTP still receives semantic review");
    rule.emotion_compliance.compliance_violation = true;
    check(needsLlm(gated,rule), "compliance exception retains customer ambiguity review");
}

void httpHardening() {
    const Json noCalls = {{"calls", Json::array()}};
    const auto queryCalls = [](const auto &, const auto &, const auto &, unsigned limit, unsigned) {
        check(limit >= 1 && limit <= 500, "out-of-range limit reached the calls query");
        return Json::array();
    };
    const auto expect = [](const httplib::Result &result, int status, const Json &body, const char *reason) {
        check(result && result->status == status && Json::parse(result->body, nullptr, false) == body, reason);
    };

    setenv("HTTP_API_KEY", "test-http-key", 1);
    httplib::Server server;
    configureHttp(server, queryCalls);
    LocalHttpListener listener(server);
    httplib::Client client(listener.url());
    const httplib::Headers bearer = {{"Authorization", "Bearer test-http-key"}};
    const httplib::Headers apiKey = {{"X-API-Key", "test-http-key"}};
    const Json unauthorized = {{"error", "unauthorized"}};
    expect(client.Get("/api/v1/calls"), 401, unauthorized, "missing API key");
    expect(client.Get("/api/v1/calls", {{"Authorization", "Bearer test-httq-key"}}), 401, unauthorized,
           "wrong Bearer key");
    expect(client.Get("/api/v1/calls", {{"X-API-Key", "test-http-keys"}}), 401, unauthorized,
           "wrong X-API-Key");
    expect(client.Get("/api/v1/calls/fixture/transcript"), 401, unauthorized, "transcript requires auth");
    expect(client.Post("/api/v1/recordings/ready", "{}", "application/json"), 401, unauthorized,
           "recording enqueue requires auth");
    expect(client.Get("/api/v1/calls?limit=1", bearer), 200, noCalls, "valid Bearer key");
    expect(client.Get("/api/v1/calls?limit=500", apiKey), 200, noCalls, "valid X-API-Key");
    expect(client.Get("/health"), 200, {{"status", "ok"}}, "health is unauthenticated");

    for (const auto *query : {"/api/v1/calls?limit=0", "/api/v1/calls?limit=501", "/api/v1/calls?limit=10000000"})
        expect(client.Get(query, bearer), 400, {{"error", "invalid limit"}}, "pagination bounds");

    auto rejectPath = [&](const Json &path) {
        Json body = {{"call_id", "fixture"}};
        body.update(path);
        expect(client.Post("/api/v1/recordings/ready", apiKey, body.dump(), "application/json"),
               400, {{"error", "invalid recording path"}}, "unsafe recording path or object key");
    };
    rejectPath({{"audio_path", "../recording.wav"}});
    rejectPath({{"audio_object_key", "folder/../recording.wav"}});
    rejectPath({{"audio_path", "recording.wav"}, {"audio_object_key", "folder\\..\\recording.wav"}});
    const auto nulPath = std::string("folder") + '\0' + "/recording.wav";
    rejectPath({{"audio_path", nulPath}});
    rejectPath({{"audio_object_key", nulPath}});

    setenv("HTTP_API_KEY", "", 1);
    httplib::Server openServer;
    configureHttp(openServer, queryCalls);
    LocalHttpListener openListener(openServer);
    httplib::Client openClient(openListener.url());
    expect(openClient.Get("/api/v1/calls"), 200, noCalls, "empty API key preserves open access");
}

void modelRouting() {
    auto data = dialogue("mock");
    data["segments"].back()["raw_text"] = "I lost my job and I cannot pay.";
    std::ifstream examples("resources/prompts/voice_labeling_fewshot.json");
    const auto response = Json::parse(examples)[1]["expected_output"];
    httplib::Server server;
    std::atomic<int> requests{0};
    std::promise<Json> longCallPrompt;
    server.Post("/chat/completions", [&](const auto &req, auto &res) {
        const auto index = requests++;
        auto answer = response;
        if (index == 3) {
            const Json body = Json::parse(req.body);
            longCallPrompt.set_value(Json::parse(body.at("messages").back().at("content").get<std::string>()));
        }
        if (index == 1) answer["ptp"].erase("promise_strength");
        if (index == 2) std::this_thread::sleep_for(std::chrono::milliseconds(450));
        Json api = {{"choices", Json::array({{{"message", {{"content", answer.dump()}}}}})}};
        res.set_content(api.dump(),"application/json");
    });
    LocalHttpListener listener(server);
    setenv("DASHSCOPE_BASE_URL", listener.url().c_str(), 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS","2",1);
    setenv("DASHSCOPE_MAX_RETRIES", "2", 1);
    setenv("ENABLE_LLM","1",1);
    check(labelTranscript(data).at("llm_used") == true, "valid LLM response");
    check(labelTranscript(data).at("llm_used") == false && requests == 2, "schema error rejected without retry");
    setenv("DASHSCOPE_MAX_RETRIES", "0", 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS","0.1",1);
    check(labelTranscript(data).at("llm_used") == false && requests == 3, "timeout falls back to rules");
    setenv("DASHSCOPE_API_KEY","",1);
    check(labelTranscript(data).at("llm_used") == false && requests == 3, "missing key skips model request");
    setenv("DASHSCOPE_API_KEY","test-only",1);
    data["duration_ms"] = 4500;
    data["segments"] = Json::array({{{"raw_text","hello"},{"start_ms",0},{"end_ms",3000},
                                     {"speaker_role","unknown"},{"speaker_id","channel-0"},{"asr_confidence",1}}});
    check(labelTranscript(data).at("llm_used")==false && requests==3, "gate skips model");
    NormalizedCall longCall;
    longCall.call_time = 1795651200;
    RuleResult rules;
    for (int i = 0; i < 20; ++i) {
        Segment s;
        s.segment_id = i;
        s.speaker_role = i % 2 ? "customer" : "agent";
        s.raw_text = i == 8 ? "Can you make the payment tomorrow?" :
                     i == 9 ? "I cannot pay until Friday." : "Hello.";
        s.normalized_text = normalizeText(s.raw_text);
        longCall.segments.push_back(s);
    }
    rules.willingness.key_evidence = {longCall.segments[9].raw_text};
    setenv("DASHSCOPE_TIMEOUT_SECONDS","2",1);
    setenv("DASHSCOPE_AGENT_SEGMENT_LIMIT","3",1);
    setenv("DASHSCOPE_CUSTOMER_SEGMENT_LIMIT","3",1);
    inferWithLlm(longCall, rules);
    const auto prompt = longCallPrompt.get_future().get();
    check(prompt.at("call_time") == "2026-11-26", "prompt uses resolved Philippine calendar date");
    std::vector<int> ids;
    for (const auto& turn : prompt.at("turns")) ids.push_back(turn.at("segment_id"));
    check(std::is_sorted(ids.begin(), ids.end()) && ids.size() == 6 && prompt.at("omitted_turn_count") == 14 &&
          std::count(ids.begin(), ids.end(), 8) && std::count(ids.begin(), ids.end(), 9) &&
          std::count(ids.begin(), ids.end(), 19), "long prompt retains the question and its customer evidence");
    setenv("ENABLE_LLM","0",1);
}

void modelRetries() {
    std::ifstream examples("resources/prompts/voice_labeling_fewshot.json");
    const auto label = Json::parse(examples)[1]["expected_output"];
    const Json completion = {{"choices", Json::array({{{"message", {{"content", label.dump()}}}}})}};

    std::atomic<int> transientRequests{0}, badRequests{0}, timeoutRequests{0}, unavailableRequests{0};
    httplib::Server server;
    server.Post("/transient/chat/completions", [&](const auto &req, auto &res) {
        const auto index = transientRequests++;
        if (Json::parse(req.body).at("max_tokens") != 1024) {
            res.status = 400;
        } else if (index < 2) {
            res.status = index == 0 ? 503 : 429;
        } else {
            res.set_content(completion.dump(), "application/json");
        }
    });
    server.Post("/bad/chat/completions", [&](const auto &, auto &res) {
        ++badRequests;
        res.status = 400;
    });
    server.Post("/timeout/chat/completions", [&](const auto &, auto &res) {
        if (timeoutRequests++ == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(450));
        res.set_content(completion.dump(), "application/json");
    });
    server.Post("/unavailable/chat/completions", [&](const auto &, auto &res) {
        ++unavailableRequests;
        res.status = 503;
    });

    LocalHttpListener listener(server);
    const NormalizedCall call;
    const RuleResult rules;
    setenv("DASHSCOPE_API_KEY", "test-only", 1);
    unsetenv("DASHSCOPE_NOPROXY");
    setenv("DASHSCOPE_MAX_TOKENS", "4096oops", 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "NaN", 1);
    setenv("DASHSCOPE_CONNECT_TIMEOUT_SEC", "many", 1);
    setenv("DASHSCOPE_MAX_RETRIES", "invalid", 1);
    setenv("DASHSCOPE_BASE_URL", (listener.url() + "/transient").c_str(), 1);
    check(inferWithLlm(call, rules) == label && transientRequests == 3, "503 and 429 retried with fallback settings");

    const auto failsWith = [&](const std::string &route, std::string_view status) {
        setenv("DASHSCOPE_BASE_URL", (listener.url() + route).c_str(), 1);
        try {
            inferWithLlm(call, rules);
        } catch (const std::runtime_error &e) {
            return std::string_view(e.what()).starts_with(status);
        }
        return false;
    };
    check(failsWith("/bad", "HTTP 400 ") && badRequests == 1, "HTTP 400 is not retried");

    setenv("DASHSCOPE_MAX_RETRIES", "1", 1);
    check(failsWith("/unavailable", "HTTP 503 ") && unavailableRequests == 2, "retry budget is enforced");

    setenv("DASHSCOPE_BASE_URL", (listener.url() + "/timeout").c_str(), 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "0.1", 1);
    check(inferWithLlm(call, rules) == label && timeoutRequests == 2, "timeout retried with fractional timeout");
}

struct Fixture {
    Store store;
    std::unique_ptr<MYSQL, decltype(&mysql_close)> db{mysql_init(nullptr), mysql_close};
    std::string call = "mvp_test_" + std::to_string(getpid()) + "_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    Fixture() {
        check(db && mysql_real_connect(db.get(), env::envOrDef("MYSQL_HOST", "127.0.0.1").c_str(),
                                       env::envOrDef("MYSQL_USER", "voice_risk").c_str(),
                                       env::envOrDef("MYSQL_PASSWORD", "").c_str(),
                                       env::envOrDef("MYSQL_DATABASE", "voice_risk_mvp").c_str(),
                                       std::stoul(env::envOrDef("MYSQL_PORT", "3307")), nullptr, 0),
              "test database connection");
    }
    ~Fixture() {
        // Only delete the synthetic call owned by this test instance.
        for (auto table : {"call_labels", "call_transcripts", "offline_tasks"})
            mysql_query(db.get(),
                        ("DELETE FROM " + std::string(table) + " WHERE call_id='" + call + "'").c_str());
    }
};
void integration() {
    Fixture f;
    auto &store = f.store;
    Transcript t{std::string(64, 'a'), "+639171234567", "00639189876543", dialogue(f.call)};
    for (auto &seg : t.data["segments"])
        seg["speaker_id"] = "channel-" + seg.at("speaker_id").get<std::string>();
    store.saveTranscript(t, "ggml-medium.bin");
    auto stored = store.transcript(f.call, t.id);
    check(stored && stored->data == t.data && stored->caller == "09171234567" &&
              stored->callee == "09189876543",
          "plaintext transcript and normalized parties");
    Recording rec{f.call, "fixture.rec", t.caller, t.callee, 0};
    rec.time = 1761804000;
    check(store.enqueue(rec) && !store.enqueue(rec), "idempotent queue");
    auto conflict = rec;
    conflict.path = "other.rec";
    bool rejected = false;
    try { store.enqueue(conflict); } catch (const std::domain_error &) { rejected = true; }
    check(rejected, "conflicting recording path rejected");
    auto first = relabel(store, f.call, t.id);
    check(first["result_version"] == 1, "first version");
    auto worker = [&] {
        Store separate;
        return relabel(separate, f.call)["result_version"].get<unsigned>();
    };
    auto one = std::async(std::launch::async, worker), two = std::async(std::launch::async, worker);
    check(std::set<unsigned>{one.get(), two.get()} == std::set<unsigned>{2, 3},
          "concurrent version allocation");
    for (auto filters : {std::pair{"+639171234567", ""}, std::pair{"", "639189876543"},
                         std::pair{"09171234567", "09189876543"}}) {
        auto calls = store.calls(filters.first, filters.second, f.call, 100, 0);
        check(calls.size() == 1 && calls[0]["result_version"] == 3 && calls[0]["transcript_data"] == t.data,
              "latest joined call query");
    }
    check(store.calls("8001", "", f.call, 100, 0).empty(), "mismatched filter");
    std::string sql = "SELECT ";
    for (auto &[group, names] : fields)
        for (auto &field : names) {
            if (sql != "SELECT ")
                sql += " AND ";
            auto expr = "JSON_EXTRACT(result_data,'$." + group + "." + field + "')";
            if (field == "key_evidence")
                sql += "(" + field + " <=> " + expr + ")";
            else if (first[group][field].is_boolean())
                sql += "(" + field + " = (" + expr + " = CAST('true' AS JSON)))";
            else
                sql += "(CAST(" + field + " AS CHAR) <=> CASE WHEN JSON_TYPE(" + expr +
                       ")='NULL' THEN NULL ELSE " +
                       (first[group][field].is_number()
                            ? "CAST(CAST(JSON_UNQUOTE(" + expr + ") AS DECIMAL(14,2)) AS CHAR)"
                            : "JSON_UNQUOTE(" + expr + ")") +
                       " END)";
        }
    sql += " FROM call_labels WHERE call_id='" + f.call + "' AND result_version=1";
    check(mysql_query(f.db.get(), sql.c_str()) == 0, mysql_error(f.db.get()));
    std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> r(mysql_store_result(f.db.get()),
                                                               mysql_free_result);
    auto row = mysql_fetch_row(r.get());
    check(row && row[0] && std::string(row[0]) == "1", "all 15 direct columns agree with result JSON");
    r.reset();
    check(first.size() == fields.size() + 6 && first.at("transcript_id") == t.id &&
          first.at("call_id") == f.call && first.at("caller_number") == stored->caller &&
          first.at("callee_number") == stored->callee && first.at("llm_used") == false,
          "persisted label has exactly the MVP keys");
    check(store.transcript(f.call, t.id)->data == t.data, "relabel reuses the stored raw transcript");
    auto auditCheck = [&](const std::string& query, const char* message) {
        check(mysql_query(f.db.get(), query.c_str()) == 0, mysql_error(f.db.get()));
        std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> result(mysql_store_result(f.db.get()),
                                                                     mysql_free_result);
        auto values = mysql_fetch_row(result.get());
        check(values && values[0] && std::string(values[0]) == "1", message);
    };
    for (const auto* table : {"offline_tasks", "call_transcripts", "call_labels"})
        auditCheck("SELECT COUNT(*)>0 AND SUM(created_by='voice_risk_mvp')=COUNT(*) "
                   "AND SUM(updated_by IS NULL)=COUNT(*) FROM " + std::string(table) +
                   " WHERE call_id='" + f.call + "'", "service attribution on insert and no-op relabel");
    auditCheck("SELECT updated_at IS NULL FROM call_transcripts WHERE call_id='" + f.call + "'",
               "idempotent transcript writes retain an unknown update time");
    auto changed = *stored;
    changed.caller = "09171234568";
    store.saveLabels(f.call, changed, first);
    auditCheck("SELECT updated_by='voice_risk_mvp' AND updated_at IS NOT NULL "
               "AND caller_number='09171234568' FROM call_transcripts WHERE call_id='" + f.call + "'",
               "real transcript metadata changes record updater and update time");
}
} // namespace

int main(int argc, char **argv) {
    try {
        loadEnvironment();
        setenv("ENABLE_LLM", "0", 1);
        if (argc == 2 && std::string(argv[1]) == "--mysql")
            integration();
        else if (argc == 2 && std::string(argv[1]) == "--core") {
            runObjectStoreTargetTests();
            unit();
            whisperCases();
            auditedCallRegressions();
            modelFusion();
        } else {
            runIoSafetyTests();
            unit();
            whisperCases();
            auditedCallRegressions();
            modelFusion();
            httpHardening();
            modelRouting();
            modelRetries();
        }
        std::cout << "Passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
