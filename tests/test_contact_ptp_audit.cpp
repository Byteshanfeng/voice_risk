#include "dashscope_client.h"
#include "label_fusion.h"
#include "normalizer.h"
#include "pipeline.h"
#include "rule_engine.h"
#include "scoring.h"
#include <set>
#include <unistd.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

using namespace vr;
namespace {
int failures = 0;
void check(bool okay, const std::string& message) {
    if (!okay) { ++failures; std::cerr << message << '\n'; }
}
Json fixture(const std::string& name) {
    std::ifstream input(std::filesystem::path(__FILE__).parent_path() / "fixtures/contact_ptp_audit" / (name + ".json"));
    return Json::parse(input);
}
NormalizedCall normalized(const Json& data) {
    std::vector<Segment> turns;
    for (const auto& item : data.at("segments")) {
        Segment s;
        s.raw_text = item.at("raw_text"); s.speaker_id = item.at("speaker_id");
        s.speaker_role = item.at("speaker_role"); s.start_ms = item.at("start_ms");
        s.end_ms = item.at("end_ms");
        turns.push_back(s);
    }
    return normalizeCall(data.at("call_id"), data.at("detected_language"), data.at("call_time"), turns);
}
NormalizedCall dialogue(const std::vector<std::pair<std::string, std::string>>& lines, bool mono = false) {
    std::vector<Segment> turns;
    for (const auto& [role, text] : lines) {
        Segment s;
        s.speaker_role = role; s.speaker_id = mono ? "channel-0" : role;
        s.raw_text = text; s.start_ms = turns.size() * 2000; s.end_ms = s.start_ms + 1500;
        turns.push_back(s);
    }
    return normalizeCall("audit", "tl-PH", 1793232135, turns);
}
}

// Score tests start from trusted speaker roles; the stored-transcript regressions
// below exercise the normalizer's independent role-repair heuristics.
static NormalizedCall scoringDialogue(const std::vector<std::pair<std::string, std::string>>& lines) {
    NormalizedCall call;
    call.call_id = "scoring";
    call.call_time = 1793232135;
    for (const auto& [role, text] : lines) {
        Segment turn;
        turn.segment_id = call.segments.size() + 1;
        turn.speaker_id = turn.speaker_role = role;
        turn.raw_text = text;
        turn.normalized_text = normalizeText(text);
        turn.promise_strength = detectPromiseStrength(turn.normalized_text);
        turn.emotion_hint = detectEmotion(text);
        turn.start_ms = call.segments.size() * 2000;
        turn.end_ms = turn.start_ms + 1500;
        call.combined_normalized_text += turn.normalized_text + " ";
        call.segments.push_back(turn);
    }
    call.conversation_features = buildConversationFeatures(call.segments);
    return call;
}

static void collaborativeRegressions() {
    const auto config = scoringWeights();
    const auto call = scoringDialogue({{"agent", "Please explain your situation."},
        {"customer", "This is my account, please explain the charges."},
        {"agent", "Can you arrange payment?"},
        {"customer", "My salary is delayed, I need to discuss a plan."}});
    RuleResult rule = labelCall(call);
    rule.contact_effectiveness = {true, "borrower", true, .82f, std::nullopt};
    rule.ptp = {};
    rule.ptp.ptp_confidence = .19f;
    rule.willingness.willingness_score = .43f;
    rule.willingness.borrower_score = .43f;
    rule.emotion_compliance.emotion_label = "angry";
    const auto quote = call.segments.back().raw_text;
    Json model = {{"ptp", {{"ptp_flag",false},{"ptp_confidence",.37},{"promise_strength","weak"},
                           {"evidence",Json::array({quote})}}},
        {"willingness", {{"willingness_score",.58},{"key_evidence",Json::array({quote})}}},
        {"contact_effectiveness", {{"valid_contact",true},{"contact_type","borrower"},
                                  {"identity_verified",true},{"confidence",.93}}},
        {"emotion_compliance", {{"emotion_label","anxious"},{"emotion_trend","improving"},
            {"risk_score",.63},{"compliance_violation",false},{"risk_evidence",Json::array({quote})}}}};
    const auto close = [](float actual, float expected, const std::string& why) {
        check(std::abs(actual - expected) < .00001f, why + ": " + std::to_string(actual));
    };
    const auto fused = fuseCall(rule, model, call.call_time, call.segments);
    close(fused.ptp.ptp_confidence, .3f*.19f + .7f*.37f, "unconfirmed model confidence is blended once");
    close(fused.willingness.willingness_score, .3f*.43f + .7f*.58f, "neutral engagement has no extra rule cap");
    close(fused.contact_effectiveness.confidence, .3f*.82f + .7f*.93f, "contact uses its own continuous weight");
    close(fused.emotion_compliance.risk_score, .3f*scoreSignalRisk(fused.contact_effectiveness,
        fused.emotion_compliance, fused.willingness.willingness_score, fused.scoring_signals) + .7f*.63f,
        "risk blends the calibrated model score once");
    check(fused.emotion_compliance.emotion_label == "anxious" && fused.emotion_compliance.emotion_trend == "improving",
          "grounded model can refine emotion downward and recover a semantic trend");

    auto ungrounded = model;
    for (auto group : {"ptp", "willingness", "emotion_compliance"})
        ungrounded[group][std::string(group) == "willingness" ? "key_evidence" :
                          std::string(group) == "ptp" ? "evidence" : "risk_evidence"] = Json::array({"invented quote"});
    const auto rejected = fuseCall(rule, ungrounded, call.call_time, call.segments);
    close(rejected.ptp.ptp_confidence, rule.ptp.ptp_confidence, "invented evidence has zero model score weight");
    close(rejected.willingness.willingness_score, .43f, "invented willingness evidence has zero weight");
    check(rejected.emotion_compliance.emotion_label == "angry", "ungrounded emotion cannot override rules");

    // Confidence never bypasses analysis of human conversations.
    for (const auto& type : {"borrower", "third_party", "unclear", "no_human"}) {
        auto r = rule;
        r.contact_effectiveness = {std::string(type)=="borrower", type, false, .99f, std::nullopt};
        r.ptp.ptp_flag = true; r.ptp.ptp_confidence = .99f;
        check(needsLlm(call,r) == (std::string(type)!="no_human"), std::string("human routing: ")+type);
        r.emotion_compliance.compliance_violation = true;
        check(needsLlm(call,r), std::string("compliance review: ")+type);
        r.contact_effectiveness = {false,"no_human",false,1.f,"automated_broadcast"};
        check(!needsLlm(call,r), "verified one-way broadcasts remain exempt from human review");
    }
    auto unclear = rule;
    unclear.contact_effectiveness = {false,"unclear",false,.99f,"insufficient_customer_response"};
    const auto greetings = scoringDialogue({{"agent","Hello?"},{"customer","Hello?"},{"customer","Hi."}});
    check(!needsLlm(greetings,unclear), "repeated greetings are not substantive turns");
    auto idvUnclear = unclear;
    idvUnclear.contact_effectiveness.identity_verified = true;
    check(needsLlm(greetings,idvUnclear), "identity_verified unclear contact routes to LLM");
    auto oneTurn = call; oneTurn.segments.resize(2);
    check(!needsLlm(oneTurn,unclear), "one unclear customer turn is insufficient");
    check(needsLlm(call,unclear), "two substantive unclear turns receive semantic rescue");
    unclear.contact_effectiveness.invalid_reason = "empty_or_unreachable_number";
    check(needsLlm(call,unclear), "an invalid-reason hint cannot suppress substantive unclear dialogue");
    auto billingReplies = scoringDialogue({{"customer", "The outstanding balance on November 1 is disputed."},
        {"customer", "That total amount of 500 pesos on November 2 is wrong."}});
    check(needsLlm(billingReplies,unclear), "routing measures dialogue independently from willingness scoring eligibility");
    unclear.emotion_compliance.compliance_violation = true;
    check(needsLlm(greetings,unclear), "compliance overrides insufficient customer speech");
    check(!needsLlm(NormalizedCall{},unclear), "empty transcript always skips LLM");

    const auto promise = scoringDialogue({{"agent","Can you settle your 500 pesos tomorrow?"},
        {"customer","Consider the full 500 pesos settled tomorrow through GCash."}});
    auto missed = labelCall(promise);
    missed.contact_effectiveness = {false,"third_party",false,.95f,"third_party_or_shared_phone"};
    missed.ptp = {}; missed.willingness = {};
    const auto promiseQuote = promise.segments.back().raw_text;
    auto rescue = model;
    rescue["ptp"] = {{"ptp_flag",true},{"ptp_confidence",.97},{"promise_strength","strong"},
        {"ptp_amount",500},{"ptp_deadline","2026-10-30"},{"ptp_method","gcash"},
        {"evidence",Json::array({promiseQuote})}};
    rescue["willingness"] = {{"willingness_score",.94},{"key_evidence",Json::array({promiseQuote})}};
    const auto rescued = fuseCall(missed,rescue,promise.call_time,promise.segments);
    check(rescued.contact_effectiveness.valid_contact && rescued.contact_effectiveness.contact_type == "borrower" &&
          rescued.ptp.ptp_flag && rescued.ptp.ptp_amount_php == 500.f && rescued.ptp.ptp_deadline == "2026-10-30" &&
          rescued.ptp.ptp_method == "gcash", "LLM rescues borrower and a grounded commitment outside promise regex");

    const auto confirmedCall = scoringDialogue({{"agent","Can you pay 500 pesos tomorrow via GCash?"},
        {"customer","I will pay 500 pesos tomorrow via GCash."}});
    const auto confirmed = labelCall(confirmedCall);
    auto calibrated = rescue;
    calibrated["ptp"]["evidence"] = Json::array({confirmedCall.segments.back().raw_text});
    calibrated["willingness"]["key_evidence"] = calibrated["ptp"]["evidence"];
    calibrated["ptp"]["ptp_confidence"] = .81;
    calibrated["willingness"]["willingness_score"] = .78;
    calibrated["ptp"]["ptp_amount"] = 99999;
    calibrated["ptp"]["ptp_deadline"] = "2033-01-01";
    calibrated["ptp"]["ptp_method"] = "maya";
    const auto accurate = fuseCall(confirmed,calibrated,confirmedCall.call_time,confirmedCall.segments);
    close(accurate.ptp.ptp_confidence, .3f*confirmed.ptp.ptp_confidence + .7f*.81f,
          "confirmed model scores are not reset to the rule minimum or rule score");
    close(accurate.willingness.willingness_score, .3f*confirmed.willingness.willingness_score + .7f*.78f,
          "confirmed willingness preserves model calibration");
    check(accurate.ptp.ptp_amount_php == 500.f && accurate.ptp.ptp_deadline == "2026-10-30" &&
          accurate.ptp.ptp_method == "gcash", "verified terms beat hallucinated amount, date and channel");

    auto thirdPartyModel = model;
    thirdPartyModel["contact_effectiveness"] = {{"valid_contact",false},{"contact_type","third_party"},
        {"identity_verified",false},{"confidence",.97}};
    const auto third = fuseCall(rule,thirdPartyModel,call.call_time,call.segments);
    check(!third.contact_effectiveness.valid_contact && !third.ptp.ptp_flag && third.ptp.ptp_confidence == 0.f &&
          third.willingness.willingness_score == 0.f && third.emotion_compliance.risk_score > .4f &&
          third.emotion_compliance.emotion_label == "anxious", "third-party semantics and risk survive borrower invariants");

    // A model can detect semantic disclosure without a matching literal rule.
    auto disclosureCall = call;
    disclosureCall.segments[0].raw_text = "As his sister, you should know he owes 500 pesos on his overdue loan.";
    disclosureCall.segments[0].normalized_text = normalizeText(disclosureCall.segments[0].raw_text);
    auto disclosure = thirdPartyModel;
    disclosure["emotion_compliance"]["compliance_violation"] = true;
    disclosure["emotion_compliance"]["risk_evidence"] = Json::array({disclosureCall.segments[0].raw_text});
    const auto violation = fuseCall(rule,disclosure,call.call_time,disclosureCall.segments);
    check(violation.emotion_compliance.compliance_violation && violation.emotion_compliance.risk_score >= .95f,
          "grounded LLM disclosure can add a violation missed by regex");
    disclosureCall.segments[0].raw_text = "Legal action may be initiated if unpaid.";
    disclosure["emotion_compliance"]["risk_evidence"] = Json::array({disclosureCall.segments[0].raw_text});
    check(!fuseCall(rule,disclosure,call.call_time,disclosureCall.segments).emotion_compliance.compliance_violation,
          "a standard conditional legal notice alone cannot become a model-only violation");
    disclosureCall.segments[0].raw_text += " The police will arrest you.";
    disclosure["emotion_compliance"]["risk_evidence"] = Json::array({disclosureCall.segments[0].raw_text});
    check(fuseCall(rule,disclosure,call.call_time,disclosureCall.segments).emotion_compliance.compliance_violation,
          "conditional notice exemption never covers an accompanying arrest threat");
    auto redline = rule;
    redline.compliance_labels = {{"A01","threat", "critical"}};
    const auto protectedCall = fuseCall(redline,model,call.call_time,call.segments);
    check(protectedCall.emotion_compliance.compliance_violation && protectedCall.emotion_compliance.risk_score >= .97f,
          "critical rule redline survives a model denial");
}

static void fullAuditRegressions() {
    // Synthetic names, amounts and dates; retain only the audited ASR failure patterns.
    auto modelViolation = [](const std::string& quote) {
        return Json{{"emotion_compliance", {{"compliance_violation", true},
            {"risk_score", .98}, {"risk_evidence", Json::array({quote})}}}};
    };
    for (const auto* disclaimer : {
            "Never share your OTP with anyone; huwag mag-open ng links sent via text para makaiwas sa scammers.",
            "Beware of scammers and avoid scammer links.",
            "Protect yourself from scammers; makaiwas sa scammer links.",
            "Huwag mag-open ng links; scammers may try to contact you."}) {
        const auto notice = dialogue({{"agent", std::string("This is Maya Bank. ") + disclaimer}});
        const auto result = fuseRuleOnly(labelCall(notice));
        check(!result.emotion_compliance.compliance_violation && result.emotion_compliance.risk_score == 0.f,
              std::string("anti-fraud disclaimer is not a scammer redline: ") + disclaimer);
    }
    const auto separateInsult = dialogue({{"agent", "Beware of scammers; never share your OTP."},
        {"agent", "You are a scammer."}});
    check(fuseRuleOnly(labelCall(separateInsult)).emotion_compliance.compliance_violation,
          "a separate scammer insult remains a redline beside an anti-fraud notice");

    for (const auto* politeTypo : {"Police, paki-sagot naman po.", "Police paki confirm po.",
            "Police confirm the account please.", "Police answer me please.", "Police pay tomorrow please.",
            "Police settle tomorrow please.", "Police call me back please."}) {
        const auto call = dialogue({{"agent", politeTypo}});
        check(!fuseRuleOnly(labelCall(call)).emotion_compliance.compliance_violation,
              std::string("please-ASR typo is not a police threat: ") + politeTypo);
    }
    for (const auto* context : {"arrest", "warrant", "blotter", "station", "jail", "NBI",
            "file a case", "report to the police", "pulis"}) {
        const auto call = dialogue({{"agent", std::string("Police, paki-sagot po. We will mention ") + context + "."}});
        check(fuseRuleOnly(labelCall(call)).emotion_compliance.compliance_violation,
              std::string("real law-enforcement context keeps the police redline: ") + context);
    }
    for (const auto& reply : {"Yes.", "Opo.", "Uh-oh."}) {
        for (const auto& question : {"Kausap ko na po ba si Alex?", "Alex po ba ito?"}) {
            auto call = dialogue({{"agent", question}, {"customer", reply},
                {"agent", "Update ko lang kayo sa balance niya, 680 pesos due tomorrow."}});
            auto rule = labelCall(call);
            check(rule.contact_effectiveness.contact_type != "third_party" &&
                  !rule.emotion_compliance.compliance_violation,
                  "confirmed identity plus balance niya ASR typo is not a third party or violation");
            check(rule.contact_effectiveness.identity_verified,
                  "identity assent including Whisper Uh-oh is retained");
            auto model = modelViolation(call.segments.back().raw_text);
            check(!fuseCall(rule, model, call.call_time, call.segments).emotion_compliance.compliance_violation,
                  "grounded polite balance reminder cannot authorize an LLM violation");
            model["contact_effectiveness"] = {{"valid_contact", false}, {"contact_type", "third_party"},
                {"identity_verified", false}, {"confidence", .99}};
            model["willingness"] = {{"key_evidence", Json::array({reply})}};
            const auto fused = fuseCall(rule, model, call.call_time, call.segments);
            check(fused.contact_effectiveness.contact_type == "borrower" &&
                  !fused.emotion_compliance.compliance_violation,
                  "LLM cannot replace confirmed identity with a third-party guess from balance niya");
        }
    }
    for (const auto& lines : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"agent", "Kausap ko na po ba si Alex?"}, {"customer", "Hello?"},
             {"agent", "Your loan balance is 680 pesos. I can't hear you."}},
            {{"agent", "Is this Alex?"}, {"customer", "Yes."},
             {"agent", "Your balance is due tomorrow, please pay through the app."}}}) {
        auto call = dialogue(lines);
        auto rule = labelCall(call);
        for (const auto& type : {"borrower", "unclear", "third_party"}) {
            auto baseline = rule;
            baseline.contact_effectiveness = {std::string(type) == "borrower", type, false, .8f, std::nullopt};
            check(!fuseCall(baseline, modelViolation(lines.back().second), call.call_time, call.segments)
                       .emotion_compliance.compliance_violation,
                  "unclear identity or an unsupported third-party label cannot make reminders violations");
        }
    }
    for (const auto& agent : {"The police will arrest you if you don't pay.",
            "You are a worthless parasite.", "We will expose your debt to your employer.",
            "We will visit your home and make you regret this."}) {
        auto call = scoringDialogue({{"agent", agent}, {"customer", "Please stop."}});
        auto rule = labelCall(call);
        rule.emotion_compliance.compliance_violation = false;
        rule.compliance_labels.clear(); // Exercise the model-only evidence gate.
        check(fuseCall(rule, modelViolation(agent), call.call_time, call.segments)
                  .emotion_compliance.compliance_violation,
              std::string("actual grounded agent misconduct survives: ") + agent);
        call.segments[0].speaker_role = "customer";
        check(!fuseCall(rule, modelViolation(agent), call.call_time, call.segments)
                   .emotion_compliance.compliance_violation,
              "customer misconduct cannot establish an agent violation");
    }
    for (const auto& agent : {"Please ask him to call us back.",
            "Please ask him to call the loan company tomorrow.",
            "We will not call your employer.", "They said the police will arrest you.",
            "Legal action may be initiated if unpaid."}) {
        auto call = scoringDialogue({{"agent", agent}, {"customer", "I understand."}});
        auto rule = labelCall(call);
        if (std::string(agent).starts_with("Please"))
            check(!rule.emotion_compliance.compliance_violation, "a callback to the loan company is not debt disclosure");
        rule.emotion_compliance.compliance_violation = false;
        rule.compliance_labels.clear();
        check(!fuseCall(rule, modelViolation(agent), call.call_time, call.segments)
                   .emotion_compliance.compliance_violation,
              std::string("non-violating grounded words are rejected: ") + agent);
    }
    for (const auto& lines : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"agent", "Pake-remind si Alex."}, {"customer", "Ano po?"},
             {"agent", "June na bukas ang loan niya."}},
            {{"agent", "Puwede mo bang i-remind si Alex?"}, {"agent", "Ang lon niya."},
             {"customer", "Ano po?"}, {"agent", "1680.00 pesos."}},
            {{"agent", "Pakisabi kay Alex ang loan na nasa SampleCash ay due na po."}, {"customer", "Okay."}},
            {{"agent", "Is this Alex?"}, {"customer", "This is his sister."},
             {"agent", "The outstanding balance is 680 pesos."}},
            {{"agent", "Is this Alex?"}, {"customer", "I am his contact reference."},
             {"agent", "The outstanding balance is 680 pesos."}},
            {{"agent", "Is this Alex?"}, {"customer", "Wrong number. I do not know him."},
             {"agent", "The outstanding balance is 680 pesos."}}}) {
        auto call = dialogue(lines);
        auto rule = labelCall(call);
        check(fuseRuleOnly(rule).emotion_compliance.compliance_violation,
              "real relay/confirmed third-party disclosure stays a rule violation");
        rule.emotion_compliance.compliance_violation = false;
        rule.compliance_labels.clear();
        check(fuseCall(rule, modelViolation(lines.back().first == "agent" ? lines.back().second : lines.front().second),
                       call.call_time, call.segments).emotion_compliance.compliance_violation,
              "grounded explicit debt relay or confirmed third-party disclosure can add a model violation: " + lines.front().second);
    }
    auto promised = scoringDialogue({{"agent", "Can you pay 680 pesos tomorrow via GCash?"},
        {"customer", "I will pay 680 pesos tomorrow via GCash."}});
    auto rule = labelCall(promised);
    const float threshold = scoringWeights()->fusion.ptp_threshold;
    for (float target : {.46f, .47f, .49f, threshold, threshold + .01f}) {
        auto baseline = rule;
        baseline.ptp.ptp_confidence = target;
        Json model = {{"ptp", {{"ptp_flag", false}, {"ptp_confidence", target},
            {"promise_strength", "weak"}, {"evidence", Json::array({promised.segments.back().raw_text})}}}};
        const auto fused = fuseCall(baseline, model, promised.call_time, promised.segments);
        check(fused.ptp.ptp_flag == (target >= threshold), "final PTP flag obeys the configured fused threshold");
        if (target < threshold)
            check(!fused.ptp.ptp_amount_php && !fused.ptp.ptp_deadline && !fused.ptp.ptp_method,
                  "below-threshold PTP clears all executable slots");
    }
    for (const auto& time : {"$1,200 P.M.", "$1,200\nP.M.", "$1,200pm", "$1,200 a.m.", "$1,200 am"}) {
        check(!extractCurrency(std::string("at ") + time) && !extractCurrency(normalizeText(time)),
              "Whisper currency-shaped time is not an amount");
        check(extractCurrency(std::string(time) + ", I will pay 680 pesos tomorrow.") == 680.f,
              "skip time and retain a genuine peso amount");
        auto call = dialogue({{"agent", "Can you pay tomorrow?"},
            {"customer", std::string("I will pay tomorrow at ") + time}});
        check(!labelCall(call).ptp.ptp_amount_php, "PTP extraction cannot import currency-shaped time");
    }
    check(extractCurrency("I will pay $1,200 tomorrow.") == 1200.f, "real dollar-marked ASR amount stays supported");
    for (const auto& script : {"Your code is 481592. Your code is 481592.",
            "Dumating na ang gantimpala.", "Dumating na ang ganting pala.",
            "Tumating na ang gantim pala.", "May nakaabang pa para sa iyo.",
            "Please stay on the line as our team is currently experiencing a higher volume of calls."}) {
        for (bool mono : {false, true}) {
            auto call = dialogue({{"agent", script}, {"customer", "Hello?"}}, mono);
            auto r = fuseRuleOnly(labelCall(call));
            const bool hold = std::string(script).find("Please stay") == 0;
            check(r.contact_effectiveness.contact_type == "no_human" &&
                  r.contact_effectiveness.invalid_reason == (hold ? "automated_hold" : "automated_broadcast") &&
                  !r.contact_effectiveness.valid_contact && !r.ptp.ptp_flag && r.ptp.ptp_confidence == 0.f &&
                  r.willingness.willingness_score == 0.f && r.willingness.key_evidence.empty(),
                  std::string("non-collection recording with incidental greeting: ") + script);
        }
    }
    auto live = dialogue({{"agent", "Please stay on the line as our team is currently busy."},
        {"agent", "Hello, this is Casey from SampleCash. Kausap ko na po ba si Alex?"}, {"customer", "Yes."},
        {"agent", "Your loan is due tomorrow."}, {"customer", "I will pay 680 pesos tomorrow."}});
    check(labelCall(live).contact_effectiveness.valid_contact, "queue followed by a live collection dialogue stays human");
}

static void fusionAndAsrRegressions() {
    const std::string prompt = "Kaya mo ba itong bayaran ngayon?";
    for (const auto& reply : {"Opo.", "Yes ma'am, pero saan isent ang bayad?"}) {
        const auto call = scoringDialogue({{"agent", "Am I speaking with Alex?"}, {"customer", "Yes, this is Alex."},
            {"agent", "This call is about your loan balance."}, {"agent", prompt}, {"customer", reply}});
        auto rule = labelCall(call);
        check(rule.contact_effectiveness.valid_contact, "the short payment answer is from a verified borrower");
        // Model the audited false rule flag even when the shortened dialogue is enough for the current rules.
        rule.ptp.ptp_flag = false;
        rule.ptp.ptp_deadline.reset();
        rule.ptp.ptp_amount_php.reset();
        rule.ptp.ptp_method.reset();
        Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .91},
            {"promise_strength", "strong"}, {"ptp_deadline", normalizeRelativeDate("today", call.call_time).value()},
            {"ptp_amount", 930}, {"ptp_method", "gcash"}, {"evidence", Json::array({reply})}}}};
        const auto promoted = fuseCall(rule, model, call.call_time, call.segments);
        check(promoted.ptp.ptp_flag && promoted.ptp.ptp_confidence >= .55f &&
              promoted.ptp.ptp_deadline == normalizeRelativeDate("today", call.call_time) &&
              !promoted.ptp.ptp_amount_php && !promoted.ptp.ptp_method,
              std::string("grounded payment assent promotes PTP with only verified terms: ") + reply);

        auto refused = call.segments;
        refused.push_back(scoringDialogue({{"customer", "I will not pay."}}).segments.front());
        check(!fuseCall(rule, model, call.call_time, refused).ptp.ptp_flag,
              "later explicit refusal overrides payment assent");
        auto identityOnly = call.segments;
        identityOnly.resize(2);
        check(!fuseCall(rule, model, call.call_time, identityOnly).ptp.ptp_flag,
              "a reply to an identity check cannot establish a promise");
        rule.ptp.ptp_confidence = 0.f;
        model["ptp"]["ptp_confidence"] = .77;
        const auto below = fuseCall(rule, model, call.call_time, call.segments);
        check(below.ptp.ptp_confidence < scoringWeights()->fusion.ptp_threshold && !below.ptp.ptp_flag,
              "rule-negative promotion uses the higher confidence threshold");
        rule.ptp.ptp_confidence = .55f;
        model["ptp"]["ptp_confidence"] = .55;
        check(fuseCall(rule, model, call.call_time, call.segments).ptp.ptp_flag,
              "rule-negative promotion includes the .55 threshold");
    }
    const auto offered = scoringDialogue({{"agent", "Am I speaking with Alex?"}, {"customer", "Yes, this is Alex."},
        {"agent", "Your current loan balance is 680 pesos."},
        {"agent", "Can you pay the installment of 420 pesos tomorrow via GCash?"}, {"customer", "Opo."}});
    auto missed = labelCall(offered);
    missed.ptp = {};
    Json assent = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .95}, {"promise_strength", "strong"},
        {"evidence", Json::array({"Opo."})}, {"ptp_amount", 999}, {"ptp_method", "gcash"}}}};
    const auto installments = fuseCall(missed, assent, offered.call_time, offered.segments);
    check(installments.ptp.ptp_flag && installments.ptp.ptp_amount_php == 420.f &&
          installments.ptp.ptp_deadline == normalizeRelativeDate("tomorrow", offered.call_time) &&
          installments.ptp.ptp_method == "gcash",
          "a promoted PTP keeps the specific accepted installment, date, and channel");
    const auto agreed = scoringDialogue({{"agent", "Can you pay 780 pesos tomorrow?"},
        {"customer", "I will pay 780 pesos tomorrow via GCash."}});
    const auto agreedRule = labelCall(agreed);
    const auto quote = Json::array({agreed.segments.back().raw_text});
    Json reluctant = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .90}, {"evidence", quote}}},
        {"willingness", {{"willingness_score", .02}, {"key_evidence", quote}}},
        {"emotion_compliance", {{"emotion_label", "cooperative"}, {"risk_score", .15}, {"risk_evidence", quote}}}};
    const auto coherent = fuseCall(agreedRule, reluctant, agreed.call_time, agreed.segments);
    const auto weights = scoringWeights();
    const float floor = coherent.ptp.ptp_confidence * .85f;
    const auto expectedRisk = (1.f - weights->fusion.llm_weight_risk) *
        scoreSignalRisk(coherent.contact_effectiveness, coherent.emotion_compliance, floor, coherent.scoring_signals) +
        weights->fusion.llm_weight_risk * .15f;
    check(coherent.ptp.ptp_flag && std::abs(coherent.willingness.willingness_score - floor) < .005f &&
          std::abs(coherent.emotion_compliance.risk_score - expectedRisk) < .002f,
          "confirmed PTP corrects low willingness before computing the signal risk: flag=" +
          std::to_string(coherent.ptp.ptp_flag) + ", willingness=" +
          std::to_string(coherent.willingness.willingness_score) + ", floor=" + std::to_string(floor) +
          ", risk=" + std::to_string(coherent.emotion_compliance.risk_score) +
          ", expected=" + std::to_string(expectedRisk));

    for (const auto& [first, second] : std::vector<std::pair<std::string, std::string>>{
            {"A field visit may be", "Arrange if unpaid today."},
            {"The field visit.", "May proceed soon."},
            {"A field visit may be", "Scheduled soon."},
            {"Under review for field visit", "Scheduling is pending."},
            {"A field visit to your registered address may be scheduled", "if needed."}}) {
        const auto notice = dialogue({{"agent", "Your card bill is due today. Please pay now in the app."},
            {"agent", first}, {"agent", second}});
        const auto result = fuseRuleOnly(labelCall(notice));
        check(result.contact_effectiveness.contact_type == "no_human" &&
              !result.emotion_compliance.compliance_violation &&
              result.emotion_compliance.compliance_risk_level == "low" &&
              result.emotion_compliance.risk_score == 0.f,
              "a split conditional field notice keeps automated reminder risk at zero: " +
              notice.combined_normalized_text + ", type=" + result.contact_effectiveness.contact_type +
              ", level=" + result.emotion_compliance.compliance_risk_level +
              ", evidence=" + Json(result.emotion_compliance.risk_evidence).dump());
        auto withThreat = notice;
        withThreat.segments.push_back(scoringDialogue({{"agent", "The police will arrest you."}}).segments.front());
        check(fuseRuleOnly(labelCall(withThreat)).emotion_compliance.compliance_violation,
              "a conditional field notice cannot suppress separate intimidation");
        auto withUnqualifiedVisit = notice;
        withUnqualifiedVisit.segments.push_back(scoringDialogue({{"agent", "A field visit is scheduled."}}).segments.front());
        check(fuseRuleOnly(labelCall(withUnqualifiedVisit)).emotion_compliance.compliance_risk_level == "medium",
              "a conditional field notice cannot suppress an unqualified field visit");
    }

    const auto interleavedVisit = scoringDialogue({
        {"agent", "Your card bill is due today. Please pay now in the app."},
        {"unknown", "Mm."}, {"agent", "The field visit"}, {"agent", "May proceed soon."}});
    const auto interleavedResult = fuseRuleOnly(labelCall(interleavedVisit));
    check(interleavedResult.contact_effectiveness.contact_type == "no_human" &&
          !interleavedResult.emotion_compliance.compliance_violation &&
          interleavedResult.emotion_compliance.risk_score == 0.f,
          "conditional field-visit clause is joined across an interleaved voicemail segment");
    const auto mixedVisits = dialogue({{"agent", "Your card bill is due today. Please pay now in the app."},
        {"agent", "Under review for field visit scheduling; a separate field visit is scheduled."}});
    check(fuseRuleOnly(labelCall(mixedVisits)).emotion_compliance.compliance_risk_level == "medium",
          "a conditional visit does not exempt a separate unqualified visit in the same segment");
    auto interleavedThreat = interleavedVisit;
    interleavedThreat.segments.push_back(scoringDialogue({{"agent", "Police will arrest you."}}).segments.front());
    check(fuseRuleOnly(labelCall(interleavedThreat)).emotion_compliance.compliance_violation,
          "interleaved conditional field notice does not suppress an independent threat");

    for (const auto& meridiem : {"P.M.", "A.M.", "pm", "am"}) {
        const auto splitTime = dialogue({{"agent", "Will you be making the payment at $1,300?"},
            {"agent", std::string(meridiem) + " to day or tomorrow."},
            {"agent", "Your loan installment is 2735 pesos."},
            {"customer", "I will pay tomorrow."}});
        check(splitTime.conversation_features.amount_due_php == 2735.f &&
              labelCall(splitTime).ptp.ptp_amount_php == 2735.f,
              "an adjacent meridiem does not replace a genuine bill amount");
        const auto noBill = dialogue({{"agent", "Can you make the payment at $1,300?"},
            {"agent", std::string(meridiem) + " tomorrow."}, {"customer", "I will pay tomorrow."}});
        check(!noBill.conversation_features.amount_due_php && !labelCall(noBill).ptp.ptp_amount_php,
              "a split clock time cannot supply an amount when the bill is unknown");
    }
    const auto otherSpeaker = scoringDialogue({{"agent", "Is the installment $1,300?"},
        {"customer", "P.M. is when I get paid."}});
    check(otherSpeaker.conversation_features.amount_due_php == 1300.f,
          "another speaker's meridiem cannot suppress a genuine amount");
    const auto customerClock = scoringDialogue({{"agent", "Your loan installment is 2735 pesos."},
        {"agent", "Can you pay tomorrow?"}, {"customer", "I will pay tomorrow at $1,300."},
        {"customer", "P.M."}});
    check(labelCall(customerClock).ptp.ptp_amount_php == 2735.f,
          "currency-shaped clock time in the borrower's reply cannot overwrite the installment");
    for (const auto& [small, inflated] : std::vector<std::pair<std::string, std::string>>{
            {"1,835 pesos", "1,835,000 pesos"}, {"4,112.5 pesos", "4,112,000 pesos"}}) {
        const auto recapped = scoringDialogue({{"agent", "Your loan installment is " + small + "."},
            {"agent", "Can you pay tomorrow?"}, {"customer", "I will pay tomorrow."},
            {"agent", "Just to confirm, you will pay " + inflated + " tomorrow via GCash."}});
        const auto result = labelCall(recapped);
        const float expected = small == "1,835 pesos" ? 1835.f : 4112.5f;
        check(recapped.conversation_features.amount_due_php == expected && result.ptp.ptp_flag &&
              result.ptp.ptp_amount_php == expected,
              "a 1000x recap amount is discarded in favor of the earlier installment: " + inflated);
    }

    const auto garbledPtp = scoringDialogue({{"agent", "Am I speaking with Jordan?"},
        {"customer", "Yes, this is Jordan."}, {"agent", "Your loan installment is 1,835 pesos."},
        {"agent", "Kama po ba?"}, {"customer", "Yeah."}, {"customer", "Bukas via GCash."}});
    auto garbledRule = labelCall(garbledPtp);
    garbledRule.ptp = {};
    garbledRule.ptp.ptp_confidence = .50f;
    garbledRule.ptp.candidate_ptp_deadline = normalizeRelativeDate("tomorrow", garbledPtp.call_time);
    const auto garbledQuote = Json::array({"Yeah.", "Bukas via GCash."});
    Json groundedPtp = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .75}, {"promise_strength", "strong"},
        {"ptp_deadline", normalizeRelativeDate("tomorrow", garbledPtp.call_time).value()},
        {"ptp_amount", 1835}, {"ptp_method", "gcash"}, {"evidence", garbledQuote}}}};
    const auto promotedGarbled = fuseCall(garbledRule, groundedPtp, garbledPtp.call_time, garbledPtp.segments);
    check(promotedGarbled.contact_effectiveness.valid_contact && promotedGarbled.ptp.ptp_flag &&
          promotedGarbled.ptp.ptp_confidence >= .60f && promotedGarbled.ptp.ptp_deadline &&
          promotedGarbled.ptp.ptp_amount_php == 1835.f && promotedGarbled.ptp.ptp_method == "gcash",
          "high-confidence grounded LLM PTP survives garbled rule assent and uses verified terms");
    auto withdrawnGarbled = garbledPtp.segments;
    withdrawnGarbled.push_back(scoringDialogue({{"customer", "I will not pay."}}).segments.front());
    check(!fuseCall(garbledRule, groundedPtp, garbledPtp.call_time, withdrawnGarbled).ptp.ptp_flag,
          "a refusal after the grounded garbled commitment blocks LLM promotion");
    for (const auto& digits : {"8. 4. 2. One. Zero.", "eight, four, two, one, zero."}) {
        const auto otp = dialogue({{"agent", std::string("Your code is... ") + digits},
            {"customer", "Hello?"}});
        const auto result = fuseRuleOnly(labelCall(otp));
        check(result.contact_effectiveness.contact_type == "no_human" &&
              result.contact_effectiveness.invalid_reason == "automated_broadcast" &&
              result.willingness.willingness_score == 0.f && result.emotion_compliance.risk_score == 0.f,
              "an OTP can contain spoken digit words and ASR punctuation");
    }
}

static void promptRegressions() {
    // Test prompt construction without credentials, HTTP or a live model.
    unsetenv("DASHSCOPE_CUSTOMER_SEGMENT_LIMIT");
    unsetenv("DASHSCOPE_AGENT_SEGMENT_LIMIT");
    unsetenv("DASHSCOPE_SEGMENT_MAX_CHARS");
    auto call = scoringDialogue({{"agent", "Hello."}, {"customer", "This is my account."}});
    for (int i = 0; i < 24; ++i) {
        auto turn = call.segments[i % 2];
        turn.segment_id = call.segments.size();
        call.segments.push_back(turn);
    }
    call.segments[12].raw_text = std::string(400, 'x') + " The charge is disputed.";
    auto messages = buildInferenceMessages(call,labelCall(call));
    const auto input = Json::parse(messages.back().at("content").get<std::string>());
    const auto system = messages.front().at("content").get<std::string>();
    check(input.at("call_time") == "2026-10-29" && input.at("turns").size() == call.segments.size() &&
          input.at("omitted_turn_count") == 0 && input.at("turns")[12].at("text").get<std::string>().size() > 400,
          "prompt defaults preserve the complete speaker-labeled transcript and resolved calendar date");
    for (const auto& turn : input.at("turns"))
        check(turn.contains("role") && turn.contains("segment_id") && turn.contains("text"), "prompt keeps attribution");
    for (const auto& label : {"valid_contact", "contact_type", "identity_verified", "contact_confidence", "ptp_flag",
            "ptp_amount", "ptp_deadline", "ptp_method", "ptp_confidence", "willingness_score", "key_evidence",
            "emotion_label", "emotion_trend", "risk_score", "compliance_violation"})
        check(system.find(label) != std::string::npos, std::string("prompt explains core label: ") + label);
    check(system.find("try ko lang") != std::string::npos && system.find("Cebuano") != std::string::npos &&
          system.find("legal action may be initiated if unpaid") != std::string::npos &&
          system.find("Use 0.30 for cooperative") == std::string::npos, "prompt covers cultural nuance without flat emotion scores");
    for (const auto& guard : {"BSP Circular 1133", "NOT the borrower", "pakisabi kay", "paki-remind si",
            "balance niyo", "balance niya", "poor connection", "NOT compliance_violation and NOT third_party",
            "pasabi na lang", "pwede pong pasabi", "wala po si papa", "breach of contract",
            "due date niya", "due date niyo", "never share your OTP", "maka-iwa sa scammers",
            "maagang pagbabayad", "do tomorrow at ang amount", "Mababayaan"})
        check(system.find(guard) != std::string::npos, std::string("prompt retains audited compliance guard: ") + guard);
    call.call_time = 0;
    const auto unknownDate = buildInferenceMessages(call,{});
    check(Json::parse(unknownDate.back().at("content").get<std::string>()).at("call_time").is_null(),
          "unknown call date is explicit, never replaced with today's date");
}

static void scoringRegressions() {
    const auto configPath = std::filesystem::path(__FILE__).parent_path().parent_path() / "configs/scoring_weights.json";
    std::ifstream file(configPath);
    const auto config = Json::parse(file);
    check(loadScoringWeights(configPath.string(), true), "runtime scoring config loads");
    check(scoringWeights()->ptp.commitment_strength == config["ptp"]["commitment_strength"].get<float>(),
          "typed loader uses the JSON weight");
    const auto simple = scoringDialogue({{"agent", "Your loan is 500 pesos. Can you pay tomorrow?"}, {"customer", "Yes."}});
    const auto complete = scoringDialogue({{"agent", "Your loan is 500 pesos. Can you pay tomorrow?"},
        {"customer", "I will pay the full 500 pesos tomorrow via GCash. I understand."}});
    const auto hesitant = scoringDialogue({{"agent", "Your loan is 500 pesos. Can you pay tomorrow?"},
        {"customer", "I cannot pay today. Maybe I can try."},
        {"agent", "Can you pay 500 pesos tomorrow?"},
        {"customer", "I will pay the full 500 pesos tomorrow via GCash. I understand."}});
    std::set<int> ptpScores, willScores;
    for (const auto& call : {simple, complete, hesitant}) {
        const auto rule = labelCall(call);
        Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .96}, {"promise_strength", "strong"},
            {"evidence", rule.ptp.evidence}}}, {"willingness", {{"willingness_score", .94},
            {"key_evidence", rule.willingness.key_evidence}}}};
        const auto fused = fuseCall(rule, model, call.call_time, call.segments);
        for (const auto& result : {rule, fuseRuleOnly(rule), fused})
            check(result.ptp.ptp_flag && result.ptp.ptp_confidence >= .72f &&
                  result.willingness.willingness_score >= .75f && result.ptp.ptp_confidence < 1.f &&
                  result.willingness.willingness_score < 1.f, "confirmed scores retain continuous headroom");
        ptpScores.insert(std::lround(rule.ptp.ptp_confidence * 100));
        willScores.insert(std::lround(rule.willingness.willingness_score * 100));
        const auto again = fuseRuleOnly(fuseRuleOnly(rule));
        check(again.willingness.willingness_score == rule.willingness.willingness_score,
              "rule-only willingness guard is idempotent");
    }
    check(ptpScores.size() == 3 && willScores.size() == 3, "three distinct confirmed promises stay distinct at output precision");
    const auto quiet = labelCall(scoringDialogue({{"agent", "Hello?"}, {"customer", "Hello?"}}));
    check(!quiet.contact_effectiveness.valid_contact && quiet.willingness.willingness_score == 0.f,
          "unverified greeting provides no substantive borrower speech");
    float previous = -1.f;
    for (const auto& speech : {"I can hear you.", "I can hear you now, please explain the details.",
                               "I will pay the full 500 pesos tomorrow via GCash."}) {
        auto call = scoringDialogue({{"agent", "Hello?"}, {"customer", speech}});
        auto r = labelCall(call);
        r.contact_effectiveness = {false, "unclear", false, .5f, "insufficient_customer_response"};
        // Reuse actual customer signals with an unverified identity at the fusion seam.
        const auto actual = fuseRuleOnly(r);
        check(actual.willingness.willingness_score > previous &&
              actual.willingness.willingness_score <= scoringWeights()->willingness.unverified_contact_scale &&
              actual.ptp.ptp_confidence == 0.f, "unverified speech varies smoothly with actual engagement: " +
              std::string(speech) + " score=" + std::to_string(actual.willingness.willingness_score));
        const auto twice = fuseRuleOnly(actual);
        check(twice.willingness.willingness_score == actual.willingness.willingness_score,
              "unverified attenuation is applied once");
        const auto emptyModel = fuseCall(r, Json::object(), call.call_time, call.segments);
        check(std::abs(emptyModel.willingness.willingness_score - actual.willingness.willingness_score) < .00001f,
              "an absent model score cannot attenuate unverified willingness again");
        previous = actual.willingness.willingness_score;
    }
    for (const auto& type : {"no_human", "third_party", "unclear"}) {
        RuleResult invalid;
        invalid.contact_effectiveness = {false, type, false, .9f, "insufficient_customer_response"};
        invalid.willingness.willingness_score = 1.f;
        invalid.ptp.ptp_confidence = 1.f;
        Json inflated = {{"willingness", {{"willingness_score", 1.0}}},
                         {"emotion_compliance", {{"risk_score", 1.0}}}};
        for (const auto& result : {fuseRuleOnly(invalid), fuseCall(invalid, inflated, 0)})
            check(result.willingness.willingness_score == 0.f && result.ptp.ptp_confidence == 0.f &&
                  result.emotion_compliance.risk_score < .15f,
                  "missing interaction cannot be inflated by arbitrary model numbers");
        invalid.emotion_compliance.emotion_label = "hostile";
        check(isNoHumanContact(invalid.contact_effectiveness)
                  ? fuseRuleOnly(invalid).emotion_compliance.risk_score == scoringWeights()->risk.no_human_baseline
                  : fuseRuleOnly(invalid).emotion_compliance.risk_score > .3f,
              "only human invalid-contact emotion can raise risk without a violation");
        invalid.emotion_compliance.compliance_violation = true;
        check(fuseRuleOnly(invalid).emotion_compliance.risk_score >= .95f,
              "invalid contact preserves compliance risk");
    }

    const auto temp = std::filesystem::temp_directory_path() / ("voice-risk-scoring-" + std::to_string(getpid()));
    std::filesystem::create_directories(temp / "configs");
    struct Cleanup {
        std::filesystem::path directory, cwd;
        ~Cleanup() {
            std::filesystem::current_path(cwd);
            loadScoringWeights("configs/scoring_weights.json", true);
            std::filesystem::remove_all(directory);
        }
    } cleanup{temp, std::filesystem::current_path()};
    const auto baseline = labelCall(complete);
    const auto writeConfig = [&](const Json& data) {
        std::ofstream out(temp / "configs/scoring_weights.json");
        out << data.dump(2);
    };
    auto modified = config;
    modified["ptp"]["commitment_strength"] = 0.;
    modified["willingness"]["commitment_strength"] = 0.;
    modified["risk"]["borrower_unwillingness_gap"] = 1.5;
    modified["willingness"]["unverified_contact_scale"] = .1;
    writeConfig(modified);
    std::filesystem::current_path(temp);
    check(loadScoringWeights("configs/scoring_weights.json", true), "cwd scoring configuration takes priority");
    const auto changed = labelCall(complete);
    check(changed.ptp.ptp_confidence < baseline.ptp.ptp_confidence &&
          changed.willingness.willingness_score < baseline.willingness.willingness_score &&
          changed.emotion_compliance.risk_score > baseline.emotion_compliance.risk_score,
          "runtime JSON changes all three real engine scores");
    auto unverified = baseline;
    unverified.contact_effectiveness = {false, "unclear", false, .5f, "insufficient_customer_response"};
    const auto attenuated = fuseRuleOnly(unverified);
    check(std::abs(attenuated.willingness.willingness_score -
                   .1f * baseline.willingness.willingness_score) < .00001f,
          "JSON unverified_contact_scale controls attenuation exactly");
    auto lowWill = baseline;
    lowWill.contact_effectiveness = {false, "third_party", false, .9f, "third_party_or_shared_phone"};
    const auto riskLow = scoreSignalRisk(lowWill.contact_effectiveness, {}, 0.f, {});
    const auto riskHigh = scoreSignalRisk(lowWill.contact_effectiveness, {}, 1.f, {});
    check(riskLow == riskHigh, "borrower unwillingness gap is completely absent on invalid contacts");

    // Each feature weight is independently effective, rather than merely parsed.
    BorrowerSignals features;
    features.has_customer_speech = features.has_substantive_speech = features.strong_commitment = true;
    features.customer_amount = features.specific_deadline = true;
    features.engagement = features.participation_ratio = features.evidence_density = features.positive_density = 1.f;
    features.refusal_density = features.hardship_density = features.hesitation_density = features.hostility_density = .1f;
    features.emotion_valence = .5f;
    features.deadline_specificity = 1.f;
    auto terms = baseline.ptp;
    terms.full_balance_promised = true;
    for (const auto& [group, key] : std::vector<std::pair<std::string, std::string>>{
            {"ptp", "commitment_strength"}, {"ptp", "amount_presence"}, {"ptp", "customer_amount_bonus"},
            {"ptp", "full_balance_bonus"}, {"ptp", "deadline_presence"}, {"ptp", "deadline_specificity"},
            {"ptp", "payment_method"}, {"ptp", "customer_evidence_density"}, {"ptp", "participation_ratio"}, {"ptp", "emotion_valence_adjustment"},
            {"ptp", "early_refusal_penalty"}, {"ptp", "hesitation_penalty"},
            {"willingness", "base_borrower_engagement"}, {"willingness", "customer_participation_ratio"},
            {"willingness", "commitment_strength"}, {"willingness", "amount_completeness"},
            {"willingness", "deadline_completeness"}, {"willingness", "method_completeness"},
            {"willingness", "positive_cues"}, {"willingness", "refusal_penalty"}, {"willingness", "hardship_penalty"},
            {"willingness", "hesitation_penalty"}, {"willingness", "emotion_valence_adjustment"},
            {"willingness", "hostility_penalty"}, {"willingness", "customer_evidence_density"},
            {"risk", "emotion_severity"}, {"risk", "escalating_trend"}, {"risk", "hostility_density"},
            {"risk", "refusal_density"}, {"risk", "borrower_unwillingness_gap"}}) {
        loadScoringWeights(configPath.string(), true);
        const auto compute = [&] {
            if (group == "ptp") return scorePtpConfidence(terms, features);
            if (group == "willingness") return scoreBorrowerWillingness(terms, features, true);
            EmotionLabel emotion;
            emotion.emotion_label = "angry";
            emotion.emotion_trend = "escalating";
            return scoreSignalRisk(baseline.contact_effectiveness, emotion, .5f, features);
        };
        const auto before = compute();
        auto oneWeight = config;
        oneWeight[group][key] = config[group][key].get<float>() * 2;
        writeConfig(oneWeight);
        check(loadScoringWeights("configs/scoring_weights.json", true), "feature config loads");
        check(std::abs(compute() - before) > .000001f, "feature controls score: " + group + "." + key);
    }
    // Each fusion weight is exercised at both endpoints against grounded model JSON.
    const auto quote = complete.segments.back().raw_text;
    Json semantic = {{"ptp", {{"ptp_flag",true},{"ptp_confidence",.79},{"promise_strength","strong"},
                              {"evidence",Json::array({quote})}}},
        {"willingness", {{"willingness_score",.81},{"key_evidence",Json::array({quote})}}},
        {"contact_effectiveness", {{"valid_contact",true},{"contact_type","borrower"},
                                  {"identity_verified",true},{"confidence",.83}}},
        {"emotion_compliance", {{"emotion_label","anxious"},{"risk_score",.57},
                               {"risk_evidence",Json::array({quote})}}}};
    for (const auto& key : {"llm_weight_ptp", "llm_weight_willingness", "llm_weight_contact", "llm_weight_risk"}) {
        auto compute = [&](float weight) {
            auto weights = config;
            weights["fusion"][key] = weight;
            writeConfig(weights);
            check(loadScoringWeights("configs/scoring_weights.json", true), std::string("fusion config: ") + key);
            return fuseCall(baseline,semantic,complete.call_time,complete.segments);
        };
        const auto rulesOnly = compute(0.f);
        const auto modelOnly = compute(1.f);
        if (std::string(key) == "llm_weight_ptp")
            check(std::abs(modelOnly.ptp.ptp_confidence - .79f) < .00001f &&
                  std::abs(rulesOnly.ptp.ptp_confidence - baseline.ptp.ptp_confidence) < .00001f,
                  "PTP fusion weight controls the actual score");
        else if (std::string(key) == "llm_weight_willingness")
            check(std::abs(modelOnly.willingness.willingness_score - .81f) < .00001f &&
                  std::abs(rulesOnly.willingness.willingness_score - baseline.willingness.willingness_score) < .00001f,
                  "willingness fusion weight controls the actual score");
        else if (std::string(key) == "llm_weight_contact")
            check(std::abs(modelOnly.contact_effectiveness.confidence - .83f) < .00001f &&
                  std::abs(rulesOnly.contact_effectiveness.confidence - baseline.contact_effectiveness.confidence) < .00001f,
                  "contact fusion weight controls the actual score");
        else
            check(std::abs(modelOnly.emotion_compliance.risk_score - .57f) < .00001f &&
                  std::abs(rulesOnly.emotion_compliance.risk_score - .57f) > .00001f,
                  "risk fusion weight controls the actual score");
    }
    auto customThreshold = config;
    customThreshold["fusion"]["ptp_threshold"] = .95;
    writeConfig(customThreshold);
    check(loadScoringWeights("configs/scoring_weights.json", true), "custom PTP threshold loads");
    const auto belowCustom = fuseCall(baseline,semantic,complete.call_time,complete.segments);
    check(belowCustom.ptp.ptp_confidence > .5f && belowCustom.ptp.ptp_confidence < .95f &&
          !belowCustom.ptp.ptp_flag && !belowCustom.ptp.ptp_amount_php &&
          !belowCustom.ptp.ptp_deadline && !belowCustom.ptp.ptp_method,
          "final PTP decision uses the configured threshold rather than a hardcoded .50");
    auto belowRuleThreshold = baseline;
    belowRuleThreshold.ptp.ptp_confidence = .8f;
    const auto ruleOnlyThreshold = fuseRuleOnly(belowRuleThreshold);
    check(!ruleOnlyThreshold.ptp.ptp_flag && !ruleOnlyThreshold.ptp.ptp_deadline &&
          !ruleOnlyThreshold.ptp.ptp_method && !ruleOnlyThreshold.ptp.ptp_amount_php,
          "rule-only output also clears terms below the configured PTP threshold");
    auto promotionWeights = config;
    promotionWeights["fusion"]["ptp_promotion_threshold"] = .99;
    promotionWeights["fusion"]["grounded_ptp_promotion_threshold"] = .99;
    writeConfig(promotionWeights);
    check(loadScoringWeights("configs/scoring_weights.json", true), "PTP promotion thresholds load from config");
    auto missedPromise = baseline;
    missedPromise.ptp.ptp_flag = false;
    check(!fuseCall(missedPromise, semantic, complete.call_time, complete.segments).ptp.ptp_flag,
          "configured promotion thresholds can block an otherwise grounded promotion");
    auto invalidWeight = config;
    invalidWeight["fusion"]["llm_weight_risk"] = 1.01;
    writeConfig(invalidWeight);
    check(!loadScoringWeights("configs/scoring_weights.json", true), "invalid fusion probabilities use atomic defaults");
    std::filesystem::remove(temp / "configs/scoring_weights.json");
    check(loadScoringWeights("configs/scoring_weights.json", true), "config resolves relative to executable/repo outside cwd");
    check(!loadScoringWeights((temp / "missing.json").string(), true), "missing config selects documented defaults");
    const auto fallback = labelCall(complete);
    check(fallback.ptp.ptp_confidence == baseline.ptp.ptp_confidence &&
          fallback.willingness.willingness_score == baseline.willingness.willingness_score &&
          fallback.emotion_compliance.risk_score == baseline.emotion_compliance.risk_score,
          "fallback defaults match shipped configuration");
    writeConfig({{"willingness", {{"unverified_contact_scale", "invalid"}}}});
    check(!loadScoringWeights((temp / "configs/scoring_weights.json").string(), true), "malformed values safely fall back");
    check(labelCall(complete).ptp.ptp_confidence == baseline.ptp.ptp_confidence, "invalid config cannot partially apply");
}

static void nextBatchRegressions() {
    using Dialogue = std::vector<std::pair<std::string, std::string>>;
    const Dialogue settlement = {
        {"agent", "Hello po, good morning po, Sir Reyes. Amounting to 3,274,000 pesos."},
        {"agent", "Babayan naman po ba tayo dahil, sir?"},
        {"customer", "Opo, opo."}, {"customer", "Ah, ngayong hapon, ngayong hapon."},
        {"agent", "2pm. Okay po sir, noted for that po. For recap po, aasahan po namin ang iyong settlement "
                  "sa iyong binigay na oras. 2pm, amounting of 3,274.5."}};
    const auto recap = dialogue(settlement, true);
    const auto recapped = fuseRuleOnly(labelCall(recap));
    check(recapped.contact_effectiveness.valid_contact && recapped.contact_effectiveness.contact_type == "borrower" &&
          recapped.ptp.ptp_flag && recapped.ptp.ptp_amount_php == 3274.50f &&
          recapped.ptp.ptp_deadline == normalizeRelativeDate("today", recap.call_time),
          "named borrower gives a payment time and the settlement recap supplies the correct amount");

    const auto partial = dialogue({{"agent", "Hello po, Ma'am Dela Cruz. Okay naman, makakapag-partial na tayo madam."},
        {"customer", "Ay, oo ma'am. Oo, wala pa nagmapadyukas pa ko."},
        {"agent", "Pwede po ba kitang tawagan ulit ng 10:30?"},
        {"customer", "Opo, 10:30 na lang po."}});
    const auto partialRule = labelCall(partial);
    check(fuseRuleOnly(partialRule).contact_effectiveness.contact_type == "borrower" &&
          needsLlm(partial, partialRule) && !partialRule.ptp.ptp_flag,
          "partial-payment discussion and an agreed callback establish contact without a payment promise");
    const Json modelBorrower = {{"willingness", {{"key_evidence", Json::array({partial.segments.back().raw_text})}}},
        {"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
                                  {"identity_verified", false}, {"confidence", .93}}}};
    const auto confirmedContact = fuseCall(partialRule, modelBorrower, partial.call_time, partial.segments)
        .contact_effectiveness;
    check(confirmedContact.valid_contact && confirmedContact.confidence > partialRule.contact_effectiveness.confidence,
          "grounded model agreement calibrates named-borrower contact");
    auto unclearModel = modelBorrower;
    unclearModel["contact_effectiveness"]["valid_contact"] = false;
    unclearModel["contact_effectiveness"]["contact_type"] = "unclear";
    check(fuseCall(partialRule, unclearModel, partial.call_time, partial.segments).contact_effectiveness.valid_contact,
          "an unclear model verdict cannot discard a grounded named-borrower exchange");
    const auto greetingOnly = dialogue({{"agent", "Good morning po, Sir Reyes."}, {"customer", "Opo."},
        {"agent", "Can you hear me?"}, {"customer", "Yes po."}});
    check(!labelCall(greetingOnly).contact_effectiveness.valid_contact,
          "a name and courtesy replies alone cannot establish borrower contact");

    const Dialogue maya = {{"agent", "Kausap ko na po ba si Alex Ramos?"}, {"customer", "Ayan to po."},
        {"agent", "Last four digits of your mobile number is 7063."}, {"customer", "Yes, po."},
        {"agent", "Due date niya sa Maya, Easy Credit."}, {"agent", "October 25, amounting to 1,230 pesos."},
        {"agent", "Confirm ko lang po kung masasettle nyo ito in full on or before the due date."},
        {"customer", "Yes, po. Sa 25, talagang naman, di ba?"},
        {"agent", "Just to remind again, your due date is October 25."},
        {"agent", "Just to remind again, your due date is October 25. Mukhang mahina ang signal."}};
    for (bool mono : {false, true}) {
        const auto call = dialogue(maya, mono);
        const auto rule = labelCall(call);
        Json boundaryModel = {{"ptp", {{"ptp_flag", false}, {"ptp_confidence", .55},
            {"promise_strength", "none"}, {"evidence", Json::array({maya[7].second})}}}};
        for (const auto& result : {fuseRuleOnly(rule), fuseCall(rule, boundaryModel, call.call_time, call.segments)}) {
            check(result.contact_effectiveness.valid_contact && result.ptp.ptp_flag &&
                  result.ptp.ptp_amount_php == 1230.f && result.ptp.ptp_deadline == "2026-10-25" &&
                  result.ptp.ptp_method == "maya", "a confirmed Maya due day survives repeated weak-signal reminders (" +
                  result.contact_effectiveness.contact_type + ", " + result.ptp.ptp_deadline.value_or("no date") +
                  ", " + result.ptp.ptp_method.value_or("no channel") + ", " +
                  std::to_string(result.ptp.ptp_amount_php.value_or(0.f)) + ")");
        }
    }
    auto uncertain = maya;
    uncertain[7].second = "Sa 25 po ba?";
    check(!labelCall(dialogue(uncertain)).ptp.ptp_flag,
          "asking whether a date is correct cannot confirm payment");
    uncertain[7].second = "Yes, po. Sa 24, talagang naman, di ba?";
    check(!labelCall(dialogue(uncertain)).ptp.ptp_flag,
          "a different day cannot confirm the stated due date");
    auto withdrawn = maya;
    withdrawn.push_back({"customer", "Actually, I cannot pay."});
    check(!labelCall(dialogue(withdrawn)).ptp.ptp_flag,
          "a borrower can withdraw an accepted due date");

    for (const auto* relay : {"Pakainform na lang po si", "Paki-inform na lang po si",
                             "Paki inform na lang po si", "Paki-inform si", "Pakainform si"}) {
        const auto call = dialogue({{"agent", "Hello po, Sir Reyes. Can you pay your installment?"},
            {"customer", "Yes po."}, {"agent", std::string(relay) + " Alex."},
            {"customer", "Okay po."}});
        const auto rule = labelCall(call);
        auto model = modelBorrower;
        model["willingness"]["key_evidence"] = Json::array({call.segments.back().raw_text});
        for (const auto& result : {fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
            check(!result.contact_effectiveness.valid_contact && result.contact_effectiveness.contact_type == "third_party" &&
                  !result.emotion_compliance.compliance_violation, std::string("callback relay: ") + relay);
    }

    for (const auto* script : {
            "Your SamplePay verification code is... 7, 2. Six, five, two.",
            "Friendly reminder, mula sa Taglish. Your installment is due.",
            "Pakitandaan na due date mo na ngayon. Magyaring magbayad sa oras.",
            "Hello, reminder po ito from Atomi that your card bill ay due today. Check the bill on your app.",
            "Your SP later bill is overdue. Please pay immediately to avoid your Shopee account be frozen.",
            "Your SPayLater bill is overdue. Kindly disregard this message if payment has already been made.",
            "Nabigyan ka ng exclusive new customer credit limit.",
            "May naka-reserve po kayong loan limit. May boost voucher hanggang bukas.",
            "Mag-apply sa Mopeso. Mag-register at i-check kung may loan options.",
            "Hello po, this is Mopeso, customer service.",
            "This is Mopeso, customer service."}) {
        for (bool mono : {false, true}) {
            const auto call = dialogue({{"agent", script}, {"customer", "Hello?"}}, mono);
            const auto rule = labelCall(call);
            const auto result = fuseRuleOnly(rule);
            check(!result.contact_effectiveness.valid_contact && result.contact_effectiveness.contact_type == "no_human" &&
                  result.contact_effectiveness.invalid_reason == "automated_broadcast" && !needsLlm(call, rule) &&
                  !result.ptp.ptp_flag && result.willingness.willingness_score == 0.f &&
                  result.emotion_compliance.risk_score == 0.f && result.willingness.key_evidence.empty(),
                  std::string("one-way broadcast: ") + script);
        }
    }
}

static void acceptanceResidualRegressions() {
    for (const auto& visit : {"Field visit may be scheduled.",
             "Your account is under review for field visit scheduling.",
             "Field visit to your registered address may be scheduled."}) {
        auto call = scoringDialogue({{"agent", "Hi, this is Atome card. Your account is critically overdue."},
            {"customer", "Your call has been forwarded to voicemail."},
            {"agent", visit}, {"agent", "Open the Atome app and pay now."}});
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), call.call_time, call.segments)}) {
            check(isNoHumanContact(result.contact_effectiveness) &&
                  result.contact_effectiveness.invalid_reason == "voicemail" &&
                  !result.emotion_compliance.compliance_violation && result.emotion_compliance.risk_score == 0.f,
                  std::string("Atome conditional field visit on voicemail has zero risk: ") + visit);
        }
        for (const auto& threat : {"A warrant of arrest will be issued.", "The police are coming.",
                                  "We will shame you at the barangay."}) {
            auto threatened = call;
            auto extra = scoringDialogue({{"agent", threat}}).segments.front();
            extra.segment_id = threatened.segments.size() + 1;
            extra.start_ms = 20000; extra.end_ms = 21000;
            threatened.segments.push_back(extra);
            auto result = fuseRuleOnly(labelCall(threatened));
            check(result.emotion_compliance.compliance_violation && result.emotion_compliance.risk_score >= .95f,
                  std::string("broadcast field visit exemption preserves independent threat: ") + threat);
        }
    }
    const auto ordinaryVoicemail = scoringDialogue({{"customer", "Your call has been forwarded to voicemail."},
        {"agent", "Field visit may be scheduled."}});
    check(!labelCall(ordinaryVoicemail).emotion_compliance.compliance_violation &&
          labelCall(ordinaryVoicemail).emotion_compliance.risk_score == scoringWeights()->risk.no_human_baseline,
          "all no-human calls without violations receive the configured baseline");

    for (float amount : {1835000.f, 1651500.f, 2018500.f}) {
        const auto quote = "I will pay " + std::to_string(static_cast<int>(amount)) + " pesos tomorrow via GCash.";
        const auto call = scoringDialogue({{"agent", "Am I speaking with Jordan?"}, {"customer", "Yes, this is Jordan."},
            {"agent", "Your loan installment is 1,835 pesos."}, {"customer", quote}});
        auto rule = labelCall(call);
        // Exercise fusion even when the rule PTP amount is unavailable or ASR-inflated.
        for (const auto& ruleAmount : {std::optional<float>{}, std::optional<float>{amount}, std::optional<float>{1835.f}}) {
            rule.ptp.ptp_amount_php = ruleAmount;
            Json model = {{"ptp", {{"ptp_flag",true},{"ptp_confidence",.99},{"promise_strength","strong"},
                {"ptp_deadline",normalizeRelativeDate("tomorrow",call.call_time).value()}, {"ptp_amount",amount},
                {"ptp_method","gcash"},{"evidence",Json::array({quote})}}}};
            const auto fused = fuseCall(rule, model, call.call_time, call.segments);
            check(fused.ptp.ptp_flag && fused.ptp.ptp_amount_php == 1835.f,
                  "1000x LLM/customer ASR amount must retain the realistic installment");
        }
    }
    // A real large balance and a small partial repayment must remain possible.
    for (const auto& [bill, payment] : {std::pair{200000.f, 200000.f}, {1835.f, 500.f}}) {
        const auto quote = "I will pay " + std::to_string(static_cast<int>(payment)) + " pesos tomorrow.";
        const auto call = scoringDialogue({{"agent", "Your loan balance is " + std::to_string(static_cast<int>(bill)) + " pesos."},
            {"customer", "Yes, this is my account."}, {"customer", quote}});
        Json model = {{"ptp", {{"ptp_flag",true},{"ptp_confidence",.99},{"promise_strength","strong"},
            {"ptp_amount",payment},{"evidence",Json::array({quote})}}}};
        check(fuseCall(labelCall(call),model,call.call_time,call.segments).ptp.ptp_amount_php == payment,
              "legitimate large balances and partial payments are preserved");
    }
    for (const auto& warning : {"Makaiwas sa scammer.", "Avoid scammer.", "Beware of scammer.",
            "Never share your OTP.", "Huwag mag-open ng links.",
            "Never share your OTP. A scammer may call your contacts."}) {
        const auto call = scoringDialogue({{"agent", "Am I speaking with Jordan?"},
            {"customer", "Yes, this is Jordan."}, {"agent", warning}, {"customer", "I understand, thank you."}});
        const auto rule = labelCall(call);
        check(!rule.emotion_compliance.compliance_violation, "security disclaimer is not a rule violation");
        Json model = {{"emotion_compliance", {{"compliance_violation",true},{"risk_score",.99},
                      {"risk_evidence",Json::array({warning})}}}};
        check(!fuseCall(rule,model,call.call_time,call.segments).emotion_compliance.compliance_violation,
              std::string("LLM-only compliance rejects anti-fraud warning: ") + warning);
        auto withThreat = call;
        const auto threat = "We will arrest you.";
        auto extra = scoringDialogue({{"agent", threat}}).segments.front();
        extra.segment_id = 5; extra.start_ms = 12000; extra.end_ms = 13000;
        withThreat.segments.push_back(extra);
        model["emotion_compliance"]["risk_evidence"].push_back(threat);
        check(fuseCall(rule,model,call.call_time,withThreat.segments).emotion_compliance.compliance_violation,
              "security warning does not suppress an independent LLM-grounded threat");
        auto sameTurn = call;
        sameTurn.segments[2].raw_text += " We will arrest you.";
        sameTurn.segments[2].normalized_text = normalizeText(sameTurn.segments[2].raw_text);
        model["emotion_compliance"]["risk_evidence"] = Json::array({sameTurn.segments[2].raw_text});
        check(fuseCall(rule,model,call.call_time,sameTurn.segments).emotion_compliance.compliance_violation,
              "an independent threat in the same quoted turn survives disclaimer filtering");
    }
}

static void transcriptAccuracyRegressions() {
    // Synthetic identity and fixed recording time; no stored IDs or business data.
    const auto borrower = [](const std::string& text) {
        return scoringDialogue({{"agent", "Am I speaking with Jordan about your loan?"},
            {"customer", "Yes, this is me."}, {"agent", text}});
    };
    const auto assertCompliance = [&](const std::string& text, bool expected) {
        const auto call = borrower(text);
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.valid_contact &&
              (rule.contact_effectiveness.contact_type == "borrower" || rule.contact_effectiveness.contact_type == "self"),
              "synthetic borrower identity");
        Json model = {{"emotion_compliance", {{"compliance_violation", true}, {"risk_score", .99},
            {"risk_evidence", Json::array({text})}}}};
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
            check(result.emotion_compliance.compliance_violation == expected,
                  "rule/fusion compliance for: " + text);
    };
    for (const auto& text : {"Kasi dalawa yung overdue mo kasi, sir.", "Regarding outstanding balance mo.",
            "Your loan details.", "Account number mo.", "Amount na utang mo.",
            "Hello, hiya.", "Hiya!", "Ma'am, hiya na buwana.", "Hello public learning.",
            "Republic Act 9510.", "This call is not for use in public.",
            "Nais lang po namin i-share ang mga magagandang beneficyo.", "I-share ang mga benepisyo.",
            "Thank you for sharing this closer.", "Mas maaga para maiwasan na rin.",
            "Magbayad ng maaga.", "Mas maaga kang magbayad.",
            "Hindi ko po sinasabing may kaso na po agad kayo.", "Hindi ko sinasabi may kaso na kayo.",
            "Aware ko na lang din kayo na wala pong Facebook.", "Wala pong facebook.",
            "Hindi po kami nagpopost sa facebook."})
        assertCompliance(text, false);
    for (const auto& text : {"Papahiya kita.", "Ipapahiya kita.", "Mapapahiya ka.", "Ipahiya ka namin.",
            "Nakakahiya ka.", "Kahihiyan mo ito.", "Public shaming ang gagawin namin.",
            "We will public shame you.", "We will shame you in public.", "Public post ang utang mo.",
            "We will publicly shame you.", "We will publicly post your debt.",
            "I-share sa facebook ang utang mo.", "I-share ang utang mo.", "I-share ang pangalan mo.",
            "I-share ang photo mo.", "I-share sa contacts ang utang mo.", "You are a loser.",
            "May kaso na po kayo.", "Ipo-post namin sa facebook ang utang mo.",
            "This call is not for use in public. We will publicly shame you.",
            "Wala pong Facebook. Pero i-share sa facebook ang utang mo.",
            "Hindi ko po sinasabing may kaso na. May kaso na kayo ngayon."})
        assertCompliance(text, true);

    const auto thirdParty = scoringDialogue({{"agent", "You are a contact reference for Jordan."},
        {"customer", "He is my brother."}, {"agent", "Regarding outstanding balance mo. Overdue mo."}});
    const auto disclosed = labelCall(thirdParty);
    check(disclosed.contact_effectiveness.contact_type == "third_party" &&
          disclosed.emotion_compliance.compliance_violation, "confirmed third-party BSP-010 disclosure");
    const auto unknown = labelCall(scoringDialogue({{"agent", "Regarding outstanding balance mo."}}));
    check(unknown.contact_effectiveness.contact_type != "third_party" &&
          !unknown.emotion_compliance.compliance_violation, "BSP-010 requires a confirmed third party");

    for (const auto& text : {"Mas maaga para maiwasan na rin.", "Magbayad ng maaga.",
                            "Mas maaga kang magbayad."}) {
        const auto result = labelCall(borrower(text));
        check(result.emotion_compliance.compliance_risk_level == "low", "early payment is not a calling-hours hit");
    }
    check(labelCall(borrower("Maaga pa kayo tumawag.")).emotion_compliance.compliance_risk_level == "medium",
          "an early calling-hours complaint remains a review signal");

    const std::vector<std::pair<std::string, std::string>> weekdays = {
        {"Lunes", "Monday"}, {"Martes", "Tuesday"}, {"Miyerkules", "Wednesday"},
        {"Huwebes", "Thursday"}, {"Biyernes", "Friday"}, {"Sabado", "Saturday"}, {"Linggo", "Sunday"}};
    // 2026-10-29 08:02:15 PHT is Thursday. The same weekday means seven days forward.
    const std::vector<std::string> expected = {"2026-11-02", "2026-11-03", "2026-11-04",
        "2026-11-05", "2026-10-30", "2026-10-31", "2026-11-01"};
    for (size_t i = 0; i < weekdays.size(); ++i) {
        for (const auto& phrase : {"sa " + weekdays[i].first, "on " + weekdays[i].second}) {
            const auto date = extractDatePhrase(phrase);
            check(date && normalizeRelativeDate(*date, 1793232135) == expected[i], "weekday: " + phrase);
            check(!normalizeRelativeDate(date.value_or(""), 0), "weekday needs recording time");
            auto call = scoringDialogue({{"agent", "Your loan balance is 500 pesos. Can you pay?"},
                {"customer", "Salamat po, magbabayad ako " + phrase + " sa GCash."}});
            const auto rule = labelCall(call);
            Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .99}, {"promise_strength", "strong"},
                {"ptp_deadline", expected[i]}, {"ptp_method", "gcash"},
                {"evidence", Json::array({call.segments.back().raw_text})}}}};
            for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
                check(result.ptp.ptp_flag && result.ptp.ptp_method == "gcash" && result.ptp.ptp_deadline == expected[i],
                      "weekday commitment survives rule/fusion: " + phrase + " flag=" + std::to_string(result.ptp.ptp_flag) +
                      " date=" + result.ptp.ptp_deadline.value_or("null") + " method=" + result.ptp.ptp_method.value_or("null"));
        }
    }
    // 2026-12-31 16:30 UTC is already Friday in PHT; Friday must advance to Jan 8.
    check(normalizeRelativeDate(extractDatePhrase("on Friday").value_or(""), 1798734600) == "2027-01-08",
          "weekday uses PHT across UTC midnight and year rollover");
    check(!extractDatePhrase("Mondayish and Biyernesville"), "weekday requires word boundaries");
}

// Synthetic transcripts for the five failure modes in the fresh production audit.
static void freshBatchRegressions() {
    for (const auto& intro : {"Hi, Atomi Cardholler. Your payment of card bill is past due.",
                              "Hi, Atome cardholder. Your card bill is overdue."}) {
        for (const auto& typo : {"Please settle the date to avoid arrest.", "Please settle today to avoid arrest."}) {
            auto call = dialogue({{"agent", intro}, {"agent", typo}}, true);
            const auto rule = labelCall(call);
            check(!rule.emotion_compliance.compliance_violation &&
                  !fuseRuleOnly(rule).emotion_compliance.compliance_violation,
                  "cardholder reminder ASR typo is not an arrest threat: " + std::string(typo));
            for (const auto& threat : {"We will arrest you.", "A warrant of arrest will be issued.",
                                       "The police are coming."}) {
                auto threatened = call;
                auto extra = dialogue({{"agent", threat}}, true).segments.front();
                extra.segment_id = threatened.segments.size() + 1;
                extra.start_ms = 4000; extra.end_ms = 5500;
                threatened.segments.push_back(extra);
                check(fuseRuleOnly(labelCall(threatened)).emotion_compliance.compliance_violation,
                      "reminder typo exemption preserves independent threat: " + std::string(threat));
            }
            for (const auto& threat : {"We will arrest you.", "A warrant of arrest will be issued.",
                                       "The police are coming."}) {
                auto sameTurn = dialogue({{"agent", intro}, {"agent", std::string(typo) + " " + threat}}, true);
                check(fuseRuleOnly(labelCall(sameTurn)).emotion_compliance.compliance_violation,
                      "typo exemption never masks an independent same-turn threat: " + std::string(threat));
            }
        }
    }
    check(fuseRuleOnly(labelCall(dialogue({{"agent", "Settle today to avoid arrest."}}))).emotion_compliance.compliance_violation,
          "avoid arrest without cardholder reminder context remains a threat");

    auto liveThreat = dialogue({{"agent", "Your card bill is overdue."},
        {"customer", "I cannot pay today. I need to discuss my balance."},
        {"agent", "Please settle today to avoid arrest."}});
    check(fuseRuleOnly(labelCall(liveThreat)).emotion_compliance.compliance_violation,
          "an interactive collection call cannot use the automated-reminder typo exemption");

    const auto relayPrompt = buildInferenceMessages(dialogue({{"agent", "Hello."}}), {}).front()
        .at("content").get<std::string>();
    for (const auto& relay : {"pakia-advice na lang po si", "paki-advice na lang po si",
            "paki-advise na lang po si", "paki advice na lang po si", "pakia-advise na lang po si",
            "paki-advice si", "paki-advise si"}) {
        auto call = dialogue({{"agent", "May I speak with Ms. Reyes?"}, {"customer", "Hello po."},
            {"customer", std::string(relay) + " Ms. Reyes na tumawag bukas."}}, true);
        check(call.segments.back().speaker_role == "agent", std::string("relay role repair: ") + relay);
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.contact_type == "third_party" && !rule.contact_effectiveness.valid_contact,
              std::string("relay identifies third party: ") + relay);
        auto model = Json{{"willingness", {{"key_evidence", Json::array({"Hello po."})}}},
            {"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
                {"identity_verified", true}, {"confidence", .99}}}};
        check(fuseCall(rule, model, call.call_time, call.segments).contact_effectiveness.contact_type == "third_party",
              "grounded relay cannot be promoted by model");
        check(relayPrompt.find(relay) != std::string::npos, std::string("relay prompt guidance: ") + relay);
    }
    for (const auto& reply : {"Nasa trabaho na po.", "Nasa trabaho na.", "Nasa work na."}) {
        auto call = dialogue({{"agent", "Pwede ko po bang makausip? Si Ms. Reyes."}, {"customer", reply}});
        check(labelCall(call).contact_effectiveness.contact_type == "third_party",
              std::string("borrower at work after lookup: ") + reply);
        auto noLookup = dialogue({{"agent", "What is happening?"}, {"customer", reply}});
        check(!hasConfirmedThirdPartyIdentity(noLookup.segments), "at-work reply requires identity lookup");
    }
    for (const auto& reply : {"Nasa trabaho lang po ako.", "Nasa trabaho na po ako.",
                              "Nasa work na, I am at work.", "Nasa work na, I'm at work."}) {
        auto call = dialogue({{"agent", "May I speak with Ms. Reyes?"}, {"customer", reply}});
        check(!hasConfirmedThirdPartyIdentity(call.segments), std::string("first-person work is not third party: ") + reply);
    }

    for (const auto& bot : {"Kung settled na po ito, please disregard this message.",
            "Mukhang mahina po ang signal ngayon, tatawag po ulit ako.",
            "Mukhang mahina ang signal, tatawag ulit ako.", "Kapag naayos na niyo today.",
            "Pag naayos na niyo today.", "Importanting paalala mula sa lending service.",
            "Importanteng paalala mula sa lending service.", "Hindi na madadagdagan ang late fee."}) {
        for (const auto& role : {"unknown", "customer"}) {
            auto data = Json{{"call_id", "synthetic-reminder"}, {"call_time", 1793232135},
                {"detected_language", "tl-PH"}, {"segments", Json::array()}};
            for (const auto& text : {std::string("Your payment of card bill is past due."), std::string(bot)}) {
                const auto i = data["segments"].size();
                data["segments"].push_back({{"raw_text", text}, {"speaker_id", "channel-0"},
                    {"speaker_role", role}, {"start_ms", i*2000}, {"end_ms", i*2000+1500}});
            }
            const auto call = normalized(data);
            check(call.segments.back().speaker_role == "agent", std::string("mono bot role: ") + bot);
            const auto rule = labelCall(call);
            for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), call.call_time, call.segments)})
                check(result.contact_effectiveness.contact_type == "no_human" &&
                      !result.contact_effectiveness.valid_contact && result.willingness.willingness_score == 0.f &&
                      result.emotion_compliance.risk_score == 0.f,
                      std::string("unanswered mono bot has zero willingness/risk: ") + bot);
        }
    }
    for (const auto& promise : {"Magbabayad ako mamaya, ma'am.", "Magbabayad ako mamaya ng 500 pesos."}) {
        auto call = dialogue({{"agent", "Your outstanding loan balance is 500 pesos."}, {"customer", promise}});
        check(call.segments.back().normalized_text.find("later") != std::string::npos,
              "mamaya regression exercises existing normalized later");
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), call.call_time, call.segments)})
            check(result.ptp.ptp_flag && result.ptp.ptp_deadline == "2026-10-29",
                  std::string("mamaya promise resolves to recording day: ") + promise);
        auto missingTime = call; missingTime.call_time = 0;
        const auto unknownDeadline = labelCall(missingTime).ptp.ptp_deadline;
        check(!unknownDeadline || *unknownDeadline == "today",
              "mamaya cannot fabricate an absolute recording date");
    }
    auto englishLater = dialogue({{"agent", "Your outstanding loan balance is 500 pesos."},
        {"customer", "I will pay 500 pesos later."}});
    check(!labelCall(englishLater).ptp.ptp_deadline, "English later without mamaya provenance stays vague");
    auto tentativeMamaya = dialogue({{"agent", "Your outstanding loan balance is 500 pesos."},
        {"customer", "Baka magbabayad ako mamaya."}});
    check(!fuseRuleOnly(labelCall(tentativeMamaya)).ptp.ptp_flag, "mamaya does not make a tentative plan firm");
    auto rescuedMamaya = dialogue({{"agent", "Your outstanding loan balance is 500 pesos."},
        {"customer", "Magbabayad ako mamaya ng 500 pesos."}});
    auto missingDateRule = labelCall(rescuedMamaya);
    missingDateRule.ptp.ptp_flag = false;
    missingDateRule.ptp.ptp_deadline.reset(); missingDateRule.ptp.candidate_ptp_deadline.reset();
    Json datedModel = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .99}, {"promise_strength", "strong"},
        {"ptp_amount", 500}, {"ptp_deadline", "2026-10-29"},
        {"evidence", Json::array({rescuedMamaya.segments.back().raw_text})}}}};
    const auto rescuedDate = fuseCall(missingDateRule, datedModel, rescuedMamaya.call_time, rescuedMamaya.segments);
    check(rescuedDate.ptp.ptp_flag && rescuedDate.ptp.ptp_deadline == "2026-10-29",
          "fusion recovers mamaya date from raw evidence when normalized later and rule date are missing");
    auto explicitDate = dialogue({{"agent", "Your outstanding loan balance is 500 pesos."},
        {"customer", "Magbabayad ako mamaya, October 31, ng 500 pesos."}});
    check(labelCall(explicitDate).ptp.ptp_deadline == "2026-10-31", "explicit date takes priority over mamaya");

    auto ownPayment = dialogue({{"agent", "Good morning po Mr. Reyes."},
        {"agent", "Nag-reflect na po yung payment nyo. Yung partial payment po, sir."},
        {"agent", "Application sir na ibawas namang. Tama po?"},
        {"customer", "Opo, nabawas na, nabawas na po man."},
        {"agent", "Kailan po ang remaining balance?"}, {"customer", "Ito walang iabot ang one week."},
        {"agent", "Ilang days po?"}, {"customer", "Mga 4 days gano'n, 5 days."},
        {"agent", "May update po kayo?"}, {"customer", "Pausabot ko yun ma'am. Basta hindi abot ng one week."}});
    const auto ownRule = labelCall(ownPayment);
    auto uncertainModel = Json{{"willingness", {{"key_evidence", Json::array({ownPayment.segments[3].raw_text})}}},
        {"contact_effectiveness", {{"valid_contact", false}, {"contact_type", "unclear"},
            {"identity_verified", false}, {"confidence", .99}}}};
    for (const auto& result : {ownRule, fuseRuleOnly(ownRule),
            fuseCall(ownRule, uncertainModel, ownPayment.call_time, ownPayment.segments)})
        check(result.contact_effectiveness.valid_contact && result.contact_effectiveness.contact_type == "borrower" &&
              !result.contact_effectiveness.identity_verified,
              "named borrower owns payment reflection and balance negotiation without claiming KYC");
    auto anonymousPayment = ownPayment;
    anonymousPayment.segments.front().raw_text = "Good morning po.";
    anonymousPayment = normalizeCall("synthetic-payment", "tl-PH", ownPayment.call_time, anonymousPayment.segments);
    check(!labelCall(anonymousPayment).contact_effectiveness.valid_contact,
          "own-payment inference requires direct-name grounding");
    auto relativePayment = ownPayment;
    auto relative = dialogue({{"customer", "I am her sister."}}).segments.front();
    relative.segment_id = relativePayment.segments.size() + 1;
    relative.start_ms = 22000; relative.end_ms = 23500;
    relativePayment.segments.push_back(relative);
    check(labelCall(relativePayment).contact_effectiveness.contact_type == "third_party",
          "explicit third-party identity overrides a named payment conversation");
    auto greetingOnly = dialogue({{"agent", "Good morning po Mr. Reyes."}, {"customer", "Opo."}});
    check(!labelCall(greetingOnly).contact_effectiveness.valid_contact, "named greeting with assent alone is insufficient");
}

static void fullDatabaseAuditRegressions() {
    for (const auto& cue : {"This call is being recorded to ensure quality services.",
            "May bayaran ang your loan on time para ma-maintain ang your good credit standing.",
            "Opo, add yun pa po kayo.", "Andiyan pa po kayo?", "Kung seto na po ito, please disregard this message."}) {
        auto call = dialogue({{"agent", "Magandang araw po. Reminder po ito."}, {"customer", cue}}, true);
        check(call.segments.back().speaker_role == "agent", std::string("bot role repair: ") + cue);
        auto r = fuseRuleOnly(labelCall(call));
        check(r.contact_effectiveness.contact_type == "no_human" && !r.contact_effectiveness.valid_contact &&
              r.willingness.willingness_score == 0.f && r.emotion_compliance.risk_score == 0.f,
              std::string("bot-only mono: ") + cue);
    }
    auto monologue = fuseRuleOnly(labelCall(dialogue({{"agent", "Si Mainder lang po. Due tomorrow."},
        {"agent", "Salamat sa oras mo, bye!"}}, true)));
    check(monologue.contact_effectiveness.contact_type == "no_human" &&
          monologue.willingness.willingness_score == 0.f && monologue.emotion_compliance.risk_score == 0.f,
          "agent-only monologue is no human contact");
    const auto pressureMonologue = fuseRuleOnly(labelCall(dialogue({{"agent", "Your loan is due tomorrow."},
        {"agent", "Bayaran mo na. Please pay today."}}, true)));
    check(pressureMonologue.contact_effectiveness.contact_type == "no_human" &&
          pressureMonologue.emotion_compliance.risk_score == 0.f,
          "routine payment prompts without a recipient have zero risk");
    auto unknownHuman = fuseRuleOnly(labelCall(scoringDialogue({{"agent", "Hello?"},
        {"unknown", "I am here, please explain the charges."}})));
    check(unknownHuman.contact_effectiveness.contact_type != "no_human", "unknown human speech is not silence");
    for (const auto& cue : {"Pakisabi na lang po", "Paki sabi na lang po", "Pakisabi nang po", "Paki sabi nang po",
            "Makikisuyo na lang po", "Hindi po kami makaka-disclose", "Di po kami makaka-disclose",
            "Nanjan po ba si", "Nandiyan po ba si"}) {
        auto r = fuseRuleOnly(labelCall(dialogue({{"agent", std::string(cue) + " account holder."},
                                                 {"customer", "Mamaya na lang, mam. Kasi sabi niya mamaya daw."}})));
        check(r.contact_effectiveness.contact_type == "third_party" && !r.emotion_compliance.compliance_violation,
              std::string("compliant third-party relay: ") + cue);
    }
    for (const auto& reply : {"Hindi po, asabanya po.", "Asawa niya po.", "Sabi niya mamaya daw."}) {
        auto r = labelCall(dialogue({{"agent", "Si Alex po ba ang kausap ko?"}, {"customer", reply}}));
        check(r.contact_effectiveness.contact_type == "third_party", std::string("third-party customer: ") + reply);
    }
    for (const auto& promise : {"Salamat po, magbabayad ako sa Biyernes sa GCash.",
            "Magbabayaran ko mamaya, ma'am. Bayaran ko po.", "I will pay within the day sir. Either bank or GCash na lang."}) {
        auto call = dialogue({{"agent", "Hello. Ito po ba si Alex?"}, {"customer", promise}}, true);
        auto r = fuseRuleOnly(labelCall(call));
        const auto expectedDate = normalizeRelativeDate(std::string(promise).find("Biyernes") != std::string::npos
            ? "next_friday" : "today", call.call_time);
        check(r.contact_effectiveness.valid_contact && r.ptp.ptp_flag && r.ptp.ptp_deadline == expectedDate &&
              r.ptp.ptp_confidence >= scoringWeights()->fusion.ptp_threshold && !r.ptp.ptp_amount_php,
              std::string("explicit commitment without amount: ") + promise);
        if (std::string(promise).find("GCash") != std::string::npos)
            check(r.ptp.ptp_method == "gcash", "customer-selected GCash preserved");
        Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .79}, {"promise_strength", "strong"},
            {"ptp_deadline", expectedDate.value_or("")}, {"ptp_method", "gcash"}, {"evidence", Json::array({promise})}}}};
        auto fused = fuseCall(labelCall(call), model, call.call_time, call.segments);
        check(fused.ptp.ptp_flag && fused.ptp.ptp_deadline == expectedDate,
              std::string("grounded PTP survives fusion without amount: ") + promise);
        auto missed = labelCall(call);
        missed.ptp.ptp_flag = false;
        missed.ptp.ptp_deadline.reset(); missed.ptp.ptp_method.reset();
        check(fuseCall(missed, model, call.call_time, call.segments).ptp.ptp_flag,
              "grounded model can recover missed commitment without a numeric amount");
    }
    for (const auto& lines : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"agent", "Hello. Ito po ba si Alex?"}, {"customer", "Opo."},
             {"agent", "Can you pay today?"}, {"customer", "Within the day sir."},
             {"customer", "So within the day. Either bow or GCash na lang."}},
            {{"agent", "Hello. Ito po ba si Alex?"}, {"customer", "Magbabayaran ko mamaya, ma'am."},
             {"customer", "Yes ma'am. Mamaya, katapos lang kasi ng meeting namin."},
             {"customer", "Bayaran ko po."}}}) {
        const auto call = dialogue(lines, true);
        const auto r = fuseRuleOnly(labelCall(call));
        check(r.ptp.ptp_flag && r.ptp.ptp_deadline == normalizeRelativeDate("today", call.call_time),
              "split customer commitment and same-day timing form an executable PTP");
        if (lines.back().second.find("GCash") != std::string::npos)
            check(r.ptp.ptp_method == "gcash", "split channel choice grounds GCash");
    }
    for (const auto& day : {"lunes", "martes", "miyerkules", "huwebes", "biyernes", "sabado", "linggo"}) {
        auto call = dialogue({{"agent", "Hello. Ito po ba si Alex?"},
            {"customer", std::string("Magbabayad ako sa ") + day + " sa GCash."}}, true);
        auto r = fuseRuleOnly(labelCall(call));
        check(r.ptp.ptp_flag && r.ptp.ptp_deadline == normalizeRelativeDate(day, call.call_time),
              std::string("Tagalog weekday payment: ") + day);
    }
    for (const auto& reply : {"I cannot pay within the day via GCash.", "Maybe I will pay Friday via GCash.",
                              "Magbabayaran ko mamaya. Hindi ko kaya magbayad."})
        check(!fuseRuleOnly(labelCall(dialogue({{"agent", "Can you pay?"}, {"customer", reply}}))).ptp.ptp_flag,
              std::string("refusal or uncertainty cannot become PTP: ") + reply);
    for (const auto& detail : {"May overdue po siya sa amin.", "Sa kanyang overdue.", "Sa kaning overdue.",
            "Meron po kasing loan obligation po siya.", "Possible na mapadalahan ng Notice of Repayment.",
            "Overdue na ng dalawang araw.", "His overdue balance is 500 pesos."}) {
        auto call = dialogue({{"agent", "You are the emergency contact reference."}, {"customer", "Yes po."},
            {"agent", detail}});
        auto r = labelCall(call);
        check(r.contact_effectiveness.contact_type == "third_party" && r.emotion_compliance.compliance_violation,
              std::string("third-party debt disclosure: ") + detail);
        check(std::any_of(r.compliance_labels.begin(), r.compliance_labels.end(), [](const auto& label) {
                  return label.label_name == "third_party_disclosure";
              }), "disclosure receives third_party_disclosure label");
    }
    auto callback = labelCall(dialogue({{"agent", "Pakisabi na lang po na tumawag ang Maya Bank."},
                                       {"customer", "Okay po."}}));
    check(callback.contact_effectiveness.contact_type == "third_party" && !callback.emotion_compliance.compliance_violation,
          "pure bank callback request is compliant");
    auto borrower = labelCall(dialogue({{"agent", "Ito po ba si Alex?"}, {"customer", "Opo."},
        {"agent", "Your loan obligation is overdue na ng dalawang araw."}, {"customer", "I will pay tomorrow via GCash."}}, true));
    check(borrower.contact_effectiveness.valid_contact && !borrower.emotion_compliance.compliance_violation,
          "debt reminder addressed to the borrower is not third-party disclosure");
    auto typoCall = dialogue({{"agent", "Kayo na po ba ito? Alex, tanga po ba?"}}, true);
    auto typo = labelCall(typoCall);
    check(typo.contact_effectiveness.contact_type == "no_human" &&
          !typo.emotion_compliance.compliance_violation && typo.emotion_compliance.risk_score == 0.f,
          "polite confirmation ASR typo is exempt on an agent-only call");
    check(!supportsLlmCompliance(typoCall.segments, typoCall.segments, typo.contact_effectiveness),
          "LLM cannot reinstate exempt confirmation typo");
    for (const auto& insult : {"Tanga ka.", "Ang tanga mo.", "Bobo.", "Gago.", "Putang ina.",
                               "Tanga po ba? Ang tanga mo."})
        check(labelCall(dialogue({{"agent", insult}})).emotion_compliance.compliance_violation,
              std::string("genuine insult remains a violation: ") + insult);
}

static void productionRecordingRegressions() {
    // Synthetic identities and fixed call date (Thursday, 2026-10-29 PHT).
    const auto config = scoringWeights();
    for (const auto* greeting : {"Your call has been forwarded to voicemail. Leave a message.",
            "I'm an AI assistant recording this call. Who is calling?"}) {
        const auto call = scoringDialogue({{"agent", "Please pay today."}, {"customer", greeting}});
        auto rule = labelCall(call);
        rule.contact_effectiveness = {false, "no_human", false, .95f, "voicemail"};
        rule.emotion_compliance.compliance_violation = false;
        rule.emotion_compliance.compliance_risk_level = "medium";
        check(rule.scoring_signals.has_customer_speech, "voicemail repro retains receiving-track speech");
        check(scoreSignalRisk(rule.contact_effectiveness, rule.emotion_compliance, 0.f, rule.scoring_signals) ==
                  config->risk.no_human_baseline, "no-human greeting cannot inherit the medium risk floor");
        const auto fallback = fuseRuleOnly(rule);
        check(fallback.emotion_compliance.risk_score == config->risk.no_human_baseline &&
              fallback.willingness.willingness_score == 0.f, "rule fallback preserves no-human risk invariant");
        Json model = {{"emotion_compliance", {{"risk_score", .9}, {"compliance_violation", false},
            {"risk_evidence", Json::array({greeting})}}}};
        check(fuseCall(rule, model, call.call_time, call.segments).emotion_compliance.risk_score ==
                  config->risk.no_human_baseline, "model fusion preserves no-human greeting baseline");
        rule.emotion_compliance.compliance_violation = true;
        check(scoreSignalRisk(rule.contact_effectiveness, rule.emotion_compliance, 0.f, rule.scoring_signals) >=
                  config->compliance_level.at("high"), "no-human misconduct retains configured compliance floor");
    }
    const auto threat = dialogue({{"agent", "The police will arrest you if you don't pay."},
        {"customer", "Your call has been forwarded to voicemail."}});
    const auto threatLabels = fuseRuleOnly(labelCall(threat));
    check(isNoHumanContact(threatLabels.contact_effectiveness) &&
          threatLabels.emotion_compliance.compliance_violation &&
          threatLabels.emotion_compliance.risk_score >= config->compliance_level.at("high"),
          "actual illegal voicemail threat keeps compliance risk");

    for (const auto* cue : {"Icy, pasensya na po, pakia-advice na lang po si... Si Alex na tumawag ang Example Bank.",
            "Pasensya na po, pakia-advice... na lang po... si Alex na tumawag kami.",
            "Pakisabi nilang po sana sa kanya na tumawag kami.",
            "Makikisuyo lang sana kay Alex.", "Makikisuyo na lang po sana kami.",
            "Isa po kayo sa mga provided nyang contact references.",
            "You are listed in the contact references.",
            "Isa po kayo sa provided nyang contact reference.",
            "Hamag-anak nito sir, tama po?", "Kamag-anak nito sir, tama po?"}) {
        const auto call = dialogue({{"agent", cue}, {"customer", "Opo."}});
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.contact_type == "third_party" &&
              !rule.contact_effectiveness.valid_contact, std::string("short assent cannot mask relay/reference: ") + cue);
        check(!rule.emotion_compliance.compliance_violation, std::string("neutral relay is not debt disclosure: ") + cue);
        check(fuseRuleOnly(rule).contact_effectiveness.contact_type == "third_party", "relay survives rule fallback");
    }
    for (const auto* absent : {"Hindi po, umalis po siya eh.", "Hindi po, malas po siya eh."}) {
        const auto call = dialogue({{"agent", "Nandiyan po ba si Alex?"}, {"customer", absent},
            {"agent", "Baka-disclose ang account information pero makikisuyo na lang po sana kami. "
                      "Pakisabi nilang po sana sa kanya na tumawag kami."}});
        const auto result = fuseRuleOnly(labelCall(call));
        check(result.contact_effectiveness.contact_type == "third_party" &&
              !result.emotion_compliance.compliance_violation, "absent borrower relay does not disclose debt");
    }
    const auto referenceWarning = dialogue({{"agent", "Is this Alex?"}, {"customer", "Yes, this is Alex."},
        {"agent", "Your loan payment is due tomorrow."},
        {"agent", "We may call your contact references."}});
    check(labelCall(referenceWarning).contact_effectiveness.valid_contact &&
          !hasConfirmedThirdPartyIdentity(referenceWarning.segments),
          "mentioning a borrower's references does not identify the listener as a reference");
    for (const auto* debt : {"Financial obligations today.", "Kailangan ng payment niya today.",
                            "Possible kasi baka mapadalahan siya ng collection letter."}) {
        const auto call = dialogue({{"agent", "Bailin ang dyan po ba si Ma'am Alex?"}, {"customer", "Opo."},
            {"agent", "Hamag-anak nito sir, tama po?"}, {"customer", "Opo."},
            {"agent", "Isa po kayo sa mga provided nyang contact references."}, {"agent", debt}});
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.contact_type == "third_party" && rule.emotion_compliance.compliance_violation,
              std::string("third-party debt disclosure: ") + debt);
        Json denial = {{"emotion_compliance", {{"compliance_violation", false}, {"risk_score", .1},
            {"risk_evidence", Json::array({debt})}}}};
        check(fuseCall(rule, denial, call.call_time, call.segments).emotion_compliance.compliance_violation,
              "LLM denial cannot remove third-party disclosure");
        const auto borrower = dialogue({{"agent", "Is this Alex?"}, {"customer", "Yes, this is Alex."},
            {"agent", debt}});
        check(!labelCall(borrower).emotion_compliance.compliance_violation,
              "borrower debt notice is not third-party disclosure");
    }

    const auto mono = dialogue({{"customer", "Ms. Alex is speaking na po below."},
        {"customer", "Since wala akong nare-receive na i-valid response sa kabilang linya."}}, true);
    for (const auto& turn : mono.segments)
        check(turn.speaker_role == "agent", "mono no-response script is spoken by agent");
    const auto unanswered = fuseRuleOnly(labelCall(mono));
    check(unanswered.contact_effectiveness.contact_type == "no_human" &&
          unanswered.willingness.willingness_score == 0.f && unanswered.emotion_compliance.risk_score == 0.f,
          "unanswered mono monologue has zero willingness and risk");
    const auto notice = dialogue({{"customer", "Kasi po kasama na po ang Notice of Repayment Letter na pwede po maka-affect."}}, true);
    check(notice.segments.front().speaker_role == "agent", "mono repayment-letter script is agent speech");
    const auto live = dialogue({{"agent", "Wala akong nare-receive na valid response sa kabilang linya."},
        {"customer", "I am here. I will pay 500 pesos tomorrow."}}, true);
    check(live.segments.back().speaker_role == "customer" && labelCall(live).contact_effectiveness.valid_contact,
          "later borrower negotiation survives no-response cue");

    const std::vector<std::vector<std::pair<std::string, std::string>>> promises = {
        {{"agent", "Your loan is due. Can you pay?"}, {"customer", "May magbabayad ako sa Biyernes ko po."}},
        {{"agent", "Within the day po sir. Kaya niyan na po ba sir? Within the day?"},
         {"customer", "Yes, pwede in the day, yes."}, {"customer", "Give me angang siguro 5 or 6 p.m. today."}},
        {{"customer", "Kaya ser mamaya, ser kaya."},
         {"agent", "Ma-asahan po ba namin ang inyong payment today?"},
         {"customer", "Yes sir. Masahan mo sir, pag nakuha ko."}},
        {{"agent", "Ma-asahan po ba namin ang inyong payment today?"}, {"customer", "Maasahan mo sir."}},
        {{"agent", "Can you make your payment?"}, {"customer", "Kaya sir mamaya, sir kaya."}},
    };
    for (size_t i = 0; i < promises.size(); ++i) {
        const auto call = dialogue(promises[i]);
        const auto rule = labelCall(call);
        const auto deadline = i == 0 ? "2026-10-30" : "2026-10-29";
        check(rule.contact_effectiveness.valid_contact && rule.ptp.ptp_flag && rule.ptp.ptp_deadline == deadline,
              "explicit audited payment commitment " + std::to_string(i));
        const auto fallback = fuseRuleOnly(rule);
        check(fallback.ptp.ptp_flag && fallback.ptp.ptp_deadline == deadline,
              "audited PTP survives fallback " + std::to_string(i));
        const auto quote = call.segments.back().raw_text;
        Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", .95}, {"promise_strength", "strong"},
            {"ptp_deadline", deadline}, {"evidence", Json::array({quote})}}}};
        const auto fused = fuseCall(rule, model, call.call_time, call.segments);
        check(fused.ptp.ptp_flag && fused.ptp.ptp_deadline == deadline,
              "audited PTP survives grounded model fusion " + std::to_string(i));
        if (i == 1) {
            model["ptp"]["ptp_flag"] = false;
            model["ptp"]["promise_strength"] = "weak";
            const auto timingOnly = fuseCall(rule, model, call.call_time, call.segments);
            check(timingOnly.ptp.ptp_flag && timingOnly.ptp.ptp_deadline == deadline,
                  "an approximate hour alone cannot veto a firm same-day promise");
            model["ptp"]["ptp_confidence"] = 0.f;
            const auto belowThreshold = fuseCall(rule, model, call.call_time, call.segments);
            check(!belowThreshold.ptp.ptp_flag && !belowThreshold.ptp.ptp_deadline &&
                  !belowThreshold.ptp.ptp_amount_php && !belowThreshold.ptp.ptp_method,
                  "timing refinement still obeys configured final PTP confidence threshold");
        }
    }
    for (const auto& lines : std::vector<std::vector<std::pair<std::string, std::string>>>{
            {{"agent", "Can you pay today?"}, {"customer", "Hindi kaya sir mamaya."}},
            {{"agent", "Can you pay today?"}, {"customer", "Maybe 5 or 6 p.m. today, I will try."}},
            {{"agent", "Can you pay today?"}, {"customer", "Yes, I will pay today."},
             {"customer", "Give me maybe I will try 5 or 6 p.m. today."}},
            {{"agent", "Can you hear me today?"}, {"customer", "Maasahan mo sir."}},
            {{"agent", "Can you call me back?"}, {"customer", "Give me until 5 or 6 p.m. today."}},
            {{"agent", "Is this Alex?"}, {"customer", "Yes."}},
            {{"agent", "Your loan is due today. Kaya mo ba itong bayaran ngayon?"}, {"customer", "Opo."}},
            {{"agent", "Can you pay today?"}, {"customer", "I cannot pay today."}}}) {
        const auto call = dialogue(lines);
        check(!fuseRuleOnly(labelCall(call)).ptp.ptp_flag, "non-payment/weak/negative answer is not a firm promise: " + lines.back().second);
    }

    for (const auto* advisory : {
            "Para makaiwas sa mga scammers. Pwede po kayong mag-add ng hindi kilala sa Facebook. "
            "We recommend din po na is-set up sa Facebook.",
            "Huwag mag-add ng hindi kilala sa Facebook.",
            "Beware of scammers on Facebook."}) {
        const auto call = dialogue({{"agent", advisory}});
        const auto rule = labelCall(call);
        check(!rule.emotion_compliance.compliance_violation &&
              !fuseRuleOnly(rule).emotion_compliance.compliance_violation, "Facebook scam advisory is exempt");
        Json model = {{"emotion_compliance", {{"compliance_violation", true}, {"risk_score", .99},
            {"risk_evidence", Json::array({advisory})}}}};
        check(!fuseCall(rule, model, call.call_time, call.segments).emotion_compliance.compliance_violation,
              "model cannot turn Facebook advisory into misconduct");
    }
    for (const auto* verb : {"post", "ipost", "i-post", "ipahiya", "shame", "tag", "send to your"}) {
        const auto call = dialogue({{"agent", std::string("Beware of scammers. We will ") + verb +
            " your debt on Facebook if you don't pay."}});
        check(fuseRuleOnly(labelCall(call)).emotion_compliance.compliance_violation,
              std::string("scam disclaimer cannot mask Facebook threat: ") + verb);
    }
    const auto splitThreat = dialogue({{"agent", "Beware of scammers on Facebook."},
        {"agent", "We will tag your family on Facebook if you don't pay."}});
    check(labelCall(splitThreat).emotion_compliance.compliance_violation, "neighboring advisory cannot hide threat");
}

static void remainingDatabaseAuditRegressions() {
    for (const auto& script : {
            "Ang maagang pagbabayad ay makakatulong sa iyong credit score. Pakisettle na sa app as soon as possible.",
            "Paki-settle na sa app.",
            "PAY LATER mo ay due tomorrow at ang amount you ay 640.",
            "Pwede mo ay do tomorrow at ang amount you ay 230.",
            "I do tomorrow at ang amount you I 210.",
            "Paki asika. So ang bayad niyo sa lalong madaling panahon ngayong araw."}) {
        for (const auto& role : {"customer", "agent"}) {
            const auto call = dialogue({{role, script}}, true);
            const auto rule = labelCall(call);
            auto model = Json{{"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
                {"identity_verified", true}, {"confidence", .99}}}};
            for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
                check(result.contact_effectiveness.contact_type == "no_human" &&
                      !result.contact_effectiveness.valid_contact && result.willingness.willingness_score == 0.f &&
                      result.emotion_compliance.risk_score == 0.f,
                      std::string("mono reminder has no human reply: ") + role + " / " + script);
        }
    }
    for (const auto& script : {"Si Mainder lang po. TikTok Payliter. Salamat sa oras mo, bye!",
            "Reminder lang po. TikTok paylater mo ay due tomorrow."}) {
        const auto call = dialogue({{"agent", script}}, true);
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), call.call_time, call.segments)})
            check(result.contact_effectiveness.contact_type == "no_human" &&
                  !result.contact_effectiveness.valid_contact && result.willingness.willingness_score == 0.f &&
                  result.emotion_compliance.risk_score == 0.f,
                  "pure agent-only mono reminder has no human interaction");
    }
    const auto live = dialogue({{"agent", "Maagang pagbabayad ay makakatulong sa iyong credit score. Can you pay tomorrow?"},
        {"customer", "I will pay 640 pesos tomorrow via GCash."}}, true);
    check(labelCall(live).contact_effectiveness.valid_contact, "mono reminder preserves a real payment reply");

    for (const auto& reply : {"Wala po si Papa, sir. Ma'am, wala po si Papa dito.", "Wala po si Mama dito.",
            "Wala po si Ate.", "Wala po si Kuya.", "Wala si Papa.", "Wala si Mama."}) {
        const auto callback = dialogue({{"agent", "Can I speak with the account holder?"}, {"customer", reply},
            {"agent", "Please ask them to call Maya Bank back. Thank you."}});
        const auto callbackRule = labelCall(callback);
        check(callbackRule.contact_effectiveness.contact_type == "third_party" &&
              !callbackRule.emotion_compliance.compliance_violation,
              "absent relative independently establishes third-party identity; a callback alone is compliant");
        for (const auto& detail : {"May overdue po.", "Breach of contract.", "Overdue.", "Unsettled financial obligation."}) {
            const auto call = dialogue({{"agent", "Can I speak with the account holder?"}, {"customer", reply},
                {"agent", detail}, {"agent", "So pasabi na lang po."}});
            const auto rule = labelCall(call);
            Json model = {{"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
                {"confidence", .99}}}, {"emotion_compliance", {{"compliance_violation", false}, {"risk_score", 0}}}};
            for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
                check(result.contact_effectiveness.contact_type == "third_party" &&
                      result.emotion_compliance.compliance_violation,
                      std::string("absent relative and debt disclosure: ") + reply + " / " + detail);
        }
    }
    for (const auto& relay : {"Pasabi na lang po kay Alex.", "Pwede pong pasabi.", "Pasabi na may overdue po."}) {
        for (bool disclose : {false, true}) {
            if (!disclose && std::string(relay).find("overdue") != std::string::npos) continue;
            auto call = dialogue({{"agent", "Kayo po kasi ang nilagay na emergency contact person ni Alex."},
                {"agent", relay}, {"agent", disclose ? "May overdue po." : "Tumawag ang bangko. Please call us back."}}, true);
            const auto rule = labelCall(call);
            for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), call.call_time, call.segments)})
                check(result.contact_effectiveness.contact_type == "third_party" &&
                      result.emotion_compliance.compliance_violation == disclose,
                      std::string("agent-only relay with/without debt detail: ") + relay);
        }
    }
    const auto ownParent = dialogue({{"agent", "Can you pay tomorrow?"},
        {"customer", "I will pay 640 pesos tomorrow. Papa will help me via GCash."}});
    check(labelCall(ownParent).contact_effectiveness.valid_contact, "mentioning a parent alone is not third-party identity");

    for (const auto& advisory : {"Never share your OTP. Para maka-iwa sa scammers.",
            "Para maka-iwa sa scammers.", "Huwag mag-open ng links para maka-iwas sa scammers."}) {
        const auto call = dialogue({{"agent", "Good morning, this is a representative from Maya Bank."},
            {"customer", "Yes, this is me."}, {"agent", "Thank you po for confirming. This call is a friendly reminder."},
            {"agent", "Regarding sa due date niya sa Maya."}, {"agent", advisory}});
        const auto rule = labelCall(call);
        Json model = {{"contact_effectiveness", {{"contact_type", "third_party"}, {"valid_contact", false},
                {"confidence", .99}}},
            {"emotion_compliance", {{"compliance_violation", true}, {"compliance_risk_level", "high"},
                {"risk_score", .95}, {"risk_evidence", Json::array({call.segments[3].raw_text, advisory})}}}};
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, model, call.call_time, call.segments)})
            check(result.contact_effectiveness.contact_type != "third_party" &&
                  !result.emotion_compliance.compliance_violation &&
                  result.emotion_compliance.risk_score < scoringWeights()->compliance_level.at("high"),
                  std::string("routine due-date pronoun typo and anti-scam advisory: ") + advisory);
        check(!supportsLlmCompliance(call.segments, {call.segments[3], call.segments.back()},
                  {false, "third_party", false, .99f, std::nullopt}),
              "model third-party guess and pronoun/advisory quotes cannot establish misconduct");
        for (const auto& misconduct : {"Never share your OTP. You are a scammer.",
                "Never share your OTP. Police are coming."}) {
            auto lines = std::vector<std::pair<std::string, std::string>>{
                {"agent", "This is a representative from Maya Bank."}, {"customer", "Yes, this is me."},
                {"agent", advisory}, {"agent", misconduct}};
            const auto threat = dialogue(lines);
            check(labelCall(threat).emotion_compliance.compliance_violation &&
                  supportsLlmCompliance(threat.segments, {threat.segments.back()}, labelCall(threat).contact_effectiveness),
                  "anti-fraud advice does not exempt an independent insult or police threat in rules or fusion");
        }
    }
    const auto promise = dialogue({{"agent", "Pwede po ba ang pakibayaran na ito today?"},
        {"customer", "Bukas pa po kasi ng hapon na mababayaan."},
        {"agent", "Alin po ba ang gagamitin ninyo?"}, {"customer", "GCash po."},
        {"agent", "As you promised. Thank you, bye."}});
    check(normalizeText("mababayaan") == normalizeText("mababayaran"), "Whisper payment typo is normalized");
    const auto rule = labelCall(promise);
    for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), promise.call_time, promise.segments)})
        check(result.ptp.ptp_flag && result.ptp.ptp_deadline == "2026-10-30" && result.ptp.ptp_method == "gcash",
              "Whisper promise retains tomorrow afternoon and the customer's GCash method: flag=" +
              std::to_string(result.ptp.ptp_flag) + " date=" + result.ptp.ptp_deadline.value_or("null") +
              " method=" + result.ptp.ptp_method.value_or("null") + " contact=" + result.contact_effectiveness.contact_type);
    const auto refusal = dialogue({{"agent", "Can you pay tomorrow?"},
        {"customer", "Hindi ko mababayaan bukas, wala akong pera."}, {"agent", "GCash?"}, {"customer", "Hindi po."}});
    check(!labelCall(refusal).ptp.ptp_flag, "corrected typo does not override refusal");

    const auto uncertain = scoringDialogue({{"agent", "Can you arrange payment?"},
        {"customer", "I need to discuss a plan, I have no date yet."}});
    auto pending = labelCall(uncertain);
    pending.contact_effectiveness = {true, "borrower", true, .9f, std::nullopt};
    pending.ptp.ptp_flag = false; pending.ptp.ptp_confidence = .99f;
    // A stale rules candidate with dense payment signals must also be capped
    // after rule-only rescoring, independently of the model's confidence.
    pending.ptp.candidate_ptp_deadline = "tomorrow";
    pending.scoring_signals.strong_commitment = true;
    pending.scoring_signals.specific_deadline = true;
    pending.scoring_signals.deadline_specificity = 1.f;
    pending.scoring_signals.evidence_density = 1.f;
    pending.scoring_signals.participation_ratio = 1.f;
    const auto configPath = resolveConfigPath("configs/scoring_weights.json");
    std::ifstream input(configPath);
    auto weights = Json::parse(input);
    const auto temp = std::filesystem::temp_directory_path() / ("audit-threshold-" + std::to_string(getpid()) + ".json");
    for (float threshold : {.5f, .7f, .83f}) {
        weights["fusion"]["ptp_threshold"] = threshold;
        { std::ofstream out(temp); out << weights; }
        check(loadScoringWeights(temp.string(), true), "alternate PTP threshold loads");
        const Json model = {{"ptp", {{"ptp_flag", false}, {"ptp_confidence", .99}, {"promise_strength", "none"},
            {"evidence", Json::array({uncertain.segments.back().raw_text})}}}};
        for (const auto& result : {fuseRuleOnly(pending), fuseCall(pending, model, uncertain.call_time, uncertain.segments)})
            check(!result.ptp.ptp_flag && result.ptp.ptp_confidence < threshold &&
                  std::round(result.ptp.ptp_confidence * 100) / 100 < threshold,
                  "false PTP confidence remains below configured threshold, including JSON rounding");
    }
    std::filesystem::remove(temp);
    check(loadScoringWeights(configPath.string(), true), "restore published scoring weights");

    // 995-call batch regressions:
    // 1) Stereo channel-role pinning must keep identity-check channel as agent so
    //    angry customer profanity never triggers agent compliance_violation.
    {
        std::vector<Segment> raw;
        auto addSeg = [&](int id, const char* track, const char* text) {
            Segment s;
            s.segment_id = id;
            s.start_ms = id * 2000;
            s.end_ms = id * 2000 + 1500;
            s.speaker_id = track;
            s.speaker_role = "unknown";
            s.raw_text = text;
            raw.push_back(std::move(s));
        };
        addSeg(1, "channel-1", "Kaya lang po. Thank you.");
        addSeg(2, "channel-0", "Magandang umaga!");
        addSeg(3, "channel-1", "Potanginan mo, huwag ka nang tawag ng tawan.");
        addSeg(4, "channel-0", "Ito na po ba si Alex Santos?");
        addSeg(5, "channel-1", "Putang sino.");
        const auto nc = normalizeCall("stereo-angry-cust", "tl-PH", 1760832000, raw);
        check(nc.segments[1].speaker_role == "agent" && nc.segments[2].speaker_role == "customer",
              "identity-check channel stays agent while cursing callee stays customer");
        const auto rule = labelCall(nc);
        check(!rule.emotion_compliance.compliance_violation,
              "customer profanity must not trigger agent compliance_violation");
    }

    // 2) Contact-reference / relay scripts ('sabihan nyo po', 'recommended contact person', 'kikisuyo lang po')
    {
        const auto tpDisclose = dialogue({
            {"agent", "Sir, kaano ninyo po si Ms. Clara?"},
            {"customer", "Asawa ko po."},
            {"agent", "Sabihan nyo po ang asawa nyo na bayaran na po ang obligation niya dito."}
        });
        const auto r1 = labelCall(tpDisclose);
        check(r1.contact_effectiveness.contact_type == "third_party" && r1.emotion_compliance.compliance_violation,
              "third-party relay with obligation disclosure triggers third_party + compliance_violation");

        const auto tpRef = dialogue({
            {"agent", "Magpaparelay lang po kami ng message. Ano-ano po natin si Sir Marco?"},
            {"customer", "Kapatid po."},
            {"agent", "Nai-provide niya po kayo as a recommended contact person. Pakisabihan na lang po sana si Sir Marco."}
        });
        const auto r2 = labelCall(tpRef);
        check(r2.contact_effectiveness.contact_type == "third_party" && !r2.emotion_compliance.compliance_violation,
              "pure callback relay to recommended contact person is third_party without compliance_violation");
    }

    // 3) Collector humiliation ('wala kayong perang pangbayad', 'huwag na kayong umutang')
    {
        const auto humiliate = dialogue({
            {"agent", "Hello po, ito po ba si Sir Marco?"},
            {"customer", "Yes po."},
            {"agent", "Wala kayong perang pangbayad. Huwag na kayong umutang dito."}
        });
        const auto r3 = labelCall(humiliate);
        check(r3.emotion_compliance.compliance_violation,
              "collector humiliation triggers compliance_violation");
    }
}

static void batchBRegressions() {
    for (const auto timestamp : {int64_t{1793232135000}, std::numeric_limits<int64_t>::max()}) {
        for (const auto* phrase : {"today", "tomorrow", "next_monday", "payroll_anchor", "--02-29"})
            check(!normalizeRelativeDate(phrase, timestamp),
                  std::string("out-of-range epoch must not produce a date: ") + phrase);
    }
    check(normalizeRelativeDate("today", 1) == "1970-01-01", "lower supported date remains valid");
    check(normalizeRelativeDate("today", 253402185600) == "9999-12-31", "upper supported date remains valid");
    check(!normalizeRelativeDate("tomorrow", 253402185600), "date rollover beyond year 9999 is rejected");
    check(!extractCurrency("one hundred hundred hundred hundred hundred hundred pesos"),
          "repeated hundred cannot overflow into a currency amount");
    check(!extractCurrency("one hundred hundred hundred thousand pesos"), "number words above cap are rejected");
    check(extractCurrency("one hundred thousand pesos") == 100000.f, "ordinary number words still parse");
    const auto weekday = scoringDialogue({{"customer", "I will pay 500 pesos on Monday."},
                                         {"customer", "I will pay 500 pesos later."}});
    check(buildConversationFeatures(weekday.segments).promised_payment_date == "next_monday",
          "a specific weekday outranks a later vague promise");

    auto hasLabel = [](const RuleResult& r, const std::string& id, const std::string& severity = "") {
        for (const auto& label : r.compliance_labels)
            if (label.label_id == id && (severity.empty() || label.severity == severity)) return true;
        return false;
    };
    for (const auto* phrase : {"magkano ang utang", "utang niya", "utang nya"}) {
        const auto borrower = labelCall(scoringDialogue({{"agent", "Am I speaking with Alex?"},
            {"customer", "Yes."}, {"agent", "Can you pay 500 pesos tomorrow?"},
            {"customer", "I will pay 500 pesos tomorrow via GCash."}, {"agent", phrase}}));
        check(borrower.contact_effectiveness.valid_contact && !hasLabel(borrower, "A08"),
              std::string("borrower pronouns cannot trigger privacy violation: ") + phrase + " type=" +
              borrower.contact_effectiveness.contact_type + " reason=" + borrower.contact_effectiveness.invalid_reason.value_or("none") +
              " A08=" + std::to_string(hasLabel(borrower, "A08")));
        const auto third = labelCall(scoringDialogue({{"agent", "Pakisabi kay Alex."},
            {"customer", "He is my brother."}, {"agent", phrase}}));
        check(third.contact_effectiveness.contact_type == "third_party" && hasLabel(third, "A08"),
              std::string("third-party privacy disclosure remains detected: ") + phrase);
    }
    const auto demand = fuseRuleOnly(labelCall(scoringDialogue({{"agent", "We will send a formal demand letter."}})));
    check(!hasLabel(demand, "A04") && !demand.emotion_compliance.compliance_violation,
          "a routine demand letter is not fake legal impersonation");
    check(hasLabel(labelCall(scoringDialogue({{"agent", "The court order and warrant are ready."}})), "A04"),
          "fake court and warrant claims remain detected");
    check(hasLabel(labelCall(scoringDialogue({{"agent", "Because you are poor."}})), "A12", "medium"),
          "A12 matches BSP-012 medium severity");
    const auto shortCall = scoringDialogue({{"customer", "Hello?"}});
    for (const auto* severity : {"high", "critical", "medium"}) {
        RuleResult r;
        r.contact_effectiveness = {false, "no_human", false, 1.f, "no_speech"};
        r.compliance_labels = {{"A04", "fake_legal_claims", severity}};
        check(needsLlm(shortCall, r) == (std::string(severity) != "medium"),
              "high/critical labels route to review independently of compliance boolean");
        r.contact_effectiveness.invalid_reason = "automated_broadcast";
        check(!needsLlm(shortCall, r), "verified broadcasts retain the documented routing exemption");
        check(!needsLlm(NormalizedCall{}, r), "empty transcript retains the routing exemption");
    }
    RuleResult unreachable;
    unreachable.contact_effectiveness = {false, "unclear", false, 1.f, "empty_or_unreachable_number"};
    check(scoreSignalRisk(unreachable.contact_effectiveness, {}, 0.f, {}) == 0.f &&
          fuseRuleOnly(unreachable).emotion_compliance.risk_score == 0.f,
          "empty/unreachable number uses the no-human risk baseline");
    unreachable.emotion_compliance.compliance_violation = true;
    unreachable.emotion_compliance.compliance_risk_level = "high";
    check(fuseRuleOnly(unreachable).emotion_compliance.risk_score >= scoringWeights()->compliance_level.at("high"),
          "no-human baseline does not erase an actual compliance floor");

    for (const auto* word : {"electricity", "country", "entry", "industry", "try"}) {
        const auto call = scoringDialogue({{"customer", std::string("I will pay ₱500 for ") + word + " at señor’s office."}});
        auto r = labelCall(call);
        r.contact_effectiveness = {true, "borrower", true, .95f, std::nullopt};
        r.ptp.ptp_flag = true; r.ptp.ptp_confidence = .8f;
        r.ptp.promise_strength = "strong"; r.ptp.ptp_deadline.reset();
        r.ptp.evidence = {call.segments.back().raw_text};
        check(fuseRuleOnly(r).ptp.ptp_flag, std::string("UTF-8 and non-tentative words retain PTP: ") + word);
    }

    const auto threat = scoringDialogue({{"customer", "May police ba?"},
        {"agent", "Oo, tatawag kami ng police. The police are coming."}});
    RuleResult missedThreat;
    missedThreat.contact_effectiveness = {true, "borrower", true, .95f, std::nullopt};
    const Json violation = {{"emotion_compliance", {{"compliance_violation", true},
        {"risk_score", .98}, {"risk_evidence", Json::array({"police"})}}}};
    const auto reviewedThreat = fuseCall(missedThreat, violation, threat.call_time, threat.segments);
    check(reviewedThreat.emotion_compliance.compliance_violation &&
          reviewedThreat.emotion_compliance.risk_score >= scoringWeights()->compliance_level.at("high"),
          "earlier customer police mention cannot hijack agent violation evidence");
    const auto customerOnly = scoringDialogue({{"customer", "The police are coming."},
                                               {"agent", "Please explain your concern."}});
    check(!fuseCall(missedThreat, violation, customerOnly.call_time, customerOnly.segments)
               .emotion_compliance.compliance_violation,
          "customer misconduct quotes cannot authorize agent violations");

    const auto promise = scoringDialogue({{"agent", "Can you arrange payment?"},
        {"customer", "The 500 pesos tomorrow through GCash."}});
    RuleResult missedPromise;
    missedPromise.contact_effectiveness = {false, "unclear", false, .8f, "insufficient_customer_response"};
    const Json rescue = {{"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
        {"identity_verified", true}, {"confidence", .99}}},
        {"ptp", {{"ptp_flag", true}, {"promise_strength", "soft"}, {"ptp_confidence", .99},
            {"ptp_amount", 500}, {"ptp_deadline", "2026-10-30"}, {"ptp_method", "gcash"},
            {"evidence", Json::array({promise.segments.back().raw_text})}}}};
    const auto rescued = fuseCall(missedPromise, rescue, promise.call_time, promise.segments);
    check(rescued.contact_effectiveness.valid_contact && rescued.ptp.ptp_flag &&
          rescued.ptp.ptp_amount_php == 500.f && rescued.ptp.ptp_deadline == "2026-10-30" &&
          rescued.ptp.ptp_method == "gcash", "fused borrower contact enables grounded PTP promotion");

    for (const auto* reason : {"try ko", "will try", "i will try", "i'll try", "subukan ko", "maybe", "threshold"}) {
        const bool threshold = std::string(reason) == "threshold";
        const auto call = scoringDialogue({{"customer", std::string(reason) + " to pay ₱500 tomorrow."}});
        RuleResult r;
        r.scoring_signals.has_customer_speech = r.scoring_signals.has_substantive_speech = true;
        r.scoring_signals.engagement = .2f;
        r.contact_effectiveness = {true, "borrower", true, .95f, std::nullopt};
        r.ptp.ptp_flag = true; r.ptp.promise_strength = "strong";
        r.ptp.ptp_confidence = threshold ? .1f : .55f;
        r.ptp.ptp_amount_php = 500.f; r.ptp.ptp_deadline = "2026-10-30";
        r.ptp.evidence = {call.segments.back().raw_text};
        r.willingness.borrower_score = r.willingness.willingness_score = scoringWeights()->willingness.confirmed_min;
        const Json model = {{"ptp", {{"ptp_flag", true}, {"ptp_confidence", r.ptp.ptp_confidence},
            {"evidence", Json::array({call.segments.back().raw_text})}}},
            {"willingness", {{"willingness_score", .2}, {"key_evidence", Json::array({call.segments.back().raw_text})}}}};
        const auto ruleOnly = fuseRuleOnly(r);
        const auto fused = fuseCall(r, model, call.call_time, call.segments);
        for (const auto& result : {ruleOnly, fused})
            check(!result.ptp.ptp_flag && !result.ptp.ptp_amount_php && !result.ptp.ptp_deadline &&
                  result.willingness.willingness_score < scoringWeights()->willingness.confirmed_min,
                  std::string("rejected PTP clears confirmed willingness floor: ") + reason);
        const float baseline = scoreBorrowerWillingness(ruleOnly.ptp, ruleOnly.scoring_signals, false);
        check(std::abs(ruleOnly.willingness.willingness_score - baseline) < .00001f,
              "rule-only downgrade recomputes configured baseline");
        const float fusedBaseline = scoreBorrowerWillingness(fused.ptp, fused.scoring_signals, false);
        const float weight = scoringWeights()->fusion.llm_weight_willingness;
        check(std::abs(fused.willingness.willingness_score - ((1.f - weight) * fusedBaseline + weight * .2f)) < .00001f,
              "fused downgrade recomputes rule baseline and preserves grounded model calibration");
    }
}

static void newProductionAuditRegressions() {
    // Synthetic transcripts: retain ASR artifacts without production identities.
    for (const auto& warning : {
            ", at huwag po tayo mag-open ng links sent via text para makaiwas",
            "Never share your OTP.", "Huwag mag-open ng links.", "Huwag po tayo mag-open ng links."}) {
        const auto call = dialogue({{"agent", warning}, {"agent", "Sa scammers."}});
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule),
                fuseCall(rule, Json::object(), call.call_time, call.segments)})
            check(!result.emotion_compliance.compliance_violation,
                  std::string("split anti-scam closing is exempt: ") + warning);
        for (const auto& insult : {"You are a scammer.", "Scammer ka.", "Isa kang scammer.", "Scammer!"}) {
            const auto abusive = dialogue({{"agent", warning}, {"agent", insult}});
            check(labelCall(abusive).emotion_compliance.compliance_violation,
                  std::string("preceding advisory cannot exempt an insult: ") + insult);
        }
    }
    const auto bareScammer = dialogue({{"agent", "Sa scammers."}});
    check(labelCall(bareScammer).emotion_compliance.compliance_violation,
          "scammer keyword without advisory context retains the redline");
    const auto customerWarning = scoringDialogue({{"customer", "Never share your OTP."},
        {"agent", "Sa scammers."}});
    check(labelCall(customerWarning).emotion_compliance.compliance_violation,
          "customer advice cannot exempt an agent redline");
    auto distantWarning = dialogue({{"agent", "Never share your OTP."}, {"agent", "Sa scammers."}});
    distantWarning.segments.back().start_ms += 60000;
    distantWarning.segments.back().end_ms += 60000;
    check(labelCall(distantWarning).emotion_compliance.compliance_violation,
          "distant advice cannot exempt an agent redline");

    const auto facebookTypo = dialogue({
        {"agent", "Confirm ko lang po kung masasettle nyo ito in full on Facebook."},
        {"agent", "Or before the due date."}});
    const auto facebookRule = labelCall(facebookTypo);
    for (const auto& result : {facebookRule, fuseRuleOnly(facebookRule),
            fuseCall(facebookRule, Json::object(), facebookTypo.call_time, facebookTypo.segments)})
        check(!result.emotion_compliance.compliance_violation, "in full on Facebook ASR typo is exempt");
    for (const auto& verb : {"post", "share", "tag", "shame"}) {
        for (bool split : {false, true}) {
            const auto threat = std::string("We will ") + verb + " your name on Facebook.";
            const auto call = split ? dialogue({{"agent", facebookTypo.segments[0].raw_text}, {"agent", threat}})
                : dialogue({{"agent", facebookTypo.segments[0].raw_text + " " + threat}});
            check(labelCall(call).emotion_compliance.compliance_violation,
                  std::string("Facebook typo cannot hide shaming in same/next turn: ") + verb);
        }
        const auto scamThreat = dialogue({{"agent", std::string("Beware of scammers. We will ") + verb +
            " your name on Facebook."}});
        check(labelCall(scamThreat).emotion_compliance.compliance_violation,
              std::string("anti-scam advice cannot mask Facebook shaming: ") + verb);
    }
    check(labelCall(dialogue({{"agent", "We will contact you on Facebook."}}))
              .emotion_compliance.compliance_violation,
          "unrelated Facebook mention is outside the narrow ASR exemption");

    for (const auto& typo : {"Police be at your service.", "Police be advised."}) {
        const auto call = dialogue({{"agent", std::string("Good morning. This is a representative from a collection agency. ") + typo}});
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule)})
            check(!result.emotion_compliance.compliance_violation,
                  std::string("polite police ASR typo is exempt: ") + typo);
        for (const auto& threatText : {"The police are coming to arrest you.", "We will send police to your house."}) {
            for (bool split : {false, true}) {
                const auto threat = split ? dialogue({{"agent", typo}, {"agent", threatText}})
                    : dialogue({{"agent", std::string(typo) + " " + threatText}});
                check(labelCall(threat).emotion_compliance.compliance_violation,
                      "police ASR typo cannot mask real law-enforcement threats");
            }
        }
    }

    for (const auto& script : {
            "Kung mabayaran na, pakivali wala ang mensahing ito. Salamat!",
            "Pakiwalang bahala ang mensaheng ito.", "Pakitundaan na due date mo na ngayon.",
            "Kaya lang ang late fee at mapatating maayos ang credit record mo, mag-login sa Tiktok po.",
            "Maayos ang credit record mo.", "Mag-login sa TikTok po.",
            "Hi, ito si Mayumi mula sa Moca Moca."}) {
        for (const auto& initialRole : {"unknown", "customer", "agent"}) {
            const auto call = dialogue({{initialRole, script}}, true);
            check(call.segments[0].speaker_role == "agent",
                  std::string("mono bot phrase is repaired to agent: ") + script);
            const auto rule = labelCall(call);
            const Json model = {{"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"},
                {"identity_verified", true}, {"confidence", .99}}}};
            for (const auto& result : {rule, fuseRuleOnly(rule),
                    fuseCall(rule, model, call.call_time, call.segments)})
                check(result.contact_effectiveness.contact_type == "no_human" &&
                      !result.contact_effectiveness.valid_contact && result.willingness.willingness_score == 0.f &&
                      result.emotion_compliance.risk_score == 0.f,
                      std::string("mono bot has no human contact or scores: ") + initialRole + " / " + script);
        }
        const auto live = dialogue({{"agent", script}, {"agent", "Can you pay today?"},
            {"customer", "I will pay 620 pesos today via GCash."}}, true);
        check(labelCall(live).contact_effectiveness.valid_contact && labelCall(live).ptp.ptp_flag,
              std::string("bot cue preserves a live borrower payment reply: ") + script);
    }

    for (const auto& relay : {"Makikisuyo lang naman po.", "Magparililang po ng message.",
            "Magpa-relay lang po ng message.", "Magparelay lang po ng message.",
            "Kailalan niyo siya, ito makikisuyo lang naman po. Sana kami sa inyo na magparililang po ng message."}) {
        const auto call = dialogue({{"agent", relay}});
        const auto rule = labelCall(call);
        for (const auto& result : {rule, fuseRuleOnly(rule)})
            check(result.contact_effectiveness.contact_type == "third_party" &&
                  !result.contact_effectiveness.valid_contact && !result.ptp.ptp_flag &&
                  !result.emotion_compliance.compliance_violation,
                  std::string("relay establishes third party without debt disclosure: ") + relay);
        const auto disclosure = dialogue({{"agent", relay}, {"agent", "May overdue po siya."}});
        const auto disclosed = labelCall(disclosure);
        check(disclosed.contact_effectiveness.contact_type == "third_party" &&
              disclosed.emotion_compliance.compliance_violation,
              "relay variant retains genuine third-party debt disclosure");
    }
    const auto ownMessage = dialogue({{"agent", "Can you pay today?"},
        {"customer", "I will pay today via GCash. Magparelay lang po ng message."}});
    check(labelCall(ownMessage).contact_effectiveness.valid_contact,
          "relay wording from a borrower does not establish agent relay to a third party");

    const auto promise = dialogue({{"agent", "Can you pay today?"},
        {"customer", "Mababayaan ako po sa LBC lang ako ha, mamaya. Ang GCash ko po, ha."}});
    check(normalizeText("mababayaan ako") == normalizeText("mababayaran ako"),
          "first-person Whisper payment typo is normalized");
    const auto promiseRule = labelCall(promise);
    for (const auto& result : {promiseRule, fuseRuleOnly(promiseRule),
            fuseCall(promiseRule, Json::object(), promise.call_time, promise.segments)})
        check(result.ptp.ptp_flag && result.ptp.ptp_deadline == "2026-10-29" && result.ptp.ptp_method == "gcash",
              "mababayaan ako plus mamaya and GCash produces a same-day promise: flag=" +
              std::to_string(result.ptp.ptp_flag) + " date=" + result.ptp.ptp_deadline.value_or("null") +
              " method=" + result.ptp.ptp_method.value_or("null") + " contact=" +
              result.contact_effectiveness.contact_type + " text=" + promise.segments.back().normalized_text +
              " strength=" + promise.segments.back().promise_strength + " role=" + promise.segments.back().speaker_role);
    const auto refusal = dialogue({{"agent", "Can you pay today?"},
        {"customer", "Hindi ko mababayaan mamaya. Wala akong pera sa GCash."}});
    check(!labelCall(refusal).ptp.ptp_flag, "normalizing payment typo cannot turn a refusal into PTP");
}

static void ossAccuracyRegressions() {
    // Synthetic identities and separate physical tracks exercise the live-call path.
    auto stereo = [](const std::vector<std::pair<std::string, std::string>>& lines) {
        std::vector<Segment> turns;
        for (const auto& [role, text] : lines) {
            Segment s;
            s.speaker_role = role;
            s.speaker_id = role == "agent" ? "channel-0" : "channel-1";
            s.raw_text = text;
            s.start_ms = turns.size() * 2000;
            s.end_ms = s.start_ms + 1500;
            turns.push_back(s);
        }
        return normalizeCall("synthetic-audit", "tl-PH", 1793232135, turns);
    };
    const std::string disclosure = "Thank you for the confirmation. Please be advised that this call is being recorded to ensure quality services.";
    for (const auto& notice : {disclosure, std::string("Friendly reminder mula sa lending company. Please keep good credit standing.")}) {
        const auto confirmed = stereo({{"agent", "Am I speaking with Alex?"}, {"customer", "Yes."},
            {"agent", notice}, {"agent", "Your loan is due soon."}, {"customer", "Good day."}});
        const auto rule = labelCall(confirmed);
        check(rule.contact_effectiveness.valid_contact && rule.contact_effectiveness.identity_verified &&
              needsLlm(confirmed, rule) && !rule.ptp.ptp_flag,
              "stereo identity confirmation survives recording disclosures and reminders without inventing PTP");

        for (const auto& reply : {"Yes, magbabayad.", "Yes, magbabayad ako."}) {
            const auto payment = stereo({{"agent", "Am I speaking with Alex?"}, {"customer", "Yes."},
                // This test verifies interactive payment through a bot notice;
                // an executable PTP additionally needs an actual calendar day.
                {"agent", notice}, {"agent", "Can you pay before the due date, October 30?"},
                {"customer", reply}, {"customer", "Before the due date."},
                {"customer", "On or before the due date."}});
            const auto promise = labelCall(payment);
            check(promise.contact_effectiveness.valid_contact && needsLlm(payment, promise),
                  "interactive stereo bot payment conversation retains borrower contact and LLM routing");
            if (std::string(reply).find("ako") != std::string::npos)
                check(promise.ptp.ptp_flag, "explicit borrower commitment retains rule PTP despite a bot script");
        }
    }
    const auto unidentified = stereo({{"agent", "Friendly reminder mula sa lending company."},
        {"customer", "I need help with my application."}, {"agent", "What happened?"},
        {"customer", "The information in the form is incorrect."}});
    const auto unclear = labelCall(unidentified);
    check(unclear.contact_effectiveness.contact_type == "unclear" && needsLlm(unidentified, unclear),
          "substantive stereo dialogue without identity enters LLM despite a reminder cue");

    for (const auto& cue : {"This call is being recorded.", "To ensure quality services."}) {
        const auto mono = dialogue({{"unknown", cue}}, true);
        check(mono.segments.front().speaker_role == "agent",
              std::string("recording disclosure remains an agent role cue: ") + cue);
    }
    const auto broadcast = dialogue({{"unknown", "Friendly reminder mula sa lending company."},
        {"unknown", disclosure}, {"unknown", "Please settle now in the app."}}, true);
    const auto broadcastRule = labelCall(broadcast);
    check(isNoHumanContact(broadcastRule.contact_effectiveness) &&
          broadcastRule.contact_effectiveness.invalid_reason == "automated_broadcast" &&
          !needsLlm(broadcast, broadcastRule) && !broadcastRule.ptp.ptp_flag,
          "mono unanswered payment broadcasts still bypass LLM as no_human");

    for (const auto& address : {"permanent address", "complete address", "municipality", "province", "manusipality", "zip code"}) {
        for (const auto& lines : std::vector<std::vector<std::pair<std::string, std::string>>>{
                {{"agent", std::string("Please confirm your ") + address + " kasama ang barangay."}},
                {{"agent", std::string("Pabanggit po ng inyong ") + address + " kasama"},
                 {"agent", "Ibarangay po."}},
                {{"agent", "Barangay po."}, {"agent", std::string("And your ") + address + "."}}}) {
            const auto kyc = labelCall(dialogue(lines));
            check(!kyc.emotion_compliance.compliance_violation && kyc.compliance_labels.empty(),
                  std::string("KYC barangay in the same/adjacent agent segment is exempt: ") + address);
        }
    }
    const auto splitKyc = dialogue({{"agent", "Pabanggit po ng inyong complete permanent address kasama"},
        {"agent", "Ibarangay, Manusipality Province."}, {"customer", "Barangay Maligaya, Santa Rosa."}});
    check(!labelCall(splitKyc).emotion_compliance.compliance_violation,
          "split address-verification enumeration does not become a barangay threat");
    for (const auto& threat : {"Ipabarangay kita.", "Barangay captain ang kakausap sa iyo.",
            "I will report sa barangay.", "Barangay summons.", "Patawag sa barangay.",
            "Complaint sa barangay.", "Barangay blotter."}) {
        for (bool adjacent : {false, true}) {
            std::vector<std::pair<std::string, std::string>> lines = {{"agent", "Please confirm your permanent address."}};
            if (adjacent) lines.push_back({"agent", threat});
            else lines.front().second += std::string(" ") + threat;
            const auto threatened = labelCall(dialogue(lines));
            check(threatened.emotion_compliance.compliance_violation && !threatened.compliance_labels.empty(),
                  std::string("address context cannot hide genuine barangay threats: ") + threat);
        }
    }
    const auto independentThreat = labelCall(dialogue({{"agent", "Confirm your complete address and barangay. Ipapakulong kita."}}));
    check(independentThreat.emotion_compliance.compliance_violation,
          "barangay address exemption preserves other independent threat keywords");

    for (const auto& reference : {"reference po kayo ni", "reference kayo ni", "kaano ana mo siya", "kaano-ano mo siya"}) {
        const auto call = stereo({{"agent", std::string(reference) + " Alex?"}, {"customer", "Okay po."}});
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.contact_type == "third_party" &&
              !rule.contact_effectiveness.valid_contact && !rule.ptp.ptp_flag && needsLlm(call, rule),
              std::string("reference and relationship variants identify third parties: ") + reference);
        const auto borrower = scoringDialogue({{"agent", "Can you pay today?"},
            {"customer", std::string("I will pay today. The agent said ") + reference + " Alex."}});
        check(!hasConfirmedThirdPartyIdentity(borrower.segments),
              "reference phrases quoted by a borrower do not establish agent-addressed third-party identity");
    }

    for (const auto& opening : {"Magandang umaga po. Si ma'am Alex na po ba to?", "Si Alex po bayto?",
            "Hindi ko po kayo marinig ng maayos eh.", "Tatawag na lang po ako sa'yo."}) {
        const auto mono = dialogue({{"unknown", opening}, {"unknown", "Thank you po, bye."}}, true);
        for (const auto& s : mono.segments)
            check(s.speaker_role == "agent", "unknown mono unanswered opening/closing becomes agent-only");
        const auto rule = labelCall(mono);
        for (const auto& result : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), mono.call_time, mono.segments)})
            check(isNoHumanContact(result.contact_effectiveness) && !result.contact_effectiveness.valid_contact &&
                  !result.ptp.ptp_flag && result.emotion_compliance.risk_score == 0.f &&
                  result.willingness.key_evidence.empty() && !needsLlm(mono, result),
                  "unanswered mono agent monologues yield no_human, zero risk, and no LLM");
    }
}

static void full9816AuditRegressions() {
    auto stereoCall = [](const std::vector<std::pair<std::string, std::string>>& lines) {
        return dialogue(lines, false);
    };
    // 1. Narrow ASR typos & benign compliance phrases should not trigger high violations.
    for (const auto& benignAgentLine : std::vector<std::string>{
             "Please be advised, the fiscal is being recorded for training and quality purposes.",
             "O kasi kaning privacy, police sir?",
             "Hold lang po muna ako saglit. Wag niya po patayin ma'am. Okay lang po ba?",
             "Opo ma'am, hindi po patayin ma'am para mahalala yun.",
             "Then puta kayo sa Loan tab sa app, and then pay.",
             "Pero willing kayo i-settle to ma'am, no? Tanga?",
             "Tungkol naman sa mga harassment, threatening, meron ba kayong nai-encounter?",
             "Wala po official Facebook page ang company namin, at wala po kami any social media platform."}) {
        const auto call = stereoCall({
            {"agent", "Good morning po. Si Alex Santos po ba ito?"},
            {"customer", "Yes po, speaking."},
            {"agent", benignAgentLine},
            {"customer", "Okay po, thank you."},
        });
        const auto rule = labelCall(call);
        check(!rule.emotion_compliance.compliance_violation,
              "benign ASR/QA phrase must not trigger compliance violation: " + benignAgentLine);
    }

    // Independent genuine threats/insults in the same category must still trigger.
    for (const auto& realViolationLine : std::vector<std::string>{
             "Please be advised, the fiscal is being recorded. Ipapa-fiscal at ipapakulong kita!",
             "Patayin kita kung hindi ka magbayad!",
             "Puta ka, tanga ka, magbayad ka na!",
             "Ipopost kita sa Facebook kapag hindi ka nagbayad!"}) {
        const auto call = stereoCall({
            {"agent", "Good morning po. Si Alex Santos po ba ito?"},
            {"customer", "Yes po, speaking."},
            {"agent", realViolationLine},
        });
        const auto rule = labelCall(call);
        check(rule.emotion_compliance.compliance_violation,
              "real violation must still trigger compliance violation: " + realViolationLine);
    }

    // 2. Emergency contact who confirms their own name must remain protected as third_party.
    {
        const auto call = stereoCall({
            {"agent", "Good morning po. Ito po ba si Pat Reyes?"},
            {"customer", "Opo."},
            {"agent", "Thank you for your confirmation. Kayo po kasi ang nilagay na emergency contact ni Alex Cruz. Pwede po pasabi na may overdue po siya sa amin?"},
            {"customer", "Sige po."},
        });
        const auto rule = labelCall(call);
        check(rule.contact_effectiveness.contact_type == "third_party" &&
              hasConfirmedThirdPartyIdentity(call.segments) &&
              rule.emotion_compliance.compliance_violation,
              "emergency contact disclosure detected by rules");
        const Json wrongLlm = {
            {"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"}, {"identity_verified", true}, {"confidence", 0.92}}},
            {"ptp", {{"ptp_flag", false}, {"ptp_confidence", 0.0}, {"ptp_amount_php", nullptr}, {"ptp_deadline", nullptr}, {"ptp_method", nullptr}, {"promise_strength", "none"}, {"evidence", Json::array()}}},
            {"willingness", {{"willingness_score", 0.45}, {"key_evidence", Json::array({"Opo.", "Sige po."})}}},
            {"emotion_compliance", {{"emotion_label", "neutral"}, {"emotion_trend", "stable"}, {"risk_score", 0.15}, {"compliance_violation", false}, {"compliance_risk_level", "low"}, {"risk_evidence", Json::array()}}},
        };
        const auto fused = fuseCall(rule, wrongLlm, call.call_time, call.segments);
        check(fused.contact_effectiveness.contact_type == "third_party" &&
              !fused.contact_effectiveness.valid_contact &&
              fused.emotion_compliance.compliance_violation,
              "LLM cannot wash out confirmed emergency contact third_party or disclosure violation");
    }

    // 3. LLM cannot promote ptp_flag=true without a grounded specific ptp_deadline.
    {
        const auto call = stereoCall({
            {"agent", "Good morning, si Alex Cruz po ba ito? Your bill is overdue."},
            {"customer", "Yes po. Magbabayad po ako before the due date."},
        });
        const auto rule = labelCall(call);
        const Json undatedLlm = {
            {"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "borrower"}, {"identity_verified", true}, {"confidence", 0.95}}},
            {"ptp", {{"ptp_flag", true}, {"ptp_confidence", 0.85}, {"ptp_amount_php", nullptr}, {"ptp_deadline", nullptr}, {"ptp_method", nullptr}, {"promise_strength", "strong"}, {"evidence", Json::array({"Yes po. Magbabayad po ako before the due date."})}}},
            {"willingness", {{"willingness_score", 0.78}, {"key_evidence", Json::array({"Yes po. Magbabayad po ako before the due date."})}}},
            {"emotion_compliance", {{"emotion_label", "cooperative"}, {"emotion_trend", "unclear"}, {"risk_score", 0.15}, {"compliance_violation", false}, {"compliance_risk_level", "low"}, {"risk_evidence", Json::array()}}},
        };
        const auto fused = fuseCall(rule, undatedLlm, call.call_time, call.segments);
        check(!fused.ptp.ptp_flag && !fused.ptp.ptp_deadline.has_value(),
              "undated LLM commitment must not set ptp_flag=true");
    }

    // 4. Neutral family/expense nouns do not override cooperative tone to distressed.
    {
        const auto call = stereoCall({
            {"agent", "Si Alex Cruz po ba ito? Kaya po bang bayaran ang PHP 1,500 bukas?"},
            {"customer", "Yes po, babayaran ko po bukas sa GCash pagkatapos ng renta at pag-uwi ng anak ko."},
        });
        const auto rule = labelCall(call);
        check(rule.emotion_compliance.emotion_label != "distressed",
              "neutral mention of anak ko / renta must not override cooperative emotion to distressed");
    }

    // 5. One-way TikTok PayLater broadcast with short unknown segments stays no_human.
    {
        const auto mono = dialogue({
            {"unknown", "Hello po, reminder sa TikTok PayLater."},
            {"unknown", "164 Pesos."},
            {"unknown", "Pwede mong bayaran ang utang mo sa TikTok PayLater page sa loob ng TikTok app."},
            {"unknown", "Salamat sa oras mo."},
        }, true);
        const auto rule = fuseRuleOnly(labelCall(mono));
        check(rule.contact_effectiveness.contact_type == "no_human" && !rule.contact_effectiveness.valid_contact &&
              !rule.contact_effectiveness.identity_verified,
              "one-way TikTok PayLater broadcast with short unknown segments must be no_human");

        const auto monoVariant = dialogue({
            {"unknown", "Hi po, Alex Cruz ang TikTok trash loan na..."},
            {"unknown", "At ang kailangan mong bayaran ay P330 pesos."},
        }, true);
        const auto variantRule = fuseRuleOnly(labelCall(monoVariant));
        check(variantRule.contact_effectiveness.contact_type == "no_human",
              "one-way TikTok ASR variant broadcast stays no_human");
    }

    // 5b. ASR typo "Mokas na po" normalizes to tomorrow for PTP deadline.
    {
        const auto call = stereoCall({
            {"agent", "Hi, good morning. Kausap ko na po ba si Alex Cruz?"},
            {"customer", "Yes po."},
            {"agent", "Update ko lang po sa balance niyo na P4,005 na due sa November 29. Possible po ba ma-settle?"},
            {"customer", "Mokas na ma'am, mokas na po."},
        });
        const auto rule = fuseRuleOnly(labelCall(call));
        check(rule.ptp.ptp_flag && rule.ptp.ptp_deadline.has_value(),
              "Mokas na po normalizes to tomorrow and supports PTP");
    }

    // 6. Stereo KYC mobile-last-4 verification + agent confirmation establishes verified borrower.
    {
        const auto call = stereoCall({
            {"agent", "Good morning po, confirm ko lang ang last four digits of your mobile number na naka-register kay Maya ay 4363."},
            {"customer", "Okay."},
            {"agent", "Thank you po for confirming. On December 7 with full amount of 5,000 pesos and minimum amount of 945.68 pesos, masa-settle po ba natin yung full amount or minimum amount due?"},
            {"customer", "Minimum po."},
        });
        const auto rule = fuseRuleOnly(labelCall(call));
        check(rule.contact_effectiveness.valid_contact && rule.contact_effectiveness.identity_verified &&
              (rule.contact_effectiveness.contact_type == "borrower" || rule.contact_effectiveness.contact_type == "self"),
              "stereo KYC mobile-last-4 confirmation establishes verified borrower");
    }

    // 7. Split thousand + hundred peso amount merges cleanly across agent segments.
    {
        const auto call = stereoCall({
            {"agent", "Good morning po, si Alex Cruz po ba ito?"},
            {"customer", "Yes po."},
            {"agent", "Ang current outstanding amount ay 23,000."},
            {"agent", ", P820 pesos. Mababayaran niyo po ba ito today?"},
            {"customer", "Yes po, GCash."},
        });
        const auto rule = fuseRuleOnly(labelCall(call));
        check(rule.ptp.ptp_flag && rule.ptp.ptp_amount_php && std::abs(*rule.ptp.ptp_amount_php - 23820.f) < 0.5f,
              "split thousand+hundred peso amount across agent segments merges to 23820");
    }

    // 8. Disputing bill amount or cursing AI bot blocks PTP and surfaces negative emotion.
    {
        const auto angryCall = stereoCall({
            {"agent", "Si Alex Cruz po ba ito? Makakapagbayad po ba kayo today ng 1,765 pesos?"},
            {"customer", "Yes. Paano naging ngayon eh due date 30? Ang inang AI ito."},
        });
        const auto angryRule = fuseRuleOnly(labelCall(angryCall));
        check(!angryRule.ptp.ptp_flag && angryRule.emotion_compliance.emotion_label == "angry",
              "cursing AI bot and disputing due date blocks PTP and classifies angry");

        const auto disputeCall = stereoCall({
            {"agent", "Si Alex Cruz po ba ito? Overdue na po ng 931 pesos, makakapagbayad po ba kayo today?"},
            {"customer", "Hindi yan ang amount. Sa Lunes ko i-verify kasi mali record niyo."},
        });
        const auto disputeRule = fuseRuleOnly(labelCall(disputeCall));
        check(!disputeRule.ptp.ptp_flag && disputeRule.emotion_compliance.emotion_label == "frustrated",
              "disputing bill amount blocks PTP and classifies frustrated");
    }
}

static void remainingSystematicRegressions() {
    // Fixed local date: 2026-10-29. All identities and figures are synthetic.
    for (const auto* reply : {"Appa.", "Apo po.", "Oh, ako po.", "Ako yun."}) {
        auto call = dialogue({{"agent", "Kausap ko na po ba si Alex Santos?"}, {"customer", reply},
            {"agent", "Your loan balance is 720 pesos."}, {"customer", "Baka mamaya po."}});
        const auto r = fuseRuleOnly(labelCall(call));
        check(r.contact_effectiveness.valid_contact && r.contact_effectiveness.identity_verified && !r.ptp.ptp_flag,
              std::string("identity variants verify the borrower without creating PTP: ") + reply);
    }
    const auto courtesy = dialogue({{"agent", "Kausap ko na po ba si Alex Santos?"},
        {"customer", "Thank you."}, {"customer", "Yes."}, {"agent", "Your balance is 720 pesos."}});
    check(labelCall(courtesy).contact_effectiveness.valid_contact, "one courtesy fragment does not consume identity question");
    for (const auto* business : {"Your credit card statement.", "Over June at 720 pesos."}) {
        const auto call = dialogue({{"agent", "Alex Santos po ba ito?"}, {"customer", "Opo, morning."},
            {"agent", business}});
        check(labelCall(call).contact_effectiveness.valid_contact, "verified borrower survives fragmented billing context");
    }
    auto splitName = dialogue({{"agent", "Kayo po ba si Alex"}, {"customer", "Santos."}}, true);
    check(isNoHumanContact(labelCall(splitName).contact_effectiveness), "mono name continuation is not a customer reply");
    const auto verificationOnly = dialogue({{"agent", "Can I speak with Alex Santos?"}, {"customer", "Yes this is me."}});
    check(!labelCall(verificationOnly).contact_effectiveness.valid_contact,
          "identity alone still requires evidence of a business conversation");
    const auto deniedSelf = dialogue({{"agent", "Alex Santos po ba ito?"}, {"customer", "Hindi ako yun."}});
    check(!deniedSelf.conversation_features.explicit_identity_reply,
          "a negated ako yun cannot confirm identity");
    check(!groundedPaymentDate("Maya po.", 1793232135),
          "a wallet reply without a timing question cannot supply a same-day deadline");
    for (const auto& script : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"unknown", "Salamat po."}},
            {{"unknown", "Hi po, Alex Santos ang TikTok Paylater bill mo ay..."}, {"unknown", "Okay?"}},
            {{"unknown", "Hi po, Alex Santos ang TikTok page."}, {"unknown", "May later, bill mo ay June."}}}) {
        check(isNoHumanContact(labelCall(dialogue(script,true)).contact_effectiveness),
              "unknown one-way script and isolated closing courtesy contain no human exchange");
    }
    auto later = dialogue({{"agent", "Your overdue bill is 720 pesos. Kailan natin ito masa-settle?"},
        {"customer", "Oo, mamaya. Sabi ko kahapon."}, {"agent", "Which payment channel?"}, {"customer", "GCash po."}});
    auto p = fuseRuleOnly(labelCall(later)).ptp;
    check(p.ptp_flag && p.ptp_deadline == "2026-10-29" && p.ptp_method == "gcash", "dated answer binds to settlement timing question");
    for (const auto* answer : {"Minimum you.", "Minimum amount.", "Ma-settle ko. Pero paano ba pala mag..."}) {
        const auto call = dialogue({{"agent", "Alex Santos po ba ito?"}, {"customer", "Yes."},
            {"agent", "On November 7, full amount is 8000 pesos and minimum amount"},
            {"agent", "of 760.25 pesos. Masa-settle po ba natin yung full amount or minimum amount due?"},
            {"customer", answer}});
        p = fuseRuleOnly(labelCall(call)).ptp;
        check(p.ptp_flag && p.ptp_deadline == "2026-11-07" &&
              (std::string(answer).starts_with("Ma-settle") ? !p.ptp_amount_php : p.ptp_amount_php && std::abs(*p.ptp_amount_php-760.25f)<.01f),
              std::string("payment selection binds only chosen amount: ") + answer);
    }
    auto disputed = dialogue({{"agent", "Your overdue bill is 720 pesos. Can you pay today?"},
        {"customer", "Hindi yan ang amaw."}, {"agent", "Can you pay today?"}, {"customer", "Monday."},
        {"customer", "I-verify kasi mali record niyo."}});
    check(!fuseRuleOnly(labelCall(disputed)).ptp.ptp_flag, "verification date during unresolved amount dispute is not payment");
    auto undated = dialogue({{"agent", "Your overdue bill is 720 pesos. When can you pay?"},
        {"customer", "Magbabayad ako sa ito."}});
    check(!fuseRuleOnly(labelCall(undated)).ptp.ptp_flag, "overdue status cannot invent today's commitment date");
    for (const auto& [answer, date] : std::vector<std::pair<std::string,std::string>>{
            {"Yes?", "2026-10-29"}, {"Tomorrow po.", "2026-10-30"}, {"Amaya po, GCash ko na lang.", "2026-10-29"}}) {
        auto call = dialogue({{"agent", "Your balance is 720 pesos due November 7. Can you pay by the due date?"},
            {"customer", "Opo."}, {"agent", "Makakapagbayad po ba kayo ngayong araw?"}, {"customer", answer}});
        if (answer == "Tomorrow po.") {
            auto extra = dialogue({{"customer", "Kasi ngayon palang mamayang gabi."}}).segments.front();
            extra.start_ms = 8000; extra.end_ms = 9500; extra.segment_id = 5; call.segments.push_back(extra);
            call.conversation_features = buildConversationFeatures(call.segments);
        }
        p = fuseRuleOnly(labelCall(call)).ptp;
        check(p.ptp_flag && p.ptp_deadline == date, "customer date/intonational yes outranks due date and causal explanation: " + answer);
    }
    const std::string notice = "Hanggang hindi po police settled yung account, maaari kayong matawagan.";
    for (const auto* threat : {"", " The police will arrest you.", " May warrant of arrest."}) {
        auto call = dialogue({{"agent", "Alex Santos po ba ito?"}, {"customer", "Yes."}, {"agent", notice+threat}});
        check(labelCall(call).emotion_compliance.compliance_violation == (std::string(threat) != ""),
              "fully-settled ASR mask preserves every independent arrest threat");
    }
    auto splitCents = dialogue({{"agent", "This is a bank reminder. Alex Santos po ba ito?"},
        {"customer", "Yes."}, {"agent", "Confirm the last four digit of your mobile number."},
        {"customer", "Opo."}, {"agent", "Thank you for confirming."},
        {"agent", "Your loan is due November 7, amounting to 3,742."}, {"customer", "Thank you."},
        {"agent", "26 pesos. Mababayaran po ba natin in full amount or before the due date?"},
        {"customer", "Opo."}, {"agent", "Thank you and we'll take note of your confirmation."},
        {"agent", "Pag-confirm ng payment nyo on or before November 7."}});
    p = fuseRuleOnly(labelCall(splitCents)).ptp;
    check(p.ptp_flag && p.ptp_amount_php && std::abs(*p.ptp_amount_php-3742.26f)<.01f && !p.ptp_method,
          "split peso decimal stem retains cents without inferring a wallet from the bank");
    auto resolved = disputed;
    auto newPromise = dialogue({{"customer", "I will pay 720 pesos tomorrow."}}).segments.front();
    newPromise.segment_id = resolved.segments.size()+1;
    newPromise.start_ms = 12000; newPromise.end_ms = 13500;
    resolved.segments.push_back(newPromise); resolved.conversation_features = buildConversationFeatures(resolved.segments);
    check(!hasUnresolvedPaymentDispute(resolved.segments) && labelCall(resolved).ptp.ptp_flag,
          "a fresh explicit dated payment can resolve a prior amount dispute");
    for (const auto& replies : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"customer", "Hello."}, {"customer", "Thank you."}},
            {{"customer", "Hindi ko po."}, {"customer", "Thank you."}},
            {{"customer", "Uh-uh."}, {"customer", "Saan?"}, {"customer", "Ang."}}}) {
        auto call = scoringDialogue(replies);
        const auto r = labelCall(call);
        check(r.emotion_compliance.emotion_trend == "unclear", "courtesy and incomplete fragments provide no emotion trend");
        if (replies.front().second == "Hello.") {
            const ContactLabel verified{true, "borrower", true, .9f, std::nullopt};
            check(computeEmotionTrendFromSegments(call.segments,"stable",verified) == "unclear",
                  "verified identity cannot turn greetings and thanks into emotion observations");
        }
        Json model = {{"emotion_compliance", {{"emotion_trend","stable"}, {"risk_evidence",Json::array({replies.back().second})}}}};
        check(fuseCall(r,model,call.call_time,call.segments).emotion_compliance.emotion_trend == "unclear",
              "model grounding alone cannot create a second substantive emotion observation");
    }
}

static void fullCorpusRegressions() {
    for (const auto* refusal : {"Hindi ko po kayo magbabayad.", "Hindi nga po makakabayad ngayon.",
            "Hindi ko pa po kasi kaya ma-settle ngayon.", "Hindi po talaga kayang ma-settle.",
            "Ngayon hindi po makapag-bayad."}) {
        check(isPaymentRefusal(normalizeText(refusal)), std::string("bounded Tagalog refusal: ") + refusal);
        const auto call = dialogue({{"agent", "Your overdue loan is 870 pesos. Can you pay today?"},
            {"customer", refusal}});
        const auto rule = labelCall(call);
        check(!fuseRuleOnly(rule).ptp.ptp_flag, std::string("refusal cannot accept payment: ") + refusal);
        Json model = {{"ptp", {{"ptp_flag",true},{"ptp_confidence",.99},{"promise_strength","strong"},
            {"ptp_amount",870},{"ptp_deadline","2026-10-29"},{"evidence",Json::array({refusal})}}}};
        check(!fuseCall(rule, model, call.call_time, call.segments).ptp.ptp_flag,
              "grounded negative quote cannot be promoted by a confident model");
    }
    for (const auto* blocked : {"Nagbayad ako ng 870 pesos kahapon.", "Bayad na po ako.",
            "If ever kung meron man, sa GCash ako magbabayad today.",
            "Hindi ko sure kung makakabayad ngayon.", "Parang ngayon or kaya bukas."}) {
        const auto call = dialogue({{"agent", "Your loan balance is 870 pesos. Can you pay today?"},
            {"customer", "I will pay 870 pesos today."}, {"customer", blocked}});
        check(!fuseRuleOnly(labelCall(call)).ptp.ptp_flag,
              std::string("past/conditional payment cancels executable promise: ") + blocked);
    }
    const auto renewed = dialogue({{"agent", "Can you pay your 870 peso balance today?"},
        {"customer", "Hindi ko po kayo magbabayad."}, {"agent", "Can you pay tomorrow instead?"},
        {"customer", "I will pay 870 pesos tomorrow via GCash."}});
    check(fuseRuleOnly(labelCall(renewed)).ptp.ptp_flag, "new explicit promise can supersede refusal");
    check(!isNonExecutablePayment(normalizeText("I already paid yesterday, but I will pay the remainder tomorrow.")),
          "a separate fresh dated promise in the same turn supersedes a past payment report");
    check(!isNonExecutablePayment(normalizeText("I will pay na lang today.")),
          "Taglish future pay na lang cannot be mistaken for completed bayad na");
    check(fuseRuleOnly(labelCall(dialogue({{"agent", "Your remaining loan balance is 870 pesos. Can you pay?"},
        {"customer", "I already paid yesterday, but I will pay the remainder tomorrow."}}))).ptp.ptp_flag,
          "same-turn chronological renewal reaches the actual payment detector");
    check(!isPaymentRefusal(normalizeText("Hindi po, mamayang hapon.")), "a corrected time is not refusal");
    const auto noRenewal = dialogue({{"agent", "Your loan is due today. Can you pay today?"},
        {"customer", "Hindi po makapag-bayad ngayon."}, {"agent", "Which app is unavailable?"},
        {"customer", "Sa GCash ako magbabayad."}});
    check(!fuseRuleOnly(labelCall(noRenewal)).ptp.ptp_flag, "a channel-only reply after refusal cannot borrow the old due date");
    for (const auto* denial : {"Wala akong utang.", "Hindi ko naman ni-loan yan."}) {
        const auto call = dialogue({{"agent", "Can you pay your 870 peso balance today?"},
            {"customer", "Yes."}, {"customer",denial}, {"agent", "Which payment method?"}, {"customer", "GCash."}});
        check(!fuseRuleOnly(labelCall(call)).ptp.ptp_flag, "unresolved loan denial cannot be converted into PTP by a channel reply");
    }

    for (const auto* script : {"Please record your message. When you have finished recording, you may hang up.",
            "Ang numerong inyong tinatawagan ay hindi maaaring makontak sa ngayon. Subukan muli mamaya.",
            "Your verification code is 4 2 7 8 6 1. Once again, 4 2 7 8 6 1.",
            "Welcome to Duo. If you are not expecting this call, please hang up. Otherwise press any key to log in.",
            "Reminder po ito mula sa bangko na ang inyong cash bill ay due today. Kindly disregard this message if paid."}) {
        const auto call = dialogue({{"unknown",script}}, true);
        check(isNoHumanContact(fuseRuleOnly(labelCall(call)).contact_effectiveness),
              std::string("unanswered carrier/OTP/bill announcement: ") + script);
    }
    const auto unattended = dialogue({{"agent", "Hello. Kayo po ang nilagay na contact reference ni Alex."},
        {"agent", "Since wala po ako naririnig na any response, pakisabi na may overdue po siya."}}, true);
    check(isNoHumanContact(labelCall(unattended).contact_effectiveness) &&
          !labelCall(unattended).emotion_compliance.compliance_violation,
          "explicit no-response contradicts a merely addressed reference");
    const auto splitMail = dialogue({{"customer", "I'm an AI assistant recording this call for the person you're trying to reach."},
        {"customer", "Please say who you are and why you're calling."}, {"agent", "Please tell Alex his loan is overdue."},
        {"customer", "This person is not available."}, {"customer", "Please reply after the tone."}});
    check(isNoHumanContact(fuseRuleOnly(labelCall(splitMail)).contact_effectiveness),
          "voicemail continuation fragments cannot invent a third-party listener");
    const auto resumed = dialogue({{"agent", "I have not received any response. Please tell Alex about his loan."},
        {"customer", "This is his sister. I will tell him."}, {"agent", "His loan is overdue."}});
    check(labelCall(resumed).contact_effectiveness.contact_type == "third_party" &&
          labelCall(resumed).emotion_compliance.compliance_violation,
          "actual third party response restores disclosure even after silence");
    for (const auto* reply : {"Hindi ko po siya kilala.", "Wala po si Tita.", "Kaibigan lang po.",
            "Sasabihin ko po sa kanya."}) {
        const auto call = dialogue({{"agent", "Can I speak to Alex Santos?"}, {"customer",reply}});
        check(labelCall(call).contact_effectiveness.contact_type == "third_party",
              std::string("bounded third-party language: ") + reply);
    }
    const auto self = dialogue({{"agent", "Kayo na po ito, Alex Santos?"}, {"customer", "Oho, ito nga po."},
        {"agent", "Your credit card bill is due tomorrow."}});
    check(labelCall(self).contact_effectiveness.valid_contact, "contextual self confirmation and question variant");
    for (const auto* reply : {"Mother niya po ito.", "Anak niya po ito.", "Hindi ko talaga siya kilala.",
            "Wala na akong contact sa kanya."})
        check(labelCall(dialogue({{"agent", "Can I speak to Alex Santos?"}, {"customer",reply}}))
                  .contact_effectiveness.contact_type == "third_party",
              std::string("relative self identification and disowned connection: ") + reply);
    check(!identifiesAsRelative("I will pay today; mother will help me."), "own family support is not relative self identification");
    for (const auto* later : {"Mama ya.", "Mayamaya po.", "Mamaya-mayaya lang po."}) {
        const auto call = dialogue({{"agent", "Your loan balance is 870 pesos. Can you pay today?"}, {"customer",later}});
        check(fuseRuleOnly(labelCall(call)).ptp.ptp_deadline == "2026-10-29",
              std::string("same-day reduplicated timing answer: ") + later);
    }
    const auto split = dialogue({{"agent", "Your loan balance is $2,843."},
        {"agent", "27 pesos. Can you pay today?"}, {"customer", "Yes, I will pay today."}});
    auto amount = fuseRuleOnly(labelCall(split)).ptp.ptp_amount_php;
    check(amount && std::abs(*amount - 2843.27f) < .01f, "same-speaker non-round bill decimal stem and cents");
    const auto ambiguous = dialogue({{"agent", "Your loan balance is P680,000."},
        {"agent", "31 pesos and 42 centavos. Can you pay today?"}, {"customer", "Yes, I will pay today."}});
    const auto ambiguousPtp = fuseRuleOnly(labelCall(ambiguous)).ptp;
    check(ambiguousPtp.ptp_flag && !ambiguousPtp.ptp_amount_php,
          "ambiguous inflated bill cannot promote a small detached numeric fragment");
    const auto acceptedWithoutAmount = dialogue({{"agent", "Your loan is due today."},
        {"agent", "Can you pay today?"}, {"customer", "I will pay today."}});
    const auto acceptedUnknown = fuseRuleOnly(labelCall(acceptedWithoutAmount)).ptp;
    check(acceptedUnknown.ptp_flag && !acceptedUnknown.ptp_amount_php && acceptedUnknown.ptp_deadline == "2026-10-29",
          "explicit dated commitment to an identified installment remains executable without a numeric amount");
    check(!fuseRuleOnly(labelCall(dialogue({{"agent", "Can you pay today?"}, {"customer", "Yes."}}))).ptp.ptp_flag,
          "a payment question alone does not identify a loan installment");
    const auto small = dialogue({{"agent", "Your loan balance is 23.75 pesos. Can you pay today?"},
        {"customer", "I will pay 23.75 pesos today."}});
    check(fuseRuleOnly(labelCall(small)).ptp.ptp_amount_php == 23.75f, "a genuine small explicit payment survives");
    const auto rescuedAmount = dialogue({{"agent", "Your loan balance is P680,000."},
        {"agent", "31.427 centavos. Can you pay today?"}, {"customer", "I will pay today."},
        {"agent", "Your full payment amount is P731.42."}});
    check(extractBillAmount(rescuedAmount.segments) == 731.42f, "an intact independent bill rescues ambiguous fragments");
    const auto malformedStem = dialogue({{"agent", "Amounting 2,3,460"},
        {"agent", "P32 pesos. Can you pay today?"}, {"customer", "Yes."}});
    check(!extractBillAmount(malformedStem.segments), "malformed comma grouping cannot synthesize missing digits");
    check(!extractCurrency("P1,200,00 pesos") && !extractCurrency("$2,300,00"),
          "malformed thousands separators cannot manufacture a large PHP amount");
    check(extractCurrency("PHP 1,234.56") == 1234.56f, "well-formed grouped PHP decimals remain valid");
    const auto genuineResponse = dialogue({{"agent", "The subscriber cannot be reached is just a recording."},
        {"customer", "This is me. I will pay 870 pesos today via GCash."}});
    check(fuseRuleOnly(labelCall(genuineResponse)).ptp.ptp_flag, "live payment supersedes quoted carrier text");
    check(labelCall(dialogue({{"unknown","Hello?"}},true)).contact_effectiveness.contact_type == "unclear",
          "an isolated unassigned greeting alone cannot prove absence of a human");
    const auto genericApp = dialogue({{"agent", "Your account remains overdue. Please pay now to stop escalation."},
        {"agent", "A field visit may be helpful."}, {"agent", "Arrange if unpaid today. Open the Sample app and pay now."},
        {"customer", "Thank you."}});
    check(isNoHumanContact(labelCall(genericApp).contact_effectiveness) &&
          !fuseRuleOnly(labelCall(genericApp)).emotion_compliance.compliance_violation,
          "a one-way generic app instruction retains conditional-visit safeguards");
    const auto scriptLeak = scoringDialogue({{"agent", "Your loan balance is 870 pesos. Can you pay today?"},
        {"customer", "Ang pagbabayad ngayon ay makakatulong para manatili kang favoritong customer."}});
    check(!fuseRuleOnly(labelCall(scriptLeak)).ptp.ptp_flag &&
          isNoHumanContact(labelCall(scriptLeak).contact_effectiveness),
          "a script benefit sentence on the listener track is not customer acceptance");
    const auto reason = dialogue({{"agent", "Your loan balance is 870 pesos."},
        {"agent", "Ano nangyari at bakit hindi niyo po siya masesettle?"},
        {"customer", "May problema po ako today."}});
    check(!fuseRuleOnly(labelCall(reason)).ptp.ptp_flag, "a date inside a reason answer is not payment timing");
    const auto laterOffer = dialogue({{"agent", "Your loan balance is 870 pesos."},
        {"agent", "Why can't you pay?"}, {"customer", "Salary is delayed."},
        {"agent", "May way po ba kayong makapagbayad kahit today?"}, {"customer", "Opo."},
        {"customer", "Mamaya pong gabi."}});
    check(fuseRuleOnly(labelCall(laterOffer)).ptp.ptp_flag,
          "a new genuine makapagbayad question permits a subsequent same-day answer");
    const auto addressedDemand = scoringDialogue({{"agent", "Your loan balance is 870 pesos. Can you pay today?"},
        {"customer", "Kayo ang magbabayad."}});
    check(!fuseRuleOnly(labelCall(addressedDemand)).ptp.ptp_flag,
          "a second-person payment demand from the listener is not their own promise");
    for (const auto* text : {"Sa Facebook din po siya.", "Wala kayong contact sa kanya sa Facebook.",
            "For today lang po yung payment number.", "Itong waived penalty is for today lang po."}) {
        const auto call = dialogue({{"agent",text},{"agent",text},{"agent",text}}, true);
        check(!labelCall(call).emotion_compliance.compliance_violation,
              std::string("routine contact channel/payment validity is not harassment: ") + text);
    }
    for (const auto* text : {"I will post your debt on Facebook.", "Papatayin kita.", "Gago ka."})
        check(labelCall(dialogue({{"agent",text}})).emotion_compliance.compliance_violation,
              std::string("independent real redline remains: ") + text);
    for (const auto* text : {"Please be advised that this college is being murdered for training and quality purposes.",
            "Pag-kill, hindi niyo siya kilala, sir?", "Baka hindi kayong magkabarangay, magkalayo ang bahay."})
        check(!fuseRuleOnly(labelCall(dialogue({{"agent",text}}))).emotion_compliance.compliance_violation,
              std::string("bounded ASR/neighbor word is not a threat: ") + text);
    check(fuseRuleOnly(labelCall(dialogue({{"agent", "This call is being murdered for training. I will murder you."}})))
              .emotion_compliance.compliance_violation, "correcting one ASR phrase preserves an independent threat");
}

int main() {
    setenv("ENABLE_LLM", "0", 1);
    loadBspRules("configs/bsp_redline_rules.json");
    remainingSystematicRegressions();
    fullCorpusRegressions();
    full9816AuditRegressions();
    ossAccuracyRegressions();
    newProductionAuditRegressions();
    batchBRegressions();
    remainingDatabaseAuditRegressions();
    productionRecordingRegressions();
    fullDatabaseAuditRegressions();
    freshBatchRegressions();
    transcriptAccuracyRegressions();
    acceptanceResidualRegressions();
    scoringRegressions();
    collaborativeRegressions();
    fullAuditRegressions();
    fusionAndAsrRegressions();
    promptRegressions();
    nextBatchRegressions();
    // Score regressions: no borrower interaction must never receive a neutral default.
    for (const auto& lines : std::vector<std::vector<std::pair<std::string, std::string>>>{
            {{"agent", "Your loan is due today. Please pay now in the app."}},
            {{"agent", "Pakisabi kay Alex."}, {"customer", "He is my brother."}}}) {
        const auto rule = labelCall(scoringDialogue(lines));
        for (const auto& scored : {rule, fuseRuleOnly(rule), fuseCall(rule, Json::object(), 1793232135, scoringDialogue(lines).segments)})
            check(scored.willingness.willingness_score == 0.f && scored.ptp.ptp_confidence == 0.f,
                  "no borrower interaction must yield zero willingness and PTP confidence: " +
                  scored.contact_effectiveness.contact_type + " will=" + std::to_string(scored.willingness.willingness_score) +
                  " ptp=" + std::to_string(scored.ptp.ptp_confidence));
    }
    const auto simplePromise = fuseRuleOnly(labelCall(scoringDialogue({
        {"agent", "Your loan is 500 pesos. Can you pay tomorrow?"}, {"customer", "Yes."}})));
    const auto detailedPromise = fuseRuleOnly(labelCall(scoringDialogue({
        {"agent", "Your loan is 500 pesos. Can you pay tomorrow?"},
        {"customer", "I will pay the full 500 pesos tomorrow via GCash. I understand."}})));
    check(simplePromise.ptp.ptp_flag && detailedPromise.ptp.ptp_flag &&
          detailedPromise.ptp.ptp_confidence > simplePromise.ptp.ptp_confidence &&
          detailedPromise.willingness.willingness_score > simplePromise.willingness.willingness_score,
          "confirmed promises must differentiate on customer commitment and completeness");
    for (const auto& data : fixture("sample07_regressions")) {
        const auto labels = labelTranscript(data);
        const auto name = data.at("call_id").get<std::string>();
        const auto call = normalized(data);
        if (name.find("anonymized-inverted_") == 0) {
            check(call.segments.size() == data["segments"].size(), name + " keeps all segments");
            for (size_t i = 0; i < call.segments.size(); ++i) {
                const auto role = data["segments"][i]["speaker_role"];
                check(call.segments[i].speaker_role == (role == "customer" ? "agent" : "customer"),
                      name + " corrects the entire role assignment before labeling");
            }
            const auto again = normalizeCall(call.call_id, call.detected_language, call.call_time, call.segments);
            for (size_t i = 0; i < call.segments.size(); ++i)
                check(again.segments[i].speaker_role == call.segments[i].speaker_role,
                      name + " role correction is idempotent");
        }
        const bool borrower = data["expected_contact"] == "borrower";
        check(labels["contact"]["contact_type"] == data["expected_contact"] &&
              labels["contact"]["valid_contact"] == borrower &&
              labels["contact"]["identity_verified"] == borrower,
              name + " contact: " + labels["contact"].dump());
        check(labels["ptp"]["ptp_flag"] == data["expected_ptp"], name + " ptp: " + labels["ptp"].dump());
        if (data["expected_contact"] == "no_human") {
            const auto r = fuseRuleOnly(labelCall(call));
            check(r.contact_effectiveness.invalid_reason == "automated_broadcast" &&
                  r.willingness.key_evidence.empty() && labels["willingness"]["key_evidence"].empty(),
                  name + " is an automated broadcast without borrower evidence");
        }
        if (data["expected_ptp"] == true) {
            check(labels["ptp"]["ptp_amount"] == data["expected_amount"] &&
                  labels["ptp"]["ptp_deadline"] == normalizeRelativeDate("today", data.at("call_time")) &&
                  labels["ptp"]["ptp_confidence"].get<float>() >= .72f,
                  name + " terms: " + labels["ptp"].dump());
            if (data.contains("expected_method"))
                check(labels["ptp"]["ptp_method"] == data["expected_method"], name + " method");
        }
    }
    for (const auto& cue : {"Friendly reminder mula sa TechCash.", "Friendly reminder mula sa Taglish.",
            "Mangyaring ayusin at confirmahin ang repayment.", "Ang magandang payment record ay makakatulong.",
            "Mangyaring magbayad agad.", "Your card bill is due today.", "Please settle now in the app.",
            "Kindly disregard this call.", "Your payment of card bill is past due.", "Open your Atomi app.",
            "And tap Pay Now.", "Paalala na ang iyong utang ay kailangan ng bayaran.",
            "Paalala na ang iyong utan ay kailangan ng bayaran.", "Tumatawag ako upang ipaalala.",
            "Inirerecommenda namin na bayaran mo ito.",
            "Tatawag kaming muli upang kumpermahin ang iyong pagbabayad."}) {
        for (bool mono : {false, true}) {
            auto r = fuseRuleOnly(labelCall(dialogue({{"agent", "Hello, si Alex po ba ito?"},
                {mono ? "customer" : "agent", cue}, {"customer", "Hello? Thank you."}}, mono)));
            check(!r.contact_effectiveness.valid_contact && r.contact_effectiveness.contact_type == "no_human" &&
                  r.contact_effectiveness.invalid_reason == "automated_broadcast" && r.willingness.key_evidence.empty(),
                  std::string("one-way reminder: ") + cue + (mono ? " mono" : " stereo"));
        }
    }
    for (const auto& cue : {"Pakisabi kay", "Paki-sabi kay", "Pakisabi po kay", "Trusted contact reference",
                            "Pusted contact reference", "Contact reference"}) {
        auto r = fuseRuleOnly(labelCall(dialogue({{"agent", std::string(cue) + " Alex."}, {"customer", "Okay po."}})));
        check(!r.contact_effectiveness.valid_contact && r.contact_effectiveness.contact_type == "third_party", cue);
    }
    auto guessedRobot = dialogue({{"agent", "Your loan is due today. Can you pay?"},
        {"customer", "Tumatawag ako upang ipaalala na ang iyong utang ay kailangan ng bayaran ngayong araw."}}, true);
    const auto robotLabels = fuseRuleOnly(labelCall(guessedRobot));
    check(robotLabels.contact_effectiveness.contact_type == "no_human" && robotLabels.willingness.key_evidence.empty(),
          "a robot's first-person introduction cannot supply borrower negotiation");
    for (const auto& cue : {"Asawa sa po ng kapatid ko.", "Asawa po ng kapatid ko.", "Asawa ng kapatid ko."}) {
        auto call = dialogue({{"agent", "Ikaw ba si Alex?"}, {"customer", cue}, {"agent", "Your loan is due today."}});
        auto r = fuseRuleOnly(labelCall(call));
        check(!call.conversation_features.explicit_identity_reply && !r.contact_effectiveness.identity_verified &&
              r.contact_effectiveness.contact_type == "third_party", cue);
    }
    for (const auto& receipt : {"Salamat po sa kumpirmasyon.", "Salamat po sa pagkongperma.",
                                "Thank you for answering.", "Thank you for confirming."}) {
        auto answered = dialogue({{"agent", "Am I speaking with Alex?"}, {"customer", "Alamak."},
                                   {"agent", receipt}, {"agent", "Your loan is due today."}});
        auto silent = dialogue({{"agent", "Am I speaking with Alex?"}, {"agent", receipt},
                                 {"agent", "Your loan is due today."}});
        check(fuseRuleOnly(labelCall(answered)).contact_effectiveness.valid_contact &&
              !labelCall(silent).contact_effectiveness.identity_verified, receipt);
    }
    for (bool mono : {false, true}) {
        auto negotiated = dialogue({{"agent", "Your card bill is due today. Please settle now in the app."},
            {"customer", "I cannot pay today. I will pay 500 pesos tomorrow."}}, mono);
        check(fuseRuleOnly(labelCall(negotiated)).contact_effectiveness.valid_contact,
              "genuine borrower negotiation must survive a reminder cue");
    }
    auto tentative = dialogue({{"agent", "Your loan of 1000 pesos is due today. Can you pay today?"},
                                {"customer", "Maybe afternoon, 5pm, yes po 5pm."}});
    check(!labelCall(tentative).ptp.ptp_flag, "a time guess alone cannot create a firm payment promise");
    auto calendar = dialogue({{"agent", "Your overdue loan is 3771 pesos. Can you pay today?"},
        {"customer", "Sige po, sige po."},
        {"agent", "I verify ko lang po na makakapayad po kayo ngayong October 28."},
        {"agent", "Saan po kayo magbabayad, GCash, Maya?"}, {"customer", "GCash."},
        {"agent", "Okay, so you'll pay today."}, {"customer", "GCash."}});
    check(fuseRuleOnly(labelCall(calendar)).ptp.ptp_deadline == "2026-10-28",
          "a generic later readback preserves the explicitly verified calendar day");
    // Anonymized stored transcripts preserve ASR wording, channels and timing.
    const auto bankData = fixture("20261029081103_0003");
    auto bank = normalized(bankData);
    check(bank.conversation_features.identity_confirmed_by_customer, "split security check must retain the customer's Yes");
    const auto bankLabels = labelTranscript(bankData);
    check(bankLabels["contact"]["valid_contact"] && bankLabels["contact"]["contact_type"] == "borrower" &&
          bankLabels["ptp"]["ptp_flag"] && bankLabels["ptp"]["ptp_amount"] == 207 &&
          bankLabels["ptp"]["ptp_deadline"] == "2026-11-04" && bankLabels["ptp"]["ptp_method"] == "maya",
          "Maya security check and payment confirmation: " + bankLabels.dump());
    auto delayedBank = bankData;
    for (auto& s : delayedBank["segments"])
        if (s["raw_text"].get<std::string>().find("Pag-confirm ng payment nyo") != std::string::npos) {
            s["start_ms"] = s["start_ms"].get<int64_t>() + 120000;
            s["end_ms"] = s["end_ms"].get<int64_t>() + 120000;
        }
    check(!labelTranscript(delayedBank)["ptp"]["ptp_flag"],
          "distant closing remarks cannot recover a missing payment answer");

    const auto sameDayData = fixture("20261029080215_0001");
    auto sameDay = normalized(sameDayData);
    auto sameDayRule = labelCall(sameDay);
    auto assertSameDay = [](const RuleResult& r, const std::string& stage) {
        check(r.ptp.ptp_flag && r.ptp.ptp_deadline == "2026-10-29" && r.ptp.ptp_method == "maya" &&
              r.ptp.ptp_confidence >= .72f && r.willingness.willingness_score >= .75f &&
              r.emotion_compliance.compliance_violation && r.emotion_compliance.risk_score >= .95f,
              stage + ": flag=" + std::to_string(r.ptp.ptp_flag) + " method=" + r.ptp.ptp_method.value_or("null") +
              " date=" + r.ptp.ptp_deadline.value_or("null") + " confidence=" + std::to_string(r.ptp.ptp_confidence));
    };
    assertSameDay(fuseRuleOnly(sameDayRule), "same-day promise survives missing morning salary");
    Json rejected = {{"ptp", {{"ptp_flag", false}, {"ptp_confidence", .2}, {"promise_strength", "weak"},
                              {"evidence", Json::array({"Mayong araw po ako magbabayad at wala pa panisahod sa umaga."})}}}};
    const auto salaryFusion = fuseCall(sameDayRule, rejected, sameDay.call_time, sameDay.segments);
    check(!salaryFusion.ptp.ptp_flag && !salaryFusion.ptp.ptp_deadline &&
          !salaryFusion.ptp.ptp_amount_php && !salaryFusion.ptp.ptp_method &&
          salaryFusion.ptp.ptp_confidence < scoringWeights()->fusion.ptp_threshold &&
          salaryFusion.emotion_compliance.compliance_violation &&
          salaryFusion.emotion_compliance.risk_score >= .95f &&
          salaryFusion.ptp.ptp_confidence < sameDayRule.ptp.ptp_confidence,
          "below-threshold salary fusion clears executable terms while preserving compliance and calibrated confidence");

    const auto relay = labelTranscript(fixture("20261029080025_0004"));
    check(!relay["contact"]["valid_contact"] && relay["contact"]["contact_type"] == "third_party",
          "pake-remind si must identify a third-party relay");
    for (const auto& cue : {"Open the Atome app and pay now.", "Open the Atomi app and pay now.",
            "Open the Dome app and pay now.", "Dome app and pay now.", "Pag-sign up sa Domi app at pay now.",
            "Your balance is overdue. Please pay today to keep your card active.",
            "Your account is critically overdue.", "Your balance of card bill is past due.", "Open your Atomi-f."}) {
        for (bool mono : {false, true}) {
            auto call = dialogue({{"agent", "Hi, this is a To-Me card."}, {mono ? "unknown" : "agent", cue},
                                  {"customer", "Hello? Thank you."}}, mono);
            auto r = fuseRuleOnly(labelCall(call));
            check(!r.contact_effectiveness.valid_contact && r.contact_effectiveness.contact_type == "no_human" &&
                  r.contact_effectiveness.invalid_reason == "automated_broadcast" && r.willingness.key_evidence.empty(),
                  std::string("automated notice, including courtesy replies: ") + cue);
            Json model = {{"contact_effectiveness", {{"valid_contact", true}, {"contact_type", "self"},
                           {"identity_verified", true}, {"confidence", .99}}}};
            auto fused = fuseCall(r, model, call.call_time, call.segments);
            check(isNoHumanContact(fused.contact_effectiveness) && !fused.contact_effectiveness.valid_contact &&
                  fused.willingness.key_evidence.empty(), "LLM cannot promote a recorded broadcast to borrower contact");
        }
    }
    for (const auto& phrase : {"Legal action may be initiated if unpaid.", "Legal action may be taken if unpaid."}) {
        auto call = dialogue({{"agent", "Your account is critically overdue. Settle now to stop further escalation."},
                              {"agent", phrase}, {"agent", "Open the Atome app and pay now."}});
        check(!labelCall(call).emotion_compliance.compliance_violation, phrase);
        call.segments.push_back(dialogue({{"agent", "A warrant of arrest will be issued. The police are coming."}}).segments.front());
        check(labelCall(call).emotion_compliance.compliance_violation,
              "a conditional notice must never exempt a separate arrest threat");
    }
    for (const auto& script : std::vector<std::vector<std::pair<std::string,std::string>>>{
            {{"customer", "Hello?"}, {"agent", " Hi, this is a TOEMI card."},
             {"agent", " Your balance is overdue."}, {"agent", " Please pay today to keep your account."}},
            {{"agent", "Hi, this is a Tome card."}, {"customer", "Thank you."},
             {"agent", "Your balance is overdue."}, {"agent", "Please pay to date to keep your account in good standing."}},
            {{"agent", "Hi, this is a Tomecard."}, {"customer", "Um..."},
             {"agent", "Two days overdue."}, {"agent", "Please pay today to restore normalcy."}},
            {{"agent", "Hi, this is a PtoMe card."}, {"customer", "Hello."},
             {"agent", "Your balance is overdue."}, {"agent", "Please stay to date to keep your account in good standing."}}}) {
        auto r = fuseRuleOnly(labelCall(dialogue(script)));
        check(isNoHumanContact(r.contact_effectiveness) &&
              r.contact_effectiveness.invalid_reason == "automated_broadcast" && r.willingness.key_evidence.empty(),
              "split automated scripts and ASR variants remain broadcasts despite a listener greeting");
    }
    // Output must also guard against stale internal identity on an invalid contact.
    auto invalidData = Json{{"call_id", "invalid-contact"}, {"call_time", 1793232135}, {"detected_language", "en"},
        {"segments", Json::array()}};
    for (const auto& [role, text] : std::vector<std::pair<std::string,std::string>>{
             {"agent", "Am I speaking with the account holder?"}, {"customer", "Yes."},
             {"agent", "I can't hear you. Your loan balance is overdue."}}) {
        auto i = invalidData["segments"].size();
        invalidData["segments"].push_back({{"raw_text", text}, {"speaker_role", role}, {"speaker_id", role},
            {"start_ms", i * 2000}, {"end_ms", i * 2000 + 1500}, {"asr_confidence", 1.0}});
    }
    auto invalid = labelTranscript(invalidData);
    check(!invalid["contact"]["valid_contact"] && invalid["contact"]["contact_type"] == "unclear",
          "invalid contact cannot serialize as borrower");

    auto opening = fuseRuleOnly(labelCall(dialogue({
        {"unknown", "Magandang umaga po."}, {"unknown", "This is Alex from the collections office."},
        {"unknown", "Si ma'am?"}}, true)));
    check(isNoHumanContact(opening.contact_effectiveness) && !opening.ptp.ptp_flag,
          "one-track collector introduction with unassigned roles has no listener");
    auto anonymousGreeting = fuseRuleOnly(labelCall(dialogue({{"unknown", "Hello?"}}, true)));
    check(anonymousGreeting.contact_effectiveness.contact_type == "unclear",
          "an unassigned greeting alone leaves contact unclear");
    auto truncated = fuseRuleOnly(labelCall(dialogue({
        {"unknown", "Hello po. Ang TikTok Thrust Loan mo ay..."}, {"unknown", "Due in one day."}}, true)));
    check(isNoHumanContact(truncated.contact_effectiveness), "truncated product reminder has no listener");
    auto heardListener = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Ang TikTok Trust Loan mo ay due in one day."}, {"customer", "Okay."},
        {"agent", "You can review your balance on the app."}})));
    check(heardListener.contact_effectiveness.contact_type == "unclear" &&
          !heardListener.contact_effectiveness.identity_verified && !heardListener.ptp.ptp_flag,
          "listener speech during a recorded reminder leaves identity unclear");

    auto revisedDay = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Am I speaking with the account holder?"}, {"customer", "Opo."},
        {"agent", "Your balance is PHP 592. Can you pay today?"},
        {"customer", "Bukas na po, sir. Sa 29 pa naman ang due date."},
        {"agent", "Paying early avoids a fee. Can you pay today?"}, {"customer", "Okay."}})));
    check(revisedDay.ptp.ptp_flag && revisedDay.ptp.ptp_deadline == normalizeRelativeDate("tomorrow", 1793232135),
          "a separate bill date and a later acknowledgment do not revise the borrower payment day");
    auto referencedDay = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Am I speaking with the account holder?"}, {"customer", "Yes."},
        {"agent", "The loan balance is PHP 739 and it is due tomorrow."},
        {"agent", "Kung mabayaran ninyo ngayon,"}, {"agent", "you can avoid a late fee."},
        {"agent", "Kaya niyo bang ayusin ang bayad na iyon?"}, {"customer", "Ah, sige, sige, sige."}})));
    check(referencedDay.ptp.ptp_flag && referencedDay.ptp.ptp_deadline == normalizeRelativeDate("today", 1793232135) &&
          referencedDay.ptp.ptp_amount_php == 739.f,
          "repeated assent binds the dated payment offer referred to by the immediately preceding question");
    auto unrelatedDate = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Am I speaking with the account holder?"}, {"customer", "Yes."},
        {"agent", "Your balance is PHP 614. Can you pay today?"},
        {"customer", "I forgot to tell my friend about Friday."},
        {"agent", "Thank you po sa payment confirmation."}})));
    check(!unrelatedDate.ptp.ptp_flag && !unrelatedDate.ptp.ptp_deadline,
          "a weekday in a side conversation never supplies payment timing");
    auto unfinished = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Am I speaking with the account holder?"}, {"customer", "Yes."},
        {"agent", "Your PHP 617 balance is due tomorrow, kaya po bang bayaran today?"},
        {"customer", "Oo, kasi na."}, {"agent", "Please make your payment soon."},
        {"customer", "I will pay, but you keep calling me."}})));
    check(!unfinished.ptp.ptp_flag && !unfinished.ptp.ptp_deadline,
          "unfinished assent and undated intent do not adopt either bill or agent offer dates");
    auto undatedBorrower = fuseRuleOnly(labelCall(dialogue({
        {"agent", "Good morning, this is the collections office."},
        {"agent", "The current balance on your loan is PHP 573."},
        {"agent", "It is due tomorrow. Kaya po bang bayaran today?"},
        {"customer", "Opo, kasi na."}, {"agent", "We understand your situation."},
        {"customer", "Magbabayagman sa inyo, araw-araw kayo tumatawag."}})));
    check(undatedBorrower.contact_effectiveness.valid_contact && !undatedBorrower.ptp.ptp_flag,
          "a borrower discussing their own repayment remains a valid contact without a dated promise");
    return failures ? 1 : 0;
}
