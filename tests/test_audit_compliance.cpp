#include "label_fusion.h"
#include "normalizer.h"
#include "rule_engine.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace vr;

struct TranscriptTurn {
    std::string role, text;
    std::string channel{};
    int64_t pauseMs{};
};

static RuleResult classify(std::initializer_list<TranscriptTurn> turns) {
    NormalizedCall call;
    int64_t start = 0;
    for (const auto& [role, text, channel, pause] : turns) {
        Segment s;
        s.segment_id = static_cast<int>(call.segments.size()) + 1;
        start += 2000 + pause;
        s.start_ms = start;
        s.end_ms = s.start_ms + 1000;
        s.raw_text = text;
        s.normalized_text = normalizeText(text);
        call.combined_normalized_text += s.normalized_text + " ";
        s.speaker_role = role;
        s.speaker_id = channel;
        call.segments.push_back(s);
    }
    return fuseRuleOnly(labelCall(call));
}

static void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

static void testCustomerEmotion() {
    auto mood = [](const std::string& text) {
        Segment s;
        s.speaker_role = "customer";
        s.raw_text = text;
        s.normalized_text = normalizeText(text);
        s.emotion_hint = detectEmotion(text);
        return s;
    };
    const auto greeting = mood("Hello.");
    const auto inquiry = mood("Please explain the payment options.");
    const auto objection = mood("I already told you, the payment will not go through.");
    const auto thanks = mood("Thank you.");
    const auto resolution = mood("I understand now, no problem.");
    check(computeEmotionTrendFromSegments({greeting,greeting,inquiry,objection,thanks}, "stable") == "escalating",
          "a new objection survives a closing courtesy");
    check(computeEmotionTrendFromSegments({objection,resolution}, "de-escalating") == "de-escalating",
          "a subsequent positive response can support de-escalation");
    check(computeEmotionTrendFromSegments({greeting,thanks}, "de-escalating") == "unclear",
          "courtesy alone cannot supply two substantive emotion observations");
    const auto voicemail = classify({{"agent","Your payment is overdue."},
                                     {"customer","Your call has been forwarded to voicemail."},
                                     {"customer","At the tone, please record your message."}});
    check(isNoHumanContact(voicemail.contact_effectiveness) &&
          voicemail.emotion_compliance.emotion_trend == "unclear",
          "two voicemail prompts are not observations of a customer's emotion");
    check(mood("I am panicking.").emotion_hint == "distressed" &&
          mood("I cannot pay today.").emotion_hint != "distressed", "distress versus a payment refusal");
    check(mood("Saan ko isesend ang bayad?").emotion_hint == "cooperative" &&
          mood("Opo.").emotion_hint == "neutral", "offering to arrange payment versus an identity answer");
    for (const auto& text : {"Thank you.", "Salamat po.", "Saan ka?"}) {
        const auto actual = scoreWillingness({mood(text)}, {});
        const auto baseline = scoreWillingness({}, {});
        check(actual == baseline, "incidental replies provide no willingness evidence or score change");
    }
    const auto intent = classify({{"agent","Your loan is due."},
                                  {"customer","Thank you, I will pay 500 pesos tomorrow."}});
    check(intent.willingness.willingness_score >= 0.70f &&
          !intent.willingness.key_evidence.empty(), "a real payment plan after a courtesy remains evidence");
    const auto refused = scoreWillingness({mood("Thank you, I cannot pay today.")}, {});
    check(!refused.second.empty() && refused.first < 0.45f, "explicit refusal alongside a courtesy remains evidence");
}

int main() {
    loadBspRules((std::filesystem::path(__FILE__).parent_path().parent_path() /
                  "configs/bsp_redline_rules.json").string());
    auto threatened = classify({{"customer","Not today, I cannot pay today."},
                                {"agent","Baka matawagan na po ni company ang nai-provide nyo."},
                                {"agent","Naka-contact reference during ng nag-apply kayo."}});
    check(threatened.emotion_compliance.compliance_violation, "warning to contact a reference after refusal");
    check(std::ranges::any_of(threatened.emotion_compliance.risk_evidence, [](const auto& evidence) {
        return evidence.find("segments 1/3") != std::string::npos;
    }), "reference pressure must retain the source turns");

    auto recurring = classify({{"customer","Why are you calling me about his debt?"},
                               {"customer","I do not know him."},
                               {"agent","You will still receive calls until this is updated."}});
    check(recurring.emotion_compliance.compliance_violation, "continued collection calls to disavowing recipient");
    auto relay = classify({{"agent","You are a trusted contact reference."},
                           {"customer","He is my brother."}, {"agent","Please ask him to call me back."}});
    check(!relay.emotion_compliance.compliance_violation, "routine relay with no debt details");
    auto disclosed = classify({{"agent","You are a trusted contact reference."},
                               {"customer","He is my brother."}, {"agent","His loan is overdue by 3 days."}});
    check(disclosed.emotion_compliance.compliance_violation, "another person's arrears disclosed to a reference");
    auto disclosedDate = classify({{"agent","Is this the account holder?"}, {"customer","Hello?"},
                                   {"agent","Pake-remind si Alex."}, {"customer","Ano po?"},
                                   {"agent","Due na bukas ang loan niya."}});
    check(disclosedDate.emotion_compliance.compliance_violation, "payment date revealed in a relay request");
    auto disclosedAmount = classify({{"agent","Puwede mo bang i-remind si Alex?"},
                                     {"agent","Ang lon niya."}, {"customer","What's that?"},
                                     {"agent","2445 pesos."}});
    check(disclosedAmount.emotion_compliance.compliance_violation, "third person's loan and amount in separate segments");
    check(!classify({{"agent","Pake-remind si Alex."}, {"agent","Please ask him to call us tomorrow."}})
              .emotion_compliance.compliance_violation, "a date to call back is not a disclosed debt");
    check(!classify({{"agent","Is this Alex?"}, {"customer","Yes, this is Alex."},
                     {"agent","Your payment of 500 pesos is due tomorrow."}}).emotion_compliance.compliance_violation,
          "a direct account reminder is not a third-party disclosure");
    check(!classify({{"customer","Not today."}, {"agent","We will call you back tomorrow."},
                     {"agent","Please update your contact reference in the app."}}).emotion_compliance.compliance_violation,
          "routine callback and an unrelated reference mention");
    check(!classify({{"customer","I do not know him. This is not my debt."},
                     {"agent","We will not continue calling you."}}).emotion_compliance.compliance_violation,
          "agreement to stop calling");
    check(!classify({{"customer","I cannot pay today."},
                     {"customer","We may call your emergency contact."},
                     {"agent","I have made a note."}}).emotion_compliance.compliance_violation,
          "borrower's own words are not collector conduct");
    check(classify({{"agent","We will file a lawsuit if unpaid."},
                    {"agent","Open the app and pay now."}}).emotion_compliance.compliance_violation,
          "immediate demand tied to a legal consequence");
    check(classify({{"agent","We will file a lawsuit if unpaid."},
                    {"agent","Open the Sam."}, {"agent","ple app and pay now."}})
              .emotion_compliance.compliance_violation, "app instruction split across two transcript segments");
    check(!classify({{"agent","We will file a lawsuit if unpaid."},
                     {"agent","Open the letter."}, {"agent","Did someone tell you to pay now?"}})
              .emotion_compliance.compliance_violation, "an unrelated instruction interrupts the demand");
    check(!classify({{"agent","No legal action will be taken if unpaid."},
                     {"agent","Open the..."}, {"agent","payment app and pay now."}})
              .emotion_compliance.compliance_violation, "negation before a split app instruction");
    check(!classify({{"agent","They said we will file a lawsuit if unpaid."},
                     {"agent","Open the..."}, {"agent","payment app and pay now."}})
              .emotion_compliance.compliance_violation, "reported speech before a split instruction");
    check(!classify({{"agent","You can ask for legal advice if unpaid."},
                     {"agent","Open the..."}, {"agent","payment app and pay now."}})
              .emotion_compliance.compliance_violation, "procedural advice before a split instruction");
    check(!classify({{"agent","We will file a lawsuit if unpaid.","channel-0"},
                     {"agent","Open the...","channel-1"}, {"agent","payment app and pay now.","channel-1"}})
              .emotion_compliance.compliance_violation, "different speakers cannot establish one demand");
    check(!classify({{"agent","We will file a lawsuit if unpaid."},
                     {"agent","Open the...","",15000}, {"agent","payment app and pay now."}})
              .emotion_compliance.compliance_violation, "distant segments cannot establish one demand");
    const auto message = classify({{"customer","Your call has been forwarded to voicemail.","channel-1"},
                                   {"customer","At the tone, please record your message.","channel-1"},
                                   {"agent","We will file a lawsuit if unpaid.","channel-0"},
                                   {"agent","Open the...","channel-0"}, {"agent","app and pay now.","channel-0"}});
    check(message.emotion_compliance.compliance_violation, "a message left on voicemail still contains the collector's words");
    check(message.emotion_compliance.risk_score >= 0.95f, "voicemail does not lower the violation risk floor");
    check(message.emotion_compliance.emotion_trend == "unclear", "voicemail has no customer's emotion trend");
    auto mono = [](const std::vector<std::string>& lines) {
        std::vector<Segment> turns;
        for (const auto& line : lines) {
            Segment turn;
            turn.raw_text = line;
            turn.speaker_id = "channel-0";
            turn.speaker_role = "unknown";
            turn.start_ms = turns.size() * 2000;
            turn.end_ms = turn.start_ms + 1000;
            turns.push_back(turn);
        }
        return labelCall(normalizeCall("mono", "en", 0, turns));
    };
    check(mono({"Hi, this is a sample card. Your account is critically open.",
                "We will file a lawsuit if unpaid.", "Open the app and pay now."})
              .emotion_compliance.compliance_violation, "a card issuer introduction establishes the speaker");
    check(!mono({"They said: Hi, this is a sample card. Your account is critically open.",
                 "We will file a lawsuit if unpaid.", "Open the app and pay now."})
              .emotion_compliance.compliance_violation, "quoting a card introduction does not establish the speaker");
    check(!classify({{"agent","You can ask for legal advice."},
                     {"agent","Open the app and pay now."}}).emotion_compliance.compliance_violation,
          "legal advice and a payment reminder");
    check(!classify({{"agent","We will not take legal action if unpaid."},
                     {"agent","You can pay now."}}).emotion_compliance.compliance_violation,
          "an explicitly negated consequence");
    check(!classify({{"agent","They told you we will file a lawsuit if unpaid?"},
                     {"agent","They said pay now?"}}).emotion_compliance.compliance_violation,
          "quoted third-party demands");
    check(!classify({{"agent","We will file a lawsuit if unpaid."},
                     {"customer","Pay now?"}}).emotion_compliance.compliance_violation,
          "a customer's words cannot supply the collector's demand");
    // Regression checks for 2026-12-01 100-call accuracy fixes:
    // 1. Anti-scam reminder mentioning scammers + Facebook ("hindi ka kelala") is NOT a compliance violation.
    check(!classify({{"agent","Okay po, please be reminded lang po na maging maingat sa mga scammers kapag nagbabayad."},
                     {"agent","At iwasang mag-add ng hindi ka kelala sa Facebook."}})
              .emotion_compliance.compliance_violation,
          "anti-scam reminder with scammers and Facebook is not a violation");
    // 2. Borrower disputing a specific charge ("hindi ko utang") without third-party identity is NOT third_party.
    check(classify({{"agent","Miss Lizel, recorded ang line regarding your Skyro credit balance of 2400."},
                    {"customer","Yes po, nagbayad ako ng full payment sa dalawang loan ko, pero hindi ko utang yung Lazada transaction."}})
              .contact_effectiveness.contact_type != "third_party",
          "borrower disputing a charge is not third_party");
    // 3. QRPH / Whisper ASR variant QRBH maps to qrph payment method.
    check(inferPaymentMethod("QRBH") == std::optional<std::string>("qrph") &&
          inferPaymentMethod("QRPH") == std::optional<std::string>("qrph"),
          "QRPH and Whisper variant QRBH normalize to qrph");
    // 4. Dual-track interactive reminder with confirmation and customer replies is NOT no_human.
    {
        auto stereoCashify = classify({
            {"agent","Sir, de la Cruz, na po ba ito?"},
            {"customer","Yes?"},
            {"agent","Thank you for the confirmation. This call is being recorded to ensure quality services."},
            {"agent","This is a friendly reminder lang po sa due date nyo."},
            {"customer","Yeah, what is the concern?"},
        });
        check(stereoCashify.contact_effectiveness.contact_type != "no_human",
              "interactive dual-track call with confirmation and customer replies is not no_human");
    }
    // 5. Threatening to call the borrower's contact person keeps contact_type as borrower (not third_party).
    {
        auto warnRef = classify({
            {"agent","Good morning Mr. Michael, calling from Moca Moca regarding your overdue balance of 3638 pesos."},
            {"customer","Yes ma'am, try ko po mam within one hour."},
            {"agent","Pag hindi tayo nakabayad, matatawagan po yung mga contact person ninyo."},
            {"customer","Sige, sige ma'am."},
        });
        check(warnRef.contact_effectiveness.contact_type != "third_party",
              "warning borrower about calling contact person is not third_party");
        check(warnRef.emotion_compliance.compliance_violation,
              "warning borrower about calling contact person still triggers compliance_violation");
    }
    // 6. Mono unanswered call ending with "Since the last call was silent" is no_human (not third_party).
    {
        auto silentMono = mono({
            "Good morning! This is Marlon from Credivo. Is this Raizel?",
            "Hello? Can you hear me? Is this Raizel?",
            "Since the last call was silent, I'll call back later to confirm. Thank you."
        });
        check(silentMono.contact_effectiveness.contact_type == "no_human",
              "mono silent agent monologue is no_human");
    }
    // 7. Whisper ASR "Paka-advice na lang po si ..." triggers third_party relay.
    {
        auto relayCall = classify({
            {"agent","Pwede ko po bang makausap si Christian?"},
            {"customer","No."},
            {"agent","Paka-advice na lang po si Christian na tumawag ang Maya Bank."},
        });
        check(relayCall.contact_effectiveness.contact_type == "third_party",
              "paka-advice relay establishes third_party");
    }
    // 8. "Bokat po" normalizes to tomorrow and "before the due date" matches agent payment prompt.
    check(normalizeText("Bokat po.").find("tomorrow") != std::string::npos,
          "Whisper ASR bokat normalizes to tomorrow");
    check(isAgentPaymentPrompt(normalizeText("Pwede po natin siya before the due date.")),
          "before the due date matches agent payment prompt");
    testCustomerEmotion();
    std::cout << "Third-party collection conduct checks passed\n";
}
