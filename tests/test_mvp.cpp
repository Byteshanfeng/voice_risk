#include "dashscope_client.h"
#include "bounded_stage.h"
#include "env_utils.h"
#include "http.h"
#include "phone_normalizer.h"
#include "pipeline.h"
#include "platform_compat.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <httplib.h>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
static int setenv(const char* k, const char* v, int overwrite) { return vr::platform::setEnv(k, v, overwrite != 0); }
static int unsetenv(const char* k) { return vr::platform::unsetEnv(k); }
#endif

using namespace vr;

void runIoSafetyTests();
void runObjectStoreTargetTests();

namespace {

void check(bool okay, const std::string &reason) {
    if (!okay)
        throw std::runtime_error("FAILED: " + reason);
}

struct LocalHttpListener {
    httplib::Server &server;
    int port = 0;
    std::jthread thread;
    explicit LocalHttpListener(httplib::Server &srv) : server(srv) {
        port = server.bind_to_any_port("127.0.0.1");
        check(port > 0, "local HTTP test listener bind");
        thread = std::jthread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }
    ~LocalHttpListener() { server.stop(); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }
};

Json loadFewshot() {
    std::ifstream ifs("resources/prompts/voice_labeling_fewshot.json");
    check(static_cast<bool>(ifs), "read fewshot JSON");
    return Json::parse(ifs);
}

Json sampleTranscript(const std::string &callId, const std::string &text) {
    return {
        {"call_id", callId},
        {"call_time", 1765339200},
        {"detected_language", "tl-PH"},
        {"segments", Json::array({
            {{"segment_id", 1},
             {"start_ms", 0},
             {"end_ms", 3000},
             {"raw_text", text},
             {"speaker_id", "channel-0"},
             {"speaker_role", "unknown"},
             {"speaker_role_confidence", 0.0},
             {"asr_confidence", 0.95}},
        })},
    };
}

void schemaAndMasking() {
    const auto examples = loadFewshot();
    check(examples.is_array() && examples.size() == 4, "four fewshot examples covering lending/gaming/both/unknown");
    for (size_t i = 0; i < examples.size(); ++i) {
        const auto expanded = normalizeLlmOutput(examples[i].at("expected_output"));
        const auto err = validateLlmOutputSchema(expanded);
        check(err.empty(), "fewshot example " + std::to_string(i) + " compact->full schema valid: " + err);
    }

    // Invalid customer_type rejected
    auto bad = normalizeLlmOutput(examples[0]["expected_output"]);
    bad["customer_type"] = "vip_invalid";
    check(!validateLlmOutputSchema(bad).empty(), "invalid customer_type rejected");

    // Inconsistent is_lending_user vs lending_groups rejected
    bad = normalizeLlmOutput(examples[0]["expected_output"]);
    bad["user_type"]["is_lending_user"] = false;
    check(!validateLlmOutputSchema(bad).empty(), "inconsistent is_lending_user rejected");

    // Inconsistent customer_type vs is_lending_user/is_gaming_user rejected
    bad = normalizeLlmOutput(examples[2]["expected_output"]);
    bad["customer_type"] = "lending";
    check(!validateLlmOutputSchema(bad).empty(), "inconsistent customer_type rejected");

    // Unavailable output validates cleanly
    check(validateLlmOutputSchema(unavailableLabels("empty_transcript")).empty(),
          "unavailableLabels passes schema validation");

    // Canonical keyword whitelist normalization (case-insensitive & separator-normalized) & due_date sync
    const Json nonCanon = {
        {"t", "both"},
        {"c", 0.91},
        {"h", Json::array({
            {{"g", "L01"}, {"k", Json::array({"Overdue", " due_date ", "bogus_kw"})}, {"e", Json::array({"past due today"})}},
            {{"g", "L03"}, {"k", Json::array({"LOAN"})}, {"e", Json::array({"MocaMoca"})}},
            {{"g", "G01"}, {"k", Json::array({"Jili"})}, {"e", Json::array({"Sa July GG"})}},
        })},
    };
    const auto canon = normalizeLlmOutput(nonCanon);
    check(validateLlmOutputSchema(canon).empty(), "canonicalized compact output validates");
    const auto &l01k = canon.at("user_type").at("lending_groups")[0].at("matched_keywords");
    const auto &l03k = canon.at("user_type").at("lending_groups")[2].at("matched_keywords");
    const auto &g01k = canon.at("user_type").at("gaming_groups")[0].at("matched_keywords");
    check(l01k == Json::array({"overdue", "due_date"}) && l03k == Json::array({"loan", "due_date"}) &&
              g01k == Json::array({"online_casino"}),
          "non-canonical keywords mapped to English canonical whitelist and due_date synced");

    // Phone normalization & PII masking
    check(normalizePhPhoneNumber("+63 917-123-4567") == "09171234567", "normalize +63 phone");
    check(normalizePhPhoneNumber("00639189876543") == "09189876543", "normalize 0063 phone");
    check(normalizePhPhoneNumber("8001") == "8001", "preserve extension");
    const auto masked = maskTranscriptIdentifiers("Call +639171234567 or test@example.com acct 1234-5678-9012-3456");
    check(masked.find("[PHONE]") != std::string::npos && masked.find("[EMAIL]") != std::string::npos &&
              masked.find("[ACCOUNT]") != std::string::npos,
          "PII masking replaces phone, email, and account");

    // Usable transcript check
    check(!isUsableTranscriptText(""), "empty text unusable");
    check(!isUsableTranscriptText(" [BLANK_AUDIO] (silence) ... "), "noise-only text unusable");
    check(isUsableTranscriptText("Magbabayad ako sa GCash"), "Taglish text usable");
    check(isUsableTranscriptText("在线赌场充值"), "Chinese text usable");
}

void pureLlmPipeline() {
    const auto examples = loadFewshot();
    const auto lendingOut = examples[0]["expected_output"];
    const auto gamingOut = examples[1]["expected_output"];
    const auto bothOut = examples[2]["expected_output"];

    std::atomic<int> calls{0};
    httplib::Server server;
    server.Post("/chat/completions", [&](const auto &req, auto &res) {
        ++calls;
        const auto body = Json::parse(req.body);
        const auto userMsg = body.at("messages").back().at("content").template get<std::string>();
        Json chosen = lendingOut;
        if (userMsg.find("online casino") != std::string::npos && userMsg.find("GCash") != std::string::npos)
            chosen = bothOut;
        else if (userMsg.find("online casino") != std::string::npos)
            chosen = gamingOut;
        const Json completion = {{"choices", Json::array({{{"message", {{"content", chosen.dump()}}}}})}};
        res.set_content(completion.dump(), "application/json");
    });

    LocalHttpListener listener(server);
    clearLlmTranscriptCache();
    setenv("DASHSCOPE_API_KEY", "test-key", 1);
    setenv("DASHSCOPE_BASE_URL", listener.url().c_str(), 1);
    setenv("DASHSCOPE_MAX_RETRIES", "0", 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "5", 1);
    setenv("LLM_TRANSCRIPT_CACHE", "1", 1);
    unsetenv("DASHSCOPE_NOPROXY");
    unsetenv("DASHSCOPE_ESCALATE_MODEL");

    // 1. Empty and noise-only transcripts short-circuit to unavailable without calling LLM
    auto emptyRes = labelTranscript(sampleTranscript("empty-1", "[BLANK_AUDIO]"));
    check(emptyRes.at("customer_type") == "unknown" &&
              emptyRes.at("user_type").at("is_lending_user").is_null() &&
              emptyRes.at("user_type").at("is_gaming_user").is_null() &&
              !emptyRes.contains("llm_used") && calls == 0,
          "noise-only transcript returns unavailable without LLM call");

    // 2. Lending call goes directly to LLM
    auto lendRes = labelTranscript(sampleTranscript("lend-1", "Overdue bill due date today, pay via GCash"));
    check(!lendRes.contains("llm_used") && lendRes.at("customer_type") == "lending" &&
              lendRes.at("user_type").at("is_lending_user") == true &&
              lendRes.at("user_type").at("is_gaming_user") == false && calls == 1,
          "lending call labeled by LLM");

    // 2b. Identical transcript text (including minor casing/punctuation variance) hits LRU cache (0 extra LLM calls)
    auto cachedRes = labelTranscript(sampleTranscript("lend-dup", "Overdue bill due date today, pay via GCash"));
    check(cachedRes == lendRes && calls == 1, "duplicate transcript hits LRU cache without extra LLM call");
    auto normCachedRes = labelTranscript(sampleTranscript("lend-dup2", "overdue bill due date today pay via gcash!!!"));
    check(normCachedRes == lendRes && calls == 1, "casing/punctuation variant hits normalized LRU cache");

    // 3. Gaming call goes directly to LLM
    auto gameRes = labelTranscript(sampleTranscript("game-1", "Welcome to online casino player account free spins"));
    check(!gameRes.contains("llm_used") && gameRes.at("customer_type") == "gaming" &&
              gameRes.at("user_type").at("is_lending_user") == false &&
              gameRes.at("user_type").at("is_gaming_user") == true && calls == 2,
          "gaming call labeled by LLM");

    // 4. Dual-hit call (both lending L04 + gaming G01/G02)
    auto bothRes = labelTranscript(sampleTranscript("both-1", "Our online casino supports GCash cash in"));
    check(!bothRes.contains("llm_used") && bothRes.at("customer_type") == "both" &&
              bothRes.at("user_type").at("is_lending_user") == true &&
              bothRes.at("user_type").at("is_gaming_user") == true && calls == 3,
          "both-type call labeled by LLM");

    // 5. Ultra-short pure greeting short-circuits with 0 LLM calls
    auto greetRes = labelTranscript(sampleTranscript("greet-1", "Hello? Opo. Thank you."));
    check(greetRes.at("customer_type") == "unknown" &&
              greetRes.at("user_type").at("is_lending_user") == false &&
              greetRes.at("user_type").at("is_gaming_user") == false && calls == 3,
          "pure greeting short-circuits without calling LLM");

    // 5b. Greeting with a brand/name/digit must NOT short-circuit
    TranscriptCall brandCall;
    brandCall.call_id = "brand-1";
    brandCall.segments.push_back({1, 0, 1000, "Hello Mocha Mocha", "channel-0", "agent", 0.9f, 0.9f});
    check(!isTrivialGreetingTranscript(brandCall), "brand name never treated as trivial greeting");
    TranscriptCall digitCall;
    digitCall.call_id = "digit-1";
    digitCall.segments.push_back({1, 0, 1000, "Yes 500", "channel-1", "customer", 0.9f, 0.9f});
    check(!isTrivialGreetingTranscript(digitCall), "digits never treated as trivial greeting");

    // 5c. Carrier voicemail short-circuits with 0 LLM calls; mixed business content does NOT
    auto vmRes = labelTranscript(sampleTranscript(
        "vm-1", "The subscriber cannot be reached. Please try your call later."));
    check(vmRes.at("customer_type") == "unknown" &&
              vmRes.at("user_type").at("is_lending_user") == false &&
              vmRes.at("user_type").at("is_gaming_user") == false && calls == 3,
          "carrier voicemail short-circuits without calling LLM");
    TranscriptCall tlVm;
    tlVm.call_id = "vm-tl";
    tlVm.segments.push_back({1, 0, 1000, "Ang numerong iyong tinatawagan ay hindi maabot sa ngayon.", "channel-0"});
    check(isCarrierVoicemailTranscript(tlVm), "Tagalog carrier voicemail short-circuits");
    TranscriptCall callScreenVm;
    callScreenVm.call_id = "vm-screen";
    callScreenVm.segments.push_back({1, 0, 1000, "Hi, if you record your name and reason for calling, I'll see if this person is available.", "channel-0"});
    check(isCarrierVoicemailTranscript(callScreenVm), "iOS/Google call-screen voicemail short-circuits");
    TranscriptCall fwdVm;
    fwdVm.call_id = "vm-fwd";
    fwdVm.segments.push_back({1, 0, 1000, "Your call has been forwarded to voicemail. The person you're trying to reach is not available. At the tone, please record your message.", "channel-0"});
    check(isCarrierVoicemailTranscript(fwdVm), "forwarded voicemail prompt short-circuits");
    TranscriptCall mixedVm;
    mixedVm.call_id = "vm-mixed";
    mixedVm.segments.push_back({1, 0, 1000, "The subscriber cannot be reached. Please pay your Atome loan.", "channel-0"});
    check(!isCarrierVoicemailTranscript(mixedVm), "voicemail mixed with business words never short-circuits");

    // 5c2. Pure OTP voice prompt short-circuits; brand/lending OTP does NOT
    auto otpRes = labelTranscript(sampleTranscript(
        "otp-1", "Your one time password is eight four two one. Do not share this code."));
    check(otpRes.at("customer_type") == "unknown" &&
              otpRes.at("user_type").at("is_lending_user") == false &&
              otpRes.at("user_type").at("is_gaming_user") == false && calls == 3,
          "pure OTP voice prompt short-circuits without calling LLM");
    TranscriptCall brandOtp;
    brandOtp.call_id = "otp-brand";
    brandOtp.segments.push_back({1, 0, 1000, "Your GCash loan one time password is 8421.", "channel-0"});
    check(!isOtpTranscript(brandOtp), "OTP mentioning brand or loan never short-circuits");

    // 5c3. Whisper noise tags ([BLANK_AUDIO], [RINGING], [BEEP], [MUSIC]) are stripped before short-circuit & prompt
    {
        TranscriptCall noisyGreet;
        noisyGreet.segments.push_back({1, 0, 1000, "[BLANK_AUDIO] Hello? (silence) Opo. [NOISE]", "channel-0"});
        check(isTrivialGreetingTranscript(noisyGreet), "noisy greeting still short-circuits");
        TranscriptCall noisyVm;
        noisyVm.segments.push_back({1, 0, 1000, "[RINGING] The subscriber cannot be reached. [BEEP]", "channel-0"});
        check(isCarrierVoicemailTranscript(noisyVm), "noisy carrier voicemail still short-circuits");
        TranscriptCall noisyOtp;
        noisyOtp.segments.push_back({1, 0, 1000, "[TONE] Your one time password is 1234. [BLANK_AUDIO]", "channel-0"});
        check(isOtpTranscript(noisyOtp), "noisy OTP still short-circuits");
        TranscriptCall noisyCall;
        noisyCall.segments.push_back({1, 0, 1000, "[BLANK_AUDIO]", "channel-0"});
        noisyCall.segments.push_back({2, 1000, 2000, "[MUSIC] Your loan is due tomorrow. [SILENCE]", "channel-0"});
        const auto msg = buildInferenceMessages(noisyCall).back().at("content").get<std::string>();
        check(msg.find("BLANK_AUDIO") == std::string::npos && msg.find("MUSIC") == std::string::npos &&
                  msg.find("SILENCE") == std::string::npos && msg.find("Your loan is due tomorrow.") != std::string::npos,
              "Whisper noise tags are stripped from LLM prompt");
    }

    // 5d. Different call dates share cache (no date: in prompt) & Whisper repetition loop collapses
    {
        TranscriptCall d1, d2;
        d1.call_id = "date-1";
        d1.call_time = 1765339200;
        d1.segments.push_back({1, 0, 1000, "Moca Moca. Thank you. Thank you. Thank you. Thank you. Thank you.", "channel-0"});
        d2 = d1;
        d2.call_id = "date-2";
        d2.call_time = 1765425600;
        const auto m1 = buildInferenceMessages(d1);
        const auto m2 = buildInferenceMessages(d2);
        const auto u1 = m1.back().at("content").get<std::string>();
        check(m1 == m2 && u1.find("date:") == std::string::npos,
              "call_time does not fragment prompt or transcript cache");
        check(u1.find("Moca Moca.") != std::string::npos &&
                  u1.find("Thank you. Thank you. Thank you.") == std::string::npos,
              "Whisper repetition loop collapses while preserving doubled brand names");
    }

    // 6. Multi-call batch inference packs N uncached calls into 1 HTTP request
    std::atomic<int> batchCalls{0};
    httplib::Server batchServer;
    batchServer.Post("/chat/completions", [&](const auto &req, auto &res) {
        ++batchCalls;
        const auto body = Json::parse(req.body);
        const auto sysMsg = body.at("messages").front().at("content").template get<std::string>();
        const auto userMsg = body.at("messages").back().at("content").template get<std::string>();
        check(sysMsg.find("BATCH MODE:") == std::string::npos &&
                  userMsg.find("BATCH MODE:") != std::string::npos,
              "batch instruction stays in user message so system prompt remains static for KV cache");
        check(userMsg.find("<CALL id=\"0\"") != std::string::npos &&
                  userMsg.find("<CALL id=\"1\"") != std::string::npos,
              "batch request contains multiple <CALL> blocks");
        Json r0 = lendingOut;
        r0["id"] = 0;
        Json r1 = gamingOut;
        r1["id"] = 1;
        const Json payload = {{"results", Json::array({r0, r1})}};
        const Json completion = {{"choices", Json::array({{{"message", {{"content", payload.dump()}}}}})}};
        res.set_content(completion.dump(), "application/json");
    });
    LocalHttpListener batchListener(batchServer);
    const auto cachePath = (std::filesystem::temp_directory_path() /
                            ("voice_risk_mvp_test_cache_" + std::to_string(::getpid()) + ".jsonl")).string();
    std::filesystem::remove(cachePath);
    clearLlmTranscriptCache();
    setenv("DASHSCOPE_BASE_URL", batchListener.url().c_str(), 1);
    setenv("LLM_CACHE_FILE", cachePath.c_str(), 1);

    TranscriptCall c0, c1, c2;
    c0.call_id = "b-0";
    c0.segments.push_back({1, 0, 1000, "overdue bill niyo na 1,500 due date ngayon magbabayad ako bukas sa GCash", "channel-0", "agent", 0.9f, 0.9f});
    c1.call_id = "b-1";
    c1.segments.push_back({1, 0, 1000, "online casino VIP team Kumusta ang laro sa player account free spins at cashback sa agent upgrade mag-cash in ako gamit username ko", "channel-0", "agent", 0.9f, 0.9f});
    c2.call_id = "b-2";
    c2.segments.push_back({1, 0, 1000, "Hello? Yes po.", "channel-1", "customer", 0.9f, 0.9f});

    auto batchRes = inferBatchWithLlm({c0, c1, c2, c0});
    check(batchRes.size() == 4 && batchRes[0] == batchRes[3] && batchCalls == 1 &&
              batchRes[0].at("customer_type") == "lending" &&
              batchRes[1].at("customer_type") == "gaming" &&
              batchRes[2].at("customer_type") == "unknown",
          "inferBatchWithLlm resolves 2 LLM calls in 1 request + 1 greeting short-circuit");

    // 7. Cross-process persistent cache reloads from LLM_CACHE_FILE after clearing memory cache
    clearLlmTranscriptCache();
    auto reloaded = inferBatchWithLlm({c0, c1}).front();
    check(reloaded.at("customer_type") == "lending" && batchCalls == 1,
          "persistent disk cache hits across cache reset with 0 extra LLM calls");
    unsetenv("LLM_CACHE_FILE");
    std::filesystem::remove(cachePath);
}

// Explicit manual evaluation only. This calls the configured model, never MySQL.
void evaluateTokens(int size) {
    check(size >= 1 && size <= 20, "batch size must be in [1,20]");
    setenv("LLM_TRANSCRIPT_CACHE", "0", 1);
    const auto fixtures = Json::parse(std::ifstream("tests/fixtures/token_eval.json"));
    int correctType = 0, correctGroups = 0;
    for (size_t start = 0; start < fixtures.size(); start += size) {
        std::vector<TranscriptCall> calls;
        for (size_t i = start; i < std::min(fixtures.size(), start + size); ++i) {
            TranscriptCall call;
            call.call_id = std::to_string(i);
            call.call_time = 1765339200;
            call.segments.push_back({1, 0, 1000, fixtures[i][1], "channel-0"});
            calls.push_back(std::move(call));
        }
        auto results = inferBatchWithLlm(calls);
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& label = results[i];
            const auto expected = fixtures[start+i][0].get<std::string>();
            const bool loan = expected.starts_with("L"), game = expected.find('G') != std::string::npos;
            const std::string type = loan ? (game ? "both" : "lending") : (game ? "gaming" : expected);
            std::string groups;
            for (const char* field : {"lending_groups", "gaming_groups"}) {
                for (const auto& group : label.at("user_type").at(field)) {
                    if (group.at("matched") == true) {
                        if (!groups.empty()) groups += " ";
                        groups += group.at("rule_id").get<std::string>();
                    }
                }
            }
            correctType += label.at("customer_type") == type;
            correctGroups += groups == (loan || game ? expected : "");
            std::cout << Json{{"index", start+i}, {"expected", expected}, {"actual", label}}.dump() << std::endl;
        }
    }
    std::cout << Json{{"batch_size", size}, {"samples", fixtures.size()},
                      {"correct_type", correctType}, {"correct_groups", correctGroups}}.dump() << std::endl;
}

void batchSafety() {
    const Json unknown = {{"t", "unknown"}, {"h", Json::array()}, {"c", 0.91}};
    const Json good = Json::parse(R"({"id":0,"t":"lending","h":[{"g":"L03","k":["loan"],"e":["loan approved"]}],"c":0.96})");
    std::atomic<int> singles{0}, batches{0}, shared{0}, authErrors{0};
    std::atomic<bool> batchNoReasoning{false}, singleNoReasoning{false};
    httplib::Server server;
    server.Post("/chat/completions", [&](const auto &req, auto &res) {
        const auto data = Json::parse(req.body);
        const auto msg = data["messages"].back()["content"].template get<std::string>();
        auto out = unknown;
        if (msg.find("auth failure") != std::string::npos) {
            ++authErrors;
            res.status = 401;
            return;
        }
        if (msg.starts_with("<CALL")) {
            ++batches;
            batchNoReasoning = data.value("reasoning_effort", "") == "none";
            auto other = good;
            other["id"] = 1; // A quote from id=0 must not be attached to id=1.
            auto duplicate = unknown;
            duplicate["id"] = 2;
            auto low = unknown;
            low["id"] = 3;
            low["c"] = 0.32;
            const auto conflicting = Json::parse(R"({"id":5,"t":"lending","c":0.96,"h":[
                {"g":"L01","k":["interest"],"e":["zero interest"]},
                {"g":"L03","k":["zero_interest"],"e":["zero interest"]}]})");
            auto missingLoan = unknown;
            missingLoan["id"] = 6;
            const auto incomplete = Json::parse(R"({"id":7,"t":"gaming","c":0.95,"h":[
                {"g":"G01","k":["online_casino"],"e":["online casino"]}]})");
            out = {{"results", Json::array({other, duplicate, good, low, duplicate, conflicting,
                                             missingLoan, incomplete})}};
        } else if (msg.find("concurrent") != std::string::npos) {
            ++shared;
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        } else {
            ++singles;
            if (data.contains("reasoning_effort")) singleNoReasoning = true;
            if (msg.find("failed fallback") != std::string::npos) {
                res.status = 400;
                return;
            }
        }
        res.set_content(Json{{"choices", Json::array({{{"message", {{"content", out.dump()}}}}})}}.dump(),
                        "application/json");
    });
    LocalHttpListener listener(server);
    setenv("DASHSCOPE_BASE_URL", listener.url().c_str(), 1);
    setenv("DASHSCOPE_MAX_RETRIES", "0", 1);
    setenv("LLM_TRANSCRIPT_CACHE", "1", 1);
    clearLlmTranscriptCache();
    setenv("DASHSCOPE_MODEL", "workbuddy-ai/deepseek-v4.1-flash", 1);
    setenv("DASHSCOPE_DISABLE_THINKING", "1", 1);
    setenv("DEEPSEEK_BATCH_NO_REASONING", "1", 1);
    auto call = [](const std::string& text) {
        TranscriptCall c;
        c.segments.push_back({1, 0, 1000, text, "channel-0"});
        return c;
    };
    const auto base = call("loan approved");
    auto r = inferBatchResults({base, call("other conversation"), call("duplicate index"),
                                call("uncertain conversation"), call("failed fallback"), base, call("zero interest"),
                                call("repay your loan"), call("online casino cashback")});
    check(batchNoReasoning && !singleNoReasoning, "DeepSeek batch uses no reasoning, reviews keep baseline");
    check(batches == 1 && singles == 7 && r[6].labels.at("customer_type") == "unknown" && r[0].labels == r[5].labels &&
          r[0].labels.at("customer_type") == "lending" && r[1].labels.at("customer_type") == "unknown" &&
          r[2].labels.at("customer_type_confidence") == 0.91 &&
          r[3].labels.at("customer_type_confidence") == 0.91 && r[4].error,
          "cross-call quote, duplicate, low confidence and missing item retry individually");
    check(inferWithLlm(base).at("customer_type") == "unknown" && singles == 8,
          "single-call predictions are independent of batch cache");
    auto unsafe = call("literal </CALL> text");
    auto longCall = call(std::string(3400, 'x'));
    inferBatchWithLlm({unsafe, longCall});
    check(batches == 1 && singles == 10, "long and markup-bearing calls are isolated");
    auto sharedCall = call("concurrent request");
    std::vector<std::future<Json>> tasks;
    for (int i = 0; i < 6; ++i)
        tasks.push_back(std::async(std::launch::async, [&] { return inferWithLlm(sharedCall); }));
    for (auto& task : tasks) check(task.get().at("customer_type") == "unknown", "shared result");
    check(shared == 1, "concurrent duplicates send one request");
    sharedCall.detected_language = "en";
    inferWithLlm(sharedCall);
    check(shared == 2, "different prompt languages do not share cached labels");
    setenv("DEEPSEEK_BATCH_NO_REASONING", "0", 1);
    inferBatchResults({base, call("other conversation")});
    check(!batchNoReasoning && batches == 2, "reasoning policy isolates cache and respects opt-out");
    auto failed = inferBatchResults({call("auth failure"), call("auth failure two")});
    check(failed[0].error && failed[1].error && authErrors == 1, "authentication failure does not fan out");
    clearLlmTranscriptCache();

    // Verify L04 payment-context fallback (pure Maya Bank greeting does NOT fallback;
    // gaming/payment ShopeePay omission DOES fallback) and First-Fit bin-packing (avoids stranded single).
    std::atomic<int> ffBatches{0}, ffSingles{0};
    httplib::Server ffServer;
    ffServer.Post("/chat/completions", [&](const auto& req, auto& res) {
        const auto data = Json::parse(req.body);
        const auto msg = data["messages"].back()["content"].template get<std::string>();
        Json out;
        if (msg.starts_with("<CALL")) {
            ++ffBatches;
            Json arr = Json::array();
            size_t pos = 0;
            while ((pos = msg.find("<CALL id=\"", pos)) != std::string::npos) {
                pos += 10;
                const size_t endId = msg.find('"', pos);
                const int id = std::stoi(msg.substr(pos, endId - pos));
                const size_t blockEnd = msg.find("</CALL>", endId);
                const auto block = msg.substr(endId, blockEnd - endId);
                if (block.find("ShopeePay") != std::string::npos) {
                    // Intentionally omit L04 on a gaming+payment call to verify single-call fallback triggers.
                    arr.push_back(Json{{"id", id}, {"t", "gaming"}, {"c", 0.95},
                                       {"h", Json::array({{{"g", "G01"}, {"k", {"online_casino"}}, {"e", {"online casino"}}}})}});
                } else {
                    arr.push_back(Json{{"id", id}, {"t", "unknown"}, {"c", 0.95}, {"h", Json::array()}});
                }
                pos = blockEnd;
            }
            out = {{"results", std::move(arr)}};
        } else {
            ++ffSingles;
            out = Json{{"t", "both"}, {"c", 0.95},
                       {"h", Json::array({{{"g", "L04"}, {"k", {"ShopeePay"}}, {"e", {"ShopeePay"}}},
                                          {{"g", "G01"}, {"k", {"online_casino"}}, {"e", {"online casino"}}}})}};
        }
        res.set_content(Json{{"choices", Json::array({{{"message", {{"content", out.dump()}}}}})}}.dump(),
                        "application/json");
    });
    LocalHttpListener ffListener(ffServer);
    setenv("DASHSCOPE_BASE_URL", ffListener.url().c_str(), 1);
    setenv("LLM_TRANSCRIPT_CACHE", "0", 1);

    // 1) Pure Maya Bank greeting vs gaming ShopeePay omission
    auto l04Res = inferBatchWithLlm({
        call("Good morning! This is Paula from Maya Bank. Can I speak to Maria?"),
        call("Does your online casino accept ShopeePay?"),
    });
    check(ffBatches == 1 && ffSingles == 1 &&
              l04Res[0].at("customer_type") == "unknown" &&
              l04Res[1].at("customer_type") == "both",
          "pure bank greeting accepts batch result without fallback while payment-context omission triggers review");

    // 2) First-Fit bin-packing: alternating 2750B and 250B calls pack into 2 batches with 0 stranded singles
    // (sequential splitting would leave the final short call stranded in a 3rd single-call request)
    ffBatches = 0;
    ffSingles = 0;
    auto bigCall = [&](char ch) { return call("long call " + std::string(2750, ch)); };
    auto smallCall = [&](const std::string& tag) { return call("short neutral call " + tag + " " + std::string(220, 'z')); };
    auto packRes = inferBatchWithLlm({bigCall('a'), bigCall('b'), smallCall("s1"), bigCall('c'), smallCall("s2")});
    check(packRes.size() == 5 && ffBatches == 2 && ffSingles == 0,
          "First-Fit bin-packing packs alternating long/short calls into 2 batches with 0 stranded singles");

    // 3) Normalized quote matching accepts casing/punctuation/speaker-tag differences without fallback,
    // while still rejecting fabricated quotes and honoring DEEPSEEK_SINGLE_REASONING_EFFORT=none
    std::atomic<int> normBatches{0}, normSingles{0};
    std::atomic<bool> sawSingleEffortNone{false};
    httplib::Server normServer;
    normServer.Post("/chat/completions", [&](const auto& req, auto& res) {
        const auto data = Json::parse(req.body);
        const auto msg = data["messages"].back()["content"].template get<std::string>();
        Json out;
        if (msg.starts_with("<CALL")) {
            ++normBatches;
            out = {{"results", Json::array({
                Json{{"id", 0}, {"t", "lending"}, {"c", 0.95},
                     {"h", Json::array({{{"g", "L01"}, {"k", {"overdue"}}, {"e", {"overdue bill today"}}}})}},
                Json{{"id", 1}, {"t", "lending"}, {"c", 0.95},
                     {"h", Json::array({{{"g", "L01"}, {"k", {"overdue"}}, {"e", {"fabricated quote not in call"}}}})}}
            })}};
        } else {
            ++normSingles;
            if (data.value("reasoning_effort", "") == "none") sawSingleEffortNone = true;
            out = Json{{"t", "unknown"}, {"c", 0.95}, {"h", Json::array()}};
        }
        res.set_content(Json{{"choices", Json::array({{{"message", {{"content", out.dump()}}}}})}}.dump(),
                        "application/json");
    });
    LocalHttpListener normListener(normServer);
    setenv("DASHSCOPE_BASE_URL", normListener.url().c_str(), 1);
    setenv("DEEPSEEK_SINGLE_REASONING_EFFORT", "none", 1);
    TranscriptCall multiTurn;
    multiTurn.segments.push_back({1, 0, 1000, "Overdue bill,", "channel-0"});
    multiTurn.segments.push_back({2, 1000, 2000, "today!", "channel-1"});
    auto normRes = inferBatchWithLlm({multiTurn, call("neutral conversation without quote")});
    unsetenv("DEEPSEEK_SINGLE_REASONING_EFFORT");
    check(normBatches == 1 && normSingles == 1 && sawSingleEffortNone &&
              normRes[0].at("customer_type") == "lending" &&
              normRes[1].at("customer_type") == "unknown",
          "normalized quote matching accepts punctuation/casing/turn differences while fabricated quotes still fallback with single reasoning_effort");
    clearLlmTranscriptCache();
}

void boundedBatches() {
    using namespace std::chrono_literals;
    std::atomic<int> pairs{0}, handled{0}, errors{0};
    std::promise<void> flushed;
    auto signal = flushed.get_future();
    BoundedStage<int> stage(3, 4, [&](int& i) {
        if (i == 2) throw std::runtime_error("single failed item");
        if (i == 3) flushed.set_value();
        ++handled;
    }, [&](int&, std::exception_ptr) { ++errors; }, 2, 100ms,
    [&](std::vector<int>& batch) {
        if (batch.size() == 2 && batch[0] == 1 && batch[1] == 2) ++pairs;
    });
    stage.push(1);
    stage.push(2);
    stage.push(3);
    check(signal.wait_for(3s) == std::future_status::ready, "partial batch flushed after deadline");
    stage.push(4);
    stage.close();
    stage.join();
    check(pairs == 1 && handled == 3 && errors == 1 && !stage.push(5),
          "one collector, independent errors and drain on close");
}

void modelRetries() {
    const auto rawLabel = loadFewshot()[1]["expected_output"];
    const auto expectedLabel = normalizeLlmOutput(rawLabel);
    const Json completion = {{"choices", Json::array({{{"message", {{"content", rawLabel.dump()}}}}})}};

    std::atomic<int> transientRequests{0}, badRequests{0}, timeoutRequests{0}, unavailableRequests{0};
    httplib::Server server;
    server.Post("/transient/chat/completions", [&](const auto &req, auto &res) {
        const auto index = transientRequests++;
        if (Json::parse(req.body).at("max_tokens") != 512) {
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
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
        res.set_content(completion.dump(), "application/json");
    });
    server.Post("/unavailable/chat/completions", [&](const auto &, auto &res) {
        ++unavailableRequests;
        res.status = 503;
    });

    LocalHttpListener listener(server);
    clearLlmTranscriptCache();
    const TranscriptCall call;
    setenv("DASHSCOPE_API_KEY", "test-only", 1);
    setenv("LLM_TRANSCRIPT_CACHE", "0", 1);
    unsetenv("DASHSCOPE_NOPROXY");
    setenv("DASHSCOPE_MAX_TOKENS", "4096oops", 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "NaN", 1);
    setenv("DASHSCOPE_CONNECT_TIMEOUT_SEC", "many", 1);
    setenv("DASHSCOPE_MAX_RETRIES", "invalid", 1);
    setenv("DASHSCOPE_BASE_URL", (listener.url() + "/transient").c_str(), 1);
    check(inferWithLlm(call) == expectedLabel && transientRequests == 3, "503 and 429 retried with fallback settings");

    const auto failsWith = [&](const std::string &route, std::string_view status) {
        setenv("DASHSCOPE_BASE_URL", (listener.url() + route).c_str(), 1);
        try {
            inferWithLlm(call);
        } catch (const std::runtime_error &e) {
            return std::string_view(e.what()).starts_with(status);
        }
        return false;
    };
    check(failsWith("/bad", "HTTP 400 ") && badRequests == 1, "HTTP 400 is not retried");

    setenv("DASHSCOPE_MAX_RETRIES", "1", 1);
    check(failsWith("/unavailable", "HTTP 503 ") && unavailableRequests == 2, "retry budget is enforced");

    setenv("DASHSCOPE_BASE_URL", (listener.url() + "/timeout").c_str(), 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "0.3", 1);
    check(inferWithLlm(call) == expectedLabel && timeoutRequests == 2, "timeout retried with fractional timeout");
}

void httpHardening() {
    setenv("HTTP_API_KEY", "secret-token", 1);
    std::string seenCustomerType;
    httplib::Server server;
    configureHttp(server, [&](const std::string &, const std::string &, const std::string &, unsigned, unsigned,
                              const std::string &customerType) {
        seenCustomerType = customerType;
        return Json::array();
    });
    LocalHttpListener listener(server);
    httplib::Client client("127.0.0.1", listener.port);

    auto health = client.Get("/health");
    check(health && health->status == 200, "health endpoint open");

    auto unauth = client.Get("/api/v1/calls");
    check(unauth && unauth->status == 401, "API requires auth when HTTP_API_KEY set");

    httplib::Headers hdr = {{"Authorization", "Bearer secret-token"}};
    auto ok = client.Get("/api/v1/calls?customer_type=gaming", hdr);
    check(ok && ok->status == 200 && seenCustomerType == "gaming",
          "calls endpoint forwards customer_type filter");

    auto badLimit = client.Get("/api/v1/calls?limit=9999", hdr);
    check(badLimit && badLimit->status == 400, "excessive limit rejected");
    unsetenv("HTTP_API_KEY");
    unsetenv("HTTP_ALLOW_UNAUTHENTICATED");
    httplib::Server closedServer;
    configureHttp(closedServer, [&](const std::string &, const std::string &, const std::string &, unsigned, unsigned,
                                    const std::string &) { return Json::array(); });
    LocalHttpListener closedListener(closedServer);
    httplib::Client closedClient("127.0.0.1", closedListener.port);
    auto closedRes = closedClient.Get("/api/v1/calls");
    check(closedRes && closedRes->status == 401, "API fails closed when HTTP_API_KEY is unset");
}

struct Fixture {
    Store store;
    std::unique_ptr<MYSQL, decltype(&mysql_close)> db{mysql_init(nullptr), mysql_close};
    std::string call = "mvp_test_" + std::to_string(getpid()) + "_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    Fixture() : store(true) {
        check(db && mysql_real_connect(db.get(), env::envOrDef("MYSQL_HOST", "127.0.0.1").c_str(),
                                       env::envOrDef("MYSQL_USER", "voice_risk").c_str(),
                                       env::envOrDef("MYSQL_PASSWORD", "").c_str(),
                                       env::envOrDef("MYSQL_DATABASE", "voice_risk_mvp").c_str(),
                                       std::stoul(env::envOrDef("MYSQL_PORT", "3307")), nullptr, 0),
              "test database connection");
    }
    ~Fixture() {
        for (auto table : {"call_labels", "call_transcripts", "offline_tasks"})
            mysql_query(db.get(),
                        ("DELETE FROM " + std::string(table) + " WHERE call_id='" + call + "'").c_str());
    }
};

void integration() {
    const auto lendingOut = loadFewshot()[0]["expected_output"];
    const Json completion = {{"choices", Json::array({{{"message", {{"content", lendingOut.dump()}}}}})}};
    httplib::Server server;
    server.Post("/chat/completions", [&](const auto &, auto &res) {
        res.set_content(completion.dump(), "application/json");
    });
    LocalHttpListener listener(server);
    setenv("DASHSCOPE_API_KEY", "test-key", 1);
    setenv("DASHSCOPE_BASE_URL", listener.url().c_str(), 1);
    setenv("DASHSCOPE_MAX_RETRIES", "0", 1);
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "5", 1);
    unsetenv("DASHSCOPE_NOPROXY");

    Fixture f;
    auto &store = f.store;
    Transcript t{std::string(64, 'a'), "+639171234567", "00639189876543",
                 sampleTranscript(f.call, "Overdue bill 1,500 due date today, magbabayad bukas sa GCash.")};
    store.saveTranscript(t, "ggml-medium.bin");
    auto stored = store.transcript(f.call, t.id);
    check(stored && stored->data == t.data && stored->caller == "09171234567" &&
              stored->callee == "09189876543",
          "plaintext transcript and normalized parties");

    Recording rec{f.call, "fixture.rec", t.caller, t.callee, 1761804000};
    check(store.enqueue(rec) && !store.enqueue(rec), "idempotent queue");

    auto first = relabel(store, f.call, t.id);
    check(first["result_version"] == 1 && !first.contains("llm_used") &&
              first["customer_type"] == "lending" &&
              first["user_type"]["is_lending_user"] == true &&
              first["user_type"]["is_gaming_user"] == false &&
              !first["user_type"].contains("classification_status"),
          "first pure-LLM relabel persisted");

    auto worker = [&] {
        Store separate;
        return relabel(separate, f.call)["result_version"].get<unsigned>();
    };
    auto one = std::async(std::launch::async, worker), two = std::async(std::launch::async, worker);
    check(std::set<unsigned>{one.get(), two.get()} == std::set<unsigned>{2, 3},
          "concurrent version allocation");

    auto filtered = store.calls("09171234567", "09189876543", f.call, 100, 0, "lending");
    check(filtered.size() == 1 && filtered[0]["result_version"] == 3 &&
              filtered[0]["transcript_data"] == t.data,
          "customer_type filter works");
    check(store.calls("", "", f.call, 100, 0, "gaming").empty(), "mismatched customer_type filter empty");

    // Verify new direct columns and trimmed result_data in MySQL
    const std::string sql =
        "SELECT customer_type='lending' AND is_lending_user=1 AND is_gaming_user=0 "
        "AND JSON_CONTAINS(matched_groups, '\"L01\"') "
        "AND JSON_CONTAINS(matched_groups, '\"L04\"') AND JSON_CONTAINS(matched_keywords, '\"GCash\"') "
        "AND JSON_CONTAINS_PATH(result_data, 'one', '$.callee_number') "
        "AND NOT JSON_CONTAINS_PATH(result_data, 'one', '$.call_id') "
        "AND NOT JSON_CONTAINS_PATH(result_data, 'one', '$.transcript_id') "
        "AND NOT JSON_CONTAINS_PATH(result_data, 'one', '$.result_version') "
        "AND NOT JSON_CONTAINS_PATH(result_data, 'one', '$.caller_number') "
        "AND NOT JSON_CONTAINS_PATH(result_data, 'one', '$.user_type.classification_status') "
        "FROM call_labels WHERE call_id='" + f.call + "' AND result_version=1";
    check(mysql_query(f.db.get(), sql.c_str()) == 0, mysql_error(f.db.get()));
    std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> r(mysql_store_result(f.db.get()), mysql_free_result);
    auto row = mysql_fetch_row(r.get());
    check(row && row[0] && std::string(row[0]) == "1", "new customer_type and user_type columns persisted accurately");

    // Verify metrics aggregation
    auto m = store.metrics();
    check(m.at("offline_tasks").at("pending").get<uint64_t>() >= 1 &&
              m.at("call_labels_latest").at("lending").get<uint64_t>() >= 1 &&
              m.at("call_transcripts_total").get<uint64_t>() >= 1,
          "store metrics reports tasks, latest labels, and transcripts");
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--token-eval") {
            loadEnvironment();
            evaluateTokens(std::stoi(argv[2]));
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--mysql") {
            loadEnvironment();
            integration();
        } else if (argc == 2 && std::string(argv[1]) == "--core") {
            unsetenv("DASHSCOPE_FEWSHOT_COUNT");
            unsetenv("DASHSCOPE_INCLUDE_FULL_SCHEMA_IN_PROMPT");
            unsetenv("LLM_SKIP_TRIVIAL_GREETING");
            unsetenv("LLM_CACHE_FILE");
            runObjectStoreTargetTests();
            schemaAndMasking();
            pureLlmPipeline();
        } else {
            unsetenv("DASHSCOPE_FEWSHOT_COUNT");
            unsetenv("DASHSCOPE_INCLUDE_FULL_SCHEMA_IN_PROMPT");
            unsetenv("LLM_SKIP_TRIVIAL_GREETING");
            unsetenv("LLM_CACHE_FILE");
            runIoSafetyTests();
            schemaAndMasking();
            pureLlmPipeline();
            batchSafety();
            boundedBatches();
            httpHardening();
            modelRetries();
        }
        std::cout << "Passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
