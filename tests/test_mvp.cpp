#include "dashscope_client.h"
#include "env_utils.h"
#include "http.h"
#include "phone_normalizer.h"
#include "pipeline.h"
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
#include <unistd.h>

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

    // Inconsistent classification_status rejected
    bad = normalizeLlmOutput(examples[2]["expected_output"]);
    bad["user_type"]["classification_status"] = "lending_only";
    check(!validateLlmOutputSchema(bad).empty(), "inconsistent classification_status rejected");

    // Unavailable output validates cleanly
    check(validateLlmOutputSchema(unavailableLabels("empty_transcript")).empty(),
          "unavailableLabels passes schema validation");

    // Canonical keyword whitelist normalization & due-date dual-group sync
    const Json nonCanon = {
        {"t", "both"},
        {"c", 0.91},
        {"h", Json::array({
            {{"g", "L01"}, {"k", Json::array({"overdue", "due date", "bogus_kw"})}, {"e", Json::array({"past due today"})}},
            {{"g", "L03"}, {"k", Json::array({"lending"})}, {"e", Json::array({"MocaMoca"})}},
            {{"g", "G01"}, {"k", Json::array({"Jili"})}, {"e", Json::array({"Sa July GG"})}},
        })},
    };
    const auto canon = normalizeLlmOutput(nonCanon);
    check(validateLlmOutputSchema(canon).empty(), "canonicalized compact output validates");
    const auto &l01k = canon.at("user_type").at("lending_groups")[0].at("matched_keywords");
    const auto &l03k = canon.at("user_type").at("lending_groups")[2].at("matched_keywords");
    const auto &g01k = canon.at("user_type").at("gaming_groups")[0].at("matched_keywords");
    check(l01k == Json::array({"逾期", "到期"}) && l03k == Json::array({"贷款", "到期"}) &&
              g01k == Json::array({"在线赌场"}),
          "non-canonical keywords mapped to canonical whitelist and due date synced");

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
              emptyRes.at("user_type").at("classification_status") == "unavailable" &&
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

    // 2b. Identical transcript text hits in-process SHA-256 LRU cache (0 extra LLM calls)
    auto cachedRes = labelTranscript(sampleTranscript("lend-dup", "Overdue bill due date today, pay via GCash"));
    check(cachedRes == lendRes && calls == 1, "duplicate transcript hits LRU cache without extra LLM call");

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
              greetRes.at("user_type").at("classification_status") == "no_match" && calls == 3,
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

    // 6. Multi-call batch inference packs N uncached calls into 1 HTTP request
    std::atomic<int> batchCalls{0};
    httplib::Server batchServer;
    batchServer.Post("/chat/completions", [&](const auto &req, auto &res) {
        ++batchCalls;
        const auto body = Json::parse(req.body);
        const auto userMsg = body.at("messages").back().at("content").template get<std::string>();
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
    const auto cachePath = (std::filesystem::temp_directory_path() / "voice_risk_mvp_test_cache.jsonl").string();
    std::filesystem::remove(cachePath);
    clearLlmTranscriptCache();
    setenv("DASHSCOPE_BASE_URL", batchListener.url().c_str(), 1);
    setenv("LLM_CACHE_FILE", cachePath.c_str(), 1);

    TranscriptCall c0, c1, c2;
    c0.call_id = "b-0";
    c0.segments.push_back({1, 0, 1000, "Pay overdue loan via GCash", "channel-0", "agent", 0.9f, 0.9f});
    c1.call_id = "b-1";
    c1.segments.push_back({1, 0, 1000, "Bingo Plus player account bonus", "channel-0", "agent", 0.9f, 0.9f});
    c2.call_id = "b-2";
    c2.segments.push_back({1, 0, 1000, "Hello? Yes po.", "channel-1", "customer", 0.9f, 0.9f});

    auto batchRes = inferBatchWithLlm({c0, c1, c2});
    check(batchRes.size() == 3 && batchCalls == 1 &&
              batchRes[0].at("customer_type") == "lending" &&
              batchRes[1].at("customer_type") == "gaming" &&
              batchRes[2].at("customer_type") == "unknown",
          "inferBatchWithLlm resolves 2 LLM calls in 1 request + 1 greeting short-circuit");

    // 7. Cross-process persistent cache reloads from LLM_CACHE_FILE after clearing memory cache
    clearLlmTranscriptCache();
    auto reloaded = inferWithLlm(c0);
    check(reloaded.at("customer_type") == "lending" && batchCalls == 1,
          "persistent disk cache hits across cache reset with 0 extra LLM calls");
    unsetenv("LLM_CACHE_FILE");
    std::filesystem::remove(cachePath);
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
            std::this_thread::sleep_for(std::chrono::milliseconds(450));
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
    setenv("DASHSCOPE_TIMEOUT_SECONDS", "0.1", 1);
    check(inferWithLlm(call) == expectedLabel && timeoutRequests == 2, "timeout retried with fractional timeout");
}

void httpHardening() {
    setenv("HTTP_API_KEY", "secret-token", 1);
    std::string seenCustomerType, seenStatus;
    httplib::Server server;
    configureHttp(server, [&](const std::string &, const std::string &, const std::string &, unsigned, unsigned,
                              const std::string &customerType, const std::string &status) {
        seenCustomerType = customerType;
        seenStatus = status;
        return Json::array();
    });
    LocalHttpListener listener(server);
    httplib::Client client("127.0.0.1", listener.port);

    auto health = client.Get("/health");
    check(health && health->status == 200, "health endpoint open");

    auto unauth = client.Get("/api/v1/calls");
    check(unauth && unauth->status == 401, "API requires auth when HTTP_API_KEY set");

    httplib::Headers hdr = {{"Authorization", "Bearer secret-token"}};
    auto ok = client.Get("/api/v1/calls?customer_type=gaming&classification_status=gaming_only", hdr);
    check(ok && ok->status == 200 && seenCustomerType == "gaming" && seenStatus == "gaming_only",
          "calls endpoint forwards customer_type and classification_status filters");

    auto badLimit = client.Get("/api/v1/calls?limit=9999", hdr);
    check(badLimit && badLimit->status == 400, "excessive limit rejected");
    unsetenv("HTTP_API_KEY");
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
              first["user_type"]["classification_status"] == "lending_only",
          "first pure-LLM relabel persisted");

    auto worker = [&] {
        Store separate;
        return relabel(separate, f.call)["result_version"].get<unsigned>();
    };
    auto one = std::async(std::launch::async, worker), two = std::async(std::launch::async, worker);
    check(std::set<unsigned>{one.get(), two.get()} == std::set<unsigned>{2, 3},
          "concurrent version allocation");

    auto filtered = store.calls("09171234567", "09189876543", f.call, 100, 0, "lending", "lending_only");
    check(filtered.size() == 1 && filtered[0]["result_version"] == 3 &&
              filtered[0]["transcript_data"] == t.data,
          "customer_type and classification_status filter works");
    check(store.calls("", "", f.call, 100, 0, "gaming", "").empty(), "mismatched customer_type filter empty");

    // Verify new direct columns in MySQL
    const std::string sql =
        "SELECT customer_type='lending' AND is_lending_user=1 AND is_gaming_user=0 "
        "AND classification_status='lending_only' AND JSON_CONTAINS(matched_groups, '\"L01\"') "
        "AND JSON_CONTAINS(matched_groups, '\"L04\"') AND JSON_CONTAINS(matched_keywords, '\"GCash\"') "
        "FROM call_labels WHERE call_id='" + f.call + "' AND result_version=1";
    check(mysql_query(f.db.get(), sql.c_str()) == 0, mysql_error(f.db.get()));
    std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> r(mysql_store_result(f.db.get()), mysql_free_result);
    auto row = mysql_fetch_row(r.get());
    check(row && row[0] && std::string(row[0]) == "1", "new customer_type and user_type columns persisted accurately");
}

} // namespace

int main(int argc, char **argv) {
    try {
        loadEnvironment();
        if (argc == 2 && std::string(argv[1]) == "--mysql") {
            integration();
        } else if (argc == 2 && std::string(argv[1]) == "--core") {
            runObjectStoreTargetTests();
            schemaAndMasking();
            pureLlmPipeline();
        } else {
            runIoSafetyTests();
            schemaAndMasking();
            pureLlmPipeline();
            httpHardening();
            modelRetries();
        }
        std::cout << "Passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
