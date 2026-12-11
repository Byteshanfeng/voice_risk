#include "aho_corasick.h"
#include "bounded_stage.h"
#include "normalizer.h"
#include "ordered_replacements.h"
#include "pipeline.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <random>
#include <set>
#include <csignal>

namespace vr {
std::string normalizeTextReference(const std::string&, const std::string&);
std::vector<std::string> normalizationLiteralCases();
}
using namespace vr;
using namespace std::chrono_literals;
namespace {
void check(bool okay, const std::string& message) {
    if (!okay) throw std::runtime_error(message);
}
void replacementTests() {
    const AhoCorasickReplacer replace({{"thank", "short"}, {"thank you", "long"},
        {"you sir", "overlap"}, {"sige", "okay"}, {"ako'y", "ako ay"}, {"pay-now", "pay now"}});
    check(replace.replaceWholeWords("THANK YOU sir") == "long sir", "leftmost-longest, case folding, overlap");
    check(replace.replaceWholeWords("sige xsige sige2 sige_ _sige sige-sige 'sige'") ==
          "okay xsige sige2 sige_ _sige okay-okay 'okay'", "word boundaries, apostrophes and hyphens");
    check(replace.replaceWholeWords("ako'y pay-now xpay-now pay-now2") ==
          "ako ay pay now xpay-now pay-now2", "literal punctuation and external boundaries");
    check(replace.replaceWholeWords("éSIGEé") == "éokayé", "UTF-8 bytes preserve ASCII regex boundaries");
    check(replace.replaceWholeWords("").empty(), "empty text");
    const AhoCorasickReplacer ties({{"a", "first"}, {"a", "second"}, {"first", "rescanned"}});
    check(ties.replaceWholeWords("a a") == "first first", "declaration-order ties, non-recursive replacements");
    const OrderedReplacements ordered = {
        {ReplacementPattern(R"(\bfoo\b)"), "bar"},
        {ReplacementPattern(R"(\bbar\b)"), "baz"},
        {ReplacementPattern(R"(\bbaz qux\b)"), "done"},
        {ReplacementPattern(R"(\bdone\s+x\b)"), "captured"},
        {ReplacementPattern(R"(\bcaptured\b)"), "result"}};
    check(ordered.apply("foo qux x bar") == "result baz", "cascade, overlap and regex barriers");
    check(ordered.apply("foo qux x bar") == ordered.applyReference("foo qux x bar"), "ordered oracle parity");
    const OrderedReplacements deletion = {
        {ReplacementPattern(R"(\ba\b)"), ""}, {ReplacementPattern(R"(\bb\b)"), "a"},
        {ReplacementPattern(R"(\ba\b)"), "end"}, {ReplacementPattern(R"(\bc\b)"), "$&x"}};
    check(deletion.apply("a-b c") == deletion.applyReference("a-b c"), "deletions, duplicate keys, regex format syntax");
}

void matcherParity() {
    const std::vector<std::string> keys = {"a", "pay", "pay now", "a-b", "'pay'", "pay-", "_x", "__", ".."};
    auto matcher = makeAC(keys);
    std::mt19937 random(9031);
    for (int n = 0; n < 300; ++n) {
        std::string text;
        for (int i = 0; i < 12; ++i) text += keys[random() % keys.size()] + std::string(1, " -'_.x"[random() % 6]);
        if (n % 2) std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::toupper(c); });
        std::vector<std::string> expected;
        for (const auto& key : keys) {
            auto word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
            std::string escaped;
            for (char c : key) { if (c == '.') escaped += '\\'; escaped += c; }
            const auto pattern = (word(key.front()) ? "\\b" : "") + escaped + (word(key.back()) ? "\\b" : "");
            if (std::regex_search(text, std::regex(pattern, std::regex::icase))) expected.push_back(key);
        }
        std::sort(expected.begin(), expected.end());
        check(matcher.extractWholeWord(text) == expected && matcher.hasAnyWholeWord(text) == !expected.empty(),
              "single-pass matcher parity with regex boundaries");
    }
    matcher.add("new-key");
    check(matcher.hasAnyWholeWord("NEW-KEY"), "unbuilt matcher fallback");
    matcher.build();
    check(matcher.hasAnyWholeWord("NEW-KEY") && !matcher.hasAnyWholeWord("xNEW-KEYx"), "rebuild after add");
}

void normalizationParity() {
    std::set<std::string> corpus = {
        "", "SALAMAT po, sige!", "foo-bar_23", "ako'y ikaw’y sila'y", "dili man maayo bag-o ugma",
        "agyaman ngarud saan nak", "late payment pieces late payment piece outstanding balance",
        "po'opo salamat-sige salamas2 _salamat", "babayaran ko po bukas sa GCash",
        "mama ya may be ma-mayak", "g loan g-cash pay maya rcbc pnb app ticket",
        "b d o b p i pala wan express m. lhuillier 7-eleven coins.ph",
        "please subscribe music plays subscribe and leave a comment",
        "magba bayad dalawang libo labingtatlo labing isa",
        "YouTube video. Thank you for watching! Good morning.", "\t\r\nSIGE\tpo\n"};
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             std::filesystem::path(MVP_SOURCE_DIR) / "tests/fixtures")) {
        if (entry.path().extension() != ".json") continue;
        std::ifstream input(entry.path());
        const auto data = Json::parse(input);
        if (!data.contains("segments")) continue;
        std::string combined;
        for (const auto& segment : data["segments"]) {
            auto text = segment.at("raw_text").get<std::string>();
            corpus.insert(text);
            combined += text + " ";
        }
        corpus.insert(combined);
    }
    for (const auto& text : normalizationLiteralCases()) corpus.insert(text);
    std::mt19937 random(82521);
    const std::vector<std::string> words = {"sige", "salamat", "opo", "po", "oo", "hindi", "bukas",
        "may be", "nga", "ako'y", "utang", "adlaw", "dili", "saan", "ano", "agyaman", "palihug",
        "human", "pay", "late payment piece", "music plays", "lampe sa nang tina", "ngayon"};
    const std::vector<std::string> separators = {" ", "-", "'", "_", ",", "\t", "é", "2", "  "};
    for (int n = 0; n < 160; ++n) {
        std::string text;
        for (int k = 0; k < 8; ++k) text += words[random() % words.size()] + separators[random() % separators.size()];
        corpus.insert(text);
    }
    size_t comparisons = 0;
    for (const auto& text : corpus) for (const auto* dialect : {"tl-PH", "ceb-PH", "ilo-PH"}) {
        check(normalizeText(text, dialect) == normalizeTextReference(text, dialect),
              "normalization parity: " + std::string(dialect) + ": " + text);
        ++comparisons;
    }
    std::cout << comparisons << " normalization oracle comparisons\n";
}

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> signalStop{false};
void requestStop(int) { signalStop.store(true, std::memory_order_relaxed); }

void boundedDrainTests(int signal) {
    std::mutex mutex;
    std::condition_variable ready;
    bool release = false;
    int entered = 0;
    std::atomic<int> completed{0}, failures{0}, destroyed{0};
    struct Lease {
        std::atomic<int>& destroyed;
        ~Lease() { ++destroyed; }
    };
    struct Item { int id; std::shared_ptr<Lease> lease; };
    BoundedStage<Item> stage(2, 2, [&](Item& item) {
        {
            std::unique_lock lock(mutex);
            ++entered;
            ready.notify_all();
            ready.wait(lock, [&] { return release; });
        }
        check(item.lease.use_count() == 1, "lease ownership remains with queued/active item");
        if (item.id == 2) throw std::runtime_error("label failed");
        ++completed;
    }, [&](Item& item, std::exception_ptr error) {
        check(item.id == 2 && item.lease, "error callback retains task and heartbeat ownership");
        try { std::rethrow_exception(error); }
        catch (const std::runtime_error& e) { check(std::string(e.what()) == "label failed", "error propagation"); }
        ++failures;
    });
    auto push = [&](int id) { return stage.push({id, std::shared_ptr<Lease>(new Lease{destroyed})}); };
    check(push(0) && push(1), "accept initial work");
    bool concurrent;
    {
        std::unique_lock lock(mutex);
        concurrent = ready.wait_for(lock, 2s, [&] { return entered == 2; });
    }
    // Release the gate even if an assertion fails, so a test failure cannot hang.
    struct Release {
        std::mutex& mutex; std::condition_variable& ready; bool& flag;
        ~Release() { std::lock_guard lock(mutex); flag = true; ready.notify_all(); }
    } releaseOnFailure{mutex, ready, release};
    check(concurrent, "multiple label workers overlap");
    check(push(2) && push(3), "queue capacity holds two waiting items");
    signalStop = false;
    const auto previous = std::signal(signal, requestStop);
    struct RestoreSignal { int signal; decltype(previous) previous; ~RestoreSignal() { std::signal(signal, previous); } } restore{signal, previous};
    auto producer = std::async(std::launch::async, [&] { return stage.waitForSpace([&] { return signalStop.load(); }); });
    check(producer.wait_for(80ms) == std::future_status::timeout, "backpressure blocks producer before new claim");
    std::raise(signal);
    check(producer.wait_for(2s) == std::future_status::ready && !producer.get(), "signal flag interrupts full-queue producer");
    check(destroyed == 0, "all four leases survive until handling");
    stage.close();
    check(!push(4), "closed queue rejects new work");
    {
        std::lock_guard lock(mutex); release = true; ready.notify_all();
    }
    stage.join();
    check(completed == 3 && failures == 1 && destroyed == 5 && stage.error(), "close drains success and error items exactly once");
    stage.close(); stage.join(); // Idempotent shutdown.
}

void concurrentLabelTests() {
    std::vector<Json> transcripts, expected;
    for (const auto& entry : std::filesystem::directory_iterator(
             std::filesystem::path(MVP_SOURCE_DIR) / "tests/fixtures/contact_ptp_audit")) {
        std::ifstream input(entry.path());
        auto data = Json::parse(input);
        if (!data.contains("segments")) continue;
        transcripts.push_back(data);
        expected.push_back(labelTranscript(data));
    }
    std::atomic<int> finished{0};
    BoundedStage<size_t> stage(4, 8, [&](size_t& i) {
        check(labelTranscript(transcripts[i % transcripts.size()]) == expected[i % expected.size()],
              "concurrent labeling preserves exact JSON");
        ++finished;
    }, [](size_t&, std::exception_ptr) {});
    for (size_t i = 0; i < 20; ++i) check(stage.push(i), "accept concurrent labeling work");
    stage.close(); stage.join();
    if (stage.error()) std::rethrow_exception(stage.error());
    check(finished == 20, "all concurrent labeling results stored by consumer");
}

void lifetimeTests() {
    std::atomic<int> completed{0};
    {
        BoundedStage<int> stage(3, 6, [&](int&) { ++completed; }, [](int&, std::exception_ptr) {});
        for (int i = 0; i < 70; ++i) check(stage.push(i), "producer keeps feeding bounded stage");
        // Destructor must close and join without requiring an explicit close.
    }
    check(completed == 70, "RAII shutdown drains every accepted item");
    const auto start = std::chrono::steady_clock::now();
    {
        auto heartbeat = std::make_shared<TaskHeartbeat>(Task{});
        BoundedStage<std::shared_ptr<TaskHeartbeat>> stage(2, 4,
            [](auto& lease) { check(bool(lease), "heartbeat moved to consumer"); },
            [](auto&, std::exception_ptr) {});
        check(stage.push(std::move(heartbeat)), "handoff heartbeat");
    }
    check(std::chrono::steady_clock::now() - start < 2s, "heartbeat timer cancels and joins promptly on drain");
}
} // namespace
int main() {
    try {
        setenv("ENABLE_LLM", "0", 1);
        replacementTests();
        matcherParity();
        normalizationParity();
        boundedDrainTests(SIGINT);
        boundedDrainTests(SIGTERM);
        lifetimeTests();
        concurrentLabelTests();
        std::cout << "Batch 2 tests passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
