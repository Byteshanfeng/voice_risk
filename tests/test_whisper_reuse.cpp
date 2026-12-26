#include "whisper_runner.h"
#include "platform_compat.h"
#include "whisper.h"
#ifdef _WIN32
static int setenv(const char* k, const char* v, int overwrite) { return vr::platform::setEnv(k, v, overwrite != 0); }
static int unsetenv(const char* k) { return vr::platform::unsetEnv(k); }
#endif
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct whisper_context {
    std::string path;
    bool gpu;
    std::atomic<int> states{0};
    std::atomic<int> calls{0};
};
struct whisper_state {
    whisper_context* owner;
    int id;
    std::string text;
};

namespace {
std::mutex statsMutex;
std::map<std::pair<std::string, bool>, int> loads;
std::vector<int> retryStates;
std::atomic<int> nextState{0}, liveStates{0}, active{0}, peak{0};
std::atomic<bool> badOwnership{false}, synchronizeCpu{false};
std::mutex overlapMutex;
std::condition_variable cpuOverlap;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void recordPeak(int n) {
    int previous = peak.load();
    while (previous < n && !peak.compare_exchange_weak(previous, n)) {}
}
} // namespace

// Implement only the public Whisper calls used by the production runner. Linking
// fails if the runner falls back to context-owned state accessors or whisper_full.
void whisper_log_set(ggml_log_callback, void*) {}
whisper_context_params whisper_context_default_params() { return {}; }
whisper_full_params whisper_full_default_params(whisper_sampling_strategy strategy) {
    whisper_full_params params{};
    params.strategy = strategy;
    return params;
}
whisper_context* whisper_init_from_file_with_params_no_state(const char* path, whisper_context_params params) {
    const std::lock_guard lock(statsMutex);
    ++loads[{path, params.use_gpu}];
    if (std::string(path) == "load-failure") return nullptr;
    return new whisper_context{path, params.use_gpu};
}
void whisper_free(whisper_context* ctx) {
    if (ctx->states != 0) badOwnership = true;
    delete ctx;
}
whisper_state* whisper_init_state(whisper_context* ctx) {
    ++ctx->states;
    ++liveStates;
    return new whisper_state{ctx, ++nextState, {}};
}
void whisper_free_state(whisper_state* state) {
    --state->owner->states;
    --liveStates;
    delete state;
}
int whisper_full_with_state(whisper_context* ctx, whisper_state* state, whisper_full_params,
                            const float* samples, int count) {
    if (state->owner != ctx || count != 1) badOwnership = true;
    recordPeak(++active);
    if (synchronizeCpu) {
        cpuOverlap.notify_all();
        std::unique_lock lock(overlapMutex);
        cpuOverlap.wait_for(lock, std::chrono::seconds(2), [] { return peak >= 2; });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    --active;
    state->text = samples[0] == 1.f ? "first" : "second";
    const int call = ++ctx->calls;
    if (ctx->path == "retry" || ctx->path == "always-fail") {
        const std::lock_guard lock(statsMutex);
        retryStates.push_back(state->id);
        if (ctx->path == "always-fail" || call == 1) return -1;
    }
    return 0;
}
int whisper_full_lang_id_from_state(whisper_state*) { return 0; }
const char* whisper_lang_str(int) { return "tl"; }
int whisper_full_n_segments_from_state(whisper_state*) { return 1; }
float whisper_full_get_segment_no_speech_prob_from_state(whisper_state*, int) { return 0.f; }
const char* whisper_full_get_segment_text_from_state(whisper_state* state, int) { return state->text.c_str(); }
int64_t whisper_full_get_segment_t0_from_state(whisper_state*, int) { return 3; }
int64_t whisper_full_get_segment_t1_from_state(whisper_state*, int) { return 8; }
int whisper_full_n_tokens_from_state(whisper_state*, int) { return 1; }
whisper_token_data whisper_full_get_token_data_from_state(whisper_state*, int, int) {
    whisper_token_data token{};
    token.p = .75f;
    token.t0 = 4;
    token.t1 = 7;
    return token;
}
const char* whisper_full_get_token_text_from_state(whisper_context* ctx, whisper_state* state, int, int) {
    if (ctx != state->owner) badOwnership = true;
    return state->text.c_str();
}

namespace {
vr::WhisperConfig config(const std::string& path) {
    vr::WhisperConfig cfg;
    cfg.modelPath = path;
    cfg.language = "auto";
    cfg.enableVad = false;
    cfg.wordTimestamps = true;
    return cfg;
}
void verify(const vr::WhisperResult& result, const char* text) {
    require(result.detected_language == "tl" && result.average_confidence == .75f && result._token_count == 1,
        "language and confidence come from worker state");
    require(result.segments.size() == 1 && result.segments[0] == nlohmann::json{
        {"text", text}, {"offsets", {{"from", 30}, {"to", 80}}},
        {"words", nlohmann::json::array({{{"word", text}, {"probability", .75f},
            {"start_ms", 40}, {"end_ms", 70}}})}}, "segment and token output stays identical");
}
void run() {
    setenv("WHISPER_USE_GPU", "0", 1);
    const auto shared = config("shared");
    // Prewarm states before the barrier: lifecycle operations intentionally take
    // an exclusive lock, while two established CPU inference calls must overlap.
    std::barrier ready(3), start(3), finished(3);
    std::exception_ptr errors[2];
    std::vector<std::jthread> workers;
    for (int i = 0; i < 2; ++i) {
        workers.emplace_back([&, i] {
            try { verify(vr::transcribePcm({float(i + 1)}, shared), i == 0 ? "first" : "second"); }
            catch (...) { errors[i] = std::current_exception(); }
            ready.arrive_and_wait();
            start.arrive_and_wait();
            try { verify(vr::transcribePcm({float(i + 1)}, shared), i == 0 ? "first" : "second"); }
            catch (...) { errors[i] = std::current_exception(); }
            finished.arrive_and_wait();
        });
    }
    ready.arrive_and_wait();
    const int warmStates = liveStates;
    peak = 0;
    synchronizeCpu = true;
    start.arrive_and_wait();
    finished.arrive_and_wait();
    synchronizeCpu = false;
    workers.clear();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    require(loads.at({"shared", false}) == 1 && warmStates == 2, "one shared model and one state per CPU thread");
    require(peak == 2 && liveStates == 0, "CPU inference overlaps and thread exit frees states");

    // Same path, different GPU flag must use a different cached model. All GPU
    // calls share the backend lock even though their states belong to threads.
    setenv("WHISPER_USE_GPU", "1", 1);
    peak = 0;
    for (int i = 0; i < 4; ++i)
        workers.emplace_back([&] { vr::transcribePcm({1.f}, shared); });
    workers.clear();
    require(loads.at({"shared", true}) == 1 && peak == 1 && liveStates == 0,
        "GPU model shares weights and serializes inference across workers");

    setenv("WHISPER_USE_GPU", "0", 1);
    std::exception_ptr serialError;
    std::jthread serial([&] {
        try {
            const int before = nextState;
            verify(vr::transcribePcm({1.f}, shared), "first");
            verify(vr::transcribePcm({2.f}, shared), "second");
            require(nextState == before + 1, "same thread reuses state across recordings");
            verify(vr::transcribePcm({1.f}, config("different")), "first");
            require(liveStates == 1 && nextState == before + 2, "context switch replaces and frees state");
            verify(vr::transcribePcm({1.f}, config("retry")), "first");
            require(retryStates.size() == 2 && retryStates[0] != retryStates[1], "transient retry recreates state");
            retryStates.clear();
            bool failed = false;
            try { vr::transcribePcm({1.f}, config("always-fail")); }
            catch (const std::runtime_error&) { failed = true; }
            require(failed && retryStates.size() == 3 && liveStates == 0, "retry exhaustion frees final state");
            require(retryStates[0] != retryStates[1] && retryStates[1] != retryStates[2], "every retry uses a fresh state");
            for (int i = 0; i < 2; ++i) {
                failed = false;
                try { vr::transcribePcm({1.f}, config("load-failure")); }
                catch (const std::runtime_error&) { failed = true; }
                require(failed, "model load failure propagates");
            }
            verify(vr::transcribePcm({1.f}, shared), "first");
        } catch (...) { serialError = std::current_exception(); }
    });
    serial.join();
    if (serialError) std::rethrow_exception(serialError);
    require(loads.at({"load-failure", false}) == 2, "failed model loads do not poison cache");
    require(!badOwnership && liveStates == 0, "all states retain the correct live model and are released");
}
} // namespace

int main() {
    try { run(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
