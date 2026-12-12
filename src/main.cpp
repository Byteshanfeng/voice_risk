#include "http.h"
#include "logger.h"
#include "pipeline.h"
#include "bounded_stage.h"
#include "env_utils.h"
#include "phone_normalizer.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <thread>
#include <sstream>

using namespace vr;
namespace fs = std::filesystem;

namespace {
static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> stopWorker{false};

void requestWorkerStop(int) {
    stopWorker.store(true, std::memory_order_relaxed);
}
void installWorkerSignals() {
    struct sigaction action{};
    action.sa_handler = requestWorkerStop;
    action.sa_flags = SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) != 0 || sigaction(SIGTERM, &action, nullptr) != 0)
        throw std::runtime_error("cannot install worker signal handlers");
}

struct LabelWork {
    PreparedRecording prepared;
    std::optional<Task> task;
    std::shared_ptr<TaskHeartbeat> heartbeat;
    size_t sequence = 0;
};

// Every consumer creates and destroys its own connection on its own thread.
// The LLM client already owns a thread_local CURL easy handle.
std::optional<Store>& labelStore() {
    thread_local std::optional<Store> db;
    return db;
}
Store& ensureLabelStore() {
    auto& db = labelStore();
    if (!db) db.emplace();
    return *db;
}

class LabelOutput {
  public:
    explicit LabelOutput(bool ordered) : ordered_(ordered) {}
    void emit(size_t sequence, const std::string& result, const std::string& error = "") {
        std::unique_lock lock(mutex_);
        if (ordered_) ready_.wait(lock, [&] { return sequence == next_; });
        if (error.empty()) std::cout << result << std::endl;
        else { failed_ = true; LOG_ERROR("worker", error); }
        ++next_;
        ready_.notify_all();
    }
    void emitError(size_t sequence, const std::string& path, const std::string& message) {
        std::ostringstream text;
        if (ordered_) text << fs::path(path) << ": ";
        text << message;
        emit(sequence, "", text.str());
    }
    bool failed() const { return failed_; } // Read after all consumers join.
  private:
    bool ordered_, failed_ = false;
    size_t next_ = 0;
    std::mutex mutex_;
    std::condition_variable ready_;
};

using LabelStage = BoundedStage<LabelWork>;
std::unique_ptr<LabelStage> makeLabelStage(int workers, LabelOutput& output) {
    return std::make_unique<LabelStage>(workers, workers * 2,
        [&output](LabelWork& item) {
            ScopedLogContext context(item.prepared.recording.call, item.task ? std::to_string(item.task->id) : "");
            auto result = finishRecording(ensureLabelStore(), item.prepared, item.task ? &*item.task : nullptr);
            item.heartbeat.reset();
            output.emit(item.sequence, result.dump());
        },
        [&output](LabelWork& item, std::exception_ptr error) {
            ScopedLogContext context(item.prepared.recording.call, item.task ? std::to_string(item.task->id) : "");
            std::string message = "unknown labeling error";
            try { std::rethrow_exception(error); }
            catch (const SqlError& e) { message = e.what(); labelStore().reset(); }
            catch (const std::exception& e) { message = e.what(); }
            catch (...) {}
            if (item.task) {
                try { failTask(ensureLabelStore(), *item.task, message); }
                catch (const std::exception& e) { message += "; task failure persistence: " + std::string(e.what()); }
            }
            item.heartbeat.reset();
            output.emitError(item.sequence, item.prepared.recording.path, message);
        });
}

} // namespace

int main(int argc, char **argv) {
    try {
        struct MysqlLibrary {
            MysqlLibrary() {
                if (mysql_library_init(0, nullptr, nullptr) != 0)
                    throw std::runtime_error("mysql_library_init failed");
            }
            ~MysqlLibrary() { mysql_library_end(); }
        };
        // Constructed before Store's TLS cleanup, so main-thread cleanup runs
        // first on exit. All worker threads are joined before main returns.
        thread_local MysqlLibrary mysqlLibrary;
        loadEnvironment();
        configureLoggerFromEnv();
        const std::string mode = argc > 1 ? argv[1] : "";
        struct Lifecycle {
            Json fields;
            ~Lifecycle() { LOG_INFO_KV("worker", "process shutdown", fields); }
        } lifecycle{Json{{"mode", mode}, {"LABEL_WORKERS", env::boundedInt("LABEL_WORKERS", 4, 1, 32)},
            {"LOG_LEVEL", env::envOrDef("LOG_LEVEL", "INFO")}, {"LOG_FORMAT", env::envOrDef("LOG_FORMAT", "text")}}};
        LOG_INFO_KV("worker", "process startup", lifecycle.fields);
        if (mode == "init-db" && argc == 2) {
            Store db(true);
            std::cout << "Schema initialized\n";
        } else if (mode == "http" && argc == 2) {
            serveHttp();
        } else if (mode == "run" && argc >= 3 && argc <= 6) {
            Store db;
            Recording input{argc > 3 ? argv[3] : "", argv[2], argc > 4 ? argv[4] : "", argc > 5 ? argv[5] : ""};
            std::cout << runRecording(db, input).dump(2) << '\n';
        } else if (mode == "batch" && argc == 3) {
            std::vector<fs::path> files;
            for (const auto &entry : fs::directory_iterator(argv[2]))
                if (entry.is_regular_file() && supportedAudio(entry.path()))
                    files.push_back(entry.path());
            std::sort(files.begin(), files.end());
            installWorkerSignals();
            std::optional<Store> db;
            const int workers = env::boundedInt("LABEL_WORKERS", 4, 1, 32);
            LabelOutput output(true);
            auto stage = workers > 1 ? makeLabelStage(workers, output) : nullptr;
            for (size_t i = 0; i < files.size(); ++i) {
                if (stopWorker.load(std::memory_order_relaxed) ||
                    (stage && !stage->waitForSpace([] { return stopWorker.load(std::memory_order_relaxed); }))) break;
                const auto& file = files[i];
                try {
                    if (!db) db.emplace();
                    Recording rec{"", file.string(), {}, {}};
                    if (stage) {
                        if (!stage->push({prepareRecording(*db, std::move(rec)), {}, {}, i}))
                            throw std::runtime_error("label queue closed before handoff");
                    } else output.emit(i, runRecording(*db, std::move(rec)).dump());
                } catch (const SqlError &e) {
                    db.reset();
                    output.emitError(i, file.string(), e.what());
                } catch (const std::exception &e) {
                    // Preserve sorted directory output order, including failures.
                    output.emitError(i, file.string(), e.what());
                }
            }
            if (stage) { stage->close(); stage->join(); }
            LOG_INFO_KV("worker", "graceful drain completed", {{"mode", mode}, {"LABEL_WORKERS", workers}});
            return output.failed() ? 1 : 0;
        } else if (mode == "relabel" && (argc == 3 || argc == 4)) {
            Store db;
            std::cout << relabel(db, argv[2], argc == 4 ? argv[3] : "").dump(2) << '\n';
        } else if (mode == "relabel-batch" && argc == 3) {
            std::ifstream in(argv[2]);
            if (!in) throw std::runtime_error("cannot open call_id list: " + std::string(argv[2]));
            std::vector<std::string> ids;
            for (std::string line; std::getline(in, line);) {
                line = trim(line);
                if (!line.empty() && line.front() != '#') ids.push_back(std::move(line));
            }
            const int workers = env::boundedInt("LABEL_WORKERS", 4, 1, 32);
            const size_t batchSize = static_cast<size_t>(env::boundedInt("DASHSCOPE_BATCH_SIZE", 1, 1, 20));
            std::atomic<size_t> cursor{0}, okCount{0}, failCount{0};
            std::mutex outMutex;
            std::vector<std::jthread> pool;
            pool.reserve(static_cast<size_t>(workers));
            for (int w = 0; w < workers; ++w) {
                pool.emplace_back([&] {
                    std::optional<Store> db;
                    while (true) {
                        const size_t start = cursor.fetch_add(batchSize, std::memory_order_relaxed);
                        if (start >= ids.size()) break;
                        const size_t end = std::min(ids.size(), start + batchSize);
                        std::vector<std::string> chunk(ids.begin() + static_cast<std::ptrdiff_t>(start),
                                                       ids.begin() + static_cast<std::ptrdiff_t>(end));
                        try {
                            if (!db) db.emplace();
                            auto results = chunk.size() > 1 ? relabelBatch(*db, chunk)
                                                            : std::vector<Json>{relabel(*db, chunk[0])};
                            okCount.fetch_add(results.size(), std::memory_order_relaxed);
                            std::lock_guard lock(outMutex);
                            for (const auto& res : results) std::cout << res.dump() << '\n';
                        } catch (const SqlError& e) {
                            db.reset();
                            failCount.fetch_add(chunk.size(), std::memory_order_relaxed);
                            LOG_ERROR("worker", chunk.front() + ": " + e.what());
                        } catch (const std::exception& e) {
                            failCount.fetch_add(chunk.size(), std::memory_order_relaxed);
                            LOG_ERROR("worker", chunk.front() + ": " + e.what());
                        }
                    }
                });
            }
            pool.clear();
            LOG_INFO_KV("worker", "relabel-batch completed",
                        {{"total", ids.size()},
                         {"batch_size", batchSize},
                         {"succeeded", okCount.load()},
                         {"failed", failCount.load()}});
            return failCount.load() > 0 ? 1 : 0;
        } else if (mode == "offline-once" && argc == 2) {
            Store db;
            processOneTask(db);
        } else if (mode == "offline-worker" && argc == 2) {
            installWorkerSignals();
            const int workers = env::boundedInt("LABEL_WORKERS", 4, 1, 32);
            LabelOutput output(false);
            auto stage = workers > 1 ? makeLabelStage(workers, output) : nullptr;

            std::optional<Store> db;
            auto idleBackoff = std::chrono::milliseconds(200);
            while (!stopWorker.load(std::memory_order_relaxed)) {
                try {
                    if (!db)
                        db.emplace();
                    if (stopWorker.load(std::memory_order_relaxed))
                        break;
                    if (stage) {
                        if (!stage->waitForSpace([] { return stopWorker.load(std::memory_order_relaxed); })) break;
                        if (auto task = db->claim()) {
                            std::shared_ptr<TaskHeartbeat> heartbeat;
                            try {
                                heartbeat = std::make_shared<TaskHeartbeat>(*task);
                                auto prepared = prepareRecording(*db, task->recording, &*task);
                                // A claimed task is always handed off, even when a
                                // signal arrives during ASR. Consumers drain it.
                                if (!stage->push({std::move(prepared), *task, heartbeat}))
                                    throw std::runtime_error("label queue closed before handoff");
                            } catch (const std::exception& e) {
                                failTask(*db, *task, e.what());
                                throw;
                            }
                            idleBackoff = std::chrono::milliseconds(200);
                            continue;
                        }
                    } else if (processOneTask(*db)) {
                        idleBackoff = std::chrono::milliseconds(200);
                        continue;
                    }
                } catch (const SqlError &e) {
                    db.reset();
                    LOG_ERROR("worker", e.what());
                } catch (const std::exception &e) {
                    LOG_ERROR("worker", e.what());
                }
                const auto deadline = std::chrono::steady_clock::now() + idleBackoff;
                while (!stopWorker.load(std::memory_order_relaxed)) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) break;
                    // Signal handlers only set the atomic flag; check it at least every 50 ms.
                    std::this_thread::sleep_until(std::min(deadline, now + std::chrono::milliseconds(50)));
                }
                idleBackoff = std::min(idleBackoff * 2, std::chrono::milliseconds(1500));
            }
            if (stage) { stage->close(); stage->join(); }
            LOG_INFO_KV("worker", "graceful drain completed", {{"mode", mode}, {"LABEL_WORKERS", workers}});
        } else {
            std::cerr << "voice_risk_mvp init-db | run <audio> [call_id [caller_number [callee_number]]]"
                         " | batch <directory> | relabel <call_id> [transcript_id]"
                         " | relabel-batch <call_id_file> | offline-once | offline-worker | http\n";
            return 2;
        }
    } catch (const std::exception &e) {
        LOG_ERROR("worker", e.what());
        return 1;
    }
}
