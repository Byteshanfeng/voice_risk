#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#if __has_include(<mysql.h>)
#include <mysql.h>
#elif __has_include(<mysql/mysql.h>)
#include <mysql/mysql.h>
#else
#include <mysql.h>
#endif
#include <nlohmann/json.hpp>

namespace vr {
using Json = nlohmann::json;
struct Recording {
    std::string call, path, caller, callee;
    int64_t time = 0;
};
struct Task {
    Recording recording;
    uint64_t id;
    unsigned attempt;
};
struct Transcript {
    std::string id, caller, callee;
    Json data;
};

void loadEnvironment();

struct SqlError : std::runtime_error {
    unsigned code;
    explicit SqlError(MYSQL *db);
};

class Store {
  public:
    explicit Store(bool initialize = false);
    bool enqueue(Recording rec);
    std::optional<Task> claim();
    bool renew(const Task &task);
    void fail(const Task &task, const std::string &error);
    std::optional<Transcript> transcript(const std::string &call, const std::string &id = "");
    void saveTranscript(const Transcript &transcript, const std::string &model);
    Json saveLabels(const std::string &call, const Transcript &transcript, Json labels,
                    const Task *task = nullptr);
    Json calls(const std::string &caller, const std::string &callee, const std::string &call, unsigned limit,
               unsigned offset, const std::string &customerType = "");
    Json metrics();

  private:
    // Keep cleanup alive until every connection on this thread has closed,
    // including connections held by other thread_local objects.
    std::shared_ptr<void> threadCleanup;
    std::unique_ptr<MYSQL, decltype(&mysql_close)> db;
    void execute(const std::string &sql);
    using Rows = std::vector<std::vector<std::string>>;
    Rows rows(const std::string &sql);
};
} // namespace vr
