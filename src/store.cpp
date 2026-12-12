#include "store.h"
#include "env_utils.h"
#include "phone_normalizer.h"
#include <chrono>
#include <fstream>
#include <random>
#include <regex>
#include <stdexcept>
#include <thread>

namespace vr {
SqlError::SqlError(MYSQL *db) : std::runtime_error(mysql_error(db)), code(mysql_errno(db)) {}

namespace {
// Hexadecimal string literals keep arbitrary UTF-8 data independent of SQL escaping modes.
std::string literal(std::string_view value) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out = "CONVERT(X'";
    out.reserve(26 + 2 * value.size());
    for (unsigned char c : value) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out + "' USING utf8mb4)";
}

std::string sqlValue(const Json &value) {
    if (value.is_null())
        return "NULL";
    if (value.is_boolean())
        return value.get<bool>() ? "1" : "0";
    if (value.is_number())
        return value.dump();
    if (value.is_string())
        return literal(value.get_ref<const std::string &>());
    return literal(value.dump());
}

struct Transaction {
    MYSQL *db;
    explicit Transaction(MYSQL *connection) : db(connection) {
        if (mysql_query(db, "START TRANSACTION"))
            throw SqlError(db);
    }
    ~Transaction() {
        if (db)
            mysql_rollback(db);
    }
    void commit() {
        if (mysql_commit(db))
            throw SqlError(db);
        db = nullptr;
    }
};

std::string ownership(const Task &t) {
    return "id=" + std::to_string(t.id) + " AND status='leased' AND attempts=" + std::to_string(t.attempt) +
           " AND leased_until > NOW(3)";
}

bool isValidUtf8(std::string_view s, size_t &codepoints) {
    codepoints = 0;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            ++i;
        } else if ((c & 0xE0) == 0xC0) {
            if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i + 1]) & 0xC0) != 0x80 || c < 0xC2)
                return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= s.size()) return false;
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) return false;
            if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= s.size() || c > 0xF4) return false;
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return false;
            if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) return false;
            i += 4;
        } else {
            return false;
        }
        ++codepoints;
    }
    return true;
}

void checkText(const std::string &value, size_t chars, bool required) {
    size_t length = 0;
    if ((required && trim(value).empty()) || value.find('\0') != std::string::npos ||
        value.size() > chars * 4 || !isValidUtf8(value, length) || length > chars)
        throw std::invalid_argument("missing or invalid recording metadata");
}
} // namespace

void loadEnvironment() {
    std::ifstream file(".env");
    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        auto pos = line.find('=');
        if (line.empty() || line.front() == '#' || pos == std::string::npos)
            continue;
        auto key = trim(line.substr(0, pos));
        auto val = trim(line.substr(pos + 1));
        if (val.size() >= 2 && (val.front() == '"' || val.front() == '\'') && val.back() == val.front())
            val = val.substr(1, val.size() - 2);
        if (!key.empty())
            setenv(key.c_str(), val.c_str(), 0);
    }
}

Store::Store(bool initialize) : db(mysql_init(nullptr), mysql_close) {
    if (!db)
        throw std::runtime_error("mysql_init failed");
    // mysql_init initializes the current thread. Share its RAII guard with
    // live connections so TLS destruction order cannot end it before mysql_close.
    struct MysqlThreadCleanup { ~MysqlThreadCleanup() { mysql_thread_end(); } };
    thread_local auto cleanup = std::make_shared<MysqlThreadCleanup>();
    threadCleanup = cleanup;
    auto database = env::envOrDef("MYSQL_DATABASE", "voice_risk_mvp");
    if (!std::regex_match(database, std::regex("[A-Za-z0-9_]{1,64}")))
        throw std::invalid_argument("invalid MYSQL_DATABASE");
    const unsigned connectTimeout = env::boundedInt("MYSQL_CONNECT_TIMEOUT_SEC", 5, 1, 300);
    const unsigned ioTimeout = 30;
    if (mysql_options(db.get(), MYSQL_SET_CHARSET_NAME, "utf8mb4") ||
        mysql_options(db.get(), MYSQL_OPT_CONNECT_TIMEOUT, &connectTimeout) ||
        mysql_options(db.get(), MYSQL_OPT_READ_TIMEOUT, &ioTimeout) ||
        mysql_options(db.get(), MYSQL_OPT_WRITE_TIMEOUT, &ioTimeout))
        throw SqlError(db.get());
    if (!mysql_real_connect(db.get(), env::envOrDef("MYSQL_HOST", "127.0.0.1").c_str(),
                            env::envOrDef("MYSQL_USER", "voice_risk").c_str(),
                            env::envOrDef("MYSQL_PASSWORD", "").c_str(),
                            initialize ? nullptr : database.c_str(),
                            std::stoul(env::envOrDef("MYSQL_PORT", "3307")), nullptr, CLIENT_FOUND_ROWS))
        throw SqlError(db.get());
    if (initialize) {
        std::ifstream schema(std::string(MVP_SOURCE_DIR) + "/deploy/mysql/schema.sql");
        if (!schema)
            throw std::runtime_error("cannot read deploy/mysql/schema.sql");
        std::string statement;
        while (std::getline(schema, statement, ';')) {
            statement = trim(statement);
            if (statement.empty())
                continue;
            if (statement.starts_with("CREATE DATABASE") || statement.starts_with("USE ")) {
                constexpr std::string_view placeholder = "voice_risk_mvp";
                if (const auto pos = statement.find(placeholder); pos != std::string::npos)
                    statement.replace(pos, placeholder.size(), "`" + database + "`");
            }
            execute(statement);
        }
        auto addColumnIfMissing = [&](std::string_view table, std::string_view column, std::string_view definition) {
            const std::string tableName(table);
            const std::string columnName(column);
            if (!rows("SHOW COLUMNS FROM " + tableName + " LIKE '" + columnName + "'").empty())
                return;
            try {
                execute("ALTER TABLE " + tableName + " ADD COLUMN " + columnName + " " + std::string(definition));
            } catch (const SqlError &e) {
                if (e.code != 1060) throw;
            }
        };
        // Upgrade databases created before audit columns and row IDs were introduced.
        for (const auto* table : {"offline_tasks", "call_transcripts", "call_labels"}) {
            const char* updatedAtDef = (std::string_view(table) == "offline_tasks")
                ? "TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)"
                : "TIMESTAMP(3) NULL DEFAULT NULL ON UPDATE CURRENT_TIMESTAMP(3)";
            for (const auto& [column, definition] : {
                     std::pair{"created_by", "VARCHAR(64) NULL DEFAULT NULL"},
                     std::pair{"updated_at", updatedAtDef},
                     std::pair{"updated_by", "VARCHAR(64) NULL DEFAULT NULL"}}) {
                addColumnIfMissing(table, column, definition);
            }
        }
        for (const auto* table : {"call_transcripts", "call_labels"})
            addColumnIfMissing(table, "id", "BIGINT UNSIGNED NOT NULL AUTO_INCREMENT UNIQUE FIRST");
        // Upgrade call_labels with pure-LLM customer_type and user_type columns.
        for (const auto& [column, definition] : {
                 std::pair{"customer_type", "VARCHAR(32) NULL"},
                 std::pair{"customer_type_confidence", "DECIMAL(5,2) NULL"},
                 std::pair{"is_lending_user", "TINYINT(1) NULL"},
                 std::pair{"is_gaming_user", "TINYINT(1) NULL"},
                 std::pair{"classification_status", "VARCHAR(32) NULL"},
                 std::pair{"matched_groups", "JSON NULL"},
                 std::pair{"matched_keywords", "JSON NULL"}}) {
            addColumnIfMissing("call_labels", column, definition);
        }
        auto addIndexIfMissing = [&](const std::string& table, const std::string& indexName,
                                     const std::string& cols) {
            if (!rows("SHOW INDEX FROM " + table + " WHERE Key_name=" + literal(indexName)).empty())
                return;
            try {
                execute("ALTER TABLE " + table + " ADD INDEX " + indexName + " (" + cols + ")");
            } catch (const SqlError &e) {
                if (e.code != 1061) throw;
            }
        };
        addIndexIfMissing("call_labels", "idx_labels_customer_type", "customer_type, created_at");
        addIndexIfMissing("call_labels", "idx_labels_user_type", "is_lending_user, is_gaming_user, created_at");
        addIndexIfMissing("call_labels", "idx_labels_created", "created_at, call_id");
        addIndexIfMissing("call_labels", "idx_labels_classification_status", "classification_status, created_at");
        addIndexIfMissing("offline_tasks", "idx_offline_leased", "status, leased_until");
    }
}

void Store::execute(const std::string &sql) {
    if (mysql_real_query(db.get(), sql.data(), sql.size()))
        throw SqlError(db.get());
}

Store::Rows Store::rows(const std::string &sql) {
    execute(sql);
    std::unique_ptr<MYSQL_RES, decltype(&mysql_free_result)> result(mysql_store_result(db.get()),
                                                                    mysql_free_result);
    if (!result)
        throw SqlError(db.get());
    Rows records;
    while (auto row = mysql_fetch_row(result.get())) {
        const auto lengths = mysql_fetch_lengths(result.get());
        auto &out = records.emplace_back();
        for (unsigned i = 0; i < mysql_num_fields(result.get()); ++i)
            out.emplace_back(row[i] ? row[i] : "", row[i] ? lengths[i] : 0);
    }
    return records;
}

bool Store::enqueue(Recording rec) {
    parseRecordingPartiesFromFilename(rec.path, rec.caller, rec.callee);
    checkText(rec.call, 128, true);
    checkText(rec.path, 512, true);
    checkText(rec.caller, 128, false);
    checkText(rec.callee, 128, false);
    if (rec.time < 0 || rec.time > 253402300799LL)
        throw std::invalid_argument("invalid call_time_epoch");
    try {
        execute("INSERT INTO offline_tasks(call_id,audio_path,caller_number,callee_number,call_time_epoch,created_by) "
                "VALUES(" +
                literal(rec.call) + "," + literal(rec.path) + "," + literal(rec.caller) + "," +
                literal(rec.callee) + "," + std::to_string(rec.time) + ",'voice_risk_mvp')");
        return true;
    } catch (const SqlError &e) {
        if (e.code != 1062)
            throw;
        auto existing = rows(
            "SELECT audio_path,caller_number,callee_number,call_time_epoch FROM offline_tasks WHERE call_id=" +
            literal(rec.call));
        if (existing.empty() || existing[0][0] != rec.path || existing[0][1] != rec.caller ||
            existing[0][2] != rec.callee || existing[0][3] != std::to_string(rec.time))
            throw std::domain_error("call_id already queued with different recording metadata");
        return false;
    }
}

std::optional<Task> Store::claim() {
    execute("UPDATE offline_tasks SET status='failed',error_message='final lease expired',leased_until=NULL,"
            "completed_at=NOW(3),updated_by='voice_risk_mvp' WHERE status='leased' AND leased_until<=NOW(3) AND attempts>=3");
    Transaction tx(db.get());
    auto found = rows("SELECT id,call_id,audio_path,caller_number,callee_number,call_time_epoch,attempts "
                      "FROM offline_tasks WHERE (status='pending' AND available_at<=NOW(3)) OR "
                      "(status='leased' AND leased_until<=NOW(3) AND attempts<3) ORDER BY available_at,id "
                      "LIMIT 1 FOR UPDATE SKIP LOCKED");
    if (found.empty()) {
        tx.commit();
        return std::nullopt;
    }
    auto &r = found.front();
    Task t{{r[1], r[2], r[3], r[4], std::stoll(r[5])},
           std::stoull(r[0]),
           static_cast<unsigned>(std::stoul(r[6]) + 1)};
    execute("UPDATE offline_tasks SET status='leased', attempts=attempts+1, error_message=NULL,"
            "leased_until=NOW(3)+INTERVAL 5 MINUTE,updated_by='voice_risk_mvp' WHERE id=" +
            std::to_string(t.id));
    tx.commit();
    return t;
}

bool Store::renew(const Task &task) {
    execute("UPDATE offline_tasks SET leased_until=NOW(3)+INTERVAL 5 MINUTE,updated_by='voice_risk_mvp' WHERE " + ownership(task));
    return mysql_affected_rows(db.get()) == 1;
}
void Store::fail(const Task &task, const std::string &error) {
    execute("UPDATE offline_tasks SET status=IF(attempts>=3,'failed','pending'),leased_until=NULL,"
            "completed_at=IF(attempts>=3,NOW(3),NULL),available_at=NOW(3)+INTERVAL 5 SECOND,error_message=" +
            literal(error) + ",updated_by='voice_risk_mvp' WHERE " + ownership(task));
}

std::optional<Transcript> Store::transcript(const std::string &call, const std::string &id) {
    auto found = rows("SELECT transcript_id,caller_number,callee_number,transcript_data FROM call_transcripts "
                      "WHERE call_id=" +
                      literal(call) + (id.empty() ? "" : " AND transcript_id=" + literal(id)) +
                      " ORDER BY created_at DESC,transcript_id DESC LIMIT 1");
    if (found.empty())
        return std::nullopt;
    auto &r = found.front();
    return Transcript{r[0], r[1], r[2], Json::parse(r[3])};
}

void Store::saveTranscript(const Transcript &t, const std::string &model) {
    // A competing worker can finish ASR first. Keep the winning immutable transcript.
    execute("INSERT INTO call_transcripts(call_id,transcript_id,caller_number,callee_number,asr_model,"
            "detected_language,segment_count,transcript_data,created_by) VALUES(" +
            sqlValue(t.data.at("call_id")) + "," + literal(t.id) + "," +
            literal(normalizePhPhoneNumber(t.caller)) + "," + literal(normalizePhPhoneNumber(t.callee)) + "," +
            literal(model) + "," + sqlValue(t.data.at("detected_language")) + "," +
            std::to_string(t.data.at("segments").size()) + "," + literal(t.data.dump()) +
            ",'voice_risk_mvp') ON DUPLICATE KEY UPDATE transcript_id=call_transcripts.transcript_id");
}

Json Store::saveLabels(const std::string &call, const Transcript &t, Json predictions, const Task *task) {
    auto caller = normalizePhPhoneNumber(t.caller), callee = normalizePhPhoneNumber(t.callee);
    Json resultData = {{"callee_number", callee},
                       {"customer_type", predictions.at("customer_type")},
                       {"customer_type_confidence", predictions.at("customer_type_confidence")},
                       {"user_type", predictions.at("user_type")}};
    Json label = resultData;
    label["call_id"] = call;
    label["transcript_id"] = t.id;
    label["caller_number"] = caller;

    Json matchedGroups = Json::array();
    Json matchedKeywords = Json::array();
    auto collectGroups = [&](const Json &groups) {
        for (const auto &g : groups) {
            if (g.at("matched").is_boolean() && g.at("matched").get<bool>()) {
                matchedGroups.push_back(g.at("rule_id"));
                for (const auto &kw : g.at("matched_keywords")) {
                    if (std::find(matchedKeywords.begin(), matchedKeywords.end(), kw) == matchedKeywords.end())
                        matchedKeywords.push_back(kw);
                }
            }
        }
    };
    const auto &ut = predictions.at("user_type");
    collectGroups(ut.at("lending_groups"));
    collectGroups(ut.at("gaming_groups"));

    std::string columns, values;
    auto addDirect = [&](const char *name, const Json &value) {
        columns += "," + std::string(name);
        values += "," + sqlValue(value);
    };
    addDirect("customer_type", predictions.at("customer_type"));
    addDirect("customer_type_confidence", predictions.at("customer_type_confidence"));
    addDirect("is_lending_user", ut.at("is_lending_user"));
    addDirect("is_gaming_user", ut.at("is_gaming_user"));
    addDirect("classification_status", ut.at("classification_status"));
    addDirect("matched_groups", matchedGroups);
    addDirect("matched_keywords", matchedKeywords);
    for (unsigned attempt = 0;; ++attempt) {
        try {
            Transaction tx(db.get());
            if (task) {
                execute("UPDATE offline_tasks SET status='succeeded',leased_until=NULL,completed_at=NOW(3),"
                        "error_message=NULL,updated_by='voice_risk_mvp' WHERE " +
                        ownership(*task));
                if (mysql_affected_rows(db.get()) != 1)
                    throw std::runtime_error("task lease lost");
            }
            // Lock the transcript before reading the latest label version. Different ASR versions
            // of one call can race on the primary key, in which case retry the whole transaction.
            execute("UPDATE call_transcripts SET updated_by=IF(NOT(caller_number <=> " + literal(caller) +
                    ") OR NOT(callee_number <=> " + literal(callee) +
                    "), 'voice_risk_mvp', updated_by),caller_number=" + literal(caller) +
                    ",callee_number=" + literal(callee) + " WHERE call_id=" + literal(call) +
                    " AND transcript_id=" + literal(t.id));
            auto versions =
                rows("SELECT COALESCE(MAX(result_version),0) FROM call_labels WHERE call_id=" + literal(call) +
                     " FOR UPDATE");
            label["result_version"] = std::stoull(versions.at(0).at(0)) + 1;
            execute("INSERT INTO "
                    "call_labels(call_id,result_version,caller_number,callee_number,transcript_id" +
                    columns + ",result_data,created_by) VALUES(" + literal(call) + "," + label["result_version"].dump() +
                    "," + literal(caller) + "," + literal(callee) + "," + literal(t.id) +
                    values + "," + literal(resultData.dump()) + ",'voice_risk_mvp')");
            tx.commit();
            return label;
        } catch (const SqlError &e) {
            if (attempt >= 7 || (e.code != 1062 && e.code != 1213 && e.code != 1205))
                throw;
            thread_local std::mt19937 rng(std::random_device{}());
            std::uniform_int_distribution<int> jitter(10, 50);
            std::this_thread::sleep_for(std::chrono::milliseconds(jitter(rng) * (attempt + 1)));
        }
    }
}

Json Store::calls(const std::string &caller, const std::string &callee, const std::string &call, unsigned limit,
                  unsigned offset, const std::string &customerType, const std::string &classificationStatus) {
    std::string sql = "SELECT l.call_id,l.result_version,l.caller_number,l.transcript_id,l.result_data,t.transcript_data "
                      "FROM call_labels l JOIN call_transcripts t "
                      "USING(call_id,transcript_id) WHERE NOT EXISTS(SELECT 1 FROM call_labels n WHERE "
                      "n.call_id=l.call_id AND n.result_version>l.result_version)";
    if (!caller.empty())
        sql += " AND l.caller_number=" + literal(normalizePhPhoneNumber(caller));
    if (!callee.empty())
        sql += " AND l.callee_number=" + literal(normalizePhPhoneNumber(callee));
    if (!call.empty())
        sql += " AND l.call_id=" + literal(call);
    if (!customerType.empty())
        sql += " AND l.customer_type=" + literal(customerType);
    if (!classificationStatus.empty())
        sql += " AND l.classification_status=" + literal(classificationStatus);
    auto result = Json::array();
    for (const auto &row : rows(sql + " ORDER BY l.created_at DESC,l.call_id LIMIT " + std::to_string(limit) +
                                " OFFSET " + std::to_string(offset))) {
        auto label = Json::parse(row[4]);
        label["call_id"] = row[0];
        label["result_version"] = std::stoull(row[1]);
        label["caller_number"] = row[2];
        label["transcript_id"] = row[3];
        label["transcript_data"] = Json::parse(row[5]);
        result.push_back(std::move(label));
    }
    return result;
}

Json Store::metrics() {
    Json tasks = {{"pending", 0}, {"leased", 0}, {"succeeded", 0}, {"failed", 0}};
    for (const auto &row : rows("SELECT status, COUNT(*) FROM offline_tasks GROUP BY status")) {
        if (!row.empty()) tasks[row[0]] = std::stoull(row[1]);
    }
    Json labels = {{"lending", 0}, {"gaming", 0}, {"both", 0}, {"other", 0}, {"unknown", 0}};
    for (const auto &row : rows(
             "SELECT COALESCE(l.customer_type, 'unknown'), COUNT(*) FROM call_labels l "
             "WHERE NOT EXISTS(SELECT 1 FROM call_labels n WHERE n.call_id=l.call_id AND n.result_version>l.result_version) "
             "GROUP BY COALESCE(l.customer_type, 'unknown')")) {
        if (!row.empty()) labels[row[0]] = std::stoull(row[1]);
    }
    uint64_t transcripts = 0;
    auto tRows = rows("SELECT COUNT(DISTINCT call_id) FROM call_transcripts");
    if (!tRows.empty() && !tRows[0].empty()) transcripts = std::stoull(tRows[0][0]);
    return {{"offline_tasks", std::move(tasks)},
            {"call_labels_latest", std::move(labels)},
            {"call_transcripts_total", transcripts}};
}
} // namespace vr
