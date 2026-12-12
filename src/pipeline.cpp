#include "pipeline.h"
#include "audio_path_safety.h"
#include "dashscope_client.h"
#include "env_utils.h"
#include "logger.h"
#include "object_store.h"
#include "packet_recording.h"
#include "phone_normalizer.h"
#include "recording_asr.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <regex>
#include <thread>

namespace fs = std::filesystem;
namespace vr {
namespace {

struct PipelineStage {
    const char *stage;
    LogClock::time_point start = LogClock::now();
    int exceptions = std::uncaught_exceptions();
    ~PipelineStage() noexcept {
        try {
            if (std::uncaught_exceptions() > exceptions)
                LOG_ERROR_KV("pipeline", "recording stage failed",
                             {{"stage", stage}, {"outcome", "failure"}, {"latency_ms", elapsedMs(start)}});
        } catch (...) {
        }
    }
};

struct LabelTimings {
    int64_t llmMs = 0;
};

int64_t parseCallTimeFromText(const std::string &text) {
    using namespace std::chrono;
    static const std::regex stamp(R"((?:^|[^0-9])(20[0-9]{12})(?![0-9]))");
    int64_t last = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), stamp), end; it != end; ++it) {
        const auto digits = (*it)[1].str();
        auto part = [&](size_t pos) { return std::stoi(digits.substr(pos, 2)); };
        year_month_day date{year(std::stoi(digits.substr(0, 4))), month(part(4)), day(part(6))};
        int h = part(8), min = part(10), sec = part(12);
        if (date.ok() && h < 24 && min < 60 && sec < 60)
            last = duration_cast<seconds>((sys_days(date) + hours(h - 8) + minutes(min) + seconds(sec))
                                              .time_since_epoch())
                       .count();
    }
    return last;
}

int64_t recordingTime(const Recording &rec) {
    if (rec.time > 0)
        return rec.time;
    auto fromFile = parseCallTimeFromText(fs::path(rec.path).filename().string());
    return fromFile > 0 ? fromFile : parseCallTimeFromText(rec.call);
}

Json transcriptFromAsr(const Recording &rec, const Json &asr, int channels) {
    const auto duration = asr.at("duration_ms").get<int64_t>();
    const auto language = asr.at("detected_language").get<std::string>();
    if (duration <= 0 || language.empty() || language.size() > 32)
        throw std::invalid_argument("invalid ASR duration or language");
    auto segments = readAsrSegments(asr.at("segments"), channels);
    Json data = {{"call_id", rec.call},
                 {"call_time", recordingTime(rec)},
                 {"duration_ms", duration},
                 {"detected_language", language},
                 {"segments", Json::array()}};
    int segId = 0;
    for (const auto &s : segments) {
        data["segments"].push_back({{"segment_id", ++segId},
                                    {"start_ms", s.start_ms},
                                    {"end_ms", s.end_ms},
                                    {"raw_text", s.raw_text},
                                    {"speaker_id", s.speaker_id},
                                    {"speaker_role", s.speaker_role},
                                    {"speaker_role_confidence", s.speaker_role_confidence},
                                    {"asr_confidence", s.asr_confidence}});
    }
    return data;
}

double hundredths(double v) { return std::round(v * 100.0) / 100.0; }

void roundScoreField(Json &obj, const char *key) {
    if (obj.contains(key) && obj[key].is_number())
        obj[key] = hundredths(obj[key].get<double>());
}

Json normalizeScores(Json out) {
    roundScoreField(out, "customer_type_confidence");
    return out;
}

Json labelTranscriptMeasured(const Json &data, LabelTimings &timings) {
    const auto callId = data.at("call_id").get<std::string>();
    ScopedLogContext context(callId);
    PipelineStage stage{"label"};

    TranscriptCall call;
    call.call_id = callId;
    call.detected_language = data.value("detected_language", std::string("tl-PH"));
    call.call_time = data.value("call_time", int64_t{0});
    if (call.call_time <= 0)
        call.call_time = parseCallTimeFromText(callId);
    if (data.contains("duration_ms") && data.at("duration_ms").is_number_integer() && data.at("duration_ms") > 0)
        call.recording_duration_ms = data.at("duration_ms").get<int64_t>();

    const auto &rawSegments = data.at("segments");
    bool hasUsableText = false;
    int nextId = 0;
    for (const auto &item : rawSegments) {
        Segment s;
        s.segment_id = item.value("segment_id", ++nextId);
        s.raw_text = item.at("raw_text").get<std::string>();
        s.start_ms = item.at("start_ms").get<int64_t>();
        s.end_ms = item.at("end_ms").get<int64_t>();
        s.speaker_id = item.at("speaker_id").get<std::string>();
        s.speaker_role = item.value("speaker_role", std::string("unknown"));
        s.speaker_role_confidence = item.value("speaker_role_confidence", 0.0f);
        s.asr_confidence = item.value("asr_confidence", 1.0f);
        if (isUsableTranscriptText(s.raw_text))
            hasUsableText = true;
        call.segments.push_back(std::move(s));
    }

    Json out;
    int64_t llmMs = 0;
    if (!hasUsableText) {
        out = unavailableLabels(call.segments.empty() ? "empty_transcript" : "noise_only");
    } else {
        const auto llmStart = LogClock::now();
        out = normalizeScores(inferWithLlm(call));
        llmMs = timings.llmMs = elapsedMs(llmStart);
    }
    LOG_INFO_KV("pipeline", "labeling completed",
                {{"stage", "label"},
                 {"outcome", "success"},
                 {"llm_ms", llmMs},
                 {"labels_ms", elapsedMs(stage.start)},
                 {"customer_type", out["customer_type"]},
                 {"classification_status", out["user_type"]["classification_status"]}});
    return out;
}

} // namespace

bool supportedAudio(const fs::path &path) {
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return ext == ".rec" || ext == ".mp3" || ext == ".wav" || ext == ".m4a" || ext == ".flac";
}

Json labelTranscript(const Json &data) {
    LabelTimings timings;
    return labelTranscriptMeasured(data, timings);
}

Json relabel(Store &store, const std::string &call, const std::string &id) {
    ScopedLogContext context(call);
    PipelineStage stage{"relabel"};
    auto t = store.transcript(call, id);
    if (!t)
        throw std::runtime_error("transcript not found");
    LabelTimings timings;
    auto labels = labelTranscriptMeasured(t->data, timings);
    const auto saveStart = LogClock::now();
    auto result = store.saveLabels(call, *t, labels);
    LOG_INFO_KV("pipeline", "relabel completed",
                {{"stage", "relabel"},
                 {"outcome", "success"},
                 {"db_save_ms", elapsedMs(saveStart)},
                 {"total_ms", elapsedMs(stage.start)},
                 {"llm_ms", timings.llmMs},
                 {"customer_type", labels["customer_type"]},
                 {"classification_status", labels["user_type"]["classification_status"]}});
    return result;
}

std::vector<Json> relabelBatch(Store &store, const std::vector<std::string> &callIds) {
    if (callIds.empty()) return {};
    if (callIds.size() == 1) return {relabel(store, callIds[0])};

    std::vector<Transcript> transcripts;
    std::vector<TranscriptCall> calls;
    transcripts.reserve(callIds.size());
    calls.reserve(callIds.size());

    for (const auto &cid : callIds) {
        auto t = store.transcript(cid);
        if (!t)
            throw std::runtime_error("transcript not found: " + cid);
        const auto &data = t->data;
        TranscriptCall call;
        call.call_id = data.at("call_id").get<std::string>();
        call.detected_language = data.value("detected_language", std::string("tl-PH"));
        call.call_time = data.value("call_time", int64_t{0});
        if (call.call_time <= 0)
            call.call_time = parseCallTimeFromText(call.call_id);
        if (data.contains("duration_ms") && data.at("duration_ms").is_number_integer() && data.at("duration_ms") > 0)
            call.recording_duration_ms = data.at("duration_ms").get<int64_t>();
        int nextId = 0;
        for (const auto &item : data.at("segments")) {
            Segment s;
            s.segment_id = item.value("segment_id", ++nextId);
            s.raw_text = item.at("raw_text").get<std::string>();
            s.start_ms = item.at("start_ms").get<int64_t>();
            s.end_ms = item.at("end_ms").get<int64_t>();
            s.speaker_id = item.at("speaker_id").get<std::string>();
            s.speaker_role = item.value("speaker_role", std::string("unknown"));
            s.speaker_role_confidence = item.value("speaker_role_confidence", 0.0f);
            s.asr_confidence = item.value("asr_confidence", 1.0f);
            call.segments.push_back(std::move(s));
        }
        transcripts.push_back(std::move(*t));
        calls.push_back(std::move(call));
    }

    const auto llmStart = LogClock::now();
    auto rawLabels = inferBatchWithLlm(calls);
    const auto llmMs = elapsedMs(llmStart);

    std::vector<Json> saved;
    saved.reserve(callIds.size());
    for (size_t i = 0; i < callIds.size(); ++i) {
        auto labels = normalizeScores(std::move(rawLabels[i]));
        saved.push_back(store.saveLabels(callIds[i], transcripts[i], labels));
    }
    LOG_INFO_KV("pipeline", "relabel batch chunk completed",
                {{"stage", "relabel_batch"},
                 {"batch_size", callIds.size()},
                 {"llm_ms", llmMs}});
    return saved;
}

PreparedRecording prepareRecording(Store &store, Recording rec, const Task *task) {
    parseRecordingPartiesFromFilename(rec.path, rec.caller, rec.callee);
    fs::path audio(rec.path);
    if (rec.call.empty())
        rec.call = audio.stem().string();
    ScopedLogContext context(rec.call, task ? std::to_string(task->id) : "");
    PipelineStage stage{"prepare"};
    if (!supportedAudio(audio))
        throw std::invalid_argument("unsupported recording extension");
    int64_t downloadMs = 0, asrMs = 0;
    LOG_INFO_KV("pipeline", "recording preparation started", {{"stage", "prepare"}});
    RecordingScratch scratch;
    const bool remote = isObjectUri(rec.path);
    const bool local = !remote && fs::is_regular_file(audio);
    if (task && !remote && (local || isAbsoluteAudioPath(rec.path)) && !allowedLocalAudio(audio))
        throw std::invalid_argument("invalid recording path");
    if (!local) {
        if (task && !remote && isAbsoluteAudioPath(rec.path))
            throw std::runtime_error("local audio file not found");
        if (!task && !rec.path.starts_with("oss://") && !rec.path.starts_with("s3://"))
            throw std::runtime_error("local audio file not found");
        audio = scratch.path / ("input" + audio.extension().string());
        PipelineStage download{"download"};
        if (!downloadAudio(rec.path, audio.string()))
            throw std::runtime_error("object download failed");
        downloadMs = elapsedMs(download.start);
        LOG_INFO_KV("pipeline", "OSS download completed",
                    {{"stage", "download"}, {"outcome", "success"}, {"download_ms", downloadMs}});
    }
    const auto cfg = whisperConfigFromEnv();
    const auto audioHash = objectFileSha256Hex(audio.string());
    if (audioHash.empty())
        throw std::runtime_error("cannot hash recording");
    const auto artifactDir = env::envOrDef("ASR_ARTIFACT_DIR", "");
    const bool external = !artifactDir.empty();
    Json asr;
    int channels;
    std::string id;
    if (external) {
        std::ifstream input(fs::path(artifactDir) / (audioHash + ".json"));
        if (!input)
            throw std::runtime_error("external ASR result missing for recording");
        input >> asr;
        channels = asr.at("channels").get<int>();
        if (channels <= 0 || channels > 64 || asr.at("schema_version") != 1 ||
            asr.at("audio_sha256") != audioHash ||
            asr.at("asr_fingerprint") !=
                asrFingerprint(audioHash, cfg, channels, asr.at("packet_capture").get<bool>()))
            throw std::invalid_argument("external ASR result does not match recording or Whisper configuration");
        id = externalAsrId(asr);
    } else {
        const auto original = audio;
        audio = unpackPacketRecording(audio, scratch.path);
        channels = probeChannelCount(audio);
        id = asrFingerprint(audioHash, cfg, channels, audio != original);
    }
    auto t = store.transcript(rec.call, id);
    const bool cached = t.has_value();
    if (!t) {
        {
            PipelineStage asrStage{"asr"};
            if (!external)
                asr = transcribeRecordingAudio(audio, scratch.path, channels, cfg);
            asrMs = elapsedMs(asrStage.start);
            LOG_INFO_KV("pipeline", "ASR completed",
                        {{"stage", "asr"},
                         {"outcome", "success"},
                         {"asr_ms", asrMs},
                         {"segment_count", asr.at("segments").size()},
                         {"source", external ? "external" : "whisper"}});
        }
        auto data = transcriptFromAsr(rec, asr, channels);
        if (external)
            data["asr_source"] = "external";
        const auto saveStart = LogClock::now();
        store.saveTranscript({id, rec.caller, rec.callee, std::move(data)},
                             fs::path(cfg.modelPath).filename().string());
        LOG_INFO_KV("pipeline", "transcript saved",
                    {{"stage", "transcript_save"}, {"db_save_ms", elapsedMs(saveStart)}});
        t = store.transcript(rec.call, id);
        if (!t)
            throw std::runtime_error("persisted transcript missing");
    }
    if (!rec.caller.empty())
        t->caller = rec.caller;
    if (!rec.callee.empty())
        t->callee = rec.callee;
    LOG_INFO_KV("pipeline", "recording prepared",
                {{"stage", "prepared"},
                 {"download_ms", downloadMs},
                 {"asr_ms", asrMs},
                 {"asr_cached", cached},
                 {"segment_count", t->data.at("segments").size()},
                 {"total_ms", elapsedMs(stage.start)}});
    return {std::move(rec), std::move(*t), stage.start, downloadMs, asrMs};
}

Json finishRecording(Store &store, const PreparedRecording &prepared, const Task *task) {
    ScopedLogContext context(prepared.recording.call, task ? std::to_string(task->id) : "");
    PipelineStage stage{"finish"};
    LabelTimings timings;
    auto labels = labelTranscriptMeasured(prepared.transcript.data, timings);
    const auto labelsMs = elapsedMs(stage.start);
    const auto saveStart = LogClock::now();
    auto result = store.saveLabels(prepared.recording.call, prepared.transcript, labels, task);
    LOG_INFO_KV("pipeline", "recording completed",
                {{"stage", "done"},
                 {"outcome", "success"},
                 {"db_save_ms", elapsedMs(saveStart)},
                 {"total_ms", elapsedMs(prepared.startedAt)},
                 {"download_ms", prepared.downloadMs},
                 {"asr_ms", prepared.asrMs},
                 {"labels_ms", labelsMs},
                 {"llm_ms", timings.llmMs},
                 {"customer_type", labels["customer_type"]},
                 {"classification_status", labels["user_type"]["classification_status"]}});
    return result;
}

Json runRecording(Store &store, Recording rec, const Task *task) {
    return finishRecording(store, prepareRecording(store, std::move(rec), task), task);
}

struct TaskHeartbeat::Impl {
    Task task;
    std::condition_variable_any timer;
    std::mutex mutex;
    std::jthread thread;
    explicit Impl(Task claimed)
        : task(std::move(claimed)),
          thread([this](std::stop_token stop) {
              ScopedLogContext context(task.recording.call, std::to_string(task.id));
              std::unique_lock lock(mutex);
              while (!stop.stop_requested()) {
                  timer.wait_for(lock, stop, std::chrono::minutes(1), [] { return false; });
                  if (stop.stop_requested())
                      break;
                  try {
                      if (!Store().renew(task)) {
                          LOG_WARN("pipeline", "lease renewal failed: task ownership lost");
                          break;
                      }
                  } catch (const std::exception &e) {
                      LOG_WARN("pipeline", std::string("lease renewal: ") + e.what());
                  }
              }
          }) {}
};

TaskHeartbeat::TaskHeartbeat(Task task) : impl_(std::make_unique<Impl>(std::move(task))) {}
TaskHeartbeat::~TaskHeartbeat() = default;

void failTask(Store &store, const Task &task, const std::string &message) {
    try {
        store.fail(task, message);
    } catch (const std::exception &first) {
        LOG_WARN("pipeline", std::string("task failure persistence reconnect: ") + first.what());
        try {
            Store().fail(task, message);
        } catch (const std::exception &retry) {
            LOG_ERROR("pipeline", std::string("task failure persistence: ") + retry.what());
        }
    }
}

bool processOneTask(Store &store) {
    auto task = store.claim();
    if (!task)
        return false;
    ScopedLogContext context(task->recording.call, std::to_string(task->id));
    PipelineStage stage{"task"};
    std::unique_ptr<TaskHeartbeat> heartbeat;
    try {
        heartbeat = std::make_unique<TaskHeartbeat>(*task);
        std::cout << runRecording(store, task->recording, &*task).dump() << std::endl;
    } catch (const std::exception &e) {
        failTask(store, *task, e.what());
        throw;
    }
    return true;
}

} // namespace vr
