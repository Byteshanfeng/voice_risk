#pragma once
#include "store.h"
#include "dashscope_client.h"
#include "types.h"
#include <chrono>
#include <filesystem>

namespace vr {

bool supportedAudio(const std::filesystem::path &path);
Json labelTranscript(const Json &transcript);

// A persisted ASR result can move to a labeling thread without retaining audio,
// Whisper state, scratch files, or the producer's database connection.
struct PreparedRecording {
    Recording recording;
    Transcript transcript;
    std::chrono::steady_clock::time_point startedAt = std::chrono::steady_clock::now();
    int64_t downloadMs = 0, asrMs = 0;
    std::optional<LabelResult> prediction;
    int64_t batchMs = 0;
};

void prepareLabels(const std::vector<PreparedRecording*>& batch);
PreparedRecording prepareRecording(Store &store, Recording rec, const Task *task = nullptr);
Json finishRecording(Store &store, const PreparedRecording &prepared, const Task *task = nullptr);

// Ownership follows the claimed task through ASR, queueing, and label storage.
// Destruction interrupts the timer and joins renewal before destroying its state.
class TaskHeartbeat {
  public:
    explicit TaskHeartbeat(Task task);
    ~TaskHeartbeat();
    TaskHeartbeat(const TaskHeartbeat &) = delete;
    TaskHeartbeat &operator=(const TaskHeartbeat &) = delete;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Json runRecording(Store &store, Recording rec, const Task *task = nullptr);
Json relabel(Store &store, const std::string &call, const std::string &transcriptId = "");
std::vector<Json> relabelBatch(Store &store, const std::vector<std::string> &callIds);
bool processOneTask(Store &store);
void failTask(Store &store, const Task &task, const std::string &message);

} // namespace vr
