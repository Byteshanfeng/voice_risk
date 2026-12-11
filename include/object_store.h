#pragma once
#include <string>
#include <optional>

namespace vr {

struct ObjectStoreConfig {
    std::string endpoint;
    std::string accessKeyId;
    std::string secretAccessKey;
    std::string bucketAudio;
    std::string region{"us-east-1"};
    int timeoutSeconds{30};
    bool enabled{true};
    std::string addressingStyle{"auto"}; // auto, virtual, path
    bool useProxy{false};
};

// The wire URL and SigV4 host/URI must always describe the same target.
struct S3RequestTarget {
    std::string bucket;
    std::string key;
    std::string host;
    std::string canonicalUri;
    std::string url;
};

struct S3SignedHeaders {
    std::string authorization;
    std::string amzDate;
    std::string payloadHash;
};

ObjectStoreConfig objectStoreConfigFromEnv();
S3RequestTarget resolveS3RequestTarget(const ObjectStoreConfig& cfg, const std::string& bucket,
                                     const std::string& objectKey);
// Empty amzDate uses the current UTC time; an explicit date allows reproducible signing.
S3SignedHeaders signS3Request(const ObjectStoreConfig& cfg, const std::string& method,
                             const S3RequestTarget& target, const std::string& payloadHash,
                             const std::string& amzDate = "");
std::string objectFileSha256Hex(const std::string& localPath);

bool downloadAudio(const std::string& objectKey, const std::string& localPath);
bool uploadObject(const std::string& objectKey, const std::string& localPath);

} // namespace vr
