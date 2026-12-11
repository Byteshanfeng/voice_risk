#include "curl_global.h"
#include <curl/curl.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace vr {
void ensureCurlGlobalInit() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        const auto result = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (result != CURLE_OK)
            throw std::runtime_error(std::string("curl_global_init failed: ") + curl_easy_strerror(result));
    });
}
} // namespace vr
