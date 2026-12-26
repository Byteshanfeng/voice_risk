#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#include <process.h>
#ifdef ERROR
#undef ERROR
#endif
#else
#include <strings.h>
#include <unistd.h>
#endif

namespace vr::platform {

inline int getPid() noexcept {
#ifdef _WIN32
    return static_cast<int>(::_getpid());
#else
    return static_cast<int>(::getpid());
#endif
}

inline int setEnv(const char *name, const char *value, bool overwrite = true) noexcept {
    if (!name || !*name) return -1;
#ifdef _WIN32
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return ::_putenv_s(name, value ? value : "") == 0 ? 0 : -1;
#else
    return ::setenv(name, value ? value : "", overwrite ? 1 : 0);
#endif
}

inline int unsetEnv(const char *name) noexcept {
    if (!name || !*name) return -1;
#ifdef _WIN32
    return ::_putenv_s(name, "") == 0 ? 0 : -1;
#else
    return ::unsetenv(name);
#endif
}

inline int strnicmp(const char *a, const char *b, size_t n) noexcept {
#ifdef _WIN32
    return ::_strnicmp(a, b, n);
#else
    return ::strncasecmp(a, b, n);
#endif
}

inline std::filesystem::path createTempDir(const std::string &prefix) {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path();
    thread_local std::mt19937_64 rng(std::random_device{}());
    static constexpr char hex[] = "0123456789abcdef";
    for (int attempt = 0; attempt < 128; ++attempt) {
        uint64_t r = rng();
        std::string suffix;
        suffix.reserve(12);
        for (int i = 0; i < 12; ++i) {
            suffix.push_back(hex[r & 0xF]);
            r >>= 4;
        }
        fs::path candidate = base / (prefix + suffix);
        std::error_code ec;
        if (fs::create_directory(candidate, ec) && !ec) {
            return candidate;
        }
    }
    throw std::runtime_error("cannot create temporary directory");
}

inline void renameReplace(const std::filesystem::path &from,
                          const std::filesystem::path &to,
                          std::error_code &ec) noexcept {
#ifdef _WIN32
    if (::MoveFileExW(from.c_str(), to.c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
        ec.clear();
    } else {
        ec = std::error_code(static_cast<int>(::GetLastError()), std::system_category());
    }
#else
    std::filesystem::rename(from, to, ec);
#endif
}

#ifdef _WIN32
// Quotes a single argument according to Microsoft C/C++ CommandLineToArgvW rules.
inline std::string quoteWindowsArg(const std::string &arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) {
        return arg;
    }
    std::string out;
    out.push_back('"');
    for (auto it = arg.begin();; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == '\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(backslashes * 2, '\\');
            break;
        } else if (*it == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(*it);
        }
    }
    out.push_back('"');
    return out;
}

inline std::string buildWindowsCommandLine(const std::vector<std::string> &args) {
    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmd.push_back(' ');
        cmd += quoteWindowsArg(args[i]);
    }
    return cmd;
}
#endif

} // namespace vr::platform
