#pragma once
#include "aho_corasick.h"
#include <optional>
#include <regex>

namespace vr {
// Retain genuine regex rules as barriers. Literal rules never interpret regex
// replacement syntax; strings containing '$' therefore stay on the regex path.
struct ReplacementPattern {
    std::regex regex;
    std::string literal;
    std::string requiredPrefix;
    ReplacementPattern(const std::regex& pattern) : regex(pattern) {}
    ReplacementPattern(const char* pattern, std::regex::flag_type flags = std::regex::ECMAScript)
        : regex(pattern, flags) {
        std::string source(pattern);
        // A leading literal after \b must occur even in a genuine regex.
        // Quantifiers on its final character can make that character optional.
        // Never infer an anchor through a group, escape, or alternation.
        if (source.starts_with("\\b") && source.find('|') == std::string::npos) {
            size_t end = 2;
            while (end < source.size() && (source[end] == ' ' || source[end] == '-' || source[end] == '\'' ||
                   (source[end] >= 'a' && source[end] <= 'z') || (source[end] >= '0' && source[end] <= '9')))
                ++end;
            requiredPrefix = source.substr(2, end - 2);
            if (end < source.size() && (source[end] == '?' || source[end] == '*' || source[end] == '{') &&
                !requiredPrefix.empty()) requiredPrefix.pop_back();
        }
        if (source.size() <= 4 || source.substr(0, 2) != "\\b" || source.substr(source.size() - 2) != "\\b") return;
        auto key = source.substr(2, source.size() - 4);
        if (key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_ '-") == std::string::npos &&
            token(key.substr(0, 1)) && token(key.substr(key.size() - 1))) literal = std::move(key);
    }
    bool mayMatchLower(const std::string& text) const {
        return requiredPrefix.empty() || text.find(requiredPrefix) != std::string::npos;
    }
    static bool token(const std::string& text) {
        return !text.empty() && text.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
    }
};

// Normalizer tables operate on lowercase text and preserve lowercase through
// every replacement. This lets literal matching and regex prefix guards share
// that invariant, including for originally case-sensitive regex rules.
class OrderedReplacements {
  public:
    using Rule = std::pair<ReplacementPattern, std::string>;
    OrderedReplacements(std::initializer_list<Rule> rules) : rules_(rules) {
        std::vector<AhoCorasickReplacer::Rule> batch;
        auto flush = [&] {
            if (!batch.empty()) {
                steps_.push_back({AhoCorasickReplacer(std::move(batch)), 0});
                batch.clear();
            }
        };
        for (size_t i = 0; i < rules_.size(); ++i) {
            const auto& [pattern, replacement] = rules_[i];
            if (pattern.literal.empty() || replacement.find('$') != std::string::npos) {
                flush();
                steps_.push_back({std::nullopt, i});
            } else if (!ReplacementPattern::token(pattern.literal)) {
                // Phrases and punctuation can overlap or be formed across an
                // earlier edit. Isolate them to preserve sequential semantics.
                flush();
                batch.emplace_back(pattern.literal, replacement);
                flush();
            } else {
                // Single-word keys cannot overlap. Split before a duplicate or
                // an earlier replacement that produces the next key. Deleting
                // a word leaves its surrounding non-word bytes in place.
                for (const auto& [key, value] : batch) {
                    if (key == pattern.literal || makeAC({pattern.literal}).hasAnyWholeWord(value)) {
                        flush();
                        break;
                    }
                }
                batch.emplace_back(pattern.literal, replacement);
            }
        }
        flush();
    }
    std::string apply(std::string text) const {
        for (const auto& step : steps_) {
            if (step.literal) text = step.literal->replaceWholeWords(text);
            else {
                const auto& [pattern, replacement] = rules_[step.rule];
                if (pattern.mayMatchLower(text)) text = std::regex_replace(text, pattern.regex, replacement);
            }
        }
        return text;
    }
#ifdef VR_TEST_NORMALIZER_REFERENCE
    std::vector<std::string> literalCases() const {
        std::vector<std::string> result;
        for (const auto& [pattern, replacement] : rules_) if (!pattern.literal.empty()) {
            result.push_back(pattern.literal);
            result.push_back(pattern.literal + "-" + replacement + "'" + pattern.literal);
        }
        return result;
    }
    std::string applyReference(std::string text) const {
        for (const auto& [pattern, replacement] : rules_) text = std::regex_replace(text, pattern.regex, replacement);
        return text;
    }
#endif
  private:
    struct Step { std::optional<AhoCorasickReplacer> literal; size_t rule; };
    std::vector<Rule> rules_;
    std::vector<Step> steps_;
};
} // namespace vr
