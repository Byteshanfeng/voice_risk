#pragma once
// Aho-Corasick 多模式关键词匹配器，用于规则关键词匹配。
// 默认不区分大小写（所有模式均以小写存储）。
#include <algorithm>
#include <array>
#include <cctype>
#include <deque>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vr {

class AhoCorasick {
  public:
    AhoCorasick() {
        nodes_.push_back({});
    }

    void add(const std::string& keyword) {
        if (keyword.empty())
            return;
        built_ = false; // 使自动机失效，需要重新调用 build()
        std::string lower = toLower(keyword);
        int cur = 0;
        for (char c : lower) {
            auto& ch = nodes_[cur].children;
            auto it = ch.find(c);
            if (it == ch.end()) {
                ch[c] = static_cast<int>(nodes_.size());
                nodes_.push_back({});
                cur = static_cast<int>(nodes_.size()) - 1;
            } else {
                cur = it->second;
            }
        }
        nodes_[cur].directOutput.push_back(lower);
    }

    void build() {
        if (built_)
            return;
        for (auto& node : nodes_) {
            node.output = node.directOutput;
            node.fail = 0;
        }
        std::deque<int> q;
        for (auto& [c, child] : nodes_[0].children) {
            nodes_[child].fail = 0;
            q.push_back(child);
        }
        while (!q.empty()) {
            int u = q.front();
            q.pop_front();
            // 合并失败链接的输出
            for (auto& w : nodes_[nodes_[u].fail].output)
                nodes_[u].output.push_back(w);
            for (auto& [c, v] : nodes_[u].children) {
                int f = nodes_[u].fail;
                while (f && !nodes_[f].children.count(c))
                    f = nodes_[f].fail;
                if (nodes_[f].children.count(c) && nodes_[f].children.at(c) != v)
                    nodes_[v].fail = nodes_[f].children.at(c);
                else
                    nodes_[v].fail = 0;
                q.push_back(v);
            }
        }
        built_ = true;
    }

    // 返回所有匹配的关键词（去重，不保留原始大小写）。
    std::vector<std::string> extract(const std::string& text) const {
        if (!built_)
            return extractLinear(text);
        std::string lower = toLower(text);
        std::vector<std::string> results;
        int cur = 0;
        for (char c : lower) {
            while (cur && !nodes_[cur].children.count(c))
                cur = nodes_[cur].fail;
            if (nodes_[cur].children.count(c))
                cur = nodes_[cur].children.at(c);
            for (auto& kw : nodes_[cur].output)
                results.push_back(kw);
        }
        deduplicate(results);
        return results;
    }

    // 返回所有满足 ASCII 词边界条件的匹配关键词。
    std::vector<std::string> extractWholeWord(const std::string& text) const {
        if (built_) {
            std::vector<std::string> result;
            visitMatches(text, true, [&](const std::string& key) { result.push_back(key); return false; });
            deduplicate(result);
            return result;
        }
        std::vector<std::string> raw = extract(text);
        if (raw.empty())
            return raw;
        std::string lower = toLower(text);
        auto isWordChar = [](unsigned char ch) { return std::isalnum(ch) || ch == '_'; };
        std::vector<std::string> results;
        for (const auto& kw : raw) {
            bool checkLeft = !kw.empty() && isWordChar(static_cast<unsigned char>(kw.front()));
            bool checkRight = !kw.empty() && isWordChar(static_cast<unsigned char>(kw.back()));
            size_t pos = lower.find(kw);
            while (pos != std::string::npos) {
                bool leftOk = !checkLeft || pos == 0 || !isWordChar(static_cast<unsigned char>(lower[pos - 1]));
                size_t endPos = pos + kw.size();
                bool rightOk =
                    !checkRight || endPos >= lower.size() || !isWordChar(static_cast<unsigned char>(lower[endPos]));
                if (leftOk && rightOk) {
                    results.push_back(kw);
                    break;
                }
                pos = lower.find(kw, pos + 1);
            }
        }
        return results;
    }

    bool hasAny(const std::string& text) const {
        return built_ ? visitMatches(text, false, [](const std::string&) { return true; }) : !extract(text).empty();
    }

    bool hasAnyWholeWord(const std::string& text) const {
        return built_ ? visitMatches(text, true, [](const std::string&) { return true; }) : !extractWholeWord(text).empty();
    }

    int countHits(const std::string& text) const {
        return static_cast<int>(extract(text).size());
    }

    bool empty() const {
        return nodes_.size() == 1;
    }

  private:
    struct Node {
        std::unordered_map<char, int> children;
        std::vector<std::string> directOutput;
        std::vector<std::string> output;
        int fail{0};
    };
    std::vector<Node> nodes_;
    bool built_{false};

    // Check boundaries at each automaton hit instead of rescanning the input
    // once per extracted keyword. Boolean callers stop at the first valid hit.
    template <class Visitor> bool visitMatches(const std::string& text, bool wholeWord, Visitor visit) const {
        const auto lower = toLower(text);
        auto word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
        int state = 0;
        for (size_t i = 0; i < lower.size(); ++i) {
            const char c = lower[i];
            while (state && !nodes_[state].children.count(c)) state = nodes_[state].fail;
            const auto next = nodes_[state].children.find(c);
            state = next == nodes_[state].children.end() ? 0 : next->second;
            for (const auto& key : nodes_[state].output) {
                if (wholeWord) {
                    const auto start = i + 1 - key.size();
                    if (word(key.front()) && start && word(lower[start - 1])) continue;
                    if (word(key.back()) && i + 1 < lower.size() && word(lower[i + 1])) continue;
                }
                if (visit(key)) return true;
            }
        }
        return false;
    }

    // 未构建状态的回退方案（在 build() 之后调用 add() 时使用）
    std::vector<std::string> extractLinear(const std::string& text) const {
        std::string lower = toLower(text);
        std::vector<std::string> results;
        // 收集所有叶子节点关键词并进行简单的子串搜索
        std::vector<std::string> all;
        collectKeywords(0, "", all);
        for (auto& kw : all)
            if (lower.find(kw) != std::string::npos)
                results.push_back(kw);
        deduplicate(results);
        return results;
    }

    void collectKeywords(int node, const std::string& prefix, std::vector<std::string>& out) const {
        for (auto& kw : nodes_[node].directOutput)
            out.push_back(kw);
        for (auto& [c, child] : nodes_[node].children)
            collectKeywords(child, prefix + c, out);
    }

    static std::string toLower(const std::string& s) {
        std::string r = s;
        std::transform(r.begin(), r.end(), r.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return r;
    }

    static void deduplicate(std::vector<std::string>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
};

// Immutable after construction; concurrent scans use only local state. Boundaries
// match ECMAScript \b for ASCII words, including digits and underscores.
class AhoCorasickReplacer {
  public:
    using Rule = std::pair<std::string, std::string>;
    explicit AhoCorasickReplacer(std::vector<Rule> rules) : rules_(std::move(rules)), nodes_(1) {
        for (size_t id = 0; id < rules_.size(); ++id) {
            auto& key = rules_[id].first;
            for (auto& c : key) c = lower(c);
            if (key.empty() || !word(key.front()) || !word(key.back()))
                throw std::invalid_argument("replacement keys must start and end with a word character");
            size_t state = 0;
            for (char c : key) {
                auto [it, inserted] = nodes_[state].next.emplace(c, nodes_.size());
                const auto child = it->second;
                if (inserted) nodes_.emplace_back();
                state = child;
            }
            nodes_[state].output.push_back(id);
        }
        std::deque<size_t> pending;
        for (const auto& [c, child] : nodes_[0].next) pending.push_back(child);
        while (!pending.empty()) {
            const auto state = pending.front();
            pending.pop_front();
            for (const auto& [c, child] : nodes_[state].next) {
                auto failure = nodes_[state].fail;
                while (failure && !nodes_[failure].next.count(c)) failure = nodes_[failure].fail;
                if (nodes_[failure].next.count(c)) failure = nodes_[failure].next.at(c);
                nodes_[child].fail = failure;
                const auto& output = nodes_[failure].output;
                nodes_[child].output.insert(nodes_[child].output.end(), output.begin(), output.end());
                pending.push_back(child);
            }
        }
    }

    std::string replaceWholeWords(const std::string& text) const {
        // One best match per start makes selection linear and deterministic:
        // leftmost first, longest at that start, then declaration order on ties.
        const auto missing = rules_.size();
        std::vector<size_t> best(text.size(), missing);
        size_t state = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            const char c = lower(text[i]);
            while (state && !nodes_[state].next.count(c)) state = nodes_[state].fail;
            const auto next = nodes_[state].next.find(c);
            state = next == nodes_[state].next.end() ? 0 : next->second;
            if (i + 1 < text.size() && word(text[i + 1])) continue;
            for (auto id : nodes_[state].output) {
                const auto length = rules_[id].first.size();
                const auto start = i + 1 - length;
                if (start && word(text[start - 1])) continue;
                auto& previous = best[start];
                if (previous == missing || length > rules_[previous].first.size() ||
                    (length == rules_[previous].first.size() && id < previous)) previous = id;
            }
        }
        std::string result;
        result.reserve(text.size());
        for (size_t i = 0; i < text.size();) {
            const auto id = best[i];
            if (id == missing) result += text[i++];
            else {
                result += rules_[id].second;
                i += rules_[id].first.size();
            }
        }
        return result;
    }

  private:
    static bool word(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    }
    static char lower(unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; }
    struct Node {
        std::unordered_map<char, size_t> next;
        std::vector<size_t> output;
        size_t fail = 0;
    };
    std::vector<Rule> rules_;
    std::vector<Node> nodes_;
};

// 工厂函数：从关键词列表构建 AhoCorasick 实例。
inline AhoCorasick makeAC(const std::vector<std::string>& keywords) {
    AhoCorasick ac;
    for (auto& kw : keywords)
        ac.add(kw);
    ac.build();
    return ac;
}

} // namespace vr
