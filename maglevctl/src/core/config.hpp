// INI file reader: [section] + key = value, '#' comments; keys become "section.key". parse() adds more lines (a later
// value of a key replaces the earlier one).
#pragma once
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

namespace mlc {

class Config {
public:
    bool load(const std::string& path)
    {
        std::ifstream f(path);
        if (!f) return false;
        const size_t slash = path.find_last_of('/');
        dir_ = slash == std::string::npos ? "." : path.substr(0, slash);
        read(f);
        return true;
    }
    void parse(const std::string& text)
    {
        std::istringstream s(text);
        read(s);
    }
    std::string str(const std::string& key, const std::string& def) const
    {
        auto it = values_.find(key);
        return it == values_.end() ? def : it->second;
    }
    float num(const std::string& key, float def) const   // def if missing; an unreadable value is noted in bad_number()
    {
        auto it = values_.find(key);
        if (it == values_.end()) return def;
        const char* s = it->second.c_str();
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || *end != '\0') {
            if (bad_.empty()) bad_ = it->first;
            return def;
        }
        return v;
    }
    const std::string& bad_number() const { return bad_; }   // first key num() could not read, "" if none
    bool numbers(const std::string& key, double* out, int n) const   // "a b c ..."; false if missing or too short
    {
        const std::string s = str(key, "");
        const char* p = s.c_str();
        for (int i = 0; i < n; ++i) {
            char* end = nullptr;
            out[i] = std::strtod(p, &end);
            if (end == p) return false;
            p = end;
        }
        return true;
    }
    std::string path(const std::string& key) const   // relative to the config file's folder
    {
        const std::string v = str(key, "");
        return v.empty() || v[0] == '/' ? v : dir_ + "/" + v;
    }

private:
    void read(std::istream& f)
    {
        std::string line, section;
        while (std::getline(f, line)) {
            line = trim(line.substr(0, line.find('#')));
            if (line.empty()) continue;
            if (line.front() == '[') { section = trim(line.substr(1, line.find(']') - 1)); continue; }
            const size_t eq = line.find('=');
            if (eq != std::string::npos) values_[section + "." + trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
        }
    }
    static std::string trim(const std::string& s)
    {
        const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    std::string dir_;
    std::map<std::string, std::string> values_;
    mutable std::string bad_;
};

}  // namespace mlc
