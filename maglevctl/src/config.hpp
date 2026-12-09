// INI file reader: [section] + key = value, '#' comments; keys become "section.key".
#pragma once
#include <cstdlib>
#include <fstream>
#include <map>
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
        std::string line, section;
        while (std::getline(f, line)) {
            line = trim(line.substr(0, line.find('#')));
            if (line.empty()) continue;
            if (line.front() == '[') { section = trim(line.substr(1, line.find(']') - 1)); continue; }
            const size_t eq = line.find('=');
            if (eq != std::string::npos) values_[section + "." + trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
        }
        return true;
    }
    std::string str(const std::string& key, const std::string& def) const
    {
        auto it = values_.find(key);
        return it == values_.end() ? def : it->second;
    }
    float num(const std::string& key, float def) const
    {
        auto it = values_.find(key);
        return it == values_.end() ? def : std::strtof(it->second.c_str(), nullptr);
    }
    std::string path(const std::string& key) const   // relative to the config file's folder
    {
        const std::string v = str(key, "");
        return v.empty() || v[0] == '/' ? v : dir_ + "/" + v;
    }

private:
    static std::string trim(const std::string& s)
    {
        const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    std::string dir_;
    std::map<std::string, std::string> values_;
};

}  // namespace mlc
