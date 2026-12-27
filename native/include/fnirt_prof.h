#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
namespace fnirt_prof {
struct Entry { double s = 0.0; long long calls = 0; };
inline std::map<std::string, Entry>& store() { static std::map<std::string, Entry> m; return m; }
struct Scope {
  std::string key;
  std::chrono::steady_clock::time_point t0;
  explicit Scope(const char* name) : key(name), t0(std::chrono::steady_clock::now()) {}
  Scope(const std::string& name) : key(name), t0(std::chrono::steady_clock::now()) {}
  ~Scope() {
    auto dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto& e = store()[key];
    e.s += dt;
    e.calls += 1;
  }
};
inline void dump_json(const char* path) {
  if (!path || !*path) return;
  std::ofstream out(path);
  out << "{\n";
  bool first = true;
  for (const auto& kv : store()) {
    if (!first) out << ",\n";
    first = false;
    out << "  \"" << kv.first << "\": {\"seconds\": " << kv.second.s << ", \"calls\": " << kv.second.calls << "}";
  }
  out << "\n}\n";
}
}
