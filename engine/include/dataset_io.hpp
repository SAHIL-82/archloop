#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "telemetry_types.hpp"

// File format: u64 count, then `count` raw TelemetryRecord structs.
inline std::vector<TelemetryRecord> load_dataset(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::uint64_t n = 0;
    if (std::fread(&n, sizeof n, 1, f) != 1) { std::fclose(f); throw std::runtime_error("bad header"); }
    std::vector<TelemetryRecord> v(n);
    if (std::fread(v.data(), sizeof(TelemetryRecord), n, f) != n) { std::fclose(f); throw std::runtime_error("short read"); }
    std::fclose(f);
    return v;
}
