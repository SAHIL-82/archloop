// Usage: executor <baseline|candidate> <dataset.bin> <threshold>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "baseline_kernel.hpp"
#include "candidate_kernel.hpp"
#include "dataset_io.hpp"

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: %s <baseline|candidate> <dataset.bin> <threshold>\n", argv[0]); return 2; }
    bool base = !std::strcmp(argv[1], "baseline");
    if (!base && std::strcmp(argv[1], "candidate")) { std::fprintf(stderr, "mode must be baseline|candidate\n"); return 2; }
    std::int32_t t = (std::int32_t)std::strtol(argv[3], nullptr, 10);
    std::vector<TelemetryRecord> d;
    try { d = load_dataset(argv[2]); } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    AggregateResult r = base ? baseline_kernel(d.data(), d.size(), t) : run_candidate_oneshot(d.data(), d.size(), t);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("{\"valid_count\": %llu, \"sum_readings\": %lld, \"max_reading\": %d, \"wall_ms\": %.4f}\n",
                (unsigned long long)r.valid_count, (long long)r.sum_readings, r.max_reading, ms);
}
