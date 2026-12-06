#include <benchmark/benchmark.h>
#include <cstdlib>
#include <string>
#include "baseline_kernel.hpp"
#include "candidate_kernel.hpp"
#include "dataset_io.hpp"

static constexpr std::int32_t kThreshold = 0;

static const std::vector<TelemetryRecord>& data() {
    static const std::vector<TelemetryRecord> d = [] {
        const char* e = std::getenv("ARCHLOOP_DATASET");
        return load_dataset(e ? e : "datasets/telemetry_1m.bin");
    }();
    return d;
}

static void BM_Baseline_AoS(benchmark::State& st) {
    const auto& d = data();
    for (auto _ : st) {
        auto r = baseline_kernel(d.data(), d.size(), kThreshold);
        benchmark::DoNotOptimize(r);
    }
    st.SetBytesProcessed(st.iterations() * d.size() * sizeof(TelemetryRecord));
}
static void BM_Candidate_OneShot(benchmark::State& st) {
    const auto& d = data();
    for (auto _ : st) {
        auto r = run_candidate_oneshot(d.data(), d.size(), kThreshold);
        benchmark::DoNotOptimize(r);
    }
    st.SetBytesProcessed(st.iterations() * d.size() * sizeof(TelemetryRecord));
}
static void BM_Candidate_KernelOnly(benchmark::State& st) {
    const auto& d = data();
    SoAData s = to_soa(d.data(), d.size());
    for (auto _ : st) {
        auto r = run_candidate_soa(s, d.size(), kThreshold);
        benchmark::DoNotOptimize(r);
    }
    // Bytes actually read by the SoA kernel (reading + valid arrays).
    st.SetBytesProcessed(st.iterations() * d.size() * 2 * sizeof(std::int32_t));
}
BENCHMARK(BM_Baseline_AoS)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Candidate_OneShot)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Candidate_KernelOnly)->Unit(benchmark::kMillisecond);
BENCHMARK_MAIN();
