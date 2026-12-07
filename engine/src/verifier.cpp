// Verifies candidate_kernel.hpp against baseline_kernel.hpp. JSON report on stdout.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "baseline_kernel.hpp"
#include "candidate_kernel.hpp"
#include "dataset_io.hpp"

static bool same(const std::vector<TelemetryRecord>& d, std::int32_t t) {
    AggregateResult b = baseline_kernel(d.data(), d.size(), t);
    AggregateResult c = run_candidate_oneshot(d.data(), d.size(), t);
    SoAData s = to_soa(d.data(), d.size());
    AggregateResult k = run_candidate_soa(s, d.size(), t);
    return b == c && b == k;
}

static std::vector<TelemetryRecord> make(std::size_t n, std::int32_t base, std::int32_t step, bool valid) {
    std::vector<TelemetryRecord> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = {i, 0, (std::int32_t)(base + (std::int64_t)step * (std::int64_t)i), valid ? 1u : 0u, 0};
    return v;
}

int main() {
    struct Res { const char* name; bool ok; };
    std::vector<Res> res;

    { bool ok = same({}, 0); res.push_back({"a_n0", ok}); }
    { bool ok = same(make(1, 5, 0, true), 4) && same(make(1, 5, 0, true), 5); res.push_back({"b_n1", ok}); }
    { bool ok = true; for (std::size_t n : {7, 15, 1023}) ok &= same(make(n, -50, 3, true), 0); res.push_back({"c_vector_tails", ok}); }
    {
        bool ok = true;
        auto d = make(64, -32, 1, true);  // negatives, includes exact 0
        for (std::int32_t t : {-33, -32, -1, 0, 1, 31, 32}) ok &= same(d, t);
        std::vector<TelemetryRecord> e = make(8, 0, 0, true);
        std::int32_t vals[8] = {INT32_MIN, INT32_MAX, -1, 0, 1, INT32_MIN, INT32_MAX, 7};
        for (int i = 0; i < 8; ++i) e[i].reading = vals[i];
        for (std::int32_t t : {INT32_MIN, INT32_MIN + 1, -1, 0, 7, INT32_MAX - 1, INT32_MAX}) ok &= same(e, t);
        res.push_back({"d_negatives_and_boundaries", ok});
    }
    {
        bool ok = same(make(1000, -500, 1, false), -1000) && same(make(1000, -500, 1, true), -1000);
        auto allv = make(1000, 1, 1, true);
        AggregateResult r = run_candidate_oneshot(allv.data(), allv.size(), 0);
        ok &= r.valid_count == 1000;
        auto none = make(1000, 1, 1, false);
        r = run_candidate_oneshot(none.data(), none.size(), 0);
        ok &= r.valid_count == 0 && r.sum_readings == 0 && r.max_reading == INT32_MIN;
        res.push_back({"e_all_invalid_all_valid", ok});
    }
    {
        auto d = make(1000003, INT32_MAX, 0, true);  // 1M * INT32_MAX overflows int32 and ~fits int64
        AggregateResult r = run_candidate_oneshot(d.data(), d.size(), 0);
        bool ok = same(d, 0) && r.sum_readings == (std::int64_t)INT32_MAX * 1000003LL;
        res.push_back({"f_sum_overflow_64bit", ok});
    }
    {
        // Any nonzero `valid` counts, not just 1.
        auto d = make(1023, -500, 1, true);
        const std::uint32_t flags[4] = {0u, 2u, 255u, 0x80000000u};
        for (std::size_t i = 0; i < d.size(); ++i) d[i].valid = flags[i % 4];
        bool ok = same(d, -1000) && same(d, 0);
        res.push_back({"h_nonunit_valid", ok});
    }
    {
        const char* env = std::getenv("ARCHLOOP_DATASET");
        std::string path = env ? env : "datasets/telemetry_1m.bin";
        bool ok = false;
        try {
            auto d = load_dataset(path);
            ok = true;
            for (std::int32_t t : {-1000001, -500000, 0, 123456, 999999, 1000000}) ok &= same(d, t);
        } catch (...) { ok = false; }
        res.push_back({"g_dataset_bit_exact", ok});
    }

    bool all = true;
    std::printf("{\n  \"cases\": {\n");
    for (std::size_t i = 0; i < res.size(); ++i) {
        all &= res[i].ok;
        std::printf("    \"%s\": \"%s\"%s\n", res[i].name, res[i].ok ? "pass" : "fail", i + 1 < res.size() ? "," : "");
    }
    std::printf("  },\n  \"passed\": %s\n}\n", all ? "true" : "false");
    return all ? 0 : 1;
}
