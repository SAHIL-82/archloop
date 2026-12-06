#pragma once
// Agnes AI may ONLY modify this file.
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "telemetry_types.hpp"

struct SoAData {
    std::vector<std::int32_t> reading;
    std::vector<std::int32_t> valid;  // 0 or 1
};

inline SoAData to_soa(const TelemetryRecord* data, std::size_t n) {
    SoAData s;
    s.reading.resize(n);
    s.valid.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        s.reading[i] = data[i].reading;
        s.valid[i] = data[i].valid != 0u;
    }
    return s;
}

// Branchless SoA kernel; 64-bit accumulators.
inline AggregateResult run_candidate_soa(const SoAData& s, std::size_t n, std::int32_t threshold) {
    const std::int32_t* __restrict r = s.reading.data();
    const std::int32_t* __restrict v = s.valid.data();
    std::int64_t count = 0, sum = 0;
    std::int32_t mx = INT32_MIN;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t m = -(v[i] & (r[i] > threshold));  // all-ones if pass
        count += (m & 1);
        sum += (std::int64_t)(r[i] & m);
        mx = std::max(mx, (r[i] & m) | (INT32_MIN & ~m));
    }
    AggregateResult out;
    out.valid_count = (std::uint64_t)count;
    out.sum_readings = sum;
    out.max_reading = mx;
    return out;
}

inline AggregateResult run_candidate_oneshot(const TelemetryRecord* data, std::size_t n,
                                             std::int32_t threshold) {
    SoAData s = to_soa(data, n);
    return run_candidate_soa(s, n, threshold);
}
