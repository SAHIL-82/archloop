#pragma once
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

// Correct branchless max select: returns a if a > b, else b.
// We need to select rd[i] if mask==1, else INT32_MIN, then compare with current max.
// To select value V if mask is 1 else 0: V & -mask (assuming mask is 0 or 1).
inline std::int32_t select_if_mask(std::int32_t val, std::int32_t mask) {
    // mask is 0 or 1. -mask is 0x00000000 if 0, 0xFFFFFFFF if 1.
    // val & -mask preserves val if mask is 1, clears to 0 if mask is 0.
    // But we want INT32_MIN if mask is 0.
    // So: (val & -mask) | (INT32_MIN & (mask - 1)).
    // If mask=1: -mask=0xFFFFFFFF, mask-1=0. Result: (val & 0xFFFFFFFF) | (INT32_MIN & 0) = val.
    // If mask=0: -mask=0x00000000, mask-1=0xFFFFFFFF. Result: (val & 0) | (INT32_MIN & 0xFFFFFFFF) = INT32_MIN.
    return (val & -mask) | (INT32_MIN & (mask - 1));
}

inline AggregateResult run_candidate_soa(const SoAData& s, std::size_t n, std::int32_t threshold) {
    AggregateResult r;
    r.valid_count = 0;
    r.sum_readings = 0;
    r.max_reading = INT32_MIN;

    if (n == 0) return r;

    const std::int32_t* __restrict rd = s.reading.data();
    const std::int32_t* __restrict vd = s.valid.data();

    std::uint64_t count = 0;
    std::int64_t sum = 0;
    std::int32_t max_val = INT32_MIN;

    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t valid_mask = static_cast<std::int32_t>(vd[i] != 0);
        std::int32_t thresh_mask = static_cast<std::int32_t>(rd[i] > threshold);
        std::int32_t mask = valid_mask & thresh_mask; 

        count += static_cast<std::uint64_t>(mask);
        sum += static_cast<std::int64_t>(rd[i]) * static_cast<std::int64_t>(mask);

        std::int32_t candidate = select_if_mask(rd[i], mask);
        if (candidate > max_val) {
            max_val = candidate;
        }
    }

    r.valid_count = count;
    r.sum_readings = sum;
    r.max_reading = max_val;

    return r;
}

inline AggregateResult run_candidate_oneshot(const TelemetryRecord* data, std::size_t n,
                                             std::int32_t threshold) {
    AggregateResult r;
    r.valid_count = 0;
    r.sum_readings = 0;
    r.max_reading = INT32_MIN;

    if (n == 0) return r;

    const TelemetryRecord* __restrict d = data;

    std::uint64_t count = 0;
    std::int64_t sum = 0;
    std::int32_t max_val = INT32_MIN;

    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t valid_mask = static_cast<std::int32_t>(d[i].valid != 0u);
        std::int32_t thresh_mask = static_cast<std::int32_t>(d[i].reading > threshold);
        std::int32_t mask = valid_mask & thresh_mask; 

        count += static_cast<std::uint64_t>(mask);
        sum += static_cast<std::int64_t>(d[i].reading) * static_cast<std::int64_t>(mask);

        std::int32_t candidate = select_if_mask(d[i].reading, mask);
        if (candidate > max_val) {
            max_val = candidate;
        }
    }

    r.valid_count = count;
    r.sum_readings = sum;
    r.max_reading = max_val;

    return r;
}
