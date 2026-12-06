#pragma once
// Agnes AI may ONLY modify this file.
// Default: naive baseline-equivalent stub (same logic as baseline_kernel.hpp). Agnes optimizes from here.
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

inline AggregateResult run_candidate_soa(const SoAData& s, std::size_t n, std::int32_t threshold) {
    AggregateResult r;
    for (std::size_t i = 0; i < n; ++i) {
        if (s.valid[i] != 0 && s.reading[i] > threshold) {
            ++r.valid_count;
            r.sum_readings += s.reading[i];
            if (s.reading[i] > r.max_reading) r.max_reading = s.reading[i];
        }
    }
    return r;
}

inline AggregateResult run_candidate_oneshot(const TelemetryRecord* data, std::size_t n,
                                             std::int32_t threshold) {
    AggregateResult r;
    for (std::size_t i = 0; i < n; ++i) {
        if (data[i].valid != 0u && data[i].reading > threshold) {
            ++r.valid_count;
            r.sum_readings += data[i].reading;
            if (data[i].reading > r.max_reading) r.max_reading = data[i].reading;
        }
    }
    return r;
}
