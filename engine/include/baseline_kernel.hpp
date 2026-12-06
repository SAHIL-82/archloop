#pragma once
#include <cstddef>
#include "telemetry_types.hpp"

// AoS conditional filter + aggregate (reference implementation).
inline AggregateResult baseline_kernel(const TelemetryRecord* recs, std::size_t n,
                                       std::int32_t threshold) {
    AggregateResult r;
    for (std::size_t i = 0; i < n; ++i) {
        if (recs[i].valid != 0u && recs[i].reading > threshold) {
            ++r.valid_count;
            r.sum_readings += recs[i].reading;
            if (recs[i].reading > r.max_reading) r.max_reading = recs[i].reading;
        }
    }
    return r;
}
