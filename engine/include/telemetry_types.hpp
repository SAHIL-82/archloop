#pragma once
#include <climits>
#include <cstdint>

// 24-byte AoS record.
struct TelemetryRecord {
    std::uint64_t timestamp_ns;
    std::uint32_t sensor_id;
    std::int32_t reading;
    std::uint32_t valid;   // 0 = invalid, nonzero = valid
    std::uint32_t _pad;
};
static_assert(sizeof(TelemetryRecord) == 24, "unexpected TelemetryRecord layout");

// Filter semantics: a record passes iff valid != 0 && reading > threshold.
struct AggregateResult {
    std::uint64_t valid_count = 0;
    std::int64_t sum_readings = 0;
    std::int32_t max_reading = INT32_MIN;  // INT32_MIN when valid_count == 0
    bool operator==(const AggregateResult& o) const {
        return valid_count == o.valid_count && sum_readings == o.sum_readings &&
               max_reading == o.max_reading;
    }
};
