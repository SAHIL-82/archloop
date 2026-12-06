#pragma once
#include <cstddef>

// Loop-carried sequential recurrence: out[i] depends on out[i-1].
// Intentionally non-vectorizable; used as a negative control.
inline float negative_control(const float* in, float* out, std::size_t n, float a) {
    float acc = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        acc = acc * a + in[i];
        out[i] = acc;
    }
    return acc;
}
