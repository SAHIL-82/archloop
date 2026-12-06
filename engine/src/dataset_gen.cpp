// Usage: dataset_gen <out.bin> [num_records=1000000] [seed=42]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "telemetry_types.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <out.bin> [n] [seed]\n", argv[0]); return 1; }
    std::uint64_t n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000000ULL;
    std::uint32_t seed = argc > 3 ? (std::uint32_t)std::strtoul(argv[3], nullptr, 10) : 42u;
    if (n < 1000000ULL || n > 5000000ULL) { std::fprintf(stderr, "n must be in [1M, 5M]\n"); return 1; }
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> sensor(0, 1023);
    std::uniform_int_distribution<std::int32_t> reading(-1000000, 1000000);
    std::bernoulli_distribution valid(0.7);
    std::vector<TelemetryRecord> recs(n);
    std::uint64_t t = 0;
    for (auto& r : recs) {
        t += 1000;
        r = {t, sensor(rng), reading(rng), valid(rng) ? 1u : 0u, 0u};
    }
    std::FILE* f = std::fopen(argv[1], "wb");
    if (!f) { std::perror("fopen"); return 1; }
    std::fwrite(&n, sizeof n, 1, f);
    std::fwrite(recs.data(), sizeof(TelemetryRecord), n, f);
    std::fclose(f);
    std::printf("wrote %llu records (seed %u) to %s\n", (unsigned long long)n, seed, argv[1]);
}
