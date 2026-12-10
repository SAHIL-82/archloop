/*
 * Times one kernel on an Apple Silicon P-core and prints one JSON line.
 *
 *   harness [--mode=kpc|wallclock] [--reps=N] [--trials=K] [--events=A,B,...]
 *   harness --info
 *
 * kpc mode reads the PMU through the private kperf/kperfdata frameworks, loaded with
 * dlopen (setup sequence follows ibireme's public kpc_demo). It needs root; without it,
 * or on any other failure, the harness falls back to wall-clock timing and says why.
 */
#include <dlfcn.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "kpc_harness.h"

#define KPC_MAX_COUNTERS 32
#define MAX_EVENTS 16
#define MAX_TRIALS 99
#define CHAIN_ADDS 64
#define CHAIN_ITERS 40000L
#define WARMUP_NS 200000000ull
#define TARGET_NS 10000000ull

typedef struct kpep_db kpep_db;
typedef struct kpep_config kpep_config;
typedef struct kpep_event kpep_event;

static int (*kpc_force_all_ctrs_get)(int *);
static int (*kpc_force_all_ctrs_set)(int);
static int (*kpc_set_config)(uint32_t, uint64_t *);
static int (*kpc_set_counting)(uint32_t);
static int (*kpc_set_thread_counting)(uint32_t);
static int (*kpc_get_thread_counters)(uint32_t, uint32_t, uint64_t *);
static int (*kpep_db_create)(const char *, kpep_db **);
static int (*kpep_db_event)(kpep_db *, const char *, kpep_event **);
static int (*kpep_config_create)(kpep_db *, kpep_config **);
static int (*kpep_config_force_counters)(kpep_config *);
static int (*kpep_config_add_event)(kpep_config *, kpep_event **, uint32_t, uint32_t *);
static int (*kpep_config_kpc)(kpep_config *, uint64_t *, size_t);
static int (*kpep_config_kpc_count)(kpep_config *, size_t *);
static int (*kpep_config_kpc_classes)(kpep_config *, uint32_t *);
static int (*kpep_config_kpc_map)(kpep_config *, size_t *, size_t);

typedef struct {
    const char *names[MAX_EVENTS];
    int count;
    const char *skipped[MAX_EVENTS];
    int skipped_count;
    size_t map[KPC_MAX_COUNTERS];
    int cycles_index;
} Pmu;

static int load_symbols(const char **why) {
    void *kperf = dlopen("/System/Library/PrivateFrameworks/kperf.framework/kperf", RTLD_LAZY);
    void *data = dlopen("/System/Library/PrivateFrameworks/kperfdata.framework/kperfdata", RTLD_LAZY);
    if (!kperf || !data) {
        *why = "cannot load kperf/kperfdata";
        return 0;
    }
#define LOAD(lib, name)                                   \
    do {                                                  \
        *(void **)(&name) = dlsym(lib, #name);            \
        if (!name) {                                      \
            *why = "missing symbol " #name;               \
            return 0;                                     \
        }                                                 \
    } while (0)
    LOAD(kperf, kpc_force_all_ctrs_get);
    LOAD(kperf, kpc_force_all_ctrs_set);
    LOAD(kperf, kpc_set_config);
    LOAD(kperf, kpc_set_counting);
    LOAD(kperf, kpc_set_thread_counting);
    LOAD(kperf, kpc_get_thread_counters);
    LOAD(data, kpep_db_create);
    LOAD(data, kpep_db_event);
    LOAD(data, kpep_config_create);
    LOAD(data, kpep_config_force_counters);
    LOAD(data, kpep_config_add_event);
    LOAD(data, kpep_config_kpc);
    LOAD(data, kpep_config_kpc_count);
    LOAD(data, kpep_config_kpc_classes);
    LOAD(data, kpep_config_kpc_map);
#undef LOAD
    return 1;
}

/* The database's internal name, e.g. "as4": the first field of struct kpep_db. */
static const char *database_name(void) {
    const char *why = NULL;
    kpep_db *db = NULL;
    if (!load_symbols(&why) || kpep_db_create(NULL, &db) || !db) return "";
    const char *name = *(const char **)db;
    return name ? name : "";
}

static int pmu_start(Pmu *pmu, char *events, const char **why) {
    int forced = 0;
    if (!load_symbols(why)) return 0;
    if (kpc_force_all_ctrs_get(&forced)) {
        *why = "no permission to use performance counters (run with sudo)";
        return 0;
    }
    kpep_db *db = NULL;
    kpep_config *config = NULL;
    if (kpep_db_create(NULL, &db)) {
        *why = "kpep_db_create failed";
        return 0;
    }
    if (kpep_config_create(db, &config) || kpep_config_force_counters(config)) {
        *why = "kpep_config_create failed";
        return 0;
    }
    pmu->cycles_index = -1;
    for (char *name = strtok(events, ","); name; name = strtok(NULL, ",")) {
        if (pmu->count >= MAX_EVENTS || pmu->skipped_count >= MAX_EVENTS) break;
        kpep_event *event = NULL;
        if (kpep_db_event(db, name, &event) || kpep_config_add_event(config, &event, 1, NULL)) {
            pmu->skipped[pmu->skipped_count++] = name; /* absent on this chip, or no free counter */
            continue;
        }
        if (strcmp(name, "FIXED_CYCLES") == 0) pmu->cycles_index = pmu->count;
        pmu->names[pmu->count++] = name;
    }
    if (pmu->cycles_index < 0) {
        *why = "FIXED_CYCLES is unavailable";
        return 0;
    }
    uint32_t classes = 0;
    size_t registers = 0;
    uint64_t values[KPC_MAX_COUNTERS] = {0};
    if (kpep_config_kpc_classes(config, &classes) || kpep_config_kpc_count(config, &registers) ||
        kpep_config_kpc_map(config, pmu->map, sizeof(pmu->map)) ||
        kpep_config_kpc(config, values, sizeof(values))) {
        *why = "cannot build the counter configuration";
        return 0;
    }
    if (kpc_force_all_ctrs_set(1)) {
        *why = "kpc_force_all_ctrs_set failed (run with sudo)";
        return 0;
    }
    if ((registers && kpc_set_config(classes, values)) || kpc_set_counting(classes) ||
        kpc_set_thread_counting(classes)) {
        kpc_force_all_ctrs_set(0);
        *why = "kpc_set_config failed";
        return 0;
    }
    return 1;
}

static void pmu_stop(void) {
    kpc_set_thread_counting(0);
    kpc_set_counting(0);
    kpc_force_all_ctrs_set(0);
}

static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* A chain of dependent register adds retires one add per cycle, which gives the clock rate. */
static void add_chain(long iterations) {
#if defined(__aarch64__)
    uint64_t x = 0, step = 1;
    __asm__ volatile("1:\n"
                     ".rept 64\n"
                     "add %0, %0, %2\n"
                     ".endr\n"
                     "subs %1, %1, #1\n"
                     "b.ne 1b\n"
                     : "+r"(x), "+r"(iterations)
                     : "r"(step)
                     : "cc");
#else
#error "the calibration harness needs an arm64 host"
#endif
}

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double quantile(double *values, int n, double q) {
    qsort(values, (size_t)n, sizeof(double), by_value);
    double at = q * (n - 1);
    int low = (int)at;
    int high = low + 1 < n ? low + 1 : low;
    return values[low] + (at - low) * (values[high] - values[low]);
}

/* Primed first, so a clock still ramping after the previous kernel is not measured. */
static double chain_ghz(void) {
    double rates[3];
    add_chain(CHAIN_ITERS);
    for (int i = 0; i < 3; ++i) {
        uint64_t start = now_ns();
        add_chain(CHAIN_ITERS);
        rates[i] = (double)(CHAIN_ITERS * CHAIN_ADDS) / (double)(now_ns() - start);
    }
    return quantile(rates, 3, 0.5);
}

typedef struct {
    double ns;
    double counts[MAX_EVENTS];
} Sample;

static Sample measure(long reps, const Pmu *pmu) {
    Sample sample = {0};
    uint64_t before[KPC_MAX_COUNTERS] = {0}, after[KPC_MAX_COUNTERS] = {0};
    if (pmu) kpc_get_thread_counters(0, KPC_MAX_COUNTERS, before);
    uint64_t start = now_ns();
    archloop_run(reps);
    uint64_t stop = now_ns();
    if (pmu) {
        kpc_get_thread_counters(0, KPC_MAX_COUNTERS, after);
        for (int i = 0; i < pmu->count; ++i)
            sample.counts[i] = (double)(after[pmu->map[i]] - before[pmu->map[i]]);
    }
    sample.ns = (double)(stop - start);
    return sample;
}

static void print_names(const char *key, const char *const *names, int count) {
    printf(", \"%s\": [", key);
    for (int i = 0; i < count; ++i) printf("%s\"%s\"", i ? ", " : "", names[i]);
    printf("]");
}

int main(int argc, char **argv) {
    const char *mode = "kpc";
    long reps = 0;
    int trials = 9;
    static char events[1024] = "FIXED_CYCLES,FIXED_INSTRUCTIONS";
    for (int i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--mode=", 7) == 0) {
            mode = argv[i] + 7;
        } else if (strncmp(argv[i], "--reps=", 7) == 0) {
            reps = atol(argv[i] + 7);
        } else if (strncmp(argv[i], "--trials=", 9) == 0) {
            trials = atoi(argv[i] + 9);
        } else if (strncmp(argv[i], "--events=", 9) == 0) {
            snprintf(events, sizeof(events), "%s", argv[i] + 9);
        } else if (strcmp(argv[i], "--info") == 0) {
            printf("{\"kpep_db\": \"%s\"}\n", database_name());
            return 0;
        } else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (strcmp(mode, "kpc") != 0 && strcmp(mode, "wallclock") != 0) {
        fprintf(stderr, "--mode must be kpc or wallclock\n");
        return 2;
    }
    if (trials < 3 || trials > MAX_TRIALS || reps < 0) {
        fprintf(stderr, "need 3 <= trials <= %d and reps >= 0\n", MAX_TRIALS);
        return 2;
    }

    /* 1. Bias to the P-cores. */
    int qos_ok = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0;
    archloop_setup();

    static Pmu pmu;
    const char *reason = "";
    int counting = strcmp(mode, "kpc") == 0 && pmu_start(&pmu, events, &reason);

    /* 2. Warm up clocks, caches and predictors. */
    for (uint64_t start = now_ns(); now_ns() - start < WARMUP_NS;) archloop_run(1);
    if (!reps) {
        for (reps = 1; reps < (1L << 40); reps *= 2) {
            if (measure(reps, NULL).ns >= (double)TARGET_NS) break;
        }
    }

    /* 3. Differential runs: N and 2N cancel the cost of reading counters and entering the loop. */
    static double short_ns[MAX_TRIALS], long_ns[MAX_TRIALS], ghz[MAX_TRIALS];
    static double short_cycles[MAX_TRIALS], long_cycles[MAX_TRIALS]; /* wall-clock estimate */
    static double short_counts[MAX_EVENTS][MAX_TRIALS], long_counts[MAX_EVENTS][MAX_TRIALS];
    const Pmu *active = counting ? &pmu : NULL;
    for (int t = 0; t < trials; ++t) {
        /* The clock moves between levels, so each run is converted with the rate around it. */
        double before = chain_ghz();
        Sample one = measure(reps, active);
        double between = chain_ghz();
        Sample two = measure(2 * reps, active);
        double after = chain_ghz();
        ghz[t] = between;
        short_ns[t] = one.ns;
        long_ns[t] = two.ns;
        short_cycles[t] = one.ns * (before + between) / 2;
        long_cycles[t] = two.ns * (between + after) / 2;
        for (int e = 0; e < pmu.count; ++e) {
            short_counts[e][t] = one.counts[e];
            long_counts[e][t] = two.counts[e];
        }
    }
    if (counting) pmu_stop();

    double elements = (double)archloop_elements() * (double)reps;
    double delta_ns = quantile(long_ns, trials, 0.5) - quantile(short_ns, trials, 0.5);
    if (delta_ns <= 0 || elements <= 0) {
        fprintf(stderr, "differential time is not positive; the machine is too noisy\n");
        return 1;
    }
    double median_long = quantile(long_ns, trials, 0.5);
    double spread = 100 * (quantile(long_ns, trials, 0.75) - quantile(long_ns, trials, 0.25)) / median_long;
    double ns_per_element = delta_ns / elements;
    double effective_ghz = quantile(ghz, trials, 0.5);
    double cycles_per_element =
        (quantile(long_cycles, trials, 0.5) - quantile(short_cycles, trials, 0.5)) / elements;
    if (cycles_per_element <= 0) {
        fprintf(stderr, "differential cycle count is not positive; the machine is too noisy\n");
        return 1;
    }
    double per_element[MAX_EVENTS] = {0};
    if (counting) {
        for (int e = 0; e < pmu.count; ++e)
            per_element[e] = (quantile(long_counts[e], trials, 0.5) -
                              quantile(short_counts[e], trials, 0.5)) / elements;
        cycles_per_element = per_element[pmu.cycles_index];
        effective_ghz = cycles_per_element / ns_per_element;
    }

    printf("{\"mode\": \"%s\", \"requested_mode\": \"%s\", \"fallback_reason\": ", counting ? "kpc" : "wallclock", mode);
    if (!counting && strcmp(mode, "kpc") == 0)
        printf("\"%s\"", reason);
    else
        printf("null");
    printf(", \"qos_ok\": %s, \"reps\": %ld, \"trials\": %d, \"elements_per_call\": %ld",
           qos_ok ? "true" : "false", reps, trials, archloop_elements());
    printf(", \"ns_per_element\": %.9g, \"cycles_per_element\": %.9g, \"effective_ghz\": %.6g, \"spread_pct\": %.3g",
           ns_per_element, cycles_per_element, effective_ghz, spread);
    printf(", \"events_per_element\": {");
    for (int e = 0; counting && e < pmu.count; ++e)
        printf("%s\"%s\": %.9g", e ? ", " : "", pmu.names[e], per_element[e]);
    printf("}");
    print_names("skipped_events", pmu.skipped, counting ? pmu.skipped_count : 0);
    printf("}\n");
    return 0;
}
