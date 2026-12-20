/* Warm timing loop shared by the C reference harnesses.
 *
 * bench_measure calls fn(ctx, i) `warmup` times untimed, then times one call
 * per sample with CLOCK_MONOTONIC until it has at least `min_samples` samples
 * and `min_total_ms` of measured time, or `max_samples` samples. It prints one
 * JSON line: {"name", "calls_per_sample", "warmup", "samples_ns"}. The Rust
 * harnesses print the same line from common/timing.rs with the same plan.
 */
#ifndef BENCH_TIMING_H
#define BENCH_TIMING_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef void (*bench_fn)(void *ctx, long index);

typedef struct {
    long warmup;
    long min_samples;
    long max_samples;
    long min_total_ms;
} bench_plan;

static uint64_t bench_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static bench_plan bench_plan_from_args(char **argv)
{
    bench_plan plan;
    plan.warmup = atol(argv[0]);
    plan.min_samples = atol(argv[1]);
    plan.max_samples = atol(argv[2]);
    plan.min_total_ms = atol(argv[3]);
    if (plan.warmup < 0 || plan.min_samples < 1 || plan.max_samples < plan.min_samples ||
        plan.min_total_ms < 0) {
        fprintf(stderr, "invalid timing plan\n");
        exit(2);
    }
    return plan;
}

static void bench_measure(const char *name, long calls_per_sample, bench_fn fn, void *ctx,
                          bench_plan plan)
{
    uint64_t *samples = malloc(sizeof(*samples) * (size_t)plan.max_samples);
    uint64_t total = 0, limit = (uint64_t)plan.min_total_ms * UINT64_C(1000000);
    long n = 0, i;

    if (!samples) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    for (i = 0; i < plan.warmup; i++) fn(ctx, i);
    while (n < plan.max_samples && (n < plan.min_samples || total < limit)) {
        uint64_t start = bench_now_ns();
        fn(ctx, plan.warmup + n);
        uint64_t elapsed = bench_now_ns() - start;
        samples[n++] = elapsed;
        total += elapsed;
    }
    printf("{\"name\":\"%s\",\"calls_per_sample\":%ld,\"warmup\":%ld,\"samples_ns\":[", name,
           calls_per_sample, plan.warmup);
    for (i = 0; i < n; i++) printf("%s%llu", i ? "," : "", (unsigned long long)samples[i]);
    printf("]}\n");
    fflush(stdout);
    free(samples);
}

#endif
