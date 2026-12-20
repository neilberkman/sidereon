"""In-process warm timing for the Python sides, the twin of `measure` in
`common/rust/src/lib.rs`.

Warm up for BENCH_WARMUP_S seconds (at least three calls), estimate the
per-call time from three further calls, pick k calls per sample so one sample
lasts about BENCH_SAMPLE_S, and take between BENCH_MIN_SAMPLES and
BENCH_SAMPLES samples, as many as fit in BENCH_BUDGET_S. Each sample reports
its elapsed time divided by k. The garbage collector stays enabled, as it is
for a user.
"""

from __future__ import annotations

import json
import math
import os
import time


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def measure(fn) -> dict:
    warmup_s = _env("BENCH_WARMUP_S", 1.0)
    sample_s = _env("BENCH_SAMPLE_S", 0.05)
    budget_s = _env("BENCH_BUDGET_S", 60.0)
    max_samples = int(_env("BENCH_SAMPLES", 31))
    min_samples = int(_env("BENCH_MIN_SAMPLES", 7))
    min_warmup = max(1, int(_env("BENCH_MIN_WARMUP", 3)))
    probe_calls = max(1, int(_env("BENCH_PROBE_CALLS", 3)))
    clock = time.perf_counter_ns

    start = clock()
    warmup_calls = 0
    while warmup_calls < min_warmup or (clock() - start) * 1e-9 < warmup_s:
        fn()
        warmup_calls += 1
    probe = clock()
    for _ in range(probe_calls):
        fn()
    warmup_calls += probe_calls
    estimate = (clock() - probe) * 1e-9 / probe_calls

    calls = max(1, math.ceil(sample_s / estimate))
    samples = int(budget_s / (estimate * calls))
    samples = min(max(samples, min_samples), max(max_samples, min_samples))
    per_call_ns = []
    for _ in range(samples):
        t0 = clock()
        for _ in range(calls):
            fn()
        per_call_ns.append((clock() - t0) / calls)
    return {"per_call_ns": per_call_ns, "calls_per_sample": calls, "warmup_calls": warmup_calls}


def print_timing(case: str, timing: dict) -> None:
    print(json.dumps({"case": case, **timing}))
