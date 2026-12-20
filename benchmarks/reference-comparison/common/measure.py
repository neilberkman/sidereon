"""Timing, load gating, output agreement and results for one comparison row.

Each harness writes its outputs as text lines ``<field> <hex> <hex> ...``,
where every value is the IEEE 754 binary64 bit pattern in hexadecimal, and
prints warm timings to standard output as one line of integer nanoseconds
per repetition (several columns when it times several spans).
"""

import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

LOAD_LIMIT = 4.0
LOAD_POLL_S = 30
LOAD_MAX_WAIT_S = float(os.environ.get("BENCH_LOAD_MAX_WAIT_S", 4 * 3600))
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def is_smoke():
    """BENCH_SMOKE=1 checks a row end to end: two timed calls, two cold runs, no load gate."""
    return os.environ.get("BENCH_SMOKE") == "1"


def is_agreement_only():
    """BENCH_AGREEMENT_ONLY=1 checks outputs without timing or load gating."""
    return os.environ.get("BENCH_AGREEMENT_ONLY") == "1"


def core():
    return os.environ["BENCH_CORE"]


def env():
    variables = dict(os.environ)
    variables.update(SINGLE_THREAD_ENV)
    return variables


def pinned(command):
    return ["taskset", "-c", core(), *map(str, command)]


def loadavg():
    with open("/proc/loadavg") as f:
        return [float(value) for value in f.read().split()[:3]]


def wait_for_load():
    """Block until the 1-minute load average is below LOAD_LIMIT."""
    start = time.monotonic()
    polls = 0
    while True:
        load = loadavg()
        if load[0] < LOAD_LIMIT or is_smoke():
            return {
                "load_before": load,
                "waited_s": int(time.monotonic() - start),
                "polls_at_or_above_limit": polls,
            }
        if time.monotonic() - start > LOAD_MAX_WAIT_S:
            sys.exit(f"1-minute load stayed at or above {LOAD_LIMIT} for {LOAD_MAX_WAIT_S} s")
        polls += 1
        print(f"load {load[0]:.2f} >= {LOAD_LIMIT}, waiting", file=sys.stderr, flush=True)
        time.sleep(LOAD_POLL_S)


def summary(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize empty timing series")
    if len(ordered) == 1:
        q1 = q3 = ordered[0]
    else:
        q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        "n": len(ordered),
        "median_ns": statistics.median(ordered),
        "q1_ns": q1,
        "q3_ns": q3,
        "iqr_ns": q3 - q1,
        "min_ns": ordered[0],
        "max_ns": ordered[-1],
    }


def warm(command, labels, warmup, repetitions, derived=None):
    """Run one in-process series; the harness performs warm-up and timing.

    ``derived`` maps a label to a function of one timing row.
    """
    gate = wait_for_load()
    started = time.time()
    result = subprocess.run(pinned(command), env=env(), check=True, stdout=subprocess.PIPE, text=True)
    rows = [[int(value) for value in line.split()] for line in result.stdout.splitlines() if line]
    if len(rows) != repetitions or any(len(row) != len(labels) for row in rows):
        sys.exit(f"unexpected timing output from {command[0]}")
    measured = {
        "warmup_calls": warmup,
        "repetitions": repetitions,
        "wall_s": int(time.time() - started),
        **gate,
        "load_after": loadavg(),
    }
    for column, label in enumerate(labels):
        measured[label] = summary([row[column] for row in rows])
    for label, function in (derived or {}).items():
        measured[label] = summary([function(row) for row in rows])
    return measured


def cold(command, runs):
    """Time whole processes: start, input loading, first call and exit."""
    subprocess.run(pinned(command), env=env(), check=True, stdout=subprocess.DEVNULL)
    gate = wait_for_load()
    times = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        subprocess.run(pinned(command), env=env(), check=True, stdout=subprocess.DEVNULL)
        times.append(time.perf_counter_ns() - start)
    return {
        "runs": runs,
        "discarded_runs_before": 1,
        **gate,
        "load_after": loadavg(),
        "process": summary(times),
    }


def measure_case(name, implementations, warmup, repetitions, cold_runs, work, labels=None, derived=None):
    """Warm and cold timings for each implementation of one case.

    ``implementations`` maps a name to ``command(warmup, repetitions, outputs)``;
    ``labels`` and ``derived`` give per-implementation timing columns.
    In agreement-only mode (``BENCH_AGREEMENT_ONLY=1``), runs each
    implementation once without timing or load gating and returns empty
    timings so outputs can be compared and recorded.
    Returns the timings and the output files.
    """
    smoke = is_smoke()
    agreement_only = is_agreement_only()
    if smoke and agreement_only:
        sys.exit("BENCH_SMOKE and BENCH_AGREEMENT_ONLY cannot both be set")
    if smoke:
        warmup, repetitions, cold_runs = 1, 2, 2
    timings = {}
    outputs = {}
    for implementation, command in implementations.items():
        path = Path(work) / f"{name}-{implementation}.txt"
        print(f"{name}: {implementation}", file=sys.stderr, flush=True)
        if agreement_only:
            subprocess.run(pinned(command(0, 1, path)), env=env(), check=True, stdout=subprocess.DEVNULL)
        else:
            columns = (labels or {}).get(implementation, ["call"])
            extra = (derived or {}).get(implementation)
            timings[implementation] = {
                "warm": warm(command(warmup, repetitions, path), columns, warmup, repetitions, extra),
                "cold": cold(command(0, 1, "-"), cold_runs),
            }
        outputs[implementation] = path
    return timings, outputs


def read_outputs(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        field, *values = line.split()
        rows.append((field, [int(value, 16) for value in values]))
    return rows


def ordered_bits(bits):
    return (~bits & (2**64 - 1)) if bits >> 63 else bits | (1 << 63)


def as_float(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def compare(reference_path, sidereon_path, require_bits):
    """Compare two output files value by value; return the per-field report."""
    reference = read_outputs(reference_path)
    sidereon = read_outputs(sidereon_path)
    if [(f, len(v)) for f, v in reference] != [(f, len(v)) for f, v in sidereon]:
        sys.exit(f"output layouts differ: {reference_path} {sidereon_path}")
    if not reference or any(not values for _, values in reference):
        sys.exit(f"no values to compare: {reference_path} {sidereon_path}")
    fields = {}
    non_finite = 0
    diff_overflow = 0
    for (field, expected), (_, actual) in zip(reference, sidereon):
        entry = fields.setdefault(
            field, {"values": 0, "differing_values": 0, "max_abs_diff": 0.0, "max_ulp": 0}
        )
        for a, b in zip(expected, actual):
            entry["values"] += 1
            fa, fb = as_float(a), as_float(b)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                non_finite += 1
                entry["differing_values"] += 1
                entry["non_finite_values"] = entry.get("non_finite_values", 0) + 1
                continue
            if a == b:
                continue
            entry["differing_values"] += 1
            diff = abs(fa - fb)
            if not math.isfinite(diff):
                diff_overflow += 1
                entry["overflowed_diff_values"] = entry.get("overflowed_diff_values", 0) + 1
                entry["max_abs_diff"] = None
            elif entry["max_abs_diff"] is not None:
                entry["max_abs_diff"] = max(entry["max_abs_diff"], diff)
            entry["max_ulp"] = max(entry["max_ulp"], abs(ordered_bits(a) - ordered_bits(b)))
    identical = non_finite == 0 and all(entry["differing_values"] == 0 for entry in fields.values())
    report = {
        "check": "to_bits equality" if require_bits else "largest difference per field",
        "bit_identical": identical,
        "values": sum(entry["values"] for entry in fields.values()),
        "fields": fields,
    }
    if non_finite > 0 or diff_overflow > 0 or (require_bits and not identical):
        print(json.dumps(report, indent=2, allow_nan=False), file=sys.stderr)
        report["failed"] = True
    return report


def command_output(command):
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return (result.stdout + result.stderr).strip()


def host():
    cpu = Path(f"/sys/devices/system/cpu/cpu{core()}")
    lscpu = command_output(["lscpu"]) or ""
    models = [line.split(":", 1)[1].strip() for line in lscpu.splitlines() if line.startswith("Model name")]
    max_khz = cpu / "cpufreq" / "cpuinfo_max_freq"
    return {
        "machine": platform.machine(),
        "kernel": platform.release(),
        "cpus": os.cpu_count(),
        "cpu_models": models,
        "pinned_core": int(core()),
        "pinned_core_max_mhz": int(max_khz.read_text()) / 1000 if max_khz.exists() else None,
        "memory_gib": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**30,
        "load_limit_1min": LOAD_LIMIT,
        "single_thread_env": SINGLE_THREAD_ENV,
    }


def jvm_flags():
    return os.environ["BENCH_JVM_FLAGS"].split()


def orekit(orekit_data):
    """The Orekit reference environment set up by orekit-env.sh."""
    return {
        "library": "Orekit",
        "version": os.environ["OREKIT_VERSION"],
        "hipparchus": os.environ["HIPPARCHUS_VERSION"],
        "orekit_data_commit": command_output(["git", "-C", orekit_data, "rev-parse", "HEAD"]),
        "java": json.loads(os.environ["BENCH_JAVA_SETTINGS"]),
        "jvm_flags": jvm_flags(),
    }


def sidereon(root):
    manifest = (Path(root) / "crates/sidereon-core/Cargo.toml").read_text()
    version = next(line.split('"')[1] for line in manifest.splitlines() if line.startswith("version"))
    commit = os.environ.get("SIDEREON_COMMIT", "")
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        sys.exit(f"expected SIDEREON_COMMIT to be a 40-hex commit hash, got: {commit!r}")
    return {
        "crate": "sidereon-core",
        "version": version,
        "commit": commit,
        "rustc": command_output(["rustc", f"+{os.environ['RUST_TOOLCHAIN']}", "--version"]),
        "build": "cargo build --release --locked (default release profile)",
    }


def write(path, results):
    """Write results.json atomically; exit non-zero if an agreement check failed."""
    if is_smoke():
        results["smoke"] = True
        path = f"{path}.smoke"
    target = Path(path)
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, target)
    failed = [
        f"{case['name']} ({reference})"
        for case in results["cases"]
        for reference, agreement in case["agreement"].items()
        if agreement.get("failed")
    ]
    if failed:
        sys.exit(f"agreement check failed for {', '.join(failed)}")
