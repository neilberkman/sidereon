"""Measurement helpers shared by the reference-comparison rows.

Every measurement runs one harness process pinned to one core with
`taskset -c $BENCH_CORE`, with the thread-count variables set to 1. Before each
measurement the 1-minute load average must be below $BENCH_LOAD_LIMIT
(default 4); the helper polls until it is and records the wait and the load
average before and after.
"""

import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

LOAD_LIMIT = float(os.environ.get("BENCH_LOAD_LIMIT", "4"))
POLL_S = float(os.environ.get("BENCH_LOAD_POLL_S", "20"))
MAX_WAIT_S = float(os.environ.get("BENCH_LOAD_MAX_WAIT_S", "21600"))
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def core():
    value = os.environ.get("BENCH_CORE")
    if value:
        return value
    cpus = os.cpu_count() or 1
    return str(min(9, cpus - 1))


CORE = core()


def loadavg():
    with open("/proc/loadavg", encoding="ascii") as handle:
        fields = handle.read().split()
    return [float(fields[0]), float(fields[1]), float(fields[2])]


def wait_for_quiet_host():
    """Poll until the 1-minute load is below the limit; return the record."""
    start = time.monotonic()
    polls = 0
    while True:
        load = loadavg()
        if load[0] < LOAD_LIMIT:
            return {
                "load_limit_1min": LOAD_LIMIT,
                "waited_s": float(f"{time.monotonic() - start:.1f}"),
                "polls_at_or_above_limit": polls,
            }
        if time.monotonic() - start > MAX_WAIT_S:
            raise SystemExit(
                f"1-minute load stayed at or above {LOAD_LIMIT} for {MAX_WAIT_S:.0f} s"
            )
        polls += 1
        time.sleep(POLL_S)


def environment():
    env = dict(os.environ)
    env.update(THREAD_ENV)
    return env


def pinned(command):
    return ["taskset", "-c", core()] + [str(part) for part in command]


def summary(samples):
    ordered = sorted(samples)
    if len(ordered) == 1:
        q1 = median = q3 = ordered[0]
    else:
        q1, median, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return {
        "n": len(ordered),
        "median": statistics.median(ordered),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": ordered[0],
        "max": ordered[-1],
    }


def warm(implementation, command):
    """Run a harness in a warm mode and return one record per JSON line it prints."""
    gate = wait_for_quiet_host()
    before = loadavg()
    output = subprocess.run(
        pinned(command), env=environment(), check=True, capture_output=True, text=True
    ).stdout
    after = loadavg()
    records = []
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        samples = record.pop("samples_ns")
        records.append(
            {
                "implementation": implementation,
                "kind": "warm",
                "measurement": record["name"],
                "calls_per_sample": record["calls_per_sample"],
                "warmup_calls": record["warmup"],
                "unit": "ns",
                "summary": summary(samples),
                "samples_ns": samples,
                "load_gate": gate,
                "loadavg_before": before,
                "loadavg_after": after,
            }
        )
    if not records:
        raise SystemExit(f"{implementation}: no timing output from {command}")
    return records


def cold(implementation, measurement, command, repetitions):
    """Wall time of whole processes: start, input loading and the first call."""
    gate = wait_for_quiet_host()
    before = loadavg()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        subprocess.run(
            pinned(command), env=environment(), check=True, stdout=subprocess.DEVNULL
        )
        samples.append(time.perf_counter_ns() - start)
    after = loadavg()
    return {
        "implementation": implementation,
        "kind": "cold",
        "measurement": measurement,
        "calls_per_sample": 1,
        "unit": "ns",
        "summary": summary(samples),
        "samples_ns": samples,
        "load_gate": gate,
        "loadavg_before": before,
        "loadavg_after": after,
    }


def run_dump(command):
    """Run a harness to write its outputs for the agreement check (untimed)."""
    subprocess.run(pinned(command), env=environment(), check=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command_line(command):
    try:
        return subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def host():
    selected_core = core()
    cpu = Path(f"/sys/devices/system/cpu/cpu{selected_core}")

    def read(path):
        try:
            return Path(path).read_text(encoding="ascii").strip()
        except OSError:
            return None

    part = None
    current = None
    cpuinfo = read("/proc/cpuinfo") or ""
    for line in cpuinfo.splitlines():
        if line.startswith("processor"):
            current = line.split(":")[1].strip()
        elif line.startswith("CPU part") and current == selected_core:
            part = line.split(":")[1].strip()
    return {
        "machine": platform.machine(),
        "kernel": platform.release(),
        "os": next(
            (
                line.split("=", 1)[1].strip('"')
                for line in (read("/etc/os-release") or "").splitlines()
                if line.startswith("PRETTY_NAME=")
            ),
            None,
        ),
        "logical_cpus": os.cpu_count(),
        "core": int(selected_core),
        "core_cpu_part": part,
        "core_capacity": read(cpu / "cpu_capacity"),
        "core_max_khz": read(cpu / "cpufreq/cpuinfo_max_freq"),
        "core_governor": read(cpu / "cpufreq/scaling_governor"),
        "pinning": f"taskset -c {selected_core}",
        "thread_environment": THREAD_ENV,
        "python": platform.python_version(),
    }


def write_results(path, document):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def require_existing_results(path, expected_row):
    """Load an existing results.json and verify it belongs to `expected_row`."""
    target = Path(path)
    if not target.is_file():
        raise SystemExit(
            f"{target}: missing results.json; run without --measure (or with "
            f"--agreement-only) first"
        )
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"{target}: cannot read existing results.json: {error}") from error
    if not isinstance(document, dict):
        raise SystemExit(f"{target}: expected a JSON object")
    actual_row = document.get("row")
    if actual_row != expected_row:
        raise SystemExit(
            f"{target}: expected row {expected_row!r}, found {actual_row!r}"
        )
    return document


def update_results_with_timings(path, expected_row, timings, updates):
    """Write new timings and measurement metadata into an existing results.json
    without dropping any existing key."""
    existing = require_existing_results(path, expected_row)
    before_top = set(existing.keys())
    before_nested = {
        key: set(existing[key].keys())
        for key in ("reference", "sidereon", "measurements")
        if isinstance(existing.get(key), dict)
    }

    existing["timings"] = timings
    if "host" in updates:
        existing["host"] = updates["host"]
    if "generated_utc" in updates:
        existing["generated_utc"] = updates["generated_utc"]

    for key in ("reference", "sidereon", "measurements"):
        if key not in updates:
            continue
        fresh = dict(updates[key])
        if isinstance(existing.get(key), dict):
            if (
                key == "sidereon"
                and fresh.get("commit") in (None, "", "unknown")
                and existing[key].get("commit") not in (None, "", "unknown")
            ):
                fresh["commit"] = existing[key]["commit"]
            updated_section = dict(existing[key])
            updated_section.update(fresh)
            existing[key] = updated_section
        else:
            existing[key] = fresh

    assert before_top.issubset(existing.keys()), (
        f"dropped top-level keys: {sorted(before_top - set(existing.keys()))}"
    )
    for key, nested_keys in before_nested.items():
        assert nested_keys.issubset(existing[key].keys()), (
            f"dropped {key} keys: {sorted(nested_keys - set(existing[key].keys()))}"
        )

    write_results(path, existing)
    return existing
