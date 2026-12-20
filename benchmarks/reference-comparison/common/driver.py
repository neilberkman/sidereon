"""Measurement driver shared by the reference-comparison rows (standard library
only).

Each side of a row is a program with the command line
`<side> <action> <workdir> [case]`:

* `outputs` writes the side's results for every case under
  `<workdir>/outputs/<side>/`;
* `warm <case>` prints one JSON line of per-call samples (see
  `common/timing.py`);
* `cold <case>` loads the inputs, makes one call and exits.

The driver runs every measured process pinned to one core with `taskset`,
waits until the one-minute load average is below the limit before each
measurement, and records the load average before and after it.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

LOAD_LIMIT = float(os.environ.get("BENCH_LOAD_LIMIT", "4"))
LOAD_POLL_S = float(os.environ.get("BENCH_LOAD_POLL_S", "15"))
MAX_LOAD_WAIT_S = float(os.environ.get("BENCH_MAX_LOAD_WAIT_S", "21600"))
COLD_RUNS = int(os.environ.get("BENCH_COLD_RUNS", "7"))
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "FLEXIBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class LoadTimeout(RuntimeError):
    pass


def core() -> str:
    return os.environ["BENCH_CORE"]


def loadavg() -> list[float]:
    return [float(v) for v in Path("/proc/loadavg").read_text().split()[:3]]


def wait_for_quiet() -> dict:
    """Block until the one-minute load average is below LOAD_LIMIT."""
    start = time.monotonic()
    first = loadavg()
    polls = 0
    while True:
        load = loadavg()
        if load[0] < LOAD_LIMIT:
            return {"waited_s": round(time.monotonic() - start, 1), "polls": polls,
                    "load_when_called": first}
        if time.monotonic() - start > MAX_LOAD_WAIT_S:
            raise LoadTimeout(f"1-minute load stayed at or above {LOAD_LIMIT} for "
                              f"{MAX_LOAD_WAIT_S:.0f} s (last {load})")
        polls += 1
        time.sleep(LOAD_POLL_S)


def pinned(cmd: list[str]) -> list[str]:
    return ["taskset", "-c", core(), *cmd]


def _run(cmd: list[str], env: dict | None, capture: bool = True,
         unset_env: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    for key in unset_env:
        full_env.pop(key, None)
    if env:
        full_env.update(env)
    result = subprocess.run(cmd, env=full_env, stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-4000:])
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def run(cmd: list[str], env: dict | None = None, unset_env: tuple[str, ...] = ()) -> str:
    """Run an unmeasured step and return its standard output."""
    return _run(cmd, env, unset_env=unset_env).stdout


def run_timed(cmd: list[str], env: dict | None = None,
              unset_env: tuple[str, ...] = ()) -> tuple[str, float]:
    """Run an unmeasured step and return `(stdout, elapsed_seconds)`."""
    t0 = time.perf_counter()
    out = _run(cmd, env, unset_env=unset_env).stdout
    return out, time.perf_counter() - t0


def quantile(values: list[float], q: float) -> float:
    """Linear interpolation between order statistics (NumPy's default)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(values: list[float]) -> dict:
    p25, median, p75 = (quantile(values, q) for q in (0.25, 0.5, 0.75))
    return {"median": median, "p25": p25, "p75": p75, "iqr": p75 - p25,
            "min": min(values), "max": max(values), "n": len(values)}


def warm(side: str, cmd: list[str], workdir: Path, case: str, env: dict | None = None,
         call: str = "") -> dict:
    """One warm measurement in a fresh pinned process."""
    quiet = wait_for_quiet()
    before = loadavg()
    out = _run(pinned([*cmd, side, "warm", str(workdir), case]), env).stdout
    after = loadavg()
    line = json.loads(out.strip().splitlines()[-1])
    samples = line["per_call_ns"]
    return {
        "case": case,
        "side": side,
        "call": call,
        "per_call_ns": summarize(samples),
        "samples_ns": samples,
        "calls_per_sample": line["calls_per_sample"],
        "warmup_calls": line["warmup_calls"],
        "load_before": before,
        "load_after": after,
        "load_wait": quiet,
    }


def cold(side: str, cmd: list[str], workdir: Path, case: str, env: dict | None = None,
         call: str = "", runs: int = COLD_RUNS) -> dict:
    """Wall time of a fresh pinned process that loads the inputs and makes one call."""
    quiet = wait_for_quiet()
    before = loadavg()
    wall = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        _run(pinned([*cmd, side, "cold", str(workdir), case]), env)
        wall.append(time.perf_counter_ns() - t0)
    after = loadavg()
    return {
        "case": case,
        "side": side,
        "call": call,
        "wall_ns": summarize(wall),
        "samples_ns": wall,
        "load_before": before,
        "load_after": after,
        "load_wait": quiet,
    }


def warm_all_cores(side: str, cmd: list[str], workdir: Path, case: str, env: dict | None = None,
                   call: str = "") -> dict:
    """One warm measurement unpinned across all available cores (parallel Rust).
    Reported apart and never compared with single-threaded measurements."""
    quiet = wait_for_quiet()
    before = loadavg()
    out = _run([*cmd, side, "warm", str(workdir), case], env,
               unset_env=("RAYON_NUM_THREADS",)).stdout
    after = loadavg()
    line = json.loads(out.strip().splitlines()[-1])
    samples = line["per_call_ns"]
    return {
        "case": case,
        "side": side,
        "call": call,
        "all_cores": True,
        "available_cores": os.cpu_count(),
        "pinned_core": None,
        "comparable_to_single_thread": False,
        "per_call_ns": summarize(samples),
        "samples_ns": samples,
        "calls_per_sample": line["calls_per_sample"],
        "warmup_calls": line["warmup_calls"],
        "load_before": before,
        "load_after": after,
        "load_wait": quiet,
    }


def cold_all_cores(side: str, cmd: list[str], workdir: Path, case: str, env: dict | None = None,
                   call: str = "", runs: int = COLD_RUNS) -> dict:
    """Wall time of a fresh unpinned process using all available cores."""
    quiet = wait_for_quiet()
    before = loadavg()
    wall = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        _run([*cmd, side, "cold", str(workdir), case], env,
             unset_env=("RAYON_NUM_THREADS",))
        wall.append(time.perf_counter_ns() - t0)
    after = loadavg()
    return {
        "case": case,
        "side": side,
        "call": call,
        "all_cores": True,
        "available_cores": os.cpu_count(),
        "pinned_core": None,
        "comparable_to_single_thread": False,
        "wall_ns": summarize(wall),
        "samples_ns": wall,
        "load_before": before,
        "load_after": after,
        "load_wait": quiet,
    }


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _first_line(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             check=False)
    except OSError:
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def host_info() -> dict:
    cpu = f"/sys/devices/system/cpu/cpu{core()}"
    model = None
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith(("CPU part", "model name")):
            model = line.split(":", 1)[1].strip()
    lscpu = {}
    for line in (_run(["lscpu"], None).stdout.splitlines()):
        key, _, value = line.partition(":")
        if key.strip() in ("Architecture", "Model name", "CPU(s)"):
            lscpu.setdefault(key.strip(), []).append(value.strip())
    return {
        "machine": platform.machine(),
        "kernel": platform.release(),
        "os": _read("/etc/os-release").split("\n")[0] if _read("/etc/os-release") else None,
        "libc": " ".join(platform.libc_ver()),
        "lscpu": lscpu,
        "cpu_part": model,
        "pinned_core": int(core()),
        "pinned_core_capacity": _read(f"{cpu}/cpu_capacity"),
        "pinned_core_max_khz": _read(f"{cpu}/cpufreq/cpuinfo_max_freq"),
        "pinned_core_governor": _read(f"{cpu}/cpufreq/scaling_governor"),
        "cc": _first_line(["cc", "--version"]),
        "cxx": _first_line(["c++", "--version"]),
        "rustc": os.environ.get("BENCH_RUSTC"),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "load_limit_1min": LOAD_LIMIT,
        "load_rule": "each measurement starts only when the 1-minute load average is below "
                     "the limit; the driver polls and waits otherwise, and records the wait "
                     "and the load average before and after the measurement",
    }


def snapshot_source(path: Path) -> dict:
    """The `<snapshot>.source` record `catalog_snapshot` writes (key=value lines)."""
    source = Path(str(path) + ".source")
    if not source.exists():
        return {"note": "supplied through BENCH_CATALOG without a source record"}
    return dict(line.split("=", 1) for line in source.read_text().splitlines() if "=" in line)


def checked(provenance) -> dict:
    """Run a bit-exact reference's provenance check: `{"reference": <its
    record>}`, or `{"reference_check_failed": <the error>}` when it raises."""
    try:
        return {"reference": provenance()}
    except Exception as error:  # noqa: BLE001 - every failure leaves the reference unverified
        return {"reference_check_failed": f"{type(error).__name__}: {error}"}


def row_status(passed: bool, reference_environment: dict) -> str:
    """`reference_unverified` when the bit-exact reference's environment failed
    its provenance check or was never checked, whatever the bits; otherwise
    `ok` when every agreement check passed and `agreement_failed` when not."""
    if "reference" not in reference_environment:
        return "reference_unverified"
    return "ok" if passed else "agreement_failed"


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def portable_paths(text: str) -> str:
    """Spell the machine's own directories as the variables that name them, so
    results.json carries no paths of the machine that produced it."""
    for name in ("BENCH_WORK", "REPO_ROOT"):
        root = os.environ.get(name, "").rstrip("/")
        if root:
            text = text.replace(root + "/", f"${name}/")
    return text.replace(os.path.expanduser("~").rstrip("/") + "/", "~/")


def write_results(path: Path, document: dict) -> None:
    path.write_text(portable_paths(json.dumps(document, indent=1, sort_keys=False)) + "\n")
