"""Time the composed-observables pipelines.

``warm``: load the inputs once, warm up, then time the horizon mask, the whole
window and the first epoch alone, ``--repeat`` times each, interleaved.
``cold``: time fresh processes that load everything and predict one epoch
(process start, imports, product parsing, horizon mask, one epoch, CSV write).

Every measurement waits until the one-minute load average is below
``--max-load`` and records the load average before and after. If it stays at or
above that for ``--max-wait`` seconds, nothing is timed: the output file gets a
record of the refusal (the load seen while waiting) and the exit status is 3.

Usage:
    python bench.py warm --impl sidereon-python|multilib --data DIR --repeat N --out FILE
    python bench.py cold --command "..." --runs N --out FILE
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODULES = {
    "sidereon-python": ROOT / "examples" / "terrain-aware-observables" / "terrain_aware_observables.py",
    "multilib": HERE / "multilib_observables.py",
}


REFUSED_EXIT = 3


class LoadTooHigh(Exception):
    """The one-minute load average never fell below the limit."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wait_for_quiet(max_load: float, log: list, max_wait_s: float, poll_s: float = 30.0) -> None:
    waited = 0.0
    started = utc_now()
    seen = []
    while (load := os.getloadavg()[0]) >= max_load:
        seen.append(load)
        if waited >= max_wait_s:
            raise LoadTooHigh({"max_load": max_load, "waited_s": waited, "from_utc": started, "to_utc": utc_now(),
                               "one_minute_load_min": min(seen), "one_minute_load_max": max(seen),
                               "polls": len(seen)})
        time.sleep(poll_s)
        waited += poll_s
    log.append({"waited_s": waited, "load_before": os.getloadavg()})


def summary(samples):
    if len(samples) == 1:
        only = samples[0]
        return {"median_s": only, "q1_s": only, "q3_s": only, "iqr_s": 0.0, "min_s": only,
                "n": 1, "samples_s": samples}
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {"median_s": median, "q1_s": q1, "q3_s": q3, "iqr_s": q3 - q1, "min_s": min(samples),
            "n": len(samples), "samples_s": samples}


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), MODULES[name])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def j2000(fields) -> float:
    import numpy as np

    stamp = np.datetime64("{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}".format(*fields), "s")
    return float((stamp - np.datetime64("2000-01-01T12:00:00", "s")) / np.timedelta64(1, "s"))


def warm(args) -> dict:
    import numpy as np

    config = json.loads((HERE / "config.json").read_text())
    data = Path(args.data)
    sp3 = next(data / p["file"] for p in config["products"] if p["role"] == "sp3")
    ionex = next(data / p["file"] for p in config["products"] if p["role"] == "ionex")
    hgt = [data / p["file"] for p in config["products"] if p["role"] == "dem"]
    module = load_module(args.impl)
    settings = module.Settings(receiver_ecef_m=np.array(config["station"]["ecef_m"]))
    window = config["window"]
    start, end, step = j2000(window["start"]), j2000(window["end"]), float(window["step_s"])
    epochs = [start + k * step for k in range(int((end - start) // step) + 1)]
    systems = "".join(config["systems"])

    log: list = []
    wait_for_quiet(args.max_load, log, args.max_wait)
    began = time.perf_counter()
    if args.impl == "multilib":
        inputs = module.load_inputs(sp3, ionex, hgt, data, systems)
        run_window = lambda horizon, ep: module.observables(inputs, settings, horizon, np.asarray(ep))
        terrain = inputs.terrain
    else:
        inputs = module.load_inputs(sp3, ionex, hgt, args.dted_dir)
        satellites = module.selected_satellites(inputs.sp3, systems)
        run_window = lambda horizon, ep: module.observables(inputs, settings, horizon, satellites, ep)
        terrain = inputs.terrain
    load_s = time.perf_counter() - began
    log[-1]["load_after"] = os.getloadavg()

    for _ in range(args.warmup):
        horizon = module.horizon_mask(terrain, settings)
        run_window(horizon, epochs)
        run_window(horizon, epochs[:1])

    wait_for_quiet(args.max_load, log, args.max_wait)
    horizon_s, window_s, single_s = [], [], []
    for _ in range(args.repeat):
        began = time.perf_counter()
        horizon = module.horizon_mask(terrain, settings)
        horizon_s.append(time.perf_counter() - began)
        began = time.perf_counter()
        rows = run_window(horizon, epochs)
        window_s.append(time.perf_counter() - began)
        began = time.perf_counter()
        run_window(horizon, epochs[:1])
        single_s.append(time.perf_counter() - began)
    log[-1]["load_after"] = os.getloadavg()
    row_count = len(rows[0]) if args.impl == "multilib" else len(rows)
    return {
        "implementation": args.impl,
        "load_s": load_s,
        "horizon": summary(horizon_s),
        "window": summary(window_s),
        "single_epoch": summary(single_s),
        "window_epochs": len(epochs),
        "rows": row_count,
        "load_average": log,
    }


def cold(args) -> dict:
    command = shlex.split(args.command)
    log: list = []
    samples = []
    for _ in range(args.runs):
        wait_for_quiet(args.max_load, log, args.max_wait)
        began = time.perf_counter()
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        samples.append(time.perf_counter() - began)
        log[-1]["load_after"] = os.getloadavg()
    return {"command": args.command, "process": summary(samples), "load_average": log}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("warm")
    w.add_argument("--impl", choices=sorted(MODULES), required=True)
    w.add_argument("--data", required=True)
    w.add_argument("--dted-dir", help="directory to cache DTED tiles converted from HGT")
    w.add_argument("--repeat", type=int, default=15)
    w.add_argument("--warmup", type=int, default=2)
    c = sub.add_parser("cold")
    c.add_argument("--command", required=True)
    c.add_argument("--runs", type=int, default=7)
    for p in (w, c):
        p.add_argument("--max-load", type=float, default=4.0)
        p.add_argument("--max-wait", type=float, default=4 * 3600.0)
        p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        result = warm(args) if args.mode == "warm" else cold(args)
    except LoadTooHigh as refusal:
        record = {"refused": True, "reason": "one-minute load average at or above max_load for max_wait_s",
                  "max_wait_s": args.max_wait, **refusal.args[0]}
        Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
        sys.exit(REFUSED_EXIT)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
