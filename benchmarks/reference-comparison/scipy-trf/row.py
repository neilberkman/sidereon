"""Driver of the scipy-trf row: outputs, agreement, warm and cold timings,
results.json. Run by run.sh in the row's venv.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))

import driver  # noqa: E402
import problems  # noqa: E402

WORK = Path(os.environ["ROW_WORK"])
STOCK = [os.environ["STOCK_PYTHON"], str(HERE / "python_side.py")]
RUST = [str(Path(os.environ["HARNESS_BIN"]) / "scipy-trf")]
NETLIB_ENV = {
    "FLEXIBLAS": "netlib",
    "LD_PRELOAD": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_COUNTS_FILE": str(WORK / "portable-math-counts.txt"),
}
SIDES = {
    "scipy": (STOCK, None, ("scipy.optimize.least_squares(fun, x0, method='trf', "
                            "jac='2-point', ...), NumPy residual")),
    "sidereon-python": (STOCK, None, "sidereon.least_squares('linear', x0, a=A, b=b, ...)"),
    "rust": (RUST, None, "solve_model / solve_data_problem, default NetlibNumerics backend"),
    "rust-nalgebra": (RUST, None, "trf_no_bounds with NalgebraThinSvd (benches/solve.rs)"),
}
REFERENCE = ("scipy-netlib", ["/usr/bin/python3", str(HERE / "python_side.py")], NETLIB_ENV)
FLOAT_FIELDS = ("x", "fun", "grad", "cost", "optimality")
INT_FIELDS = ("nfev", "njev", "status")
COLD_CASES = ("bench/small_n3_linear", "bench/large_n20_m400_linear", "spp/epoch",
              "linear/small_n3_linear")


def covers(side: str, case: dict) -> bool:
    if side == "sidereon-python":
        return case["model"] == "linear"
    if side == "rust-nalgebra":
        return case["model"] != "linear"
    return True


def value(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def floats(record: dict, field: str) -> list[str]:
    item = record[field]
    return item if isinstance(item, list) else [item]


def compare(a: dict, b: dict) -> dict:
    """Bit equality and the largest absolute difference per field."""
    out = {"bit_identical": True, "fields": {}}
    for field in FLOAT_FIELDS:
        xa, xb = floats(a, field), floats(b, field)
        same = len(xa) == len(xb) and all(int(p, 16) == int(q, 16) for p, q in zip(xa, xb))
        diff = max((abs(value(p) - value(q)) for p, q in zip(xa, xb)), default=0.0)
        out["fields"][field] = {"bit_identical": same, "max_abs_diff": diff}
        out["bit_identical"] &= same
    for field in INT_FIELDS:
        same = a[field] == b[field]
        out["fields"][field] = {"equal": same, "values": [a[field], b[field]]}
        out["bit_identical"] &= same
    return out


def summarize_pairs(pairs: dict) -> dict:
    """Largest difference per field over every case of a comparison."""
    fields = {}
    for result in pairs.values():
        for field, item in result["fields"].items():
            entry = fields.setdefault(field, {})
            if "max_abs_diff" in item:
                entry["max_abs_diff"] = max(entry.get("max_abs_diff", 0.0),
                                            item["max_abs_diff"])
                entry["bit_identical_cases"] = (entry.get("bit_identical_cases", 0)
                                                + item["bit_identical"])
            else:
                entry["equal_cases"] = entry.get("equal_cases", 0) + item["equal"]
    identical = all(r["bit_identical"] for r in pairs.values())
    return {"cases": len(pairs), "all_bit_identical": identical, "fields": fields,
            "per_case": pairs}


def main() -> None:
    inputs = WORK / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    problems.write_inputs(inputs / "cases.json")
    cases = problems.cases()

    outputs = {}
    for side, (cmd, env, _) in SIDES.items():
        driver.run([*cmd, side, "outputs", str(WORK)], env)
        outputs[side] = json.loads((WORK / "outputs" / side / "results.json").read_text())
    name, cmd, env = REFERENCE
    driver.run([*cmd, name, "outputs", str(WORK)], env)
    outputs[name] = json.loads((WORK / "outputs" / name / "results.json").read_text())

    agreement = {"reference": name, "bit_exact_checks": {}, "differences": {}}
    reference = outputs[name]["cases"]
    for side in ("rust", "sidereon-python"):
        agreement["bit_exact_checks"][f"{side} vs {name}"] = summarize_pairs({
            c["name"]: compare(outputs[side]["cases"][c["name"]], reference[c["name"]])
            for c in cases if covers(side, c)})
    for side, other in (("scipy", name), ("rust-nalgebra", name), ("scipy", "rust")):
        pairs = {c["name"]: compare(outputs[side]["cases"][c["name"]],
                                    outputs[other]["cases"][c["name"]])
                 for c in cases if covers(side, c) and covers(other, c)}
        summary = summarize_pairs(pairs)
        agreement["differences"][f"{side} vs {other}"] = summary
    passed = all(v["all_bit_identical"] for v in agreement["bit_exact_checks"].values())
    status = driver.row_status(passed, outputs[name]["environment"])
    agreement["passed"] = status == "ok"
    agreement["reference_verified"] = "reference" in outputs[name]["environment"]

    document = {
        "row": "scipy-trf",
        "schema": "sidereon-reference-comparison-row-v1",
        "status": status,
        "generated_utc": driver.now_utc(),
        "reference": {
            "library": "scipy.optimize.least_squares (method='trf')",
            "timed": "SciPy and NumPy wheels from PyPI (bundled OpenBLAS)",
            "bit_exact_reference": "SciPy 1.18.0 / NumPy 2.5.5 on FlexiBLAS netlib with the "
                                   "portable libm preloaded (run_netlib_reference.sh setup), "
                                   "residuals in the fixture generators' scalar order",
            "environments": {side: outputs[side]["environment"]
                             for side in ("scipy", "sidereon-python", name)},
        },
        "sidereon": {
            "python": {"package": "sidereon", "version": "4.6.0", "source": "PyPI wheel"},
            "rust": {"crate": "trust-region-least-squares", "commit": os.environ["SIDEREON_COMMIT"],
                     "build": "cargo build --release, default profile",
                     "rustc": os.environ.get("BENCH_RUSTC")},
        },
        "inputs": {
            "bench_problems": str(problems.BENCH_PROBLEMS.relative_to(problems.ROOT)),
            "spp_epoch": str(problems.SPP_TRACE.relative_to(problems.ROOT)),
            "cases": [{k: c[k] for k in ("name", "model", "m", "n", "loss", "batch", "ftol",
                                         "xtol", "gtol", "max_nfev")} for c in cases],
            "spp_satellites": cases[-1]["sats"],
        },
        "agreement": agreement,
        "host": driver.host_info(),
    }
    results = WORK / "results.json"
    driver.write_results(results, document)
    if os.environ.get("BENCH_AGREEMENT_ONLY"):
        sys.exit(0 if status == "ok" else f"{status}; see results.json")

    warm = []
    for case in cases:
        for side, (cmd, env, call) in SIDES.items():
            if covers(side, case):
                warm.append(driver.warm(side, cmd, WORK, case["name"], env, call))
                print(f"warm {case['name']:32} {side:16} "
                      f"{warm[-1]['per_call_ns']['median'] / 1e3:12.2f} us", flush=True)
    cold = []
    for case in (c for c in cases if c["name"] in COLD_CASES):
        for side, (cmd, env, call) in SIDES.items():
            if covers(side, case):
                cold.append(driver.cold(side, cmd, WORK, case["name"], env, call))
                print(f"cold {case['name']:32} {side:16} "
                      f"{cold[-1]['wall_ns']['median'] / 1e6:12.2f} ms", flush=True)
    document["timings"] = {
        "unit": "ns",
        "warm": warm,
        "cold": cold,
        "warm_definition": "per call (for spp/day_30s per batch of 2880 solves), median and "
                           "quartiles over samples after warm-up; see common/timing.py",
        "cold_definition": "wall time of a new pinned process that imports, loads the inputs "
                           "and makes the case's call once",
    }
    document["host"]["load_end"] = driver.loadavg()
    driver.write_results(results, document)
    if status != "ok":
        sys.exit(f"{status}; timings recorded; see results.json")


if __name__ == "__main__":
    main()
