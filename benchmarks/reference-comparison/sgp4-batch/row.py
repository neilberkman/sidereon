"""Driver of the sgp4-batch row: inputs, outputs, agreement, warm and cold
timings, results.json. Run by run.sh in the row's venv.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import numpy as np  # noqa: E402

import driver  # noqa: E402

WORK = Path(os.environ["ROW_WORK"])
STOCK = [os.environ["STOCK_PYTHON"], str(HERE / "python_side.py")]
RUST = [str(Path(os.environ["HARNESS_BIN"]) / "sgp4-batch")]
PINNED_ENV = {
    "PYTHONPATH": os.environ["PINNED_SGP4_SITE"],
    "LD_PRELOAD": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_COUNTS_FILE": str(WORK / "portable-math-counts.txt"),
}
REFERENCE = "sgp4-pinned"
SIDES = {
    "sgp4": (STOCK, {
        "single_1440": "Satrec.sgp4_array(jd, fr)",
        "catalog_init": "SatrecArray([Satrec.twoline2rv(l1, l2) for each element set])",
        "catalog_1": "SatrecArray.sgp4(jd, fr), 1 epoch",
        "catalog_60": "SatrecArray.sgp4(jd, fr), 60 epochs"}),
    "sidereon-python": (STOCK, {
        "single_1440": "Tle.propagate(unix_us)",
        "catalog_init": "[Tle(l1, l2, OpsMode.IMPROVED) for each element set]",
        "catalog_1": "propagate_batch(tles, unix_us, parallel=False), reads the TLE text "
                     "every call, 1 epoch",
        "catalog_60": "propagate_batch(tles, unix_us, parallel=False), reads the TLE text "
                      "every call, 60 epochs"}),
    "sidereon-python-preparsed": (STOCK, {
        "catalog_1": "[tle.propagate(unix_us) for tle in Tle objects read once], 1 epoch",
        "catalog_60": "[tle.propagate(unix_us) for tle in Tle objects read once], 60 epochs"}),
    "rust": (RUST, {
        "single_1440": "Satellite::propagate_jd per epoch, collected",
        "catalog_init": "Satellite::from_tle for each element set",
        "catalog_1": "Satellite::propagate_jd per satellite and epoch, 1 epoch",
        "catalog_60": "Satellite::propagate_jd per satellite and epoch, 60 epochs"}),
}
CASES = ("single_1440", "catalog_init", "catalog_1", "catalog_60")
ARRAYS = {"single_r": "km", "single_v": "km/s", "catalog_r": "km", "catalog_v": "km/s"}


def load(side: str) -> dict:
    out = WORK / "outputs" / side
    return {name: np.fromfile(out / f"{name}.f64", dtype="<f8") for name in ARRAYS}


def compare(a: dict, b: dict) -> dict:
    fields = {}
    identical = True
    for name, unit in ARRAYS.items():
        x, y = a[name], b[name]
        same_shape = x.shape == y.shape
        equal = same_shape and bool(np.array_equal(x.view("<u8"), y.view("<u8")))
        fields[name] = {
            "unit": unit,
            "values": int(x.size),
            "bit_identical": equal,
            "bit_identical_values": int(np.count_nonzero(x.view("<u8") == y.view("<u8")))
            if same_shape else 0,
            "max_abs_diff": float(np.max(np.abs(x - y))) if same_shape and x.size else None,
        }
        identical &= equal
    return {"bit_identical": identical, "fields": fields}


def main() -> None:
    snapshot = Path(os.environ["CATALOG_SNAPSHOT"])
    driver.run([*STOCK, "sgp4", "prepare-epochs", str(WORK), str(snapshot)])
    driver.run([*RUST, "rust", "prepare", str(WORK)])
    for side in ("sgp4", "sidereon-python", REFERENCE):
        driver.run([*STOCK, side, "outcomes", str(WORK)],
                   PINNED_ENV if side == REFERENCE else None)
    driver.run([*STOCK, "sgp4", "select", str(WORK)])
    catalog = json.loads((WORK / "inputs" / "catalog.json").read_text())
    single = json.loads((WORK / "inputs" / "single.json").read_text())

    for side in (*SIDES, REFERENCE):
        cmd = STOCK if side != "rust" else RUST
        driver.run([*cmd, side, "outputs", str(WORK)], PINNED_ENV if side == REFERENCE else None)
    outputs = {side: load(side) for side in (*SIDES, REFERENCE)}
    environments = {side: json.loads((WORK / "outputs" / side / "environment.json").read_text())
                    for side in ("sgp4", "sidereon-python", REFERENCE)}

    checks = {f"{side} vs {REFERENCE}": compare(outputs[side], outputs[REFERENCE])
              for side in ("rust", "sidereon-python", "sidereon-python-preparsed")}
    reference_ok = (environments[REFERENCE]["nonzero_error_codes"] == {"single": 0, "catalog": 0}
                    and environments["sgp4"]["nonzero_error_codes"] == {"single": 0, "catalog": 0})
    outcomes_agree = catalog["error_outcomes"]["disagreeing_sets"] == 0
    passed = all(c["bit_identical"] for c in checks.values()) and reference_ok and outcomes_agree
    status = driver.row_status(passed, environments[REFERENCE])

    # Where the bits differ: the states, and the element sets whose B* Sidereon
    # reads differently from each python-sgp4 build.
    shape = (catalog["kept"], -1, 3)
    differing = sorted({(int(i), int(j)) for name in ("catalog_r", "catalog_v")
                        for i, j, _ in np.argwhere(
                            outputs["rust"][name].reshape(shape).view("<u8")
                            != outputs[REFERENCE][name].reshape(shape).view("<u8"))})
    for side, env in (("sgp4", None), (REFERENCE, PINNED_ENV)):
        driver.run([*STOCK, side, "elements", str(WORK)], env)
    bstar_differs = set(json.loads((WORK / "outputs" / REFERENCE / "bstar_differs.json")
                                   .read_text()))
    diagnosis = {
        "differing_catalog_states": [
            {"satellite": catalog["tles"][i][0], "line1": catalog["tles"][i][1], "epoch_index": j,
             "bstar_differs_from_reference": i in bstar_differs}
            for i, j in differing[:20]],
        "differing_catalog_state_count": len(differing),
        "bstar_read_vs": {side: json.loads((WORK / "outputs" / side / "elements.json").read_text())
                          for side in ("sgp4", REFERENCE)},
    }
    agreement = {
        "reference": REFERENCE,
        "passed": status == "ok",
        "reference_verified": "reference" in environments[REFERENCE],
        "error_outcomes_agree": outcomes_agree,
        "error_outcomes": catalog["error_outcomes"],
        "bit_exact_checks": checks,
        "diagnosis": diagnosis,
        "error_codes": {side: environments[side]["nonzero_error_codes"]
                        for side in ("sgp4", REFERENCE)},
        "differences": {
            f"sgp4 vs {REFERENCE}": compare(outputs["sgp4"], outputs[REFERENCE]),
            "sgp4 vs rust": compare(outputs["sgp4"], outputs["rust"]),
        },
    }

    document = {
        "row": "sgp4-batch",
        "schema": "sidereon-reference-comparison-row-v1",
        "status": status,
        "generated_utc": driver.now_utc(),
        "reference": {
            "library": "sgp4 (python-sgp4, Vallado C++ extension)",
            "timed": "sgp4 2.22 wheel from PyPI",
            "bit_exact_reference": "python-sgp4 2.22 C++ from the PyPI source distribution, "
                                   "-O2 -ffp-contract=off -fno-fast-math, portable libm "
                                   "(the generate_sgp4_verification.sh build)",
            "environments": environments,
        },
        "sidereon": {
            "python": {"package": "sidereon", "version": "4.6.0", "source": "PyPI wheel"},
            "rust": {"crate": "sidereon-core", "commit": os.environ["SIDEREON_COMMIT"],
                     "build": "cargo build --release, default profile",
                     "rustc": os.environ.get("BENCH_RUSTC")},
        },
        "inputs": {
            "single": {k: single[k] for k in ("name", "source", "first_epoch_unix_us", "epochs",
                                               "step_s")},
            "catalog": {
                "source": "CelesTrak GP element sets, GROUP=active, FORMAT=tle, downloaded on "
                          "the machine running the row",
                **{k: catalog[k] for k in ("snapshot", "retrieval", "sha256", "bytes", "records",
                                           "kept", "excluded", "first_epoch_unix_us", "epochs",
                                           "step_s", "rule")},
            },
            "constants": "WGS72, improved operation mode",
            "time_input": "python-sgp4 takes the split Julian dates JulianDate::"
                          "from_unix_microseconds gives; Sidereon takes the "
                          "unix-microsecond epochs",
        },
        "agreement": agreement,
        "host": driver.host_info(),
    }
    results = WORK / "results.json"
    driver.write_results(results, document)
    if os.environ.get("BENCH_AGREEMENT_ONLY"):
        sys.exit(0 if status == "ok" else f"{status}; see results.json")

    warm, cold = [], []
    for case in CASES:
        for side, (cmd, calls) in SIDES.items():
            if case in calls:
                warm.append(driver.warm(side, cmd, WORK, case, None, calls[case]))
                print(f"warm {case:14} {side:26} "
                      f"{warm[-1]['per_call_ns']['median'] / 1e3:14.2f} us", flush=True)
    for case in CASES:
        for side, (cmd, calls) in SIDES.items():
            if case in calls:
                cold.append(driver.cold(side, cmd, WORK, case, None, calls[case]))
                print(f"cold {case:14} {side:26} "
                      f"{cold[-1]['wall_ns']['median'] / 1e6:14.2f} ms", flush=True)
    document["timings"] = {
        "unit": "ns",
        "warm": warm,
        "cold": cold,
        "warm_definition": "per call, median and quartiles over samples after warm-up; "
                           "satellites initialised beforehand except in catalog_init; see "
                           "common/timing.py",
        "cold_definition": "wall time of a new pinned process that imports, reads the inputs, "
                           "initialises the satellites and makes the case's call once",
    }
    document["host"]["load_end"] = driver.loadavg()
    driver.write_results(results, document)
    if status != "ok":
        sys.exit(f"{status}; timings recorded; see results.json")


if __name__ == "__main__":
    main()
