"""Driver of the skyfield-tca row: inputs, outputs, agreement, warm and cold
timings, results.json. Run by run.sh in the row's venv.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import driver  # noqa: E402

WORK = Path(os.environ["ROW_WORK"])
STOCK = [os.environ["STOCK_PYTHON"], str(HERE / "python_side.py")]
PINNED = [os.environ["PINNED_PYTHON"], str(HERE / "python_side.py")]
RUST = [str(Path(os.environ["HARNESS_BIN"]) / "skyfield-tca")]
PINNED_ENV = {
    "PYTHONPATH": os.environ["PINNED_SGP4_SITE"],
    "LD_PRELOAD": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_LIBRARY": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_COUNTS_FILE": str(WORK / "portable-math-counts.txt"),
    "FLEXIBLAS": "netlib",
}
REFERENCE = "skyfield-pinned"
SIDES = {
    "skyfield": (STOCK, {
        "pair_1day": "python_side.minima: searchlib.find_minima on the TEME range as "
                     "generate_skyfield_tca.search runs it, then the TEME states at the "
                     "minima, returned as NumPy arrays",
        "screen_1000": "the same search for each of the 1,000 pairs"}),
    "sidereon-python": (STOCK, {
        "pair_1day": "find_tca_candidates(4 TLE lines, start, end), default Skyfield search",
        "screen_1000": "screen_tca_candidates(primary lines, 1,000 TLE pairs, start, end, "
                       "threshold=float max), default Skyfield search"}),
    "rust": (RUST, {
        "pair_1day": "find_tca_candidates(&primary, &secondary, start, end, default options)",
        "screen_1000": "screen_tca_candidates_serial(&primary, &secondaries, start, end, "
                       "f64::MAX, default options)"}),
}
CASES = ("pair_1day", "screen_1000")
MATCH_WINDOW_S = 60.0


def value(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def flat(event: dict) -> list[str]:
    return [*event["jd"], event["seconds"], event["km"], *event["position"], *event["velocity"]]


def bit_check(a: list, b: list) -> dict:
    """Same events in the same order with the same bits, pair by pair."""
    count_mismatch, bit_mismatch, events = [], [], 0
    for i, (x, y) in enumerate(zip(a, b)):
        if len(x) != len(y):
            count_mismatch.append(i)
            continue
        events += len(x)
        if any(int(p, 16) != int(q, 16) for ex, ey in zip(x, y)
               for p, q in zip(flat(ex), flat(ey))):
            bit_mismatch.append(i)
    identical = len(a) == len(b) and not count_mismatch and not bit_mismatch
    return {"bit_identical": identical, "pairs": len(a), "events": events,
            "pairs_with_different_counts": count_mismatch[:20],
            "pairs_with_different_bits": bit_mismatch[:20]}


def differences(a: list, b: list, span_s: float) -> dict:
    """Match each event of `b` (the reference) to the nearest event of `a` in
    time, within MATCH_WINDOW_S, and report the largest differences. Events of
    `a` at a window end (one-sided minima, which Skyfield's search does not
    report) are counted and left out of the matching."""
    worst = {"seconds": 0.0, "km": 0.0, "position_km": 0.0, "velocity_km_s": 0.0}
    matched = unmatched_reference = unmatched_other = boundary = 0
    for x, y in zip(a, b):
        ends = {j for j, ex in enumerate(x)
                if abs(value(ex["seconds"])) < 1e-6 or abs(value(ex["seconds"]) - span_s) < 1e-3}
        boundary += len(ends)
        used = set(ends)
        for ey in y:
            ty = value(ey["seconds"])
            best = min(((abs(value(ex["seconds"]) - ty), j) for j, ex in enumerate(x)
                        if j not in used), default=None)
            if best is None or best[0] > MATCH_WINDOW_S:
                unmatched_reference += 1
                continue
            used.add(best[1])
            ex = x[best[1]]
            matched += 1
            worst["seconds"] = max(worst["seconds"], best[0])
            worst["km"] = max(worst["km"], abs(value(ex["km"]) - value(ey["km"])))
            for key, field in (("position_km", "position"), ("velocity_km_s", "velocity")):
                d = max(abs(value(p) - value(q)) for p, q in zip(ex[field], ey[field]))
                worst[key] = max(worst[key], d)
        unmatched_other += len(x) - len(used)
    return {"pairs": len(b), "reference_events": sum(len(y) for y in b),
            "other_events": sum(len(x) for x in a), "matched": matched,
            "unmatched_reference_events": unmatched_reference,
            "unmatched_other_events": unmatched_other, "other_events_at_window_ends": boundary,
            "match_window_s": MATCH_WINDOW_S, "max_abs_diff": worst}


def main() -> None:
    snapshot = Path(os.environ["CATALOG_SNAPSHOT"])
    driver.run([*STOCK, "skyfield", "prepare-candidates", str(WORK), str(snapshot)])
    while True:
        batch = json.loads((WORK / "inputs" / "candidates.json").read_text())
        if not batch["secondaries"]:
            break
        driver.run([*STOCK, "skyfield", "outcomes", str(WORK)])
        driver.run([*STOCK, "sidereon-python", "outcomes", str(WORK)])
        driver.run([*RUST, "rust", "outcomes", str(WORK)])
        driver.run([*PINNED, REFERENCE, "outcomes", str(WORK)], PINNED_ENV)
        driver.run([*STOCK, "skyfield", "select", str(WORK)])
    pair = json.loads((WORK / "inputs" / "pair.json").read_text())
    screen = json.loads((WORK / "inputs" / "screen.json").read_text())
    target = screen["error_outcomes"]["target_secondaries"]
    if len(screen["secondaries"]) != target:
        sys.exit(f"only {len(screen['secondaries'])} of {target} secondaries could be searched")

    driver.run([*STOCK, "skyfield", "outputs", str(WORK)])
    driver.run([*STOCK, "sidereon-python", "outputs", str(WORK)])
    driver.run([*RUST, "rust", "outputs", str(WORK)])
    driver.run([*PINNED, REFERENCE, "outputs", str(WORK)], PINNED_ENV)
    outputs = {side: json.loads((WORK / "outputs" / side / "results.json").read_text())
               for side in (*SIDES, REFERENCE)}

    span = {}
    for case, doc in (("pair_1day", pair), ("screen_1000", screen)):
        (w0, f0), (w1, f1) = ([value(v) for v in doc[k]] for k in ("start", "end"))
        span[case] = ((w1 - w0) + (f1 - f0)) * 86400.0
    checks = {
        f"{side} vs {REFERENCE}": {
            case: bit_check(outputs[side][case], outputs[REFERENCE][case])
            for case in CASES
        }
        for side in ("rust", "sidereon-python")
    }
    minima_matches = outputs["skyfield"]["minima_matches_search"]
    outcomes_agree = screen["error_outcomes"]["disagreeing_sets"] == 0
    passed = (
        all(c["bit_identical"] for side_checks in checks.values() for c in side_checks.values())
        and all(c["bit_identical"] for c in minima_matches.values())
        and outcomes_agree
    )
    status = driver.row_status(passed, outputs[REFERENCE]["environment"])
    agreement = {
        "reference": REFERENCE,
        "passed": status == "ok",
        "reference_verified": "reference" in outputs[REFERENCE]["environment"],
        "error_outcomes_agree": outcomes_agree,
        "error_outcomes": screen["error_outcomes"],
        "bit_exact_checks": checks,
        "timed_skyfield_call_vs_search": {
            "rule": "the skyfield side's timed call (python_side.minima) gives the same bits "
                    "as generate_skyfield_tca.search in the same process",
            **minima_matches},
        "differences": {
            f"skyfield vs {REFERENCE}": {
                case: {**bit_check(outputs["skyfield"][case], outputs[REFERENCE][case]),
                       **differences(outputs["skyfield"][case], outputs[REFERENCE][case],
                                     span[case])}
                for case in CASES
            },
            "skyfield vs rust": {
                case: {**bit_check(outputs["skyfield"][case], outputs["rust"][case]),
                       **differences(outputs["skyfield"][case], outputs["rust"][case],
                                     span[case])}
                for case in CASES
            },
        },
    }
    document = {
        "row": "skyfield-tca",
        "schema": "sidereon-reference-comparison-row-v1",
        "status": status,
        "generated_utc": driver.now_utc(),
        "reference": {
            "library": "Skyfield 1.54 searchlib.find_minima on the TEME range of two "
                       "EarthSatellites (generate_skyfield_tca.search)",
            "timed": "skyfield 1.54, numpy 2.5.5 and sgp4 2.22 wheels from PyPI",
            "bit_exact_reference": "the same search on NumPy 2.5.5 built from source "
                                   "(FlexiBLAS, no CPU baseline or dispatch, -ffp-contract=off) "
                                   "and python-sgp4 2.22 C++ built without contraction, "
                                   "portable libm preloaded",
            "environments": {side: outputs[side]["environment"]
                             for side in ("skyfield", "sidereon-python", REFERENCE)},
        },
        "sidereon": {
            "python": {"package": "sidereon", "version": "4.6.0", "source": "PyPI wheel"},
            "rust": {"crate": "sidereon-core", "commit": os.environ["SIDEREON_COMMIT"],
                     "build": "cargo build --release, default profile",
                     "rustc": os.environ.get("BENCH_RUSTC")},
        },
        "inputs": {
            "pair_1day": {k: pair[k] for k in ("names", "source", "start", "end", "rule")},
            "screen_1000": {
                "source": "CelesTrak GP element sets, GROUP=active, FORMAT=tle, downloaded on "
                          "the machine running the row",
                "primary": screen["primary_name"],
                "secondaries": len(screen["secondaries"]),
                **{k: screen[k] for k in ("snapshot", "retrieval", "sha256", "bytes", "records",
                                          "start", "end", "rule", "excluded")},
            },
            "dates": "split UTC Julian dates, as binary64 bits",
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
            warm.append(driver.warm(side, cmd, WORK, case, None, calls[case]))
            print(f"warm {case:12} {side:16} "
                  f"{warm[-1]['per_call_ns']['median'] / 1e6:12.3f} ms", flush=True)
    for case in CASES:
        for side, (cmd, calls) in SIDES.items():
            cold.append(driver.cold(side, cmd, WORK, case, None, calls[case]))
            print(f"cold {case:12} {side:16} "
                  f"{cold[-1]['wall_ns']['median'] / 1e6:12.3f} ms", flush=True)
    document["timings"] = {
        "unit": "ns",
        "warm": warm,
        "cold": cold,
        "warm_definition": "per call, median and quartiles over samples after warm-up; "
                           "satellites built beforehand on the Skyfield and Rust sides, TLE "
                           "text read inside the call on the Sidereon Python side (its API "
                           "takes TLE lines); see common/timing.py",
        "cold_definition": "wall time of a new pinned process that imports, reads the inputs, "
                           "builds the satellites and makes the case's call once",
    }
    document["host"]["load_end"] = driver.loadavg()
    driver.write_results(results, document)
    if status != "ok":
        sys.exit(f"{status}; timings recorded; see results.json")


if __name__ == "__main__":
    main()
