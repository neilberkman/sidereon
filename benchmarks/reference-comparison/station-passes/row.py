"""Driver of the station-passes row: inputs, outputs, agreement (passes,
event times and look angles), 30-minute reference limit handling, optional
warm/cold single-thread and separate all-cores parallel timings, and
results.json. Run by run.sh in the row's venv.
"""

from __future__ import annotations

import json
import math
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
RUST = [str(Path(os.environ["HARNESS_BIN"]) / "station-passes")]
PINNED_ENV = {
    "PYTHONPATH": os.environ["PINNED_SGP4_SITE"],
    "LD_PRELOAD": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_LIBRARY": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_COUNTS_FILE": str(WORK / "portable-math-counts.txt"),
    "FLEXIBLAS": "netlib",
}
REFERENCE = "skyfield-pinned"
CASES = ("passes_20x100", "passes_20x1000")
REFERENCE_LIMIT_S = float(os.environ.get("BENCH_REFERENCE_LIMIT_S", "1800"))
MATCH_WINDOW_S = 60.0
SLOW_CALL_THRESHOLD_S = 30.0
DAY_S = 86400.0

# Column indices in each compact pass row (21 fields).
IDX_ST = 0
IDX_SAT = 1
IDX_AOS_W, IDX_AOS_F, IDX_AOS_C = 2, 3, 4
IDX_CULM_W, IDX_CULM_F, IDX_CULM_C = 5, 6, 7
IDX_LOS_W, IDX_LOS_F, IDX_LOS_C = 8, 9, 10
IDX_MAX_EL = 11
IDX_AOS_EL, IDX_AOS_AZ, IDX_AOS_RNG = 12, 13, 14
IDX_CULM_EL, IDX_CULM_AZ, IDX_CULM_RNG = 15, 16, 17
IDX_LOS_EL, IDX_LOS_AZ, IDX_LOS_RNG = 18, 19, 20

HEX_TIME_COLS = (IDX_AOS_W, IDX_AOS_F, IDX_CULM_W, IDX_CULM_F, IDX_LOS_W, IDX_LOS_F)
HEX_LOOK_COLS = (
    IDX_MAX_EL,
    IDX_AOS_EL, IDX_AOS_AZ, IDX_AOS_RNG,
    IDX_CULM_EL, IDX_CULM_AZ, IDX_CULM_RNG,
    IDX_LOS_EL, IDX_LOS_AZ, IDX_LOS_RNG,
)
CLIP_COLS = (IDX_AOS_C, IDX_CULM_C, IDX_LOS_C)


def value(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def abs_diff(a_bits: str, b_bits: str) -> float | None:
    va, vb = value(a_bits), value(b_bits)
    if not (math.isfinite(va) and math.isfinite(vb)):
        return None
    diff = abs(va - vb)
    return diff if math.isfinite(diff) else None


def jd_diff_s(w_a: str, f_a: str, w_b: str, f_b: str) -> float | None:
    vals = (value(w_a), value(f_a), value(w_b), value(f_b))
    if not all(math.isfinite(v) for v in vals):
        return None
    diff = abs(((vals[0] - vals[2]) + (vals[1] - vals[3])) * DAY_S)
    return diff if math.isfinite(diff) else None


def az_diff_deg(a_bits: str, b_bits: str) -> float | None:
    va, vb = value(a_bits), value(b_bits)
    if not (math.isfinite(va) and math.isfinite(vb)):
        return None
    diff = abs(va - vb) % 360.0
    wrapped = min(diff, 360.0 - diff)
    return wrapped if math.isfinite(wrapped) else None


def _max_finite(current: float | None, candidate: float | None) -> float | None:
    if current is None or candidate is None or not math.isfinite(candidate):
        return None
    return max(current, candidate)


HEX_ALL_COLS = (*HEX_TIME_COLS, *HEX_LOOK_COLS)


def pass_finite(row_data: list) -> bool:
    return all(math.isfinite(value(row_data[c])) for c in HEX_ALL_COLS)


def bit_check_passes(a: list[list], b: list[list]) -> dict:
    """Assert exact bit identity and finiteness for pass counts, ordering,
    clipped flags, split-TT event times, max elevation, and look angles at all
    three events."""
    same_len = len(a) == len(b)
    pair_mismatch = []
    time_mismatch = []
    look_mismatch = []
    non_finite_a = [idx for idx, pa in enumerate(a) if not pass_finite(pa)]
    non_finite_b = [idx for idx, pb in enumerate(b) if not pass_finite(pb)]
    clipped_events = 0
    interior_events = 0
    for idx, (pa, pb) in enumerate(zip(a, b)):
        if (pa[IDX_ST], pa[IDX_SAT]) != (pb[IDX_ST], pb[IDX_SAT]):
            pair_mismatch.append(idx)
            continue
        for ccol in CLIP_COLS:
            if pb[ccol]:
                clipped_events += 1
            else:
                interior_events += 1
        if any(pa[c] != pb[c] for c in CLIP_COLS) or any(
            int(pa[c], 16) != int(pb[c], 16)
            or not math.isfinite(value(pa[c]))
            or not math.isfinite(value(pb[c]))
            for c in HEX_TIME_COLS
        ):
            time_mismatch.append(idx)
        if any(
            int(pa[c], 16) != int(pb[c], 16)
            or not math.isfinite(value(pa[c]))
            or not math.isfinite(value(pb[c]))
            for c in HEX_LOOK_COLS
        ):
            look_mismatch.append(idx)
    all_finite = not non_finite_a and not non_finite_b
    identical = (
        same_len
        and all_finite
        and not pair_mismatch
        and not time_mismatch
        and not look_mismatch
    )
    return {
        "bit_identical": identical,
        "all_finite": all_finite,
        "passes_a": len(a),
        "passes_b": len(b),
        "events_total": len(b) * 3,
        "interior_events": interior_events,
        "clipped_boundary_events": clipped_events,
        "pair_order_mismatches": pair_mismatch[:20],
        "time_bit_mismatches": time_mismatch[:20],
        "look_angle_bit_mismatches": look_mismatch[:20],
        "non_finite_passes_a": non_finite_a[:20],
        "non_finite_passes_b": non_finite_b[:20],
    }


def pass_differences(a: list[list], b: list[list]) -> dict:
    """Match each pass of `b` (reference) to the nearest pass of `a` for the
    same (station, satellite) pair within MATCH_WINDOW_S, reporting counts and
    largest absolute differences across event times and look angles."""
    by_pair_a: dict[tuple[int, int], list[list]] = {}
    by_pair_b: dict[tuple[int, int], list[list]] = {}
    non_finite_a = 0
    non_finite_b = 0
    for p in a:
        if not pass_finite(p):
            non_finite_a += 1
        by_pair_a.setdefault((p[IDX_ST], p[IDX_SAT]), []).append(p)
    for p in b:
        if not pass_finite(p):
            non_finite_b += 1
        by_pair_b.setdefault((p[IDX_ST], p[IDX_SAT]), []).append(p)

    worst: dict[str, float | None] = {
        "event_time_s": 0.0,
        "aos_time_s": 0.0,
        "culmination_time_s": 0.0,
        "los_time_s": 0.0,
        "max_elevation_deg": 0.0,
        "elevation_deg": 0.0,
        "azimuth_deg": 0.0,
        "range_km": 0.0,
    }
    matched = unmatched_ref = unmatched_other = 0
    for key in sorted(set(by_pair_a) | set(by_pair_b)):
        la = by_pair_a.get(key, [])
        lb = by_pair_b.get(key, [])
        used: set[int] = set()
        for pb in lb:
            candidates = []
            for j, pa in enumerate(la):
                if j in used:
                    continue
                d_culm = jd_diff_s(
                    pa[IDX_CULM_W], pa[IDX_CULM_F], pb[IDX_CULM_W], pb[IDX_CULM_F]
                )
                if d_culm is not None:
                    candidates.append((d_culm, j))
            best = min(candidates, default=None)
            if best is None or best[0] > MATCH_WINDOW_S:
                unmatched_ref += 1
                continue
            used.add(best[1])
            pa = la[best[1]]
            matched += 1
            d_aos = jd_diff_s(pa[IDX_AOS_W], pa[IDX_AOS_F], pb[IDX_AOS_W], pb[IDX_AOS_F])
            d_culm = best[0]
            d_los = jd_diff_s(pa[IDX_LOS_W], pa[IDX_LOS_F], pb[IDX_LOS_W], pb[IDX_LOS_F])
            worst["aos_time_s"] = _max_finite(worst["aos_time_s"], d_aos)
            worst["culmination_time_s"] = _max_finite(worst["culmination_time_s"], d_culm)
            worst["los_time_s"] = _max_finite(worst["los_time_s"], d_los)
            for d_ev in (d_aos, d_culm, d_los):
                worst["event_time_s"] = _max_finite(worst["event_time_s"], d_ev)
            worst["max_elevation_deg"] = _max_finite(
                worst["max_elevation_deg"], abs_diff(pa[IDX_MAX_EL], pb[IDX_MAX_EL])
            )
            for el_c, az_c, rng_c in (
                (IDX_AOS_EL, IDX_AOS_AZ, IDX_AOS_RNG),
                (IDX_CULM_EL, IDX_CULM_AZ, IDX_CULM_RNG),
                (IDX_LOS_EL, IDX_LOS_AZ, IDX_LOS_RNG),
            ):
                worst["elevation_deg"] = _max_finite(
                    worst["elevation_deg"], abs_diff(pa[el_c], pb[el_c])
                )
                worst["azimuth_deg"] = _max_finite(
                    worst["azimuth_deg"], az_diff_deg(pa[az_c], pb[az_c])
                )
                worst["range_km"] = _max_finite(
                    worst["range_km"], abs_diff(pa[rng_c], pb[rng_c])
                )
        unmatched_other += len(la) - len(used)

    all_finite = (
        non_finite_a == 0
        and non_finite_b == 0
        and all(v is not None for v in worst.values())
    )
    return {
        "all_finite": all_finite,
        "non_finite_other_passes": non_finite_a,
        "non_finite_reference_passes": non_finite_b,
        "reference_passes": len(b),
        "other_passes": len(a),
        "matched_passes": matched,
        "unmatched_reference_passes": unmatched_ref,
        "unmatched_other_passes": unmatched_other,
        "match_window_s": MATCH_WINDOW_S,
        "max_abs_diff": worst,
    }


def load_optional_env(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "status": "not_run",
        "reason": f"no reference size ran within the {REFERENCE_LIMIT_S:.0f} s limit",
    }


def estimate_reference_runs(stock_per_pair_s: float, pinned_per_pair_s: float, pairs: int) -> dict:
    single_s = stock_per_pair_s * pairs
    pinned_s = pinned_per_pair_s * pairs
    # Agreement runs stock Skyfield (raw + collect/altaz) and pinned Skyfield.
    agreement_s = 2.0 * single_s + pinned_s
    timed_calls = 14 if single_s >= SLOW_CALL_THRESHOLD_S else 20
    timed_s = timed_calls * single_s
    return {
        "pairs": pairs,
        "measured_time_per_pair_s": stock_per_pair_s,
        "pinned_time_per_pair_s": pinned_per_pair_s,
        "estimated_single_call_s": single_s,
        "estimated_pinned_call_s": pinned_s,
        "estimated_agreement_s": agreement_s,
        "estimated_timed_calls": timed_calls,
        "estimated_timed_s": timed_s,
        "limit_s": REFERENCE_LIMIT_S,
    }


def main() -> None:
    snapshot = Path(os.environ["CATALOG_SNAPSHOT"])
    measure_timings = os.environ.get("BENCH_TIMINGS") == "1"

    driver.run([*STOCK, "skyfield", "prepare-candidates", str(WORK), str(snapshot)])
    while True:
        batch = json.loads((WORK / "inputs" / "candidates.json").read_text())
        if not batch["satellites"]:
            break
        driver.run([*STOCK, "skyfield", "outcomes", str(WORK)])
        driver.run([*RUST, "rust", "outcomes", str(WORK)])
        driver.run([*PINNED, REFERENCE, "outcomes", str(WORK)], PINNED_ENV)
        driver.run([*STOCK, "skyfield", "select", str(WORK)])

    meta = json.loads((WORK / "inputs" / "passes_meta.json").read_text())
    target = meta["error_outcomes"]["target_satellites"]
    case_inputs = {case: json.loads((WORK / "inputs" / f"{case}.json").read_text())
                   for case in CASES}
    if len(case_inputs["passes_20x1000"]["satellites"]) != target:
        sys.exit(f"only {len(case_inputs['passes_20x1000']['satellites'])} of {target} "
                 "satellites could be searched")

    # Run Sidereon Rust serial and parallel across both sizes.
    driver.run([*RUST, "rust", "outputs", str(WORK)])
    driver.run([*RUST, "rust-parallel", "outputs", str(WORK)], unset_env=("RAYON_NUM_THREADS",))
    rust_serial = {case: json.loads((WORK / "outputs" / "rust" / f"{case}.json").read_text())
                   for case in CASES}
    rust_parallel = {case: json.loads((WORK / "outputs" / "rust-parallel" / f"{case}.json").read_text())
                     for case in CASES}

    # Probe stock and pinned reference per-pair times, apply the 30-minute limit.
    reference_status: dict[str, dict] = {}
    skyfield_outputs: dict[str, dict] = {}
    pinned_outputs: dict[str, dict] = {}

    for case in CASES:
        stock_probe = json.loads(
            driver.run([*STOCK, "skyfield", "probe", str(WORK), case]).strip().splitlines()[-1]
        )
        pinned_probe = json.loads(
            driver.run([*PINNED, REFERENCE, "probe", str(WORK), case], PINNED_ENV)
            .strip()
            .splitlines()[-1]
        )
        est = estimate_reference_runs(
            stock_probe["per_pair_s"], pinned_probe["per_pair_s"], case_inputs[case]["pairs"]
        )
        if est["estimated_single_call_s"] > REFERENCE_LIMIT_S or (
            est["estimated_agreement_s"] > REFERENCE_LIMIT_S
        ):
            reference_status[case] = {
                "status": "not_run",
                **est,
                "reason": (
                    f"estimated reference agreement ({est['estimated_agreement_s']:.1f} s; "
                    f"stock {est['estimated_single_call_s']:.1f} s, pinned "
                    f"{est['estimated_pinned_call_s']:.1f} s) exceeds the "
                    f"{REFERENCE_LIMIT_S:.0f} s (30-minute) limit"
                ),
            }
            continue
        driver.run([*STOCK, "skyfield", "outputs", str(WORK), case])
        driver.run([*PINNED, REFERENCE, "outputs", str(WORK), case], PINNED_ENV)
        skyfield_outputs[case] = json.loads(
            (WORK / "outputs" / "skyfield" / f"{case}.json").read_text()
        )
        pinned_outputs[case] = json.loads(
            (WORK / "outputs" / REFERENCE / f"{case}.json").read_text()
        )
        actual_est = estimate_reference_runs(
            skyfield_outputs[case]["per_pair_s"],
            pinned_outputs[case]["per_pair_s"],
            case_inputs[case]["pairs"],
        )
        reference_status[case] = {
            "status": "run",
            "untimed_find_events_elapsed_s": skyfield_outputs[case]["elapsed_s"],
            "untimed_collect_and_altaz_elapsed_s": (
                skyfield_outputs[case]["collect_and_altaz_elapsed_s"]
            ),
            "pinned_untimed_elapsed_s": pinned_outputs[case]["elapsed_s"],
            "open_at_end_raw_events": pinned_outputs[case]["open_at_end_raw_events"],
            **actual_est,
        }

    skyfield_env = load_optional_env(WORK / "outputs" / "skyfield" / "environment.json")
    pinned_env = load_optional_env(WORK / "outputs" / REFERENCE / "environment.json")

    # Agreement checks.
    rust_vs_pinned = {}
    rust_par_vs_serial = {}
    timed_call_checks = {}
    diff_skyfield_vs_pinned = {}
    diff_skyfield_vs_rust = {}

    for case in CASES:
        rs = rust_serial[case]
        rp = rust_parallel[case]
        rust_par_vs_serial[case] = bit_check_passes(rp["passes"], rs["passes"])
        if case in pinned_outputs:
            rust_vs_pinned[case] = bit_check_passes(rs["passes"], pinned_outputs[case]["passes"])
            timed_call_checks[case] = skyfield_outputs[case]["timed_call_matches_collect"]
            diff_skyfield_vs_pinned[case] = {
                **bit_check_passes(skyfield_outputs[case]["passes"], pinned_outputs[case]["passes"]),
                **pass_differences(skyfield_outputs[case]["passes"], pinned_outputs[case]["passes"]),
                "cause": "PyPI wheels use platform SIMD/FMA/OpenBLAS and glibc libm, whereas "
                         "skyfield-pinned uses scalar NumPy (-ffp-contract=off, FlexiBLAS netlib) "
                         "and portable libm 0.2.16",
            }
            diff_skyfield_vs_rust[case] = {
                **bit_check_passes(skyfield_outputs[case]["passes"], rs["passes"]),
                **pass_differences(skyfield_outputs[case]["passes"], rs["passes"]),
                "cause": "PyPI wheels use platform SIMD/FMA/OpenBLAS and glibc libm, whereas "
                         "Sidereon reproduces the pinned scalar portable-libm reference bit for bit",
            }
        else:
            rust_vs_pinned[case] = {"status": "not_run", **reference_status[case]}
            diff_skyfield_vs_pinned[case] = {"status": "not_run", **reference_status[case]}
            diff_skyfield_vs_rust[case] = {"status": "not_run", **reference_status[case]}

    outcomes_agree = meta["error_outcomes"]["disagreeing_sets"] == 0
    par_ok = all(c["bit_identical"] for c in rust_par_vs_serial.values())
    ref_ran = [case for case in CASES if case in pinned_outputs]
    ref_bits_ok = bool(ref_ran) and all(
        rust_vs_pinned[case]["bit_identical"] for case in ref_ran
    )
    timed_matches_ok = bool(ref_ran) and all(
        timed_call_checks[case]["bit_identical"] for case in ref_ran
    )
    stock_matches_ok = bool(ref_ran) and all(
        diff_skyfield_vs_rust[case]["unmatched_reference_passes"] == 0
        and diff_skyfield_vs_rust[case]["unmatched_other_passes"] == 0
        and diff_skyfield_vs_rust[case]["all_finite"]
        and diff_skyfield_vs_pinned[case]["all_finite"]
        for case in ref_ran
    )
    passed = outcomes_agree and par_ok and ref_bits_ok and timed_matches_ok and stock_matches_ok
    status = driver.row_status(passed, pinned_env)

    agreement = {
        "reference": REFERENCE,
        "passed": status == "ok",
        "reference_verified": "reference" in pinned_env,
        "error_outcomes_agree": outcomes_agree,
        "error_outcomes": meta["error_outcomes"],
        "reference_sizes": reference_status,
        "pass_assembly_note": (
            "Sidereon find_exact_passes_batch_* returns complete passes (rise, culmination, set) "
            "whose LOS lies in [start, end]; passes already above the mask at window open clip AOS "
            "(and culmination when descending) to start, and passes still above the mask at window "
            "close are omitted (raw Skyfield find_events lists those unclosed opening events; "
            "their counts are recorded under open_at_end_raw_events). On the pinned 2025-01-09 "
            "window, Skyfield 1.54's built-in UT1 table matches Sidereon's embedded table bit for bit."
        ),
        "bit_exact_checks": {
            f"rust vs {REFERENCE}": rust_vs_pinned,
            "rust-parallel vs rust": rust_par_vs_serial,
        },
        "timed_skyfield_call_vs_collect": {
            "rule": "raw EarthSatellite.find_events returns the exact same (times, codes) bits as "
                    "the wrapped call used to assemble passes and max elevations on 100 sampled pairs",
            **timed_call_checks,
        },
        "differences": {
            f"skyfield vs {REFERENCE}": diff_skyfield_vs_pinned,
            "skyfield vs rust": diff_skyfield_vs_rust,
        },
    }

    document = {
        "row": "station-passes",
        "schema": "sidereon-reference-comparison-row-v1",
        "status": status,
        "generated_utc": driver.now_utc(),
        "reference": {
            "library": "Skyfield 1.54 EarthSatellite.find_events for every (station, satellite) "
                       "pair, with python-sgp4 2.22 underneath",
            "timed": "skyfield 1.54, numpy 2.5.5 and sgp4 2.22 wheels from PyPI",
            "bit_exact_reference": "the same pass search on NumPy 2.5.5 built from source "
                                   "(FlexiBLAS netlib, no CPU baseline or dispatch, "
                                   "-ffp-contract=off), python-sgp4 2.22 C++ built without "
                                   "contraction, portable libm 0.2.16 preloaded, and "
                                   "configure_skyfield() routing Skyfield transcendentals "
                                   "through portable libm",
            "environments": {
                "skyfield": skyfield_env,
                REFERENCE: pinned_env,
            },
        },
        "sidereon": {
            "rust": {
                "crate": "sidereon-core",
                "commit": os.environ["SIDEREON_COMMIT"],
                "serial_call": "loop over 20 stations calling "
                               "astro::passes::find_exact_passes_batch_serial(&elements, station, "
                               "start, end, options) (default options, 10 deg mask)",
                "parallel_call": "loop over 20 stations calling "
                                 "astro::passes::find_exact_passes_batch_parallel(&elements, "
                                 "station, start, end, options) (all cores, reported apart)",
                "api_note": "sidereon-core exposes single-station batch pass search "
                            "(find_exact_passes_batch_serial / find_exact_passes_batch_parallel) "
                            "and no combined multi-station batch entry point; the harness loops "
                            "over the 20 stations calling the batch function once per station",
                "build": "cargo build --release, default profile",
                "rustc": os.environ.get("BENCH_RUSTC"),
            },
        },
        "inputs": {
            "source": "same archived CelesTrak GP active catalog snapshot as catalog-screening, "
                      "downloaded in run.sh and verified by SHA-256, plus 20 IGS stations from "
                      "IGSNetwork.json written into stations.json",
            "snapshot": meta["snapshot"],
            "retrieval": meta["retrieval"],
            "sha256": meta["sha256"],
            "bytes": meta["bytes"],
            "records": meta["records"],
            "leo_candidates": meta["leo_candidates"],
            "stations_source": meta["stations_source"],
            "stations_retrieved_utc": meta["stations_retrieved_utc"],
            "stations_count": len(meta["stations"]),
            "station_ids": [s["id"] for s in meta["stations"]],
            "start_utc": meta["start_utc"],
            "end_utc": meta["end_utc"],
            "start_unix_us": meta["start_unix_us"],
            "end_unix_us": meta["end_unix_us"],
            "mask_deg": meta["mask_deg"],
            "mask_deg_bits": meta["mask_deg_bits"],
            "rule": meta["rule"],
            "excluded": meta["excluded"],
            "cases": {
                case: {
                    "stations": len(case_inputs[case]["stations"]),
                    "satellites": len(case_inputs[case]["satellites"]),
                    "pairs": case_inputs[case]["pairs"],
                    "passes": rust_serial[case]["pass_count"],
                }
                for case in CASES
            },
        },
        "agreement": agreement,
        "timings": {},
        "host": driver.host_info(),
    }

    results = WORK / "results.json"
    driver.write_results(results, document)
    if not measure_timings:
        sys.exit(0 if status == "ok" else f"{status}; see results.json")

    warm, cold = [], []
    parallel_warm, parallel_cold = [], []
    timings_not_run = []

    rust_call = "20-station loop calling find_exact_passes_batch_serial(&elements, station, start, end, 10 deg)"
    rust_par_call = "20-station loop calling find_exact_passes_batch_parallel(&elements, station, start, end, 10 deg)"
    skyfield_call = "20-station x N-satellite loop calling sat.find_events(station, t0, t1, altitude_degrees=10.0)"

    for case in CASES:
        warm.append(driver.warm("rust", RUST, WORK, case, None, rust_call))
        cold.append(driver.cold("rust", RUST, WORK, case, None, rust_call))
        parallel_warm.append(driver.warm_all_cores("rust-parallel", RUST, WORK, case, None,
                                                   rust_par_call))
        parallel_cold.append(driver.cold_all_cores("rust-parallel", RUST, WORK, case, None,
                                                   rust_par_call))
        ref_info = reference_status[case]
        if ref_info["status"] != "run" or ref_info["estimated_timed_s"] > REFERENCE_LIMIT_S:
            timings_not_run.append({
                "case": case,
                "side": "skyfield",
                "pairs": ref_info["pairs"],
                "measured_time_per_pair_s": ref_info["measured_time_per_pair_s"],
                "estimated_single_call_s": ref_info["estimated_single_call_s"],
                "estimated_timed_s": ref_info["estimated_timed_s"],
                "limit_s": REFERENCE_LIMIT_S,
                "reason": (
                    f"estimated timed run ({ref_info['estimated_timed_s']:.1f} s) exceeds "
                    f"the {REFERENCE_LIMIT_S:.0f} s (30-minute) limit"
                ),
            })
            continue
        if ref_info["estimated_single_call_s"] >= SLOW_CALL_THRESHOLD_S:
            slow_env = {"BENCH_MIN_WARMUP": "1", "BENCH_PROBE_CALLS": "1"}
            cold_runs = min(driver.COLD_RUNS, 5)
        else:
            slow_env = None
            cold_runs = driver.COLD_RUNS
        warm.append(driver.warm("skyfield", STOCK, WORK, case, slow_env, skyfield_call))
        cold.append(driver.cold("skyfield", STOCK, WORK, case, slow_env, skyfield_call,
                                runs=cold_runs))

    document["timings"] = {
        "unit": "ns",
        "warm": warm,
        "cold": cold,
        "not_run": timings_not_run,
        "parallel_all_cores": {
            "note": "find_exact_passes_batch_parallel run unpinned across all available cores; "
                    "reported apart and never compared with single-threaded timings",
            "warm": parallel_warm,
            "cold": parallel_cold,
        },
        "warm_definition": "per call, median and quartiles over samples after warm-up; "
                           "EarthSatellites and wgs84 stations built beforehand on the Skyfield "
                           "side, ElementSets and GroundStations built beforehand on the Rust side. "
                           "Sidereon returns paired passes with max_elevation_deg; Skyfield's timed "
                           "call runs EarthSatellite.find_events returning raw (times, events) arrays",
        "cold_definition": "wall time of a new pinned process that imports, reads the inputs, "
                           "parses the TLEs and runs the 20-station pass search once",
    }
    document["host"]["load_end"] = driver.loadavg()
    driver.write_results(results, document)
    if status != "ok":
        sys.exit(f"{status}; timings recorded; see results.json")


if __name__ == "__main__":
    main()
