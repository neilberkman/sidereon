"""Driver of the catalog-screening row: inputs, outputs, agreement, 30-minute
reference limit handling, optional warm/cold single-thread and separate
all-cores parallel timings, and results.json. Run by run.sh in the row's venv.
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
RUST = [str(Path(os.environ["HARNESS_BIN"]) / "catalog-screening")]
PINNED_ENV = {
    "PYTHONPATH": os.environ["PINNED_SGP4_SITE"],
    "LD_PRELOAD": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_LIBRARY": os.environ["PORTABLE_MATH_SHIM"],
    "PORTABLE_MATH_COUNTS_FILE": str(WORK / "portable-math-counts.txt"),
    "FLEXIBLAS": "netlib",
}
REFERENCE = "skyfield-pinned"
CASES = ("catalog_100", "catalog_300", "catalog_1000")
REFERENCE_LIMIT_S = float(os.environ.get("BENCH_REFERENCE_LIMIT_S", "1800"))
MATCH_WINDOW_S = 60.0
SLOW_CALL_THRESHOLD_S = 30.0


def value(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def abs_diff(a_bits: str, b_bits: str) -> float | None:
    va, vb = value(a_bits), value(b_bits)
    if not (math.isfinite(va) and math.isfinite(vb)):
        return None
    diff = abs(va - vb)
    return diff if math.isfinite(diff) else None


def _max_finite(current: float | None, candidate: float | None) -> float | None:
    if current is None or candidate is None or not math.isfinite(candidate):
        return None
    return max(current, candidate)


def hit_key(hit: dict) -> tuple[int, int]:
    return (int(hit["primary_index"]), int(hit["secondary_index"]))


def flat(hit: dict) -> list[str]:
    return [*hit["jd"], hit["seconds"], hit["km"], *hit["position"], *hit["velocity"]]


def hit_finite(hit: dict) -> bool:
    return all(math.isfinite(value(bits)) for bits in flat(hit))


def bit_check_hits(a: list[dict], b: list[dict]) -> dict:
    """Same hits in the same order with identical pair indices and finite binary64 bits."""
    same_len = len(a) == len(b)
    pair_mismatch = []
    bit_mismatch = []
    non_finite_a = [idx for idx, ha in enumerate(a) if not hit_finite(ha)]
    non_finite_b = [idx for idx, hb in enumerate(b) if not hit_finite(hb)]
    for idx, (ha, hb) in enumerate(zip(a, b)):
        if hit_key(ha) != hit_key(hb):
            pair_mismatch.append(idx)
            continue
        if any(
            int(p, 16) != int(q, 16)
            or not math.isfinite(value(p))
            or not math.isfinite(value(q))
            for p, q in zip(flat(ha), flat(hb))
        ):
            bit_mismatch.append(idx)
    pairs_a = {hit_key(h) for h in a}
    pairs_b = {hit_key(h) for h in b}
    all_finite = not non_finite_a and not non_finite_b
    identical = same_len and all_finite and not pair_mismatch and not bit_mismatch
    return {
        "bit_identical": identical,
        "all_finite": all_finite,
        "hits_a": len(a),
        "hits_b": len(b),
        "pairs_with_hits_a": len(pairs_a),
        "pairs_with_hits_b": len(pairs_b),
        "same_hit_pairs": pairs_a == pairs_b,
        "pair_order_mismatches": pair_mismatch[:20],
        "bit_mismatches": bit_mismatch[:20],
        "non_finite_hits_a": non_finite_a[:20],
        "non_finite_hits_b": non_finite_b[:20],
    }


def hit_differences(a: list[dict], b: list[dict]) -> dict:
    """Match each hit of `b` (reference) to the nearest hit of `a` for the same
    unordered pair within MATCH_WINDOW_S, reporting counts and max differences."""
    by_pair_a: dict[tuple[int, int], list[dict]] = {}
    by_pair_b: dict[tuple[int, int], list[dict]] = {}
    non_finite_a = 0
    non_finite_b = 0
    for h in a:
        if not hit_finite(h):
            non_finite_a += 1
        by_pair_a.setdefault(hit_key(h), []).append(h)
    for h in b:
        if not hit_finite(h):
            non_finite_b += 1
        by_pair_b.setdefault(hit_key(h), []).append(h)

    worst: dict[str, float | None] = {
        "seconds": 0.0,
        "km": 0.0,
        "position_km": 0.0,
        "velocity_km_s": 0.0,
    }
    matched = unmatched_ref = unmatched_other = 0
    for pair in sorted(set(by_pair_a) | set(by_pair_b)):
        list_a = by_pair_a.get(pair, [])
        list_b = by_pair_b.get(pair, [])
        used: set[int] = set()
        for eb in list_b:
            candidates = []
            for j, ea in enumerate(list_a):
                if j in used:
                    continue
                d_sec = abs_diff(ea["seconds"], eb["seconds"])
                if d_sec is not None:
                    candidates.append((d_sec, j))
            best = min(candidates, default=None)
            if best is None or best[0] > MATCH_WINDOW_S:
                unmatched_ref += 1
                continue
            used.add(best[1])
            ea = list_a[best[1]]
            matched += 1
            worst["seconds"] = _max_finite(worst["seconds"], best[0])
            worst["km"] = _max_finite(worst["km"], abs_diff(ea["km"], eb["km"]))
            for key, field in (("position_km", "position"), ("velocity_km_s", "velocity")):
                for p, q in zip(ea[field], eb[field]):
                    worst[key] = _max_finite(worst[key], abs_diff(p, q))
        unmatched_other += len(list_a) - len(used)

    all_finite = (
        non_finite_a == 0
        and non_finite_b == 0
        and all(v is not None for v in worst.values())
    )
    return {
        "all_finite": all_finite,
        "non_finite_other_hits": non_finite_a,
        "non_finite_reference_hits": non_finite_b,
        "reference_hits": len(b),
        "other_hits": len(a),
        "reference_pairs_with_hits": len(by_pair_b),
        "other_pairs_with_hits": len(by_pair_a),
        "same_hit_pairs": set(by_pair_a) == set(by_pair_b),
        "matched": matched,
        "unmatched_reference_hits": unmatched_ref,
        "unmatched_other_hits": unmatched_other,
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


def estimate_reference_runs(per_pair_s: float, pairs: int) -> dict:
    """Estimate single-call, agreement (stock + pinned), and timed run durations."""
    single_s = per_pair_s * pairs
    # Agreement runs both stock Skyfield and pinned Skyfield once.
    agreement_s = 2.0 * single_s
    # Warm timing for fast cases uses 3 warmup + 3 probe + 7 min samples = 13 calls
    # plus 7 cold runs (20 calls); slow cases (>= 30 s/call) use 1 warmup + 1 probe +
    # 7 samples + 5 cold runs (14 calls).
    timed_calls = 14 if single_s >= SLOW_CALL_THRESHOLD_S else 20
    timed_s = timed_calls * single_s
    return {
        "pairs": pairs,
        "measured_time_per_pair_s": per_pair_s,
        "estimated_single_call_s": single_s,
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

    meta = json.loads((WORK / "inputs" / "catalog_meta.json").read_text())
    target = meta["error_outcomes"]["target_satellites"]
    case_inputs = {case: json.loads((WORK / "inputs" / f"{case}.json").read_text())
                   for case in CASES}
    if len(case_inputs["catalog_1000"]["satellites"]) != target:
        sys.exit(f"only {len(case_inputs['catalog_1000']['satellites'])} of {target} "
                 "satellites could be screened")

    # Run Sidereon Rust serial and parallel across all sizes.
    driver.run([*RUST, "rust", "outputs", str(WORK)])
    driver.run([*RUST, "rust-parallel", "outputs", str(WORK)], unset_env=("RAYON_NUM_THREADS",))
    rust_serial = json.loads((WORK / "outputs" / "rust" / "results.json").read_text())
    rust_parallel = json.loads((WORK / "outputs" / "rust-parallel" / "results.json").read_text())

    # Probe reference speed per pair for each size and apply the 30-minute limit.
    probes: dict[str, dict] = {}
    reference_status: dict[str, dict] = {}
    skyfield_outputs: dict[str, dict] = {}
    pinned_outputs: dict[str, dict] = {}

    for case in CASES:
        probe_out = driver.run([*STOCK, "skyfield", "probe", str(WORK), case])
        pinfo = json.loads(probe_out.strip().splitlines()[-1])
        probes[case] = pinfo
        est = estimate_reference_runs(pinfo["per_pair_s"], case_inputs[case]["pairs"])
        if est["estimated_single_call_s"] > REFERENCE_LIMIT_S or (
            est["estimated_agreement_s"] > REFERENCE_LIMIT_S
        ):
            reference_status[case] = {
                "status": "not_run",
                **est,
                "reason": (
                    f"estimated reference agreement ({est['estimated_agreement_s']:.1f} s for "
                    f"stock + pinned; {est['estimated_single_call_s']:.1f} s single call) "
                    f"and timed run ({est['estimated_timed_s']:.1f} s) exceed the "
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
        # Update guide using the full untimed run on this size.
        actual_per_pair = skyfield_outputs[case]["per_pair_s"]
        actual_est = estimate_reference_runs(actual_per_pair, case_inputs[case]["pairs"])
        reference_status[case] = {
            "status": "run",
            "untimed_elapsed_s": skyfield_outputs[case]["elapsed_s"],
            "pinned_untimed_elapsed_s": pinned_outputs[case]["elapsed_s"],
            "probe_per_pair_s": pinfo["per_pair_s"],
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
        rust_par_vs_serial[case] = {
            **bit_check_hits(rp["hits"], rs["hits"]),
            "errors_match": rp["errors"] == rs["errors"],
            "stats_match": rp["stats"] == rs["stats"],
            "serial_errors": len(rs["errors"]),
            "stage_counts": rs["stats"],
        }
        if case in pinned_outputs:
            rust_vs_pinned[case] = bit_check_hits(rs["hits"], pinned_outputs[case]["hits"])
            timed_call_checks[case] = skyfield_outputs[case]["timed_call_matches_search"]
            diff_skyfield_vs_pinned[case] = {
                **bit_check_hits(skyfield_outputs[case]["hits"], pinned_outputs[case]["hits"]),
                **hit_differences(skyfield_outputs[case]["hits"], pinned_outputs[case]["hits"]),
                "cause": "PyPI wheels use platform SIMD/FMA/OpenBLAS and glibc libm, whereas "
                         "skyfield-pinned uses scalar NumPy (-ffp-contract=off, FlexiBLAS netlib) "
                         "and portable libm 0.2.16",
            }
            diff_skyfield_vs_rust[case] = {
                **bit_check_hits(skyfield_outputs[case]["hits"], rs["hits"]),
                **hit_differences(skyfield_outputs[case]["hits"], rs["hits"]),
                "cause": "PyPI wheels use platform SIMD/FMA/OpenBLAS and glibc libm, whereas "
                         "Sidereon reproduces the pinned scalar portable-libm reference bit for bit",
            }
        else:
            rust_vs_pinned[case] = {"status": "not_run", **reference_status[case]}
            diff_skyfield_vs_pinned[case] = {"status": "not_run", **reference_status[case]}
            diff_skyfield_vs_rust[case] = {"status": "not_run", **reference_status[case]}

    outcomes_agree = meta["error_outcomes"]["disagreeing_sets"] == 0
    no_rust_errors = all(len(rust_serial[case]["errors"]) == 0 for case in CASES)
    par_ok = all(
        c["bit_identical"] and c["errors_match"] and c["stats_match"]
        for c in rust_par_vs_serial.values()
    )
    ref_ran = [case for case in CASES if case in pinned_outputs]
    ref_bits_ok = bool(ref_ran) and all(
        rust_vs_pinned[case]["bit_identical"] for case in ref_ran
    )
    timed_matches_ok = bool(ref_ran) and all(
        timed_call_checks[case]["bit_identical"] for case in ref_ran
    )
    # Stock PyPI wheel Skyfield must still agree on the exact same matched hits
    # with zero unmatched events on every size where the reference ran.
    stock_matches_ok = bool(ref_ran) and all(
        diff_skyfield_vs_rust[case]["unmatched_reference_hits"] == 0
        and diff_skyfield_vs_rust[case]["unmatched_other_hits"] == 0
        and diff_skyfield_vs_rust[case]["all_finite"]
        and diff_skyfield_vs_pinned[case]["all_finite"]
        for case in ref_ran
    )
    passed = (
        outcomes_agree
        and no_rust_errors
        and par_ok
        and ref_bits_ok
        and timed_matches_ok
        and stock_matches_ok
    )
    status = driver.row_status(passed, pinned_env)

    agreement = {
        "reference": REFERENCE,
        "passed": status == "ok",
        "reference_verified": "reference" in pinned_env,
        "error_outcomes_agree": outcomes_agree,
        "error_outcomes": meta["error_outcomes"],
        "reference_sizes": reference_status,
        "bit_exact_checks": {
            f"rust vs {REFERENCE}": rust_vs_pinned,
            "rust-parallel vs rust": rust_par_vs_serial,
        },
        "timed_skyfield_call_vs_search": {
            "rule": "the skyfield side's timed call gives the same bits as "
                    "generate_skyfield_tca.search (with the split-JD window and <= threshold "
                    "filters) on every hit pair plus 50 evenly spaced sample pairs",
            **timed_call_checks,
        },
        "differences": {
            f"skyfield vs {REFERENCE}": diff_skyfield_vs_pinned,
            "skyfield vs rust": diff_skyfield_vs_rust,
        },
    }

    document = {
        "row": "catalog-screening",
        "schema": "sidereon-reference-comparison-row-v1",
        "status": status,
        "generated_utc": driver.now_utc(),
        "reference": {
            "library": "Skyfield 1.54 searchlib.find_minima on TEME range over every unordered "
                       "pair (i, j) (i < j), keeping minima <= 10 km",
            "timed": "skyfield 1.54, numpy 2.5.5 and sgp4 2.22 wheels from PyPI",
            "bit_exact_reference": "the same all-pairs search on NumPy 2.5.5 built from source "
                                   "(FlexiBLAS netlib, no CPU baseline or dispatch, "
                                   "-ffp-contract=off) and python-sgp4 2.22 C++ built without "
                                   "contraction, portable libm 0.2.16 preloaded",
            "environments": {
                "skyfield": skyfield_env,
                REFERENCE: pinned_env,
            },
        },
        "sidereon": {
            "rust": {
                "crate": "sidereon-core",
                "commit": os.environ["SIDEREON_COMMIT"],
                "serial_call": "astro::tca::screen_tca_catalog_serial (default options, 10 km)",
                "parallel_call": "astro::tca::screen_tca_catalog_parallel (default options, 10 km, "
                                 "all cores, reported apart)",
                "build": "cargo build --release, default profile",
                "rustc": os.environ.get("BENCH_RUSTC"),
            },
        },
        "inputs": {
            "source": "CelesTrak GP active catalog snapshot archived by date on the Internet "
                      "Archive, downloaded in run.sh and verified by SHA-256",
            "snapshot": meta["snapshot"],
            "retrieval": meta["retrieval"],
            "sha256": meta["sha256"],
            "bytes": meta["bytes"],
            "records": meta["records"],
            "leo_candidates": meta["leo_candidates"],
            "start_utc": meta["start_utc"],
            "end_utc": meta["end_utc"],
            "start": meta["start"],
            "end": meta["end"],
            "threshold_km": meta["threshold_km"],
            "threshold_km_bits": meta["threshold_km_bits"],
            "rule": meta["rule"],
            "excluded": meta["excluded"],
            "cases": {
                case: {
                    "objects": case_inputs[case]["objects"],
                    "pairs": case_inputs[case]["pairs"],
                    "hits": len(rust_serial[case]["hits"]),
                    "pairs_with_hits": len({hit_key(h) for h in rust_serial[case]["hits"]}),
                }
                for case in CASES
            },
            "dates": "split UTC Julian dates, as binary64 bits",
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

    rust_call = "screen_tca_catalog_serial(&entries, window, 10.0, default options)"
    rust_par_call = "screen_tca_catalog_parallel(&entries, window, 10.0, default options)"
    skyfield_call = "all-pairs loop calling searchlib.find_minima on TEME range, keeping <= 10 km"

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
            "note": "screen_tca_catalog_parallel run unpinned across all available cores; "
                    "reported apart and never compared with single-threaded timings",
            "warm": parallel_warm,
            "cold": parallel_cold,
        },
        "warm_definition": "per call, median and quartiles over samples after warm-up; "
                           "EarthSatellites built beforehand on the Skyfield side and "
                           "TcaCatalogEntry values built beforehand on the Rust side",
        "cold_definition": "wall time of a new pinned process that imports, reads the inputs, "
                           "parses the TLEs and runs the catalog screen once",
    }
    document["host"]["load_end"] = driver.loadavg()
    driver.write_results(results, document)
    if status != "ok":
        sys.exit(f"{status}; timings recorded; see results.json")


if __name__ == "__main__":
    main()
