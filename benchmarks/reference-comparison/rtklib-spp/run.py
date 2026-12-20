#!/usr/bin/env python3
"""Measure the rtklib-spp row, check agreement and write results.json (see run.sh)."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import bench  # noqa: E402

FIXTURES = "crates/sidereon-core/tests/fixtures"
NAV = f"{FIXTURES}/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
STATIONS = {
    "esbc": f"{FIXTURES}/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
    "wtzr": f"{FIXTURES}/obs/WTZR00DEU_R_20201770000_01D_30S_MO_120epoch.rnx",
}
# warm-up calls, minimum samples, maximum samples, minimum measured milliseconds
EPOCH_PLAN = [240, 1200, 200000, 2000]
BATCH_PLAN = [3, 30, 5000, 3000]
COLD_REPETITIONS = 20


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("all", "agreement", "measure"),
        default="all",
    )
    for name in ("rtklib-reference", "rtklib-stock", "sidereon", "build", "work", "root",
                 "output", "sidereon-commit"):
        parser.add_argument(f"--{name}", required=True)
    return parser.parse_args(argv)


def read_dump(path):
    rows = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        label, stat, x, y, z, clock, used = line.split()
        rows[label] = (int(stat), [int(v, 16) for v in (x, y, z, clock)], used)
    return rows


def as_float(bits):
    import struct

    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def compare(reference, candidate):
    """Field-by-field agreement of two dumps keyed by epoch label."""
    labels = sorted(set(reference) | set(candidate))
    result = {
        "epochs": len(labels),
        "epochs_missing_in_one": sum(1 for l in labels if l not in reference or l not in candidate),
        "solved_by_both": 0,
        "solved_by_one_only": 0,
        "same_used_satellites": 0,
        "bit_equal_position": 0,
        "bit_equal_clock": 0,
        "max_abs_diff_x_m": 0.0,
        "max_abs_diff_y_m": 0.0,
        "max_abs_diff_z_m": 0.0,
        "max_position_diff_3d_m": 0.0,
        "max_abs_diff_clock_s": 0.0,
    }
    for label in labels:
        if label not in reference or label not in candidate:
            continue
        (rs, rbits, rused), (cs, cbits, cused) = reference[label], candidate[label]
        if rs != cs:
            result["solved_by_one_only"] += 1
            continue
        if not rs:
            continue
        result["solved_by_both"] += 1
        result["same_used_satellites"] += rused == cused
        result["bit_equal_position"] += rbits[:3] == cbits[:3]
        result["bit_equal_clock"] += rbits[3] == cbits[3]
        diffs = [abs(as_float(a) - as_float(b)) for a, b in zip(rbits, cbits)]
        for axis, diff in zip("xyz", diffs[:3]):
            key = f"max_abs_diff_{axis}_m"
            result[key] = max(result[key], diff)
        result["max_position_diff_3d_m"] = max(
            result["max_position_diff_3d_m"], sum(d * d for d in diffs[:3]) ** 0.5
        )
        result["max_abs_diff_clock_s"] = max(result["max_abs_diff_clock_s"], diffs[3])
    both = result["solved_by_both"]
    result["bit_exact"] = (
        result["epochs"] > 0
        and both > 0
        and result["epochs_missing_in_one"] == 0
        and result["solved_by_one_only"] == 0
        and result["same_used_satellites"] == both
        and result["bit_equal_position"] == both
        and result["bit_equal_clock"] == both
    )
    return result


def main(argv=None):
    args = arguments(argv)
    if args.mode == "measure":
        bench.require_existing_results(args.output, "rtklib-spp")
    root = Path(args.root)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    implementations = {
        "rtklib-demo5-stock": ([args.rtklib_stock], None),
        "rtklib-demo5-reference-arithmetic": ([args.rtklib_reference], None),
        "sidereon-default-solve": ([args.sidereon], "default"),
        "sidereon-solve-rtklib": ([args.sidereon], "rtklib"),
    }

    def command(name, mode, *rest):
        binary, estimator = implementations[name]
        return binary + [mode] + ([estimator] if estimator else []) + [str(r) for r in rest]

    nav = root / NAV
    timings, agreement = [], {}
    for station, obs_name in STATIONS.items():
        obs = root / obs_name
        if args.mode in ("all", "measure"):
            for kind, plan in (("epoch", EPOCH_PLAN), ("batch", BATCH_PLAN)):
                for name in implementations:
                    for record in bench.warm(name, command(name, "warm", kind, obs, nav, *plan)):
                        record["measurement"] = f"{station}_{record['measurement']}"
                        timings.append(record)
            for name in implementations:
                timings.append(
                    bench.cold(name, f"{station}_cold", command(name, "cold", obs, nav),
                               COLD_REPETITIONS)
                )
        if args.mode in ("all", "agreement"):
            dumps = {}
            for name in implementations:
                path = work / f"{station}-{name}.txt"
                bench.run_dump(command(name, "dump", obs, nav, path))
                dumps[name] = read_dump(path)
            reference = dumps["rtklib-demo5-reference-arithmetic"]
            agreement[station] = {
                f"{name}_vs_rtklib-demo5-reference-arithmetic": compare(reference, dumps[name])
                for name in implementations
                if name != "rtklib-demo5-reference-arithmetic"
            }

    version = next(
        line.split('"')[1]
        for line in (root / "crates/sidereon-core/Cargo.toml").read_text().splitlines()
        if line.startswith("version")
    )
    reference_meta = {
        "library": "RTKLIB demo5 (rtklibexplorer/RTKLIB)",
        "function": "pntpos",
        **json.loads(Path(args.build).read_text()),
    }
    sidereon_meta = {
        "crate": "sidereon-core",
        "version": version,
        "commit": args.sidereon_commit,
        "build": "cargo +1.98.1 build --release (default features, default release "
        "profile, dependency versions from the repository Cargo.lock)",
        "functions": {
            "sidereon-default-solve": "positioning::solve(&store, &inputs, false)",
            "sidereon-solve-rtklib": "positioning::solve_rtklib(&store, &inputs, "
            "epoch, RtklibSppOptions::default())",
        },
    }
    measurements_meta = {
        "epoch": "one solve; samples cycle through the file's epochs",
        "batch": "every epoch of the file solved in order",
        "cold": "wall time of a new process that reads and parses both files, "
        "assembles the epochs and solves the first one",
        "measure_command": "benchmarks/reference-comparison/rtklib-spp/run.sh --measure",
        "plans": {"epoch": EPOCH_PLAN, "batch": BATCH_PLAN,
                  "cold_repetitions": COLD_REPETITIONS,
                  "plan_fields": ["warmup_calls", "min_samples", "max_samples",
                                  "min_total_ms"]},
    }
    generated_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    host_info = bench.host()

    if args.mode == "measure":
        bench.update_results_with_timings(
            args.output,
            "rtklib-spp",
            timings,
            {
                "reference": reference_meta,
                "sidereon": sidereon_meta,
                "measurements": measurements_meta,
                "host": host_info,
                "generated_utc": generated_utc,
            },
        )
        for record in timings:
            s = record["summary"]
            print(f"{record['implementation']:36s} {record['measurement']:12s} "
                  f"median={s['median'] / 1e3:12.3f} us iqr={s['iqr'] / 1e3:10.3f} us n={s['n']}")
        return

    sidereon_ok = all(
        agreement[station][f"{impl}_vs_rtklib-demo5-reference-arithmetic"]["bit_exact"]
        for station in STATIONS
        for impl in ("sidereon-default-solve", "sidereon-solve-rtklib")
    )
    document = {
        "row": "rtklib-spp",
        "description": "single-point position per observation epoch from broadcast "
        "ephemerides: RTKLIB demo5 pntpos against Sidereon positioning::solve "
        "(default) and positioning::solve_rtklib",
        "reference": reference_meta,
        "sidereon": sidereon_meta,
        "configuration": {
            "signals": "GPS L1 C/A (RINEX C1C; RTKLIB readrnx option -GL1C)",
            "ephemeris": "broadcast",
            "ionosphere": "broadcast Klobuchar",
            "troposphere": "Saastamoinen (RTKLIB TROPOPT_SAAS; Sidereon "
            "TroposphereModel::Rtklib)",
            "elevation_mask_deg": 10,
            "fault_exclusion": "off",
            "initial_position": "header APPROX POSITION XYZ at every epoch, clocks zero",
            "untimed": "file reading, parsing and per-epoch input assembly",
        },
        "inputs": {
            "navigation": {"path": NAV, "sha256": bench.sha256(nav)},
            "observations": {
                station: {"path": name, "sha256": bench.sha256(root / name)}
                for station, name in STATIONS.items()
            },
        },
        "measurements": measurements_meta,
        "agreement": {
            "reference": "rtklib-demo5-reference-arithmetic",
            "fields": "position x, y, z (m), receiver clock (s), used satellites",
            "bit_exact_expected": {
                "sidereon-default-solve": True,
                "sidereon-solve-rtklib": True,
                "rtklib-demo5-stock": False,
            },
            "notes": "Since 4.5.0, positioning::solve uses RTKLIB demo5 (75a2e562) "
            "pntpos estpos iteration with broadcast satposs placement. Both "
            "positioning::solve and positioning::solve_rtklib are compared bit for "
            "bit against the reference-arithmetic demo5 build; the row fails if "
            "either does not agree bit for bit.",
            "status": "pass" if sidereon_ok else "fail",
            "results": agreement,
        },
        "timings": timings,
        "host": host_info,
        "generated_utc": generated_utc,
    }
    bench.write_results(args.output, document)
    for station, results in agreement.items():
        for name, result in results.items():
            print(f"{station} {name}: bit_exact={result['bit_exact']} "
                  f"solved_by_both={result['solved_by_both']} "
                  f"bit_equal_position={result['bit_equal_position']} "
                  f"max_3d={result['max_position_diff_3d_m']:.3e} m "
                  f"max_clock={result['max_abs_diff_clock_s']:.3e} s")
    for record in timings:
        s = record["summary"]
        print(f"{record['implementation']:36s} {record['measurement']:12s} "
              f"median={s['median'] / 1e3:12.3f} us iqr={s['iqr'] / 1e3:10.3f} us n={s['n']}")
    print(f"agreement status: {document['agreement']['status']}")
    if document["agreement"]["status"] != "pass":
        sys.exit(1)


if __name__ == "__main__":
    main()
