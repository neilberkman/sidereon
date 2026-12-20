"""Measure the orekit-frames row and write results.json (called by run.sh)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import measure  # noqa: E402

parser = argparse.ArgumentParser()
for option in ("work", "sidereon", "classpath", "orekit-data", "inputs",
               "fixture-check", "fixture-regenerated", "out"):
    parser.add_argument(f"--{option}", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]

# Epochs per call, warm-up calls, timed calls, cold process runs.
CASES = [(1, 50_000, 10_000, 20), (10_000, 30, 30, 20)]


def sidereon(per_call):
    return lambda warmup, reps, out: [args.sidereon, "run", args.inputs, per_call, warmup, reps, out]


def orekit(frame, per_call):
    return lambda warmup, reps, out: [
        "java", *measure.jvm_flags(), "-cp", args.classpath, "org.orekit.frames.FramesBench", "run",
        args.orekit_data, args.inputs, frame, per_call, warmup, reps, out,
    ]


cases = []
for per_call, warmup, repetitions, cold_runs in CASES:
    name = f"transform-{per_call}"
    timings, outputs = measure.measure_case(
        name,
        {
            "sidereon": sidereon(per_call),
            "orekit-raw": orekit("raw", per_call),
            "orekit-factory": orekit("factory", per_call),
        },
        warmup, repetitions, cold_runs, args.work,
    )
    cases.append({
        "name": name,
        "epochs_per_call": per_call,
        "agreement": {
            "orekit-raw": measure.compare(outputs["orekit-raw"], outputs["sidereon"], True),
            "orekit-factory": measure.compare(outputs["orekit-factory"], outputs["sidereon"], False),
        },
        "timings": timings,
    })

checked, differing = map(int, args.fixture_check.split())
results = {
    "row": "orekit-frames",
    "reference": {
        **measure.orekit(args.orekit_data),
        "variants": {
            "orekit-raw": "Frame chain GCRF-CIRF-TIRF-ITRF from CIRFProvider, TIRFProvider and ITRFProvider "
                          "over an EOPHistory of the written EOP without cached tidal corrections, as the "
                          "committed Orekit frame fixtures use; Sidereon reproduces it bit for bit",
            "orekit-factory": "FramesFactory.getITRF(IERSConventions.IERS_2010, false), Orekit's default "
                              "ITRF: its CIRF transform is interpolated by ShiftingTransformProvider from "
                              "cached nodes and its EOP carry cached tidal corrections; not a bit-exact "
                              "reference",
        },
        "call": "gcrf.getTransformTo(itrf, date).transformPVCoordinates(pv) per epoch, with the "
                "AbsoluteDate built from the UTC MJD and seconds before timing",
    },
    "sidereon": {
        **measure.sidereon(root),
        "call": "Iers2010EarthOrientationProvider::orientation_at_utc_mjd(mjd, seconds) then "
                "EarthOrientation::gcrf_to_itrf_state_km(position, velocity) per epoch",
    },
    "inputs": {
        "eop": "orekit-data Earth-Orientation-Parameters/IAU-2000 (finals2000A), IERS 2010, MJD 59020 "
               "to 59030, poles through arcseconds as the committed fixture writes them",
        "epochs": "10,000 UTC epochs on MJD 59025 (2020-06-25), k * 8.64 s",
        "states": "GCRF circular orbit, radius 26,560 km, inclination 55 deg, node 30 deg, km and km/s",
    },
    "committed_fixture": {
        "file": "crates/sidereon-core/tests/fixtures/earth_orientation/iers2010.txt",
        "regenerated_with_orekit_identical": args.fixture_regenerated == "identical",
        "sidereon_values_checked": checked,
        "sidereon_values_differing": differing,
    },
    "method": {
        "warm": "per call inside one process after the warm-up calls; one call is one epoch "
                "(cycling through the 10,000) or all 10,000 epochs",
        "cold": "wall time of a whole process: start, data and input loading, one call, exit; "
                "one discarded run first",
        "timer": "System.nanoTime and std::time::Instant (CLOCK_MONOTONIC)",
    },
    "host": measure.host(),
    "cases": cases,
}
measure.write(args.out, results)
if not results["committed_fixture"]["regenerated_with_orekit_identical"] or differing != 0 or checked == 0:
    sys.exit("committed Orekit earth orientation fixture check failed")
