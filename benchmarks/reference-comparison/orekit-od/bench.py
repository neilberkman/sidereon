"""Measure the orekit-od row and write results.json (called by run.sh)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import measure  # noqa: E402

parser = argparse.ArgumentParser()
for option in ("work", "sidereon", "classpath", "orekit-data", "sp3", "inputs", "de440",
               "series-math", "series-math-build", "out"):
    parser.add_argument(f"--{option}", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
satellites = Path(args.inputs).read_text().splitlines()[0].split()[1:]

# Satellites, Sun and Moon, warm-up calls, timed calls, cold process runs.
CASES = [
    ("G03", "analytic", 20, 30, 10),
    ("G03", "de440", 20, 30, 10),
    ("all", "analytic", 3, 10, 5),
    ("all", "de440", 3, 10, 5),
]


def sidereon(selection, bodies):
    return lambda warmup, reps, out: [
        args.sidereon, "run", args.sp3, args.inputs, bodies, args.de440, selection, warmup, reps, out,
    ]


def orekit(selection, bodies):
    return lambda warmup, reps, out: [
        "java", *measure.jvm_flags(), f"-Dportable.math.library={args.series_math}", "-cp", args.classpath,
        "org.orekit.frames.OrbitFitBench", "run", args.orekit_data, args.sp3, args.inputs, bodies,
        selection, warmup, reps, out,
    ]


cases = []
for selection, bodies, warmup, repetitions, cold_runs in CASES:
    name = f"{'g03' if selection == 'G03' else 'gps'}-{bodies}"
    timings, outputs = measure.measure_case(
        name,
        {"sidereon": sidereon(selection, bodies), "orekit": orekit(selection, bodies)},
        warmup, repetitions, cold_runs, args.work,
        labels={"orekit": ["call", "residual_pass"]},
        derived={"orekit": {"call_without_residual_pass": lambda row: row[0] - row[1]}},
    )
    cases.append({
        "name": name,
        "satellites": ["G03"] if selection == "G03" else satellites,
        "sun_and_moon": {
            "analytic": "analytic low-precision series (Sidereon's default; on the Orekit side the "
                        "committed fixture's SeriesBody, sine and cosine from libm 0.2.16 in a native library)",
            "de440": "DE440 lnxp1990.440 (Orekit JPLEphemeridesLoader; Sidereon DeEphemeris in the "
                     "propagation context)",
        }[bodies],
        "agreement": {"orekit": measure.compare(outputs["orekit"], outputs["sidereon"], True)},
        "timings": timings,
    })

results = {
    "row": "orekit-od",
    "reference": {
        **measure.orekit(args.orekit_data),
        "series_math_library": args.series_math_build,
        "estimator": "BatchLSEstimator, GaussNewtonOptimizer(QRDecomposer(1e-11), false), "
                     "NumericalPropagatorBuilder with DormandPrince853IntegratorBuilder(1e-3 s, 300 s, 1e-6 m), "
                     "position scale 1e-3 m, parameters convergence threshold 1e-3, 40 iterations, "
                     "80 evaluations, Position measurements sigma 1 m weight 1, mass 1 kg",
        "force_model": "HolmesFeatherstoneAttractionModel with zonal J2-J6 (sidereon-core constants) in "
                       "GCRF, ThirdBodyAttraction Sun and Moon, Relativity",
        "call": "rotate the SP3 ITRF positions to GCRF with the non-interpolating IERS 2010 frame "
                "(one transform per epoch, shared by the satellites), seed from the first position and "
                "the degree-8 Lagrange derivative, estimate(), getPhysicalCovariances(1e-14) scaled by "
                "the reduced chi-square, then the RTN residual RMS from propagating the fitted orbit to "
                "each epoch; satellites fitted one after the other",
        "setup_outside_the_call": "orekit-data loading, SP3 reading, EOP history and frame, Sun and Moon",
    },
    "sidereon": {
        **measure.sidereon(root),
        "call": "fit_sp3_ecef_precise_orbits(product, satellites, Iers2010EarthOrientationProvider, "
                "OrbitFitOptions::default()) (DE440 case: propagation_context with the DE440 ephemeris)",
        "setup_outside_the_call": "SP3 parsing, EOP provider, DE440 loading",
    },
    "inputs": {
        "sp3": "crates/sidereon-core/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3 "
               "(CODE MGEX final, 2020-06-25, 289 epochs at 5 minutes)",
        "eop": "orekit-data Earth-Orientation-Parameters (IERS 2010), MJD 59023 to 59027, the rows the "
               "Orekit fixture generator selects",
        "de440": "orekit-data DE-440-ephemerides/lnxp1990.440, read by both",
        "gps_satellites": satellites,
    },
    "method": {
        "warm": "per call inside one process after the warm-up calls",
        "cold": "wall time of a whole process: start, data and input loading, one call, exit; "
                "one discarded run first",
        "orekit_columns": "call: the whole call; residual_pass: the RTN residual propagation inside it; "
                          "call_without_residual_pass: their difference per call",
        "timer": "System.nanoTime and std::time::Instant (CLOCK_MONOTONIC)",
    },
    "host": measure.host(),
    "cases": cases,
}
measure.write(args.out, results)
