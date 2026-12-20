"""Measure the orekit-propagation row and write results.json (called by run.sh)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import measure  # noqa: E402

parser = argparse.ArgumentParser()
for option in ("work", "sidereon", "classpath", "orekit-data", "data", "ephemeris", "inputs",
               "mpmath", "out"):
    parser.add_argument(f"--{option}", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
de440 = Path(args.ephemeris) / "lnxp1990.440"

# Case, warm-up calls, timed calls, cold process runs.
CASES = [("final", 20, 40, 20), ("ephemeris", 20, 40, 20)]


def sidereon(case):
    return lambda warmup, reps, out: [args.sidereon, "run", args.inputs, de440, case, warmup, reps, out]


def orekit(case):
    return lambda warmup, reps, out: [
        "java", *measure.jvm_flags(), "-cp", args.classpath, "org.orekit.frames.PropagationBench", "run",
        args.data, args.ephemeris, args.inputs, case, warmup, reps, out,
    ]


cases = []
for name, warmup, repetitions, cold_runs in CASES:
    timings, outputs = measure.measure_case(
        name, {"sidereon": sidereon(name), "orekit": orekit(name)},
        warmup, repetitions, cold_runs, args.work,
    )
    cases.append({
        "name": name,
        "description": {
            "final": "propagate one day, return the final state",
            "ephemeris": "propagate one day and sample the trajectory at 1,441 epochs, every 60 s",
        }[name],
        "agreement": {"orekit": measure.compare(outputs["orekit"], outputs["sidereon"], True)},
        "timings": timings,
    })

epochs = [line.split() for line in Path(args.inputs).read_text().splitlines() if line.startswith("epoch")]
results = {
    "row": "orekit-propagation",
    "reference": {
        **measure.orekit(args.orekit_data),
        "orekit_data_files": "tai-utc.dat, itrf-versions.conf and finals2000A.all from that commit",
        "integrator": "DormandPrince853Integrator(1e-6 s, 3600 s, ToleranceProvider.getDefaultToleranceProvider(1e-6 m) "
                      "Cartesian tolerances), NumericalPropagator, OrbitType.CARTESIAN, FrameAlignedProvider(GCRF), mass 1 kg",
        "force_model": "HolmesFeatherstoneAttractionModel with zonal J2-J6 (sidereon-core constants) in GCRF, "
                       "ThirdBodyAttraction Sun and Moon from DE440 (lnxp1990.440), Relativity, central GM "
                       "398600.4418 km^3/s^2",
        "call": {
            "final": "build the propagator, propagate(end)",
            "ephemeris": "build the propagator, getEphemerisGenerator(), propagate(end), then "
                         "propagate(date) on the generated ephemeris for each interior epoch",
        },
    },
    "sidereon": {
        **measure.sidereon(root),
        "call": {
            "final": "StatePropagator::new(.., ForceModelKind::earth_phase_a(None), IntegratorKind::Dp54)"
                     ".propagate_to_with_context(end, DE440 context)",
            "ephemeris": "StatePropagator::new(..).ephemeris_with_context(epochs, DE440 context)",
        },
    },
    "inputs": {
        "initial_state_gcrf": "position (7000, 0, 0) km, velocity (0.5, 8.2, 1.1) km/s, the initial "
                              "state of the committed fixture's full_earth case",
        "start_tdb_j2000_s": 646_315_200,
        "span_s": 86_400,
        "epochs": len(epochs),
        "epoch_time_scales": f"TDB grid; TT instants from the Astronomical Almanac TDB-TT series in "
                             f"80-digit mpmath {args.mpmath}",
        "ephemeris": "crates/sidereon-core/tests/fixtures/bodies/de440/lnxp1990.440",
    },
    "method": {
        "warm": "per call inside one process after the warm-up calls; each call builds its propagator",
        "cold": "wall time of a whole process: start, data and input loading, one call, exit; "
                "one discarded run first",
        "timer": "System.nanoTime and std::time::Instant (CLOCK_MONOTONIC)",
    },
    "host": measure.host(),
    "cases": cases,
}
measure.write(args.out, results)
