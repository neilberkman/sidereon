"""SciPy CubicSpline clock values for SP3 clock sub-arcs with uneven end spacing.

Sample-backed SP3 clock interpolation (``PreciseEphemerisSamples``,
sample-built ``PreciseEphemerisInterpolant`` handles, and Version 1/2
``MmapPreciseEphemerisInterpolant`` stores) evaluates
``scipy.interpolate.CubicSpline(x, y)`` (not-a-knot, extrapolating) on the
clock sub-arc that serves the query. A sub-arc is split at each ``E``-flagged
epoch, which starts the next sub-arc, and holds every epoch of the satellite
with a clock value; a missing record or a bad-clock value leaves no node and
does not split the sub-arc.

Product cases (``cases``) are one satellite's clock series on a uniform epoch
grid in GPS time. ``clock_us_bits`` evaluates SciPy directly on the SP3 record
microsecond values (matching Version 1/2 stores carrying SP3-native microsecond
nodes). ``sample_clock_us_bits`` evaluates SciPy on the SI-second conversion
``(clock_us * 1e-6) / 1e-6`` that ``PreciseEphemerisSamples::from_cubic_clock_samples``
receives from ``Sp3::precise_ephemeris_samples``. Node cases (``node_cases``)
give nodes and queries directly: the small special cases n = 2 and n = 3, and
the record-offset axis a UTC prediction source interpolates a missing record on.

Each expected value is the SciPy result in microseconds, as IEEE-754 bits.
CubicSpline uses only arithmetic and IEEE square roots (no libm function).
SciPy reaches LAPACK ``dgtsv`` (four or more nodes) and ``scipy.linalg.solve``
(three nodes). The reference uses contraction-off builds of SciPy's
``_ppoly`` evaluator and netlib Reference BLAS/LAPACK:

    bash fixtures-generators/generate_sp3_clock_spline.sh SCIPY_ARCHIVE LAPACK_ARCHIVE
"""

from datetime import datetime
import json
from pathlib import Path
import platform
import struct
import sys

import numpy as np
import scipy
from scipy.interpolate import CubicSpline
from scipy.interpolate import _ppoly
from scipy.linalg import lapack


J2000_ORIGIN = datetime(2000, 1, 1, 12, 0, 0)
FIRST_EPOCH = datetime(2020, 6, 24, 0, 0, 0)


def to_bits(value: float) -> str:
    return "0x" + struct.pack(">d", float(value)).hex()


def j2000_seconds(epoch: datetime) -> int:
    delta = epoch - J2000_ORIGIN
    return delta.days * 86_400 + delta.seconds


def drifting_clock(count: int, jumps: dict[int, float], rate: float = 0.0021) -> list[str]:
    """A clock in microseconds with drift `rate` per epoch, ageing, a small
    deterministic wobble and a step at each clock event, printed as an SP3
    record does."""
    values = []
    step = 0.0
    for k in range(count):
        step += jumps.get(k, 0.0)
        wobble = ((k * 7919) % 1001 - 500) * 1.0e-6
        values.append(f"{123.456789 + rate * k + 3.0e-6 * k * k + wobble + step:.6f}")
    return values


def linear_clock(count: int) -> list[str]:
    return [f"{8.0 + 16.0 * k:.6f}" for k in range(count)]


# Each query is (epoch index, seconds after that epoch).
PRODUCT_CASES = [
    {
        "name": "gap_before_arc_end",
        "description": (
            "The record before the last is missing: the last interval is twice "
            "the one before it."
        ),
        "interval_s": 900,
        "epochs": 16,
        "gaps": [14],
        "events": [],
        "clock_us": drifting_clock(16, {}),
        "arc": [k for k in range(16) if k != 14],
        "queries": [(7, 300), (13, 0), (13, 450), (14, 0), (14, 450), (15, 0), (15, 450)],
    },
    {
        "name": "gap_after_arc_start",
        "description": (
            "The record after the first is missing: the first interval is twice "
            "the one after it."
        ),
        "interval_s": 900,
        "epochs": 16,
        "gaps": [1],
        "events": [],
        "clock_us": drifting_clock(16, {}),
        "arc": [k for k in range(16) if k != 1],
        "queries": [(0, -450), (0, 0), (0, 450), (1, 0), (1, 450), (2, 0), (8, 300)],
    },
    {
        "name": "short_last_interval_before_event",
        "description": (
            "The sub-arc ends before a clock event, and the record two epochs "
            "before the event is missing: the last interval is half the one "
            "before it."
        ),
        "interval_s": 900,
        "epochs": 20,
        "gaps": [13],
        "events": [16],
        "clock_us": drifting_clock(20, {16: 41.25}),
        "arc": [k for k in range(16) if k != 13],
        "queries": [(5, 600), (12, 450), (13, 0), (14, 300), (15, 0), (15, 300)],
    },
    {
        "name": "short_first_interval_after_event",
        "description": (
            "The sub-arc starts at a clock event, and the record two epochs "
            "after the event is missing: the first interval is half the one "
            "after it."
        ),
        "interval_s": 900,
        "epochs": 20,
        "gaps": [6],
        "events": [4],
        "clock_us": drifting_clock(20, {4: -37.5}),
        "arc": [k for k in range(4, 20) if k != 6],
        "queries": [(4, 0), (4, 600), (5, 450), (6, 0), (6, 450), (7, 0), (14, 300), (19, 450)],
    },
    {
        "name": "two_node_arc",
        "description": (
            "Clock events at epochs 8 and 11 and a missing record at 9 leave a "
            "sub-arc of two nodes, epochs 8 and 10."
        ),
        "interval_s": 900,
        "epochs": 16,
        "gaps": [9],
        "events": [8, 11],
        "clock_us": drifting_clock(16, {8: 12.5, 11: -20.0}),
        "arc": [8, 10],
        "queries": [(8, 0), (8, 600), (9, 0), (10, 0), (10, 300)],
    },
    {
        "name": "three_node_arc",
        "description": (
            "Clock events at epochs 8 and 12 and a missing record at 10 leave a "
            "sub-arc of three nodes, epochs 8, 9 and 11."
        ),
        "interval_s": 900,
        "epochs": 16,
        "gaps": [10],
        "events": [8, 12],
        "clock_us": drifting_clock(16, {8: 12.5, 12: -20.0}, rate=0.0156),
        "arc": [8, 9, 11],
        "queries": [(8, 0), (8, 300), (9, 450), (10, 0), (10, 600), (11, 0), (11, 300)],
    },
    {
        "name": "four_node_arc",
        "description": (
            "Clock events at epochs 8 and 13 and a missing record at 11 leave a "
            "sub-arc of four nodes, epochs 8, 9, 10 and 12: the last interval "
            "is twice the one before it."
        ),
        "interval_s": 900,
        "epochs": 16,
        "gaps": [11],
        "events": [8, 13],
        "clock_us": drifting_clock(16, {8: 12.5, 13: -20.0}, rate=0.0156),
        "arc": [8, 9, 10, 12],
        "queries": [(8, 0), (8, 450), (9, 300), (10, 0), (10, 450), (11, 0), (11, 600), (12, 0), (12, 300)],
    },
    {
        "name": "three_node_arc_one_second_spacing",
        "description": (
            "Clock events at epochs 6 and 9 of a one-second grid leave a "
            "sub-arc of three nodes one second apart. Its three-node system is "
            "symmetric, which scipy.linalg.solve solves by Cholesky."
        ),
        "interval_s": 1,
        "epochs": 16,
        "gaps": [],
        "events": [6, 9],
        "clock_us": drifting_clock(16, {6: 3.75, 9: -1.5}, rate=0.0027),
        "arc": [6, 7, 8],
        "queries": [(6, 0), (6, 0.25), (7, 0.5), (8, 0), (8, 0.25)],
    },
    {
        "name": "gap_before_arc_end_one_second_spacing",
        "description": (
            "A linear clock on a one-second grid with the record before the "
            "last two missing."
        ),
        "interval_s": 1,
        "epochs": 17,
        "gaps": [14],
        "events": [],
        "clock_us": linear_clock(17),
        "arc": [k for k in range(17) if k != 14],
        "queries": [(13, 0.5), (14, 0), (14, 0.5), (16, 0), (16, 0.5)],
    },
]

NODE_CASES = [
    {
        "name": "two_nodes",
        "x_s": [0.0, 900.0],
        "clock_us": ["10.0", "17.5"],
        "queries_s": [437.0],
    },
    {
        "name": "three_nodes",
        "x_s": [0.0, 900.0, 1800.0],
        "clock_us": ["10.0", "17.5", "9.0"],
        "queries_s": [437.0, 1500.0],
    },
    {
        "name": "utc_record_offsets_gap_before_arc_end",
        "description": (
            "Records at 23:59:47 through 23:59:60 and 00:00:01 to 00:00:02 UTC "
            "with clock 8 + 16 t us, t the seconds since 23:59:47, on the "
            "axis of seconds after the missing 00:00:00 record."
        ),
        "x_s": [float(t) for t in [*range(-14, 0), 1, 2]],
        "clock_us": [f"{8.0 + 16.0 * (t + 14):.6f}" for t in [*range(-14, 0), 1, 2]],
        "queries_s": [0.0],
    },
]


def documented_subarcs(clock_epochs: list[int], events: set[int]) -> list[list[int]]:
    """Sub-arcs by the documented rule: an E-flagged epoch starts a new one."""
    arcs: list[list[int]] = []
    current: list[int] = []
    for k in clock_epochs:
        if k in events and current:
            arcs.append(current)
            current = []
        current.append(k)
    if current:
        arcs.append(current)
    return arcs


def spline_values(x: list[float], y: list[float], queries: list[float]) -> list[str]:
    spline = CubicSpline(np.array(x, dtype=float), np.array(y, dtype=float))
    return [to_bits(float(value)) for value in spline(np.array(queries, dtype=float))]


def product_case(case: dict) -> dict:
    epochs = case["epochs"]
    interval = case["interval_s"]
    gaps = set(case["gaps"])
    events = set(case["events"])
    first = j2000_seconds(FIRST_EPOCH)
    x_all = [float(first + k * interval) for k in range(epochs)]
    clock_epochs = [k for k in range(epochs) if k not in gaps]
    arcs = documented_subarcs(clock_epochs, events)
    if case["arc"] not in arcs:
        raise RuntimeError(f"{case['name']}: {case['arc']} is not a documented sub-arc of {arcs}")
    x = [x_all[k] for k in case["arc"]]
    y = [float(case["clock_us"][k]) for k in case["arc"]]
    y_samples = [(value * 1.0e-6) / 1.0e-6 for value in y]
    queries = [x_all[k] + offset for k, offset in case["queries"]]
    for query in queries:
        containing = [arc for arc in arcs if x_all[arc[0]] <= query <= x_all[arc[-1]]]
        serving = containing[0] if containing else min(
            arcs,
            key=lambda arc: max(x_all[arc[0]] - query, query - x_all[arc[-1]]),
        )
        if serving != case["arc"]:
            raise RuntimeError(f"{case['name']}: query {query} is served by {serving}")
    return {
        "name": case["name"],
        "description": case["description"],
        "interval_s": interval,
        "epochs": epochs,
        "gaps": sorted(gaps),
        "events": sorted(events),
        "clock_us": case["clock_us"],
        "arc_epochs": case["arc"],
        "arc_x_j2000_s": x,
        "queries": [
            {
                "t_j2000_s": query,
                "clock_us_bits": bits,
                "sample_clock_us_bits": sample_bits,
            }
            for query, bits, sample_bits in zip(
                queries,
                spline_values(x, y, queries),
                spline_values(x, y_samples, queries),
            )
        ],
    }


def node_case(case: dict) -> dict:
    y = [float(value) for value in case["clock_us"]]
    out = {"name": case["name"]}
    if "description" in case:
        out["description"] = case["description"]
    out.update(
        {
            "x_s": case["x_s"],
            "clock_us": case["clock_us"],
            "queries": [
                {"t_s": query, "clock_us_bits": bits}
                for query, bits in zip(
                    case["queries_s"], spline_values(case["x_s"], y, case["queries_s"])
                )
            ],
        }
    )
    return out


def main() -> None:
    output, evaluator, flags = sys.argv[1:]
    if Path(_ppoly.__file__).resolve() != Path(evaluator).resolve():
        raise RuntimeError("contraction-off SciPy evaluator is required")
    if "-ffp-contract=off" not in flags.split():
        raise RuntimeError("contraction-off compiler flags are required")
    lapack_version = ".".join(str(part) for part in lapack.ilaver())
    # The v3.12.1 source release returns 3.12.0 from ILAVER.
    if lapack_version != "3.12.0":
        raise RuntimeError(f"unexpected Reference LAPACK ILAVER value: {lapack_version}")
    fixture = {
        "generator": "fixtures-generators/generate_sp3_clock_spline.py",
        "command": "bash fixtures-generators/generate_sp3_clock_spline.sh SCIPY_ARCHIVE LAPACK_ARCHIVE",
        "provenance": {
            "reference": "scipy.interpolate.CubicSpline(x, y), bc_type='not-a-knot', extrapolate=True",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "blas_lapack": "Reference BLAS/LAPACK 3.12.1",
            "lapack_ilaver": lapack_version,
            "blas_lapack_flags": flags,
            "scipy_ppoly_flags": flags,
            "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()),
            "libm": "not called: CubicSpline uses arithmetic and IEEE square roots only",
        },
        "satellite": "G01",
        "first_epoch_gpst": FIRST_EPOCH.isoformat(),
        "cases": [product_case(case) for case in PRODUCT_CASES],
        "node_cases": [node_case(case) for case in NODE_CASES],
    }
    Path(output).write_text(json.dumps(fixture, indent=2) + "\n")
    json.dump(fixture["provenance"], sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
