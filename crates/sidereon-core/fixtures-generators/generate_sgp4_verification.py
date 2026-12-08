#!/usr/bin/env python3
"""Generate tests/sgp4_verification.json from Vallado's SGP4 C++.

Run through `generate_sgp4_verification.sh`, which builds python-sgp4 2.22's
copy of Vallado's C++ (2020-07-13) with `-O2 -ffp-contract=off
-fno-fast-math -include portable-math/math.h`, links and preloads the
portable libm shim (the libm crate 0.2.16), and checks that the extension
calls `portable_sin` and `portable_cos` separately rather than a fused
`sincos`. Every state and error code in the fixture is that build's output
through python-sgp4's `Satrec` wrapper, WGS72 and opsmode 'i'. States are
written as hex floats, so they hold the reference's bits.

The satellites are the 33 element sets of Vallado's verification file
`SGP4-VER.TLE`, read from the copy in the same source distribution. Each is
propagated

* at the times Vallado's verification driver prints (`tcppver.out`): 0, then
  the start/stop/step grid on the element set's second line, and the stop
  time where the last step passes it, ending at the first error, as
  python-sgp4's own `generate_satellite_output` walks it,
* at 0, 120, 360, 720, 1080 and 1440 minutes, and
* far from epoch (`far_times`): 1e7 to 1e8 minutes either way for every
  satellite, and for the orbits without a resonance integrator also 1e9
  minutes up to the largest finite double. A resonant orbit steps its
  integrator 720 minutes at a time, about 1.4e6 steps per 1e9 minutes, so
  those times are left out, and so is every time past 2^63 minutes, where
  the integrator never ends.

Every time is propagated from a freshly initialised record, and the error
code the C++ returns is recorded with it. Where it returns code 0 with a
non-finite state, the row is marked `non_finite`. The wrapper does not
expose `irez` or `isimp`; each set's are read from python-sgp4's pure-Python
model, which only chooses the far times and labels the set.

`drag_free_iss` is the ISS element set with B* = 0 at the far times of an
orbit without resonance and at +-1e100 minutes. `small_drag` holds the ISS
and 28350 element sets with B* replaced by small values, initialised with
`Satrec.sgp4init` from the elements `twoline2rv` reads, at 0 and 1440
minutes and at times where the highest power of the time in the drag terms
overflows (`t^4`, or `t^2` for 28350's simplified drag). `iss_split_jd_tests`
are ISS states at split Julian dates, from `Satrec.sgp4(jd, fr)`.

Each row also lists, under `fp_exceptions`, the IEEE exception flags other
than inexact and underflow that the propagation raised: `invalid` where an
operation produced a NaN, `overflow` and `divide_by_zero` where one produced
an infinity. The flags are cleared before and read after each C++ call.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import sgp4
from sgp4 import vallado_cpp
from sgp4.api import WGS72, Satrec, accelerated
from sgp4.model import Satrec as PureSatrec

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tests" / "sgp4_verification.json"
SHIM_SOURCE = HERE / "portable-math" / "math.rs"
SOURCE_SHA256 = {
    "extension/SGP4.cpp": "3374ec9c642aafea9f87764da19ea03afc4570288b85626d87813687223b2eab",
    "extension/SGP4.h": "2a5ec44e059a52b3173d78d9a28bda8142b4f6497c1eb16febc2cea4b5006b0c",
    "extension/wrapper.cpp": "aff502ac0be545a53a8a460cddd33ec1ac50af3e24e2c2198b72290a84daba21",
}
FAR_TIMES = [1.0e7 + 1.0, -(1.0e7 + 1.0), 2.0e7, 1.0e8, -1.0e8]
FAR_TIMES_WITHOUT_RESONANCE = [
    1.0e9,
    -1.0e9,
    1.0e10,
    1.0e12,
    1.0e15,
    2.0**63,
    1.0e19,
    1.0e100,
    1.0e300,
    -1.0e300,
    sys.float_info.max,
    -sys.float_info.max,
]
FIXED_GRID = [0.0, 120.0, 360.0, 720.0, 1080.0, 1440.0]
LABELS = ["px", "py", "pz", "vx", "vy", "vz"]
ISS_LINE1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993"
ISS_LINE2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"
DRAG_FREE_ISS_LINE1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  00000-0 0  9999"
DRAG_FREE_ISS_TIMES = FAR_TIMES + FAR_TIMES_WITHOUT_RESONANCE + [-1.0e100]
SIMPLIFIED_DRAG_LINE1 = "1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894"
SIMPLIFIED_DRAG_LINE2 = "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490"
SMALL_DRAG_CHECK_TIMES = [0.0, 1440.0]
# (line1, line2, B*, times where the drag powers overflow)
SMALL_DRAG_SETS = [
    (ISS_LINE1, ISS_LINE2, 1.0e-77, [1.0e78, -1.0e78, 1.0e80, -1.0e80]),
    (ISS_LINE1, ISS_LINE2, 1.0e-100, [1.0e80, 1.0e100, -1.0e100]),
    (ISS_LINE1, ISS_LINE2, -1.0e-100, [1.0e100]),
    (ISS_LINE1, ISS_LINE2, 1.0e-105, [1.0e100, -1.0e100]),
    (ISS_LINE1, ISS_LINE2, 8.0e-159, [1.3e154, -1.3e154]),
    (ISS_LINE1, ISS_LINE2, 1.0e-170, [1.0e160, -1.0e160]),
    (ISS_LINE1, ISS_LINE2, 1.41e-305, [-sys.float_info.max]),
    (ISS_LINE1, ISS_LINE2, 1.0e-304, [-sys.float_info.max]),
    (SIMPLIFIED_DRAG_LINE1, SIMPLIFIED_DRAG_LINE2, 1.0e-170, [1.0e160, -1.0e160]),
]
ISS_SPLITS = [
    ("2018-07-04T00:00:00", 2458303.0, 0.5),
    ("2018-07-04T00:30:00", 2458303.0, 0.520833333333),
    ("2018-07-04T01:00:00", 2458303.0, 0.541666666667),
    ("2018-07-05T00:00:00", 2458304.0, 0.5),
]

# <fenv.h> exception bits: aarch64 and arm64 macOS, then x86-64.
FE_BITS = {
    ("aarch64", "arm64"): {"invalid": 0x01, "divide_by_zero": 0x02, "overflow": 0x04},
    ("x86_64", "AMD64"): {"invalid": 0x01, "divide_by_zero": 0x04, "overflow": 0x08},
}
FE_ALL_EXCEPT = {("aarch64", "arm64"): 0x1F, ("x86_64", "AMD64"): 0x3D}


class FloatingPointFlags:
    """Clear and read the IEEE exception flags around a C++ call."""

    def __init__(self):
        machine = platform.machine()
        key = next(k for k in FE_BITS if machine in k)
        self.bits = FE_BITS[key]
        self.all = FE_ALL_EXCEPT[key]
        self.libm = ctypes.CDLL(ctypes.util.find_library("m"))
        self.libm.feclearexcept.argtypes = [ctypes.c_int]
        self.libm.fetestexcept.argtypes = [ctypes.c_int]

    def run(self, call):
        self.libm.feclearexcept(self.all)
        result = call()
        raised = self.libm.fetestexcept(self.all)
        return result, [name for name, bit in self.bits.items() if raised & bit]


FLAGS = FloatingPointFlags()


def hexf(x: float) -> str:
    return float.hex(x)


def source_dir() -> Path:
    return Path(os.environ["SGP4_SOURCE_DIR"])


def verification_sets():
    """(line1, line2, (start, stop, step)) from the source's SGP4-VER.TLE."""
    path = source_dir() / "sgp4" / "SGP4-VER.TLE"
    lines = iter(path.read_text(encoding="ascii").replace("\r", "").splitlines())
    for line1 in lines:
        if not line1.startswith("1"):
            continue
        line2 = next(lines)
        grid = tuple(float(field) for field in line2[69:].split())
        yield line1[:69], line2[:69], grid


def driver_times(grid, reference: Satrec) -> list[float]:
    """The times python-sgp4's tcppver driver visits, ending at its first error.

    Like `generate_satellite_output` in python-sgp4's `sgp4/tests.py`
    ("do not miss last line!"), this also visits the stop time when the
    steps pass it without landing on it; `tcppver.out` prints those rows.
    """
    times = [0.0]
    error, r, _ = reference.sgp4_tsince(0.0)
    if all(math.isnan(c) for c in r):
        return times
    start, stop, step = grid
    tsince = start
    while tsince <= stop:
        if tsince == start == 0.0:
            tsince += step
            continue
        times.append(tsince)
        error, _, _ = reference.sgp4_tsince(tsince)
        if error != 0:
            return times
        tsince += step
    if tsince - stop < step - 1e-6:
        times.append(stop)
    return times


def record(out: dict, error: int, r, v, flags) -> dict:
    if error != 0:
        out["error"] = error
    else:
        state_vector = list(r) + list(v)
        for label, value in zip(LABELS, state_vector):
            out[label] = hexf(value)
        if not all(math.isfinite(x) for x in state_vector):
            out["non_finite"] = True
    if flags:
        out["fp_exceptions"] = flags
    return out


def state(lines, tsince: float) -> dict:
    reference = Satrec.twoline2rv(*lines, WGS72)
    (error, r, v), flags = FLAGS.run(lambda: reference.sgp4_tsince(tsince))
    return record({"tsince": tsince}, error, r, v, flags)


def small_drag_state(lines, bstar: float, tsince: float) -> dict:
    """A state of the element set `twoline2rv` reads, with B* replaced."""
    tle = Satrec.twoline2rv(*lines, WGS72)
    reference = Satrec()
    reference.sgp4init(
        WGS72,
        "i",
        tle.satnum,
        tle.jdsatepoch + tle.jdsatepochF - 2433281.5,
        bstar,
        tle.ndot,
        tle.nddot,
        tle.ecco,
        tle.argpo,
        tle.inclo,
        tle.mo,
        tle.no_kozai,
        tle.nodeo,
    )
    (error, r, v), flags = FLAGS.run(lambda: reference.sgp4_tsince(tsince))
    return record({"tsince": tsince}, error, r, v, flags)


def far_order(times):
    return sorted(times, key=lambda t: (t < 0.0, abs(t)))


def element_record(reference: Satrec) -> dict:
    return {
        "jdsatepoch": hexf(reference.jdsatepoch),
        "jdsatepochF": hexf(reference.jdsatepochF),
        "bstar": hexf(reference.bstar),
        "ndot": hexf(reference.ndot),
        "nddot": hexf(reference.nddot),
        "ecco": hexf(reference.ecco),
        "argpo": hexf(reference.argpo),
        "inclo": hexf(reference.inclo),
        "mo": hexf(reference.mo),
        "no_kozai": hexf(reference.no_kozai),
        "nodeo": hexf(reference.nodeo),
    }


def require_preloaded_shim() -> None:
    if getattr(ctypes.CDLL(None), "portable_math_flush_counts", None) is None:
        raise SystemExit("the portable libm shim is not preloaded")


def provenance() -> dict:
    if sgp4.__version__ != "2.22" or not accelerated:
        raise SystemExit("needs python-sgp4 2.22 with its compiled extension")
    require_preloaded_shim()
    extension = Path(os.environ["SGP4_EXTENSION"]).resolve()
    if Path(vallado_cpp.__file__).resolve() != extension:
        raise SystemExit(f"loaded {vallado_cpp.__file__}, not the build at {extension}")
    sources = {}
    for name, expected in SOURCE_SHA256.items():
        actual = hashlib.sha256((source_dir() / name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} SHA-256 {actual}, expected {expected}")
        sources[name] = actual
    return {
        "reference": "Vallado SGP4 C++ 2020-07-13 as shipped in python-sgp4 2.22, "
        "through its Satrec wrapper: twoline2rv, sgp4_tsince, sgp4(jd, fr)",
        "sgp4_version": sgp4.__version__,
        "sgp4_sdist": "sgp4-2.22.tar.gz from PyPI",
        "sgp4_sdist_sha256": os.environ["SGP4_SDIST_SHA256"],
        "source_sha256": sources,
        "compiler": os.environ["SGP4_CXX_VERSION"],
        "build_flags": os.environ["SGP4_CXX_FLAGS"],
        "sin_cos": "separate portable_sin and portable_cos calls: the shim header maps sin and cos "
        "to external functions the compiler does not treat as builtins, so it cannot fuse them "
        "into sincos; the build checks the extension imports both and no sin, cos or sincos",
        "extension_math_imports": os.environ["SGP4_EXTENSION_IMPORTS"].split(),
        "portable_math_shim": {
            "crate": "geometry-oracle-math",
            "libm_version": "0.2.16",
            "linked_and_preloaded": True,
            "source_sha256": hashlib.sha256(SHIM_SOURCE.read_bytes()).hexdigest(),
        },
        "platform": f"{platform.system()} {platform.machine()}, "
        f"{platform.python_implementation()} {platform.python_version()}",
        "gravity": "WGS72",
        "opsmode": "i",
        "generator": "fixtures-generators/generate_sgp4_verification.sh",
    }


def main() -> None:
    header = provenance()

    satellites = []
    for line1, line2, grid in verification_sets():
        reference = Satrec.twoline2rv(line1, line2, WGS72)
        times = driver_times(grid, reference)
        for t in FIXED_GRID:
            if t not in times:
                times.append(t)
        pure = PureSatrec.twoline2rv(line1, line2, WGS72)
        resonant = pure.irez != 0
        far_times = FAR_TIMES + ([] if resonant else FAR_TIMES_WITHOUT_RESONANCE)
        satellites.append(
            {
                "line1": line1,
                "line2": line2,
                "norad": line1[2:7],
                "verification_grid": list(grid),
                **element_record(reference),
                "irez": pure.irez,
                "method": reference.method,
                "isimp": pure.isimp,
                "propagations": [state((line1, line2), t) for t in times],
                "resonant": resonant,
                "far_times": [state((line1, line2), t) for t in far_order(far_times)],
            }
        )
        print(line1[2:7], "done", file=sys.stderr, flush=True)

    iss_states = []
    for label, jd, fr in ISS_SPLITS:
        iss = Satrec.twoline2rv(ISS_LINE1, ISS_LINE2, WGS72)
        (error, r, v), flags = FLAGS.run(lambda: iss.sgp4(jd, fr))
        row = {"label": label, "jd_whole": jd, "jd_fraction": fr}
        iss_states.append(record(row, error, r, v, flags))

    drag_free_states = [
        state((DRAG_FREE_ISS_LINE1, ISS_LINE2), t) for t in far_order(DRAG_FREE_ISS_TIMES)
    ]

    small_drag = []
    for line1, line2, bstar, times in SMALL_DRAG_SETS:
        small_drag.append(
            {
                "line1": line1,
                "line2": line2,
                "bstar": hexf(bstar),
                "propagations": [
                    small_drag_state((line1, line2), bstar, t)
                    for t in SMALL_DRAG_CHECK_TIMES + times
                ],
            }
        )
    small_drag_states = [p for s in small_drag for p in s["propagations"]]

    fixture = {
        **header,
        "num_satellites": len(satellites),
        "satellites": satellites,
        "iss_split_jd_tests": iss_states,
        "drag_free_iss": {
            "line1": DRAG_FREE_ISS_LINE1,
            "line2": ISS_LINE2,
            "far_times": drag_free_states,
        },
        "small_drag": small_drag,
    }
    OUT.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    rows = [p for s in satellites for p in s["propagations"]]
    far = [p for s in satellites for p in s["far_times"]]
    for name, group in (
        ("verification", rows),
        ("far", far),
        ("split JD", iss_states),
        ("drag-free", drag_free_states),
        ("small drag", small_drag_states),
    ):
        errors = sum(1 for p in group if "error" in p)
        non_finite = sum(1 for p in group if p.get("non_finite"))
        flagged = sum(1 for p in group if "fp_exceptions" in p and "error" not in p)
        print(
            f"{name}: {len(group)} rows, {errors} error codes, {non_finite} non-finite, "
            f"{flagged} error-free rows raising invalid, overflow or divide-by-zero",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
