import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import skyfield
from skyfield.data.iers import build_timescale_arrays
from skyfield.timelib import Timescale, build_delta_t

from statistics_arithmetic import bits, portable_math_provenance


NETLIB_ARTIFACTS = {
    "libflexiblas.so.3.5": "41682f8394f1fd0d0c4c78d8fcdd88812d5a9fbfe0c4a7bdac9d0b46a1e4b5de",
    "libflexiblas_netlib.so": "f6b2c7f1a590954765e2a8370b92caeacd14567a5c57c864d26ce4f10e029c0f",
    "libflexiblas_fallback_lapack.so": "8f602c69324db52a84313e6fdfe485e98d7e429a7609acff850b75ca07aa3716",
}


def netlib_provenance():
    if os.environ.get("FLEXIBLAS") != "netlib":
        raise RuntimeError("the Netlib backend is required")
    loaded = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/"):
            path = Path(fields[5])
            if any(name in path.name for name in ("libflexiblas", "libopenblas", "liblapack", "libblas")):
                loaded.add(path)
    artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in loaded}
    if len(loaded) != len(artifacts) or artifacts != NETLIB_ARTIFACTS:
        raise RuntimeError(f"unexpected BLAS/LAPACK artifacts: {artifacts}")
    return {"artifacts_sha256": dict(sorted(artifacts.items()))}


if skyfield.__version__ != "1.54":
    raise RuntimeError("Skyfield 1.54 is required")
netlib = netlib_provenance()

root = Path(__file__).resolve().parents[2]
iers = (root / "src/astro/data/iers.rs").read_text()
rows = re.findall(r"mjd: (\d+),\s+ut1_utc: ([^,]+),", iers)
mjd, dut1 = np.asarray(rows, dtype=np.float64).T
tt, delta_t, leap_dates, leap_offsets = build_timescale_arrays(mjd, dut1)
curve = build_delta_t((tt, delta_t))
ts = Timescale(curve, leap_dates, leap_offsets)

utc = [
    (1972, 1, 1, 23, 59, 59.5),
    (1972, 12, 1, 0, 0, 0.0),
    (1972, 12, 31, 23, 59, 60.5),
    (1973, 1, 1, 23, 59, 59.5),
    (2027, 7, 4, 0, 0, 0.5),
    (2100, 1, 1, 0, 0, 0.0),
    (2200, 12, 31, 15, 43, 17.25),
    (2799, 12, 31, 0, 0, 0.0),
    (2800, 1, 2, 0, 0, 0.0),
    (3000, 1, 1, 0, 0, 0.0),
]
cases = []
for calendar in utc:
    time = ts.utc(*calendar)
    assert time.tt < tt[0] or time.tt > tt[-1]
    cases.append({
        "utc": calendar,
        "tt_bits": bits(time.tt),
        "delta_t_bits": bits(time.delta_t),
        "ut1_fraction_bits": bits(time.ut1_fraction),
        "ut1_bits": bits(time.ut1),
    })

long_term = []
for year in (-2200, -2000, -1620, -1570, -1520.00001, -1520, -1000, -720,
             -719.99999, -100, 0, 1600, 1800, 1900, 1950, 1952.5, 1968,
             2799.99999, 2800, 2800.00001, 2850, 3000, 3200):
    jd = float(year * 365.25 + 1721045.0)
    long_term.append({"tt_bits": bits(jd), "delta_t_bits": bits(curve(jd))})

for jd in (np.nextafter(tt[0], -np.inf), np.nextafter(tt[-1], np.inf)):
    long_term.append({"tt_bits": bits(jd), "delta_t_bits": bits(curve(jd))})

# Include both endpoints and fractional-day queries, including a leap-second
# interval whose division-first interpolation changes the result by one ULP.
table_queries = (
    tt[0], np.nextafter(tt[0], np.inf), tt[0] + 0.125, 2442048.0031097317,
    tt[-1] - 0.375, np.nextafter(tt[-1], -np.inf), tt[-1],
)
in_table = [{"tt_bits": bits(jd), "delta_t_bits": bits(curve(jd))} for jd in table_queries]

caller_tt = np.array([ts.utc(2023, 2, day).tt for day in (25, 26)])
caller = build_delta_t((caller_tt, np.array([69.194, 69.204])))
caller_query = caller_tt[-1] + 30.0

print(json.dumps({
    "source": f"Skyfield {skyfield.__version__} build_delta_t, IERS finals2000A.all",
    "numpy_version": np.__version__,
    "flexiblas": os.environ["FLEXIBLAS"],
    "netlib": netlib,
    **portable_math_provenance(),
    "utc": cases,
    "tt": long_term,
    "in_table": in_table,
    "caller": {"tt_bits": bits(caller_query), "delta_t_bits": bits(caller(caller_query))},
}, indent=2))
