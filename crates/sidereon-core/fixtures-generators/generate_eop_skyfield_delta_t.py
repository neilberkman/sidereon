#!/usr/bin/env python3
"""Generate Skyfield 1.54 delta-T / UT1 / GMST reference values for loaded EOP excerpts.

Requires Linux with Skyfield 1.54, NumPy backed by Netlib reference BLAS/LAPACK
(`FLEXIBLAS=netlib`), and the portable libm preload documented in
`astrodynamics/delta_t.py`.
"""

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


def netlib_provenance() -> dict:
    if os.environ.get("FLEXIBLAS") != "netlib":
        raise RuntimeError("the Netlib backend is required")
    loaded = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/"):
            path = Path(fields[5])
            if any(
                name in path.name
                for name in ("libflexiblas", "libopenblas", "liblapack", "libblas")
            ):
                loaded.add(path)
    artifacts = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in loaded
    }
    if len(loaded) != len(artifacts) or artifacts != NETLIB_ARTIFACTS:
        raise RuntimeError(f"unexpected BLAS/LAPACK artifacts: {artifacts}")
    return {"artifacts_sha256": dict(sorted(artifacts.items()))}


def load_finals_ut1(path: Path, prefer_bulletin_b: bool = True) -> tuple[np.ndarray, np.ndarray]:
    mjds = []
    dut1s = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        mjd = float(line[7:15].strip())
        ut1_b = line[154:165].strip() if len(line) >= 165 else ""
        ut1_a = line[58:68].strip() if len(line) >= 68 else ""
        val = ut1_b if (prefer_bulletin_b and ut1_b) else ut1_a
        if val:
            mjds.append(mjd)
            dut1s.append(float(val))
    return np.asarray(mjds, dtype=np.float64), np.asarray(dut1s, dtype=np.float64)


def arrays_from_excerpt(root: Path, mjd: np.ndarray, dut1: np.ndarray) -> tuple:
    """Skyfield's arrays for the excerpt's rows.

    `build_timescale_arrays` counts leap seconds from the file's first row, taking it for
    1973-01-02, where `finals2000A.all` starts. The excerpt starts later, so the embedded
    table's earlier rows go in front of it and come out again afterwards.
    """
    table = (root / "src/astro/data/iers.rs").read_text()
    rows = re.findall(r"mjd: (\d+),\s*ut1_utc: ([-.\d]+),", table)
    earlier = np.array([row for row in rows if float(row[0]) < mjd[0]], dtype=np.float64)
    if earlier[0, 0] != 41684.0:
        raise RuntimeError("the embedded table must start on 1973-01-02")
    tt, delta_t, leap_dates, leap_offsets = build_timescale_arrays(
        np.concatenate([earlier[:, 0], mjd]), np.concatenate([earlier[:, 1], dut1])
    )
    return tt[len(earlier):], delta_t[len(earlier):], leap_dates, leap_offsets


def main() -> None:
    if skyfield.__version__ != "1.54":
        raise RuntimeError("Skyfield 1.54 is required")
    netlib = netlib_provenance()

    root = Path(__file__).resolve().parents[1]
    eop_dir = root / "tests/fixtures/eop"
    finals_path = eop_dir / "finals2000A_all_excerpt.txt"
    mjd, dut1 = load_finals_ut1(finals_path, prefer_bulletin_b=True)
    tt, delta_t, leap_dates, leap_offsets = arrays_from_excerpt(root, mjd, dut1)
    curve = build_delta_t((tt, delta_t))
    ts = Timescale(curve, leap_dates, leap_offsets)

    epochs = [
        (2016, 12, 31, 12, 0, 0.0),
        (2016, 12, 31, 23, 59, 60.5),
        (2017, 1, 1, 0, 0, 0.0),
        (2017, 1, 1, 12, 0, 0.0),
        (2026, 12, 16, 12, 0, 0.0),
        (2026, 12, 17, 12, 0, 0.0),
        (2027, 7, 4, 12, 0, 0.0),
    ]
    cases = []
    for cal in epochs:
        t = ts.utc(*cal)
        cases.append(
            {
                "utc": list(cal),
                "tt_bits": bits(t.tt),
                "delta_t_bits": bits(t.delta_t),
                "ut1_fraction_bits": bits(t.ut1_fraction),
                "ut1_bits": bits(t.ut1),
                "gmst_hours_bits": bits(t.gmst),
            }
        )

    print(
        json.dumps(
            {
                "source": f"Skyfield {skyfield.__version__} on finals2000A_all_excerpt.txt",
                "file_sha256": hashlib.sha256(finals_path.read_bytes()).hexdigest(),
                "numpy_version": np.__version__,
                "flexiblas": os.environ["FLEXIBLAS"],
                "netlib": netlib,
                **portable_math_provenance(),
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
