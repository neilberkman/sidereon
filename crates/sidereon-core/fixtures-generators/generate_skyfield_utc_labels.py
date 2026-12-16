"""Skyfield 1.54 split TT, TDB and UT1 for UTC labels at leap seconds.

Run through generate_skyfield_utc_labels.sh, which preloads the portable libm
shim and selects the FlexiBLAS Netlib backend as generate_skyfield_events.sh
does, and prints tests/fixtures/skyfield_utc_labels.json:

    PYTHON=<interpreter> bash generate_skyfield_utc_labels.sh \\
        > ../tests/fixtures/skyfield_utc_labels.json

`embedded` evaluates `Timescale.utc` with the UT1 rows of
src/astro/data/iers.rs and Skyfield's bundled leap-second table, the tables
the crate embeds. `future_step` appends a +1 s step in TAI-UTC at MJD 61041
(2026-01-01) to that leap-second table and gives TT and TDB only: Skyfield
builds its delta-T rows from the UT1 table, which has no step there. Every
value is the bit pattern of a binary64, as 16 hex digits.
"""

import json

import numpy as np
import skyfield

import skyfield_reference
from skyfield.timelib import Timescale
from statistics_arithmetic import bits, portable_math_provenance

STEP_MJD = 61041
STEP_TAI_MINUS_UTC = 38.0
EMBEDDED_LABELS = [
    (2016, 12, 31, 23, 59, 60.5),
    (2017, 1, 1, 0, 0, 0.0),
    (2026, 5, 13, 0, 0, 0.02),
]
FUTURE_STEP_LABELS = [
    (2025, 12, 31, 23, 59, 59.5),
    (2025, 12, 31, 23, 59, 60.5),
    (2026, 1, 1, 0, 0, 0.0),
    (2026, 1, 2, 0, 0, 0.0),
]


def row(ts, label, ut1):
    y, m, d, hour, minute, second = label
    t = ts.utc(y, m, d, hour, minute, second)
    out = {
        "utc": [y, m, d, hour, minute, bits(second)],
        "jd_whole": bits(float(t.whole)),
        "tt_fraction": bits(float(t.tt_fraction)),
        "tdb_fraction": bits(float(t.tdb_fraction)),
    }
    if ut1:
        out["ut1_fraction"] = bits(float(t.ut1_fraction))
    return out


def main():
    assert skyfield.__version__ == "1.54"
    blas = skyfield_reference.blas_provenance()
    skyfield_reference.configure()
    embedded = skyfield_reference.timescale()
    assert embedded.leap_offsets[-1] == STEP_TAI_MINUS_UTC - 1.0
    stepped = Timescale(
        embedded.delta_t_table,
        np.append(embedded.leap_dates, 2400000.5 + STEP_MJD),
        np.append(embedded.leap_offsets, STEP_TAI_MINUS_UTC),
    )
    embedded_rows = [row(embedded, label, True) for label in EMBEDDED_LABELS]
    future_step_rows = [row(stepped, label, False) for label in FUTURE_STEP_LABELS]
    provenance = portable_math_provenance()
    if not provenance["libc"].strip():
        del provenance["libc"]
    document = {
        "skyfield": skyfield.__version__,
        "numpy": np.__version__,
        "blas": blas,
        **provenance,
        "step": {"mjd": STEP_MJD, "tai_minus_utc": bits(STEP_TAI_MINUS_UTC)},
        "embedded": embedded_rows,
        "future_step": future_step_rows,
    }
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
