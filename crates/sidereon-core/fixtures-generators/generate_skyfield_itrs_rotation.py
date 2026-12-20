"""Skyfield 1.54 GCRS-to-ITRS rotation matrices across 1972-2100 and leap seconds.

Run through ``generate_skyfield_events.sh <SGP4 2.22 source> itrs_rotation``,
which builds the portable libm shim and loads NumPy's Netlib backend, and
redirect the output to ``tests/fixtures/skyfield_itrs_rotation.json``.

Every matrix entry is the bit pattern of a binary64, as 16 hex digits.
"""

import datetime
import json

import numpy as np
import skyfield
from skyfield.framelib import itrs

import skyfield_reference
from statistics_arithmetic import bits, portable_math_provenance

ANCHOR_EPOCHS = [
    (1972, 1, 1, 0, 0, 0.0),
    (1985, 7, 1, 6, 15, 30.25),
    (1999, 12, 31, 23, 59, 59.5),
    (2000, 1, 1, 12, 0, 0.0),
    (2016, 12, 31, 23, 59, 60.5),
    (2020, 2, 29, 18, 45, 12.125),
    (2024, 9, 15, 3, 22, 44.75),
    (2026, 12, 31, 23, 59, 59.0),
    (2035, 6, 1, 12, 0, 0.0),
    (2100, 1, 1, 0, 0, 0.0),
]

LEAP_SECOND_EVES = [
    (1972, 6, 30),
    (1972, 12, 31),
    (1979, 12, 31),
    (1987, 12, 31),
    (1990, 12, 31),
    (1998, 12, 31),
    (2005, 12, 31),
    (2008, 12, 31),
    (2012, 6, 30),
    (2015, 6, 30),
    (2016, 12, 31),
]


def sample_epochs():
    epochs = list(ANCHOR_EPOCHS)
    start = datetime.date(1972, 1, 1)
    end = datetime.date(2100, 1, 1)
    total_days = (end - start).days
    for k in range(260):
        day = start + datetime.timedelta(days=(k * total_days) // 259)
        hour = (k * 7) % 24
        minute = (k * 13) % 60
        second = ((k * 19) % 60) + (k % 8) * 0.125
        epochs.append((day.year, day.month, day.day, hour, minute, second))
    for year, month, day in LEAP_SECOND_EVES:
        next_day = datetime.date(year, month, day) + datetime.timedelta(days=1)
        epochs.extend([
            (year, month, day, 23, 59, 59.5),
            (year, month, day, 23, 59, 60.0),
            (year, month, day, 23, 59, 60.5),
            (next_day.year, next_day.month, next_day.day, 0, 0, 0.0),
            (next_day.year, next_day.month, next_day.day, 0, 0, 0.5),
        ])
    return list(dict.fromkeys(epochs))


def main():
    assert skyfield.__version__ == "1.54"
    blas = skyfield_reference.blas_provenance()
    skyfield_reference.configure()
    ts = skyfield_reference.timescale()

    rows = []
    for year, month, day, hour, minute, second in sample_epochs():
        t = ts.utc(year, month, day, hour, minute, second)
        rotation = itrs.rotation_at(t)
        rows.append({
            "utc": [year, month, day, hour, minute, bits(second)],
            "itrs": [
                [bits(float(rotation[i, j])) for j in range(3)]
                for i in range(3)
            ],
        })

    provenance = portable_math_provenance()
    if not provenance["libc"].strip():
        del provenance["libc"]
    header = {
        "skyfield": skyfield.__version__,
        "numpy": np.__version__,
        "blas": blas,
        **provenance,
    }
    lines = ["{"]
    for key, value in header.items():
        lines.append(f"  {json.dumps(key)}: {json.dumps(value)},")
    lines.append('  "epochs": [')
    for idx, row in enumerate(rows):
        comma = "," if idx + 1 < len(rows) else ""
        lines.append(f"    {json.dumps(row)}{comma}")
    lines.append("  ]")
    lines.append("}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
