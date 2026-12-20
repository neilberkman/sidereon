#!/usr/bin/env python3
"""Evaluate ERFA 2.0.1 Julian dates in TT for UTC labels.

For each label the driver erfa_tt.c calls

    eraDtf2d("UTC", iy, im, id, ihr, imn, sec, &utc1, &utc2)
    eraUtctai(utc1, utc2, &tai1, &tai2)
    eraTaitt(tai1, tai2, &tt1, &tt2)

and sums the two TT parts once, jd_tt = tt1 + tt2, in binary64. It is built
with the ERFA 2.0.1 sources exactly as generate_erfa_utc.py builds them
(`-O2 -ffp-contract=off -fno-fast-math`, the portable libm shim) and prints
tests/fixtures/erfa_tt.json:

    python3 generate_erfa_tt.py --erfa-source <ERFA 2.0.1>/src \\
        --portable-math <libgeometry_oracle_math.a> > ../tests/fixtures/erfa_tt.json

Every value in the fixture is the bit pattern of a binary64, as 16 hex digits.
"""

import argparse
import datetime
import json
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math"]
ERFA_ROUTINES = "cal2jd dat dtf2d erfadatextra jd2cal taitt utctai".split()
CALLS = [
    'eraDtf2d("UTC", iy, im, id, ihr, imn, sec, &utc1, &utc2)',
    "eraUtctai(utc1, utc2, &tai1, &tai2)",
    "eraTaitt(tai1, tai2, &tt1, &tt2)",
    "jd_tt = tt1 + tt2",
]
PRE_1972_SEGMENT_STARTS = [
    (1960, 1, 1),
    (1961, 1, 1),
    (1961, 8, 1),
    (1962, 1, 1),
    (1963, 11, 1),
    (1964, 1, 1),
    (1964, 4, 1),
    (1964, 9, 1),
    (1965, 1, 1),
    (1965, 3, 1),
    (1965, 7, 1),
    (1965, 9, 1),
    (1966, 1, 1),
    (1968, 2, 1),
    (1972, 1, 1),
]


def utc_labels():
    # J2000 noon plus a pre-1972 grid covering every rubber-second segment
    # start, mid-segment days, and both sides of every positive and negative
    # TAI-UTC step.
    labels = [(2000, 1, 1, 12, 0, 0.0)]
    for idx, (year, month, day) in enumerate(PRE_1972_SEGMENT_STARTS):
        date = datetime.date(year, month, day)
        for hour, minute, second in [
            (0, 0, 0.0),
            (0, 0, 0.001),
            (0, 0, 1.5),
            (6, 15, 30.25),
            (12, 0, 0.0),
            (18, 45, 12.125),
            (23, 59, 59.0),
            (23, 59, 59.875),
        ]:
            labels.append((year, month, day, hour, minute, second))
        if idx > 0:
            prev = date - datetime.timedelta(days=1)
            for hour, minute, second in [
                (0, 0, 0.0),
                (12, 0, 0.0),
                (23, 59, 59.0),
                (23, 59, 59.5),
            ]:
                labels.append((prev.year, prev.month, prev.day, hour, minute, second))
            prev_ymd = (prev.year, prev.month, prev.day)
            if prev_ymd == (1961, 7, 31):
                for second in (59.94, 59.949999):
                    labels.append((prev.year, prev.month, prev.day, 23, 59, second))
            elif prev_ymd == (1968, 1, 31):
                for second in (59.89, 59.899999):
                    labels.append((prev.year, prev.month, prev.day, 23, 59, second))
            else:
                labels.append((prev.year, prev.month, prev.day, 23, 59, 59.999))
                if prev_ymd == (1960, 12, 31):
                    labels.append((1960, 12, 31, 23, 59, 60.002))
                elif prev_ymd in {
                    (1963, 10, 31),
                    (1964, 3, 31),
                    (1964, 8, 31),
                    (1964, 12, 31),
                    (1965, 2, 28),
                    (1965, 6, 30),
                    (1965, 8, 31),
                }:
                    labels.append((prev.year, prev.month, prev.day, 23, 59, 60.05))
                elif prev_ymd == (1971, 12, 31):
                    labels.append((1971, 12, 31, 23, 59, 60.05))
                    labels.append((1971, 12, 31, 23, 59, 60.107))
        if idx + 1 < len(PRE_1972_SEGMENT_STARTS):
            nxt = datetime.date(*PRE_1972_SEGMENT_STARTS[idx + 1])
            mid = date + (nxt - date) // 2
            for hour, minute, second in [
                (0, 0, 0.0),
                (5, 30, 15.125),
                (12, 0, 0.5),
                (23, 59, 59.75),
            ]:
                labels.append((mid.year, mid.month, mid.day, hour, minute, second))
    return list(dict.fromkeys(labels))


LABELS = utc_labels()


def bits(value):
    return struct.pack(">d", value).hex()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erfa-source", type=Path, required=True)
    parser.add_argument("--portable-math", type=Path, required=True)
    args = parser.parse_args()
    lines = [f"{y} {m} {d} {hr} {mn} {sec.hex()}" for y, m, d, hr, mn, sec in LABELS]
    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "erfa_tt"
        subprocess.run(
            ["cc", *FLAGS, "-include", HERE / "erfa_math.h", "-I", args.erfa_source,
             "-o", executable, HERE / "erfa_tt.c",
             *(args.erfa_source / f"{name}.c" for name in ERFA_ROUTINES),
             args.portable_math, "-lm"],
            check=True,
        )
        rows = subprocess.check_output(
            [executable], input="\n".join(lines) + "\n", text=True
        ).splitlines()
        compiler = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
    assert len(rows) == len(LABELS)
    instants = []
    for (y, m, d, hr, mn, sec), row in zip(LABELS, rows):
        fields = row.split()
        statuses = [int(fields[i]) for i in (0, 3, 6)]
        assert statuses == [0, 0, 0], row
        utc1, utc2, tai1, tai2, tt1, tt2, jd_tt = (
            float.fromhex(fields[i]) for i in (1, 2, 4, 5, 7, 8, 9)
        )
        assert jd_tt == tt1 + tt2, row
        instants.append([
            [y, m, d, hr, mn, bits(sec)],
            *(bits(v) for v in (utc1, utc2, tai1, tai2, tt1, tt2, jd_tt)),
        ])
    provenance = {
        "erfa": "2.0.1",
        "routines": ERFA_ROUTINES,
        "calls": CALLS,
        "compiler": compiler,
        "compiler_flags": FLAGS,
        "libm": "0.2.16",
    }
    fields = ["utc_label", "utc1", "utc2", "tai1", "tai2", "tt1", "tt2", "jd_tt"]
    print("{\n"
          + f'  "provenance": {json.dumps(provenance)},\n'
          + f'  "fields": {json.dumps(fields)},\n'
          + '  "instants": [\n'
          + ",\n".join(f"    {json.dumps(r)}" for r in instants)
          + "\n  ]\n}")


if __name__ == "__main__":
    main()
