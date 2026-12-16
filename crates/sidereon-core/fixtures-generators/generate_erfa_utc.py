#!/usr/bin/env python3
"""Evaluate ERFA 2.0.1 eraDat, eraUtctai, eraTaiutc and eraDtf2d on a 1960-1972
UTC grid.

The driver erfa_utc.c is built with the ERFA 2.0.1 sources exactly as
generate_iau2006_ut1_tie.py builds them (`-ffp-contract=off`, the portable
libm shim) and prints tests/fixtures/erfa_utc.json:

    python3 generate_erfa_utc.py --erfa-source <ERFA 2.0.1>/src \\
        --portable-math <libgeometry_oracle_math.a> > ../tests/fixtures/erfa_utc.json

The grid covers every eraDat segment start from 1960-01-01 to 1972-01-01, the
day before each start, and days inside segments, at exact day fractions, the
fractions of UTC labels on an 86400 s day, and fractions next to 1. The
two-part conversions also take a part of 0.5 - 2^-54 beside each midnight, in
both orders and with both signs, where ERFA_DNINT rounds the part to day 0;
those rows add the days either side of the 2016 leap second. UTC a few
nanoseconds after 1960-01-01 0h goes to TAI through eraUtctai and back through
eraTaiutc, whose first correction can leave a guess on 1959-12-31. For every day from
1960-01-01 to 1972-12-31 the driver finds the second at which eraDtf2d starts
to flag a 23:59 label (status +2); the fixture lists the days where that
second is not 60. The future_step section repeats that search and eraDat for the
days around 2026-01-01 with the built-in table, then with the table extended by
eraSetLeapSeconds to a +1 s step in TAI-UTC on 2026-01-01 (MJD 61041). The
future_negative_step section repeats them for the days around 2026-07-01 with
that table extended again, by a -1 s step back to 37 s on 2026-07-01 (MJD
61222). Every value in the fixture is the bit pattern of a binary64, as 16 hex
digits.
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
ERFA_ROUTINES = "cal2jd dat dtf2d erfadatextra jd2cal taiutc utctai".split()
MJD_ORIGIN = 2400000.5

SEGMENT_STARTS = [
    (1960, 1, 1), (1961, 1, 1), (1961, 8, 1), (1962, 1, 1), (1963, 11, 1),
    (1964, 1, 1), (1964, 4, 1), (1964, 9, 1), (1965, 1, 1), (1965, 3, 1),
    (1965, 7, 1), (1965, 9, 1), (1966, 1, 1), (1968, 2, 1), (1972, 1, 1),
]
INSIDE_SEGMENTS = [
    (1960, 6, 15), (1962, 7, 4), (1967, 3, 15), (1969, 6, 1), (1970, 1, 1),
    (1971, 1, 1), (1972, 6, 30),
]
DAY_FRACTIONS = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0 - 2.0**-31, 1.0]
LABELS = [(0, 0, 1.0), (12, 0, 0.5), (23, 59, 59.0), (23, 59, 59.5), (23, 59, 59.875)]
NEAR_ONE = [1.0 - 2.0**-52, 1.0 - 2.0**-53]
PRE_UTC_DAYS = [(1958, 1, 1), (1959, 12, 31)]
# 0.5 - 2^-54, the largest double below one half.
HALF_BELOW = 0.5 - 2.0**-54
DNINT_EXTRA_DAYS = [(2016, 12, 31), (2017, 1, 1)]
DAY_END_SCAN = [(1960, 1, 1), (1972, 12, 31)]
# Nanoseconds after 1960-01-01 0h UTC.
FIRST_UTC_NANOSECONDS = [0.0, 1.0, 5.0, 10.0, 13.0, 14.0, 15.0, 20.0, 100.0]
# A step in TAI-UTC from 37 s to 38 s on 2026-01-01, MJD 61041.
FUTURE_STEP = (2026, 1, 38.0)
FUTURE_STEP_DAYS = [(2025, 12, 30), (2025, 12, 31), (2026, 1, 1)]
# A step in TAI-UTC back from 38 s to 37 s on 2026-07-01, MJD 61222, appended
# after FUTURE_STEP.
NEGATIVE_STEP = (2026, 7, 37.0)
NEGATIVE_STEP_DAYS = [(2026, 6, 29), (2026, 6, 30), (2026, 7, 1)]


def bits(value):
    return struct.pack(">d", value).hex()


def days():
    out = set(SEGMENT_STARTS + INSIDE_SEGMENTS)
    for y, m, d in SEGMENT_STARTS[1:]:
        before = datetime.date(y, m, d) - datetime.timedelta(days=1)
        out.add((before.year, before.month, before.day))
    return sorted(out)


def midnight_jd(y, m, d):
    return MJD_ORIGIN + (datetime.date(y, m, d) - datetime.date(1858, 11, 17)).days


def scan_days():
    day, last = datetime.date(*DAY_END_SCAN[0]), datetime.date(*DAY_END_SCAN[1])
    while day <= last:
        yield (day.year, day.month, day.day)
        day += datetime.timedelta(days=1)


def label_fraction(label):
    hour, minute, second = label
    return (hour * 3600 + minute * 60 + second) / 86400.0


def requests():
    dat, utc, tai = [], [], []
    for y, m, d in days():
        midnight = midnight_jd(y, m, d)
        for fd in DAY_FRACTIONS:
            dat.append(((y, m, d), fd, None))
        for label in LABELS:
            dat.append(((y, m, d), label_fraction(label), label))
        for fd in [0.0, 0.25, 0.5, 1.0 - 2.0**-31] + [label_fraction(l) for l in LABELS[2:]]:
            utc.append((midnight, fd))
        for fd in NEAR_ONE:
            utc.append((midnight, fd))
        for fd in [0.5, 0.75]:
            utc.append((fd, midnight))
            utc.append((midnight + fd, 0.0))
            utc.append((MJD_ORIGIN, midnight - MJD_ORIGIN + fd))
        for fd in [0.25, 0.5, 0.75, 1.0 - 2.0**-31]:
            tai.append((midnight, fd))
        tai.append((0.5, midnight))
    utc.append((MJD_ORIGIN + 37511, 1.0))
    # TAI around the 1972-01-01 step, where the last UTC day ends at 10 s.
    step = MJD_ORIGIN + 41317
    for seconds in [0.0, 9.0, 9.9, 10.0, 10.5]:
        tai.append((step, seconds / 86400.0))
    for y, m, d in days() + DNINT_EXTRA_DAYS:
        midnight = midnight_jd(y, m, d)
        for a, b in [(midnight, HALF_BELOW), (midnight + 1.0, -HALF_BELOW)]:
            utc.append((a, b))
            utc.append((b, a))
        tai.append((midnight, HALF_BELOW))
        tai.append((HALF_BELOW, midnight))
    pre = [((y, m, d), 0.5, None) for y, m, d in PRE_UTC_DAYS]
    first = midnight_jd(*SEGMENT_STARTS[0])
    there_and_back = []
    for ns in FIRST_UTC_NANOSECONDS:
        fd = ns * 1e-9 / 86400.0
        there_and_back += [(first, fd), (fd, first)]
    return dat, utc, tai, pre, there_and_back


def day_requests(step_days):
    """eraDat at each day's 0h and the end of its 23:59 minute."""
    days = [f"{y} {m} {d}" for y, m, d in step_days]
    return [f"d {day} {0.0.hex()}" for day in days] + [f"l {day}" for day in days]


def step_request(step):
    iy, im, delat = step
    return f"s {iy} {im} {delat.hex()}"


def future_step_lines():
    """The FUTURE_STEP_DAYS requests, first with the built-in table, then with
    FUTURE_STEP appended to it."""
    requests_per_table = day_requests(FUTURE_STEP_DAYS)
    return requests_per_table + [step_request(FUTURE_STEP)] + requests_per_table


def negative_step_lines():
    """The NEGATIVE_STEP_DAYS requests with NEGATIVE_STEP appended to the table
    future_step_lines leaves."""
    return [step_request(NEGATIVE_STEP)] + day_requests(NEGATIVE_STEP_DAYS)


def add_day_row(table, row):
    kind, *fields = row.split()
    y, m, d = (int(x) for x in fields[:3])
    if kind == "d":
        assert int(fields[4]) == 0, row
        dat = float.fromhex(fields[6])
        table["dat"].append([y, m, d, bits(float.fromhex(fields[3])), bits(dat)])
    else:
        assert kind == "l", row
        table["day_end"].append([y, m, d, bits(float.fromhex(fields[3]))])


def is_step_row(row, step):
    kind, *fields = row.split()
    if kind != "s":
        return False
    assert (int(fields[0]), int(fields[1]), float.fromhex(fields[2])) == step, row
    return True


def future_step_section(rows):
    tables = {"builtin": {"dat": [], "day_end": []}, "extended": {"dat": [], "day_end": []}}
    table = tables["builtin"]
    for row in rows:
        if is_step_row(row, FUTURE_STEP):
            table = tables["extended"]
            continue
        add_day_row(table, row)
    iy, im, delat = FUTURE_STEP
    return {"step": [iy, im, bits(delat)], **tables}


def negative_step_section(rows):
    assert is_step_row(rows[0], NEGATIVE_STEP), rows[0]
    table = {"dat": [], "day_end": []}
    for row in rows[1:]:
        add_day_row(table, row)
    iy, im, delat = NEGATIVE_STEP
    return {"step": [iy, im, bits(delat)], "extended": table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erfa-source", type=Path, required=True)
    parser.add_argument("--portable-math", type=Path, required=True)
    args = parser.parse_args()
    dat, utc, tai, pre, there_and_back = requests()
    lines = [f"d {y} {m} {d} {fd.hex()}" for (y, m, d), fd, _ in dat + pre]
    lines += [f"u {a.hex()} {b.hex()}" for a, b in utc]
    lines += [f"t {a.hex()} {b.hex()}" for a, b in tai]
    lines += [f"r {a.hex()} {b.hex()}" for a, b in there_and_back]
    lines += [f"l {y} {m} {d}" for y, m, d in scan_days()]
    base = len(lines)
    lines += future_step_lines()
    negative_base = len(lines)
    lines += negative_step_lines()
    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "erfa_utc"
        subprocess.run(
            ["cc", *FLAGS, "-include", HERE / "erfa_math.h", "-I", args.erfa_source,
             "-o", executable, HERE / "erfa_utc.c",
             *(args.erfa_source / f"{name}.c" for name in ERFA_ROUTINES),
             args.portable_math, "-lm"],
            check=True,
        )
        rows = subprocess.check_output(
            [executable], input="\n".join(lines) + "\n", text=True
        ).splitlines()
    assert len(rows) == len(lines)
    rows, step_rows, negative_step_rows = (
        rows[:base], rows[base:negative_base], rows[negative_base:]
    )
    out = {"dat": [], "utctai": [], "taiutc": [], "pre_utc_dat": [],
           "day_end_scan": [list(day) for day in DAY_END_SCAN], "day_end": []}
    requests_by_row = dat + pre
    for index, row in enumerate(rows):
        kind, *fields = row.split()
        if kind == "d":
            (y, m, d), fd, label = requests_by_row[index]
            status = int(fields[4])
            mjd, value = (float.fromhex(x) for x in fields[5:])
            entry = [y, m, d, bits(fd), bits(mjd), bits(value)]
            if (y, m, d) in PRE_UTC_DAYS:
                # eraDat flags a year before 1960 and returns no TAI-UTC.
                assert status == 1 and value == 0.0, row
                out["pre_utc_dat"].append(entry + [status])
            else:
                assert status == 0, row
                out["dat"].append(entry + [list(label) if label else None])
        elif kind == "l":
            y, m, d = (int(x) for x in fields[:3])
            end = float.fromhex(fields[3])
            if end != 60.0:
                out["day_end"].append([y, m, d, bits(end)])
        elif kind == "r":
            assert int(fields[2]) == 0 and int(fields[5]) == 0, row
            utc_in, tai_out, utc_out = fields[:2], fields[3:5], fields[6:]
            out["utctai"].append([bits(float.fromhex(x)) for x in utc_in + tai_out])
            out["taiutc"].append([bits(float.fromhex(x)) for x in tai_out + utc_out])
        else:
            assert int(fields[2]) == 0, row
            values = [float.fromhex(x) for x in fields[:2] + fields[3:]]
            out["utctai" if kind == "u" else "taiutc"].append([bits(v) for v in values])
    provenance = {
        "erfa": "2.0.1",
        "routines": ERFA_ROUTINES,
        "compiler_flags": FLAGS,
        "libm": "0.2.16",
    }
    body = ",\n".join(
        f'  "{key}": [\n' + ",\n".join(f"    {json.dumps(r)}" for r in value) + "\n  ]"
        for key, value in out.items()
    )
    body += f',\n  "future_step": {json.dumps(future_step_section(step_rows))}'
    negative = negative_step_section(negative_step_rows)
    body += f',\n  "future_negative_step": {json.dumps(negative)}'
    print("{\n" + f'  "provenance": {json.dumps(provenance)},\n' + body + "\n}")


if __name__ == "__main__":
    main()
