#!/usr/bin/env python3
"""RTKLIB `pephclk` on two clock records for the synthetic RINEX clock cases.

usage: synthetic_pephclk_cases.py <oracle> <pephclk_overflow_mpmath.json>

Writes the `synthetic` object of tests/fixtures/clk/rtklib_pephclk_oracle.json to
standard output; generate.sh runs it with the oracle it builds.

Each case gives the clocks `c0` and `c1` of two samples and a query, either as
epochs (`cases`) or as the elapsed seconds `t0` (query minus the first sample) and
`t1` (query minus the second) themselves (`cases` without epochs, and every case of
the mpmath overflow fixture in `overflow`).

Elapsed seconds are measured here with rational arithmetic, independently of
RTKLIB and of the crate: a civil tag is its calendar day, hours, minutes and the
exact decimal value of its seconds text, a split Julian date is the exact sum of its
two binary64 parts, and on UTC the TAI - UTC of the tag's civil day is added, so a
difference is elapsed time across a leap second (a `23:59:60.x` label takes the
count of its own day). Each difference is rounded once, to the nearest binary64.

RTKLIB evaluates each case on `gtime_t` epochs. A GPST epoch whose exact time is a
whole second plus a binary64 fraction in [0, 1) is that normalized `gtime_t`. Where
an epoch has no such `gtime_t` (a split whose exact time needs more than one
binary64 fraction, or a UTC label), and for cases given by their offsets, the
oracle evaluates translated epochs whose `timediff` offsets are the measured ones
(`translated`). The oracle refuses a case unless `timediff` gives the measured
offsets bit for bit, and this script checks them again before it records the
status and clock RTKLIB returns.

Where RTKLIB reports an outage between the samples because a clock is zero,
`interpolant` records the exact interpolant `(c1*t0 - c0*t1) / (t0 - t1)` of the
binary64 clocks and offsets, rounded once to binary64.
"""

import json
import struct
import subprocess
import sys
from datetime import date
from fractions import Fraction

UNIX_EPOCH = date(1970, 1, 1)
# Julian date of 1970-01-01 00:00, the origin of `gtime_t`'s whole seconds.
UNIX_EPOCH_JD = Fraction(4881175, 2)
# TAI - UTC in seconds on the civil days a UTC tag below names: the leap second
# inserted at the end of 2016-12-31 (IERS Bulletin C 52).
TAI_MINUS_UTC = {date(2016, 12, 31): 36, date(2017, 1, 1): 37}
MAX = sys.float_info.max


def bits(value):
    return struct.pack(">d", value).hex()


def from_bits(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def tag(scale, year, month, day, hour, minute, second):
    """A civil tag; `second` is the decimal text of its seconds field."""
    return {"tag": [scale, year, month, day, hour, minute, second]}


def split(scale, jd_whole, fraction):
    """A split Julian date given by the bits of its two parts."""
    return {"split": [scale, jd_whole, fraction]}


def scale_of(epoch):
    return (epoch.get("tag") or epoch["split"])[0]


def exact_seconds(epoch):
    """Exact seconds since 1970-01-01 00:00 on the epoch's scale, plus TAI - UTC on UTC."""
    if "tag" in epoch:
        scale, year, month, day, hour, minute, second = epoch["tag"]
        civil_day = date(year, month, day)
        value = (
            (civil_day - UNIX_EPOCH).days * 86400
            + hour * 3600
            + minute * 60
            + Fraction(second)
        )
        if scale == "UTC":
            return value + TAI_MINUS_UTC[civil_day]
        assert scale == "GPST", scale
        return value
    scale, jd_whole, fraction = epoch["split"]
    assert scale == "GPST", scale
    days = Fraction(from_bits(jd_whole)) + Fraction(from_bits(fraction)) - UNIX_EPOCH_JD
    return days * 86400


def gtime(epoch):
    """`<time>:<sec>` of the normalized `gtime_t` holding a GPST epoch exactly, or None."""
    if scale_of(epoch) != "GPST":
        return None
    value = exact_seconds(epoch)
    whole = value.numerator // value.denominator
    fraction = value - whole
    if Fraction(float(fraction)) != fraction:
        return None
    return f"{whole}:{bits(float(fraction))}"


def offset(later, earlier):
    """`later - earlier` in seconds, exact, rounded once to binary64."""
    return float(exact_seconds(later) - exact_seconds(earlier))


GPST, UTC = "GPST", "UTC"
DAY = (2026, 5, 13)
SPLIT_90_S = split(GPST, "4142c6fac0222222", "3dd1111111088889")

# name, c0, c1, first sample, second sample, query.
EPOCH_CASES = [
    # A query 10 s into a 30 s span of a day of 30 s records.
    ("tag_third_of_30_s_span", 2.0e-6, 3.0e-6,
     tag(GPST, *DAY, 0, 50, "00"), tag(GPST, *DAY, 0, 50, "30"),
     tag(GPST, *DAY, 0, 50, "10")),
    # A sample held as (2461306.0, 0.25), 2026-09-22 18:00, off the midnight boundary.
    ("split_sample_off_midnight", 2.0e-4, 4.0e-4,
     split(GPST, bits(2461306.0), bits(0.25)), tag(GPST, 2026, 9, 22, 19, 0, "00"),
     tag(GPST, 2026, 9, 22, 18, 30, "00")),
    # A query split between the reader's split of 00:01:30 and that tag.
    ("split_query_before_90_s_tag", 1.0e-4, 2.0e-4,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 1, "30"), SPLIT_90_S),
    # The middle of the leap second at the end of 2016-12-31.
    ("utc_leap_second_midpoint", 1.0e-4, 2.0e-4,
     tag(UTC, 2016, 12, 31, 23, 59, "59.999999"), tag(UTC, 2017, 1, 1, 0, 0, "00"),
     tag(UTC, 2016, 12, 31, 23, 59, "60.5")),
    # G24 of tests/fixtures/clk/synthetic_rinex_clock.clk, 15 s into its 30 s span.
    ("g24_midpoint", float("5.000000000000e-05"), float("5.000010000000e-05"),
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, *DAY, 0, 0, "15")),
    # `readrnxc` holds a missing clock as zero, and `pephclk` reports an outage at
    # a zero clock it would return or interpolate.
    ("zero_first_clock", 0.0, 2.0**-12,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, *DAY, 0, 0, "10")),
    ("zero_second_clock", 2.0**-12, 0.0,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, *DAY, 0, 0, "10")),
    ("zero_clock_at_its_sample", 0.0, 2.0**-12,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, *DAY, 0, 0, "00")),
    # `pephclk` holds the first clock up to 900 s before the first epoch.
    ("held_899_5_s_before_first_sample", 1.0e-4, 2.0e-4,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, 2026, 5, 12, 23, 45, "00.5")),
    ("none_900_5_s_before_first_sample", 1.0e-4, 2.0e-4,
     tag(GPST, *DAY, 0, 0, "00"), tag(GPST, *DAY, 0, 0, "30"),
     tag(GPST, 2026, 5, 12, 23, 44, "59.5")),
]

# name, c0, c1, t0, t1: finite interpolants, including subnormal clocks and the
# opposite binary64 maxima.
OFFSET_CASES = [
    ("finite_10_s_into_30_s", 1.0e-4, 2.0e-4, 10.0, -20.0),
    ("finite_quarter_second_after_first", -3.0e-5, 7.0e-9, 0.25, -899.75),
    ("finite_subnormal_clocks", 1.0e-310, -2.0e-310, 1.0e-3, -29.999),
    ("finite_opposite_maxima", MAX, -MAX, 0.5, -0.25),
]


def exact_interpolant(c0, c1, t0, t1):
    c0, c1, t0, t1 = (Fraction(x) for x in (c0, c1, t0, t1))
    return float((c1 * t0 - c0 * t1) / (t0 - t1))


def main():
    oracle, overflow_path = sys.argv[1:]
    with open(overflow_path, encoding="utf-8") as handle:
        overflow = json.load(handle)["cases"]
    rows, lines = [], []
    for name, c0, c1, sample0, sample1, query in EPOCH_CASES:
        t0, t1 = offset(query, sample0), offset(query, sample1)
        epochs = [gtime(query), gtime(sample0), gtime(sample1)]
        translated = None in epochs
        placement = "translated" if translated else " ".join(epochs)
        rows.append({
            "name": name, "c0": bits(c0), "c1": bits(c1),
            "epochs": {"sample0": sample0, "sample1": sample1, "query": query},
            "t0": bits(t0), "t1": bits(t1), "translated": translated,
        })
        lines.append(f"{name} {bits(c0)} {bits(c1)} {bits(t0)} {bits(t1)} {placement}")
    for name, c0, c1, t0, t1 in OFFSET_CASES:
        rows.append({
            "name": name, "c0": bits(c0), "c1": bits(c1), "epochs": None,
            "t0": bits(t0), "t1": bits(t1), "translated": True,
        })
        lines.append(f"{name} {bits(c0)} {bits(c1)} {bits(t0)} {bits(t1)} translated")
    for case in overflow:
        rows.append({
            "name": case["name"], "c0": case["c0"], "c1": case["c1"],
            "t0": case["t0"], "t1": case["t1"], "translated": True,
        })
        lines.append(
            f"{case['name']} {case['c0']} {case['c1']} {case['t0']} {case['t1']} translated"
        )

    run = subprocess.run(
        [oracle, "synthetic"], input="\n".join(lines) + "\n", capture_output=True,
        text=True, check=False,
    )
    if run.returncode:
        sys.stderr.write(run.stderr)
        raise SystemExit(run.returncode)
    results = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(results) == len(rows)
    for row, result in zip(rows, results):
        assert result["name"] == row["name"], (result["name"], row["name"])
        assert result["translated"] == row["translated"], row["name"]
        # The offsets RTKLIB measured are the offsets measured here.
        assert (result["t0"], result["t1"]) == (row["t0"], row["t1"]), row["name"]
        row["rtklib_epochs"] = result["rtklib_epochs"]
        row["status"] = result["status"]
        row["dts"] = result["dts"]
        t0, t1 = from_bits(row["t0"]), from_bits(row["t1"])
        if row["status"] == "outage" and t0 > 0.0 > t1:
            row["interpolant"] = bits(exact_interpolant(
                from_bits(row["c0"]), from_bits(row["c1"]), t0, t1))

    count = len(EPOCH_CASES) + len(OFFSET_CASES)
    dump = lambda row: json.dumps(row, separators=(",", ":"))
    sys.stdout.write('{"cases":[\n' + ",\n".join(map(dump, rows[:count])) + "\n],\n")
    sys.stdout.write('"overflow":[\n' + ",\n".join(map(dump, rows[count:])) + "\n]}")


if __name__ == "__main__":
    main()
