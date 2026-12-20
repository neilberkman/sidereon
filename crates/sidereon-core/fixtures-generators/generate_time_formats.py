#!/usr/bin/env python3
"""Generate pinned Astropy and ERFA reference vectors for ISO 8601 text,
day counts, and GPS coordinate time.

Run with a Python environment providing `astropy` and `pyerfa`:

    python3 generate_time_formats.py > ../tests/fixtures/time/time_formats_reference.json
"""

import json
import struct

import astropy
import erfa
from astropy.time import Time


def bits(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


def format_d2dtf(scale: str, ndp: int, d1: float, d2: float) -> str:
    ry, rm, rd, hmsf = erfa.d2dtf(scale, ndp, d1, d2)
    base = f"{int(ry):04d}-{int(rm):02d}-{int(rd):02d}T{int(hmsf[0]):02d}:{int(hmsf[1]):02d}:{int(hmsf[2]):02d}"
    if ndp > 0:
        return f"{base}.{int(hmsf[3]):0{ndp}d}"
    return base


ERFA_CASES = [
    # (scale, year, month, day, hour, minute, second, exact_split_match)
    # Year 0 and 9999 boundaries (continuous TAI)
    ("TAI", 0, 1, 1, 0, 0, 0.0, True),
    ("TAI", 0, 2, 29, 12, 34, 56.789, True),
    ("TAI", 0, 12, 31, 23, 59, 59.5, True),
    ("TAI", 9999, 1, 1, 0, 0, 0.0, True),
    ("TAI", 9999, 12, 31, 23, 59, 59.0, True),
    ("TAI", 9999, 12, 31, 23, 59, 59.123456789, True),
    # Century leap / non-leap dates
    ("TAI", 1900, 3, 1, 0, 0, 0.0, True),
    ("TAI", 2000, 2, 29, 23, 59, 59.9999, True),
    ("TAI", 2100, 3, 1, 6, 0, 0.0, True),
    # CCSDS & GPS epochs and J2000
    ("TAI", 1950, 1, 1, 0, 0, 0.0, True),
    ("TAI", 1958, 1, 1, 0, 0, 0.0, True),
    ("TAI", 1980, 1, 6, 0, 0, 0.0, True),
    ("UTC", 1980, 1, 6, 0, 0, 0.0, True),
    ("TAI", 2000, 1, 1, 12, 0, 0.0, True),
    ("UTC", 2000, 1, 1, 12, 0, 0.0, True),
    # CCSDS 301.0-B-4 §3.5.1.1 ASCII example
    ("UTC", 1988, 1, 18, 17, 20, 43.123456, True),
    # Pre-1972 UTC dates (rubber-second era: non-step days match split by bits)
    ("UTC", 1960, 1, 1, 0, 0, 0.0, True),
    ("UTC", 1960, 6, 15, 12, 30, 45.25, True),
    ("UTC", 1962, 7, 4, 18, 0, 0.0, True),
    ("UTC", 1967, 3, 15, 6, 15, 30.5, True),
    ("UTC", 1970, 1, 1, 0, 0, 0.0, True),
    ("UTC", 1971, 6, 30, 23, 59, 59.5, True),
    ("UTC", 1972, 1, 1, 0, 0, 0.0, True),
    # Pre-1972 step days (quasi-JD differs from uniform 86400s day)
    ("UTC", 1960, 12, 31, 23, 59, 60.004, False),
    ("UTC", 1961, 7, 31, 23, 59, 59.94, False),
    ("UTC", 1968, 1, 31, 23, 59, 59.89, False),
    ("UTC", 1971, 12, 31, 23, 59, 60.107, False),
    # Leap-second days (quasi-JD uses 86401s denominator; text & rounding match)
    ("UTC", 1972, 6, 30, 23, 59, 59.9999, False),
    ("UTC", 1972, 6, 30, 23, 59, 60.0, False),
    ("UTC", 1972, 6, 30, 23, 59, 60.5, False),
    ("UTC", 1972, 6, 30, 23, 59, 60.9999, False),
    ("UTC", 1990, 12, 31, 23, 59, 60.0, False),
    ("UTC", 2016, 12, 31, 23, 59, 59.0, False),
    ("UTC", 2016, 12, 31, 23, 59, 59.9999, False),
    ("UTC", 2016, 12, 31, 23, 59, 60.0, False),
    ("UTC", 2016, 12, 31, 23, 59, 60.25, False),
    ("UTC", 2016, 12, 31, 23, 59, 60.9999, False),
    ("UTC", 2017, 1, 1, 0, 0, 0.0, True),
    # Non-leap carry cases (end of month, leap day, end of year)
    ("UTC", 2016, 6, 30, 23, 59, 59.9999, True),
    ("UTC", 2023, 2, 28, 23, 59, 59.9999, True),
    ("UTC", 2024, 2, 28, 23, 59, 59.9999, True),
    ("UTC", 2024, 2, 29, 23, 59, 59.9999, True),
    ("UTC", 2026, 12, 31, 23, 59, 59.9999, True),
    # Exact dyadic / decimal fractions and ties
    ("UTC", 2000, 1, 1, 0, 0, 0.5, True),
    ("UTC", 2000, 1, 1, 0, 0, 0.25, True),
    ("UTC", 2000, 1, 1, 0, 0, 0.75, True),
    ("UTC", 2000, 1, 1, 0, 0, 0.125, True),
    ("UTC", 2000, 1, 1, 6, 0, 0.0, True),
    ("UTC", 2000, 1, 1, 18, 0, 0.0, True),
    ("UTC", 2026, 6, 17, 4, 32, 52.123456789, True),
    ("TAI", 2026, 6, 17, 4, 32, 52.123456789, True),
]

ASTROPY_TEXT_CASES = [
    ("0000-01-01T00:00:00", "tai", False),
    ("0000-02-29T12:34:56.789", "tai", False),
    ("1958-01-01T00:00:00", "tai", True),
    ("1960-06-15T12:30:45.25", "utc", True),
    ("1972-06-30T23:59:60.0", "utc", True),
    ("1972-06-30T23:59:60.9999", "utc", True),
    ("1980-01-06T00:00:00", "utc", True),
    ("1980-01-06T00:00:00", "tai", True),
    ("1980-01-06T00:00:19", "tai", True),
    ("1980-01-06T00:00:51.184", "tt", True),
    ("1988-01-18T17:20:43.123456", "utc", True),
    ("2000-01-01T12:00:00", "utc", True),
    ("2000-01-01T12:00:00", "tai", True),
    ("2016-06-30T23:59:59.9999", "utc", True),
    ("2016-12-31T23:59:59.9999", "utc", True),
    ("2016-12-31T23:59:60.0", "utc", True),
    ("2016-12-31T23:59:60.25", "utc", True),
    ("2016-12-31T23:59:60.9999", "utc", True),
    ("2017-01-01T00:00:00", "utc", True),
    ("2020-03-04T10:34:41.4264", "utc", True),
    ("2024-02-29T23:59:59.9999", "tai", True),
    ("2026-06-17T04:32:52.123456789", "tt", True),
    ("9999-12-31T23:59:59.123456789", "tai", True),
]

ASTROPY_GPS_CASES = [
    0.0,
    630763200.0,
    630763213.0,
    1126259462.0,
    1167264017.0,
    1167264018.0,
    1234567890.0,
    1450000000.0,
]


def main() -> None:
    erfa_rows = []
    for scale, y, m, d, h, mi, sec, exact_split in ERFA_CASES:
        d1, d2 = erfa.dtf2d(scale, y, m, d, h, mi, sec)
        d2dtf = {}
        for ndp in (0, 3, 6, 9):
            # Skip 9999-12-31 carry into year 10000 at ndp=0 if > 9999
            s = format_d2dtf(scale, ndp, d1, d2)
            d2dtf[str(ndp)] = s
        erfa_rows.append(
            {
                "scale": scale,
                "civil": [y, m, d, h, mi, f"{sec:.12g}"],
                "exact_split": exact_split,
                "d1_bits": bits(d1),
                "d2_bits": bits(d2),
                "mjd_whole_bits": bits(d1 - 2400000.5),
                "d2dtf": d2dtf,
            }
        )

    astropy_rows = []
    for text, scale, has_yday in ASTROPY_TEXT_CASES:
        t = Time(text, format="isot", scale=scale)
        isot_map = {}
        yday_map = {}
        for prec in (0, 3, 6, 9):
            t.precision = prec
            isot_map[str(prec)] = str(t.isot)
            if has_yday:
                yday_map[str(prec)] = str(t.yday)
        row = {
            "input": text,
            "scale": scale,
            "jd1_bits": bits(t.jd1),
            "jd2_bits": bits(t.jd2),
            "mjd_bits": bits(t.mjd),
            "isot": isot_map,
            "yday": yday_map,
        }
        # Only query .gps on dates >= 1960 where UTC/TAI conversion is defined.
        if not text.startswith(("0000", "1958")):
            row["gps_bits"] = bits(t.gps)
        astropy_rows.append(row)

    gps_rows = []
    for g in ASTROPY_GPS_CASES:
        t = Time(g, format="gps")
        t.precision = 9
        tt = t.tt
        tdb = t.tdb
        tai = t.tai
        utc = t.utc
        tt.precision = 9
        tdb.precision = 9
        tai.precision = 9
        utc.precision = 9
        tdb_minus_tt_s = float((tdb.jd1 - tt.jd1) * 86400.0 + (tdb.jd2 - tt.jd2) * 86400.0)
        gps_rows.append(
            {
                "gps_s": g,
                "gps_bits": bits(t.gps),
                "utc_isot": str(utc.isot),
                "tai_isot": str(tai.isot),
                "tt_isot": str(tt.isot),
                "tdb_isot": str(tdb.isot),
                "tai_mjd_bits": bits(tai.mjd),
                "tt_mjd_bits": bits(tt.mjd),
                "tdb_mjd_bits": bits(tdb.mjd),
                "tdb_minus_tt_s_bits": bits(tdb_minus_tt_s),
            }
        )

    out = {
        "provenance": {
            "astropy": astropy.__version__,
            "pyerfa": erfa.__version__,
            "erfa_lib": erfa.__erfa_version__
            if hasattr(erfa, "__erfa_version__")
            else erfa.version.erfa_version,
        },
        "erfa_dtf2d_d2dtf": erfa_rows,
        "astropy_isot_yday": astropy_rows,
        "astropy_gps": gps_rows,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
