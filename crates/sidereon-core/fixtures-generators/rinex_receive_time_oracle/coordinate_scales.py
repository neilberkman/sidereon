"""Add TT, TDB, TCG and TCB receive queries to the receive-time cases, and
derive the receive epochs of observation labels stated in those scales.

usage: python3 -I coordinate_scales.py cases.json > cases_with_coordinate_scales.json
       python3 -I coordinate_scales.py --labels > coordinate_label_cases.json

The input is the case array receive_time_oracle.c prints. No reference
implementation states a GPS receive instant in these scales as seconds past
J2000 with the TDB - TT series RINEX assembly uses, so each value is derived in
mpmath at 80 significant digits:

  GPS      the exact J2000 seconds of the GPS-time label, from the label of the
           case's GPS-scale row (its second read as its shortest decimal), and
           checked against RTKLIB's gps_j2000_s for that row
  TT       GPS + 51.184 s (TAI - GPS = 19 s, TT - TAI = 32.184 s)
  TDB      TT + (TDB - TT)(TT), the series of USNO Circular 179 eq. 2.6 as
           Skyfield `tdb_minus_tt` evaluates it, at T = TT / 36525 days
  TCG      TT + (TT - T0) L_G / (1 - L_G)          (IAU 2000 Resolution B1.9)
  TCB      TDB + (TDB - T0 - TDB0) L_B / (1 - L_B) - TDB0  (IAU 2006 Resolution B3)

with T0 = 1977-01-01 00:00:32.184 = -725803167.816 s, L_G = 6.969290134e-10,
L_B = 1.550519768e-8 and TDB0 = -6.55e-5 s, the relations ERFA 2.0.1
eraTttcg and eraTdbtcb evaluate. Each output is the binary64 nearest the
derived value (ties to even).

Derived bound: assembly holds the GPS label exactly, adds 51.184 s exactly,
and adds each coordinate offset once, computed in binary64 from the exact
epoch. Rounding of the elapsed time since T0 (at most 1.2e-7 s at these dates)
times the rates, the binary64 rates and TDB0, the series evaluation and the
second of the civil label together move the value by less than 1e-13 s before
its last rounding. The generator requires every derived value to lie more than
1e-12 s from a binary64 rounding boundary, so the nearest binary64 is the only
result within the bound, and the tests compare bits.

With --labels, each observation label in LABEL_CASES, stated in TT, TDB, TCG or
TCB with its second read as the decimal it is written as, is carried to TT by
the inverse relations

  TCG      TT = TCG - (TCG - T0) L_G                (IAU 2000 Resolution B1.9)
  TCB      TDB = TCB - (TCB - T0) L_B + TDB0        (IAU 2006 Resolution B3)
  TDB      TT is the fixed point of TT = TDB - (TDB - TT)(TT), iterated in
           mpmath until successive values agree within 1e-60 s

the forms ERFA 2.0.1 eraTcgtt and eraTcbtdb evaluate, and to GPS time as
TT - 51.184 s. Each row gives that GPS instant's J2000 seconds, its second of
the GPS day, its day of year (1 + seconds since 00:00 on 1 January of the GPS
year / 86400), and its TT, TDB, TCG and TCB queries by the relations above.

Derived bound for these rows: assembly computes each inverse offset in binary64
from the exact label and subtracts it once. For TCB at these dates the rounding
of the elapsed time since T0 (1.2e-7 s) times L_B, the binary64 L_B, the
rounding of the 19.6 s product and its decimal reading give less than 8e-15 s;
TCG gives less than 4e-16 s, and the TDB fixed point, three iterations from
zero, less than 2e-16 s. Assembly then rounds the second of the minute once
(half an ulp of 60, 3.6e-15 s) before forming the second of day. The
generator requires every second of day to lie more than 2e-14 s from a
rounding boundary, and every day of year more than 2e-14 s / 86400; the J2000
seconds keep the 1e-12 s margin above.
"""

import datetime
import json
import math
import struct
import sys
from fractions import Fraction

import mpmath

mpmath.mp.dps = 80

J2000 = datetime.datetime(2000, 1, 1, 12, 0, 0)
TT_MINUS_GPS = Fraction("51.184")
T0 = Fraction("-725803167.816")
L_G = Fraction("6.969290134e-10")
L_B = Fraction("1.550519768e-8")
TDB0 = Fraction("-6.55e-5")
CENTURY_S = Fraction(36525 * 86400)
SERIES = [
    ("0.001657", "628.3076", "6.2401"),
    ("0.000022", "575.3385", "4.2970"),
    ("0.000014", "1256.6152", "6.1969"),
    ("0.000005", "606.9777", "4.0212"),
    ("0.000005", "52.9691", "0.4444"),
    ("0.000002", "21.3299", "5.5431"),
]
SECULAR = ("0.000010", "628.3076", "4.2490")
BOUNDARY_MARGIN_S = Fraction(1, 10**12)
LABEL_MARGIN_S = Fraction(2, 10**14)
DAY_S = 86400
# Observation labels stated in a coordinate time scale: before GPS midnight and
# the 2017-01-01 00:00:10 GPS ionosphere frame, where the unconverted label is
# after both, and a fractional label in the morning.
LABEL_CASES = [
    (scale, (2017, 1, 1, hour, 0), second)
    for hour, second in [(0, "30"), (6, "0.1234567")]
    for scale in ["TT", "TDB", "TCG", "TCB"]
]


def struct_double(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def to_hex(value):
    return struct.pack(">d", value).hex()


def label_seconds(label, second):
    """Exact J2000 seconds of a label whose second is read as its shortest decimal."""
    year, month, day, hour, minute = label
    midnight = datetime.datetime(year, month, day)
    whole = (midnight - J2000) // datetime.timedelta(seconds=1)
    return Fraction(whole + hour * 3600 + minute * 60) + Fraction(repr(second))


def mp(value):
    return mpmath.mpf(value.numerator) / value.denominator


def exact(value):
    """The exact value of a finite mpf as a Fraction."""
    sign, mantissa, exponent, _ = mpmath.mpf(value)._mpf_
    magnitude = Fraction(mantissa) * Fraction(2) ** exponent
    return -magnitude if sign else magnitude


def tdb_minus_tt(tt):
    t = mp(tt / CENTURY_S)
    total = mpmath.mpf(0)
    for amplitude, frequency, phase in SERIES:
        total += mp(Fraction(amplitude)) * mpmath.sin(mp(Fraction(frequency)) * t + mp(Fraction(phase)))
    amplitude, frequency, phase = SECULAR
    total += mp(Fraction(amplitude)) * t * mpmath.sin(mp(Fraction(frequency)) * t + mp(Fraction(phase)))
    return exact(total)


def nearest(value, boundary_margin=BOUNDARY_MARGIN_S):
    """The binary64 nearest `value`, required to lie more than `boundary_margin`
    from a rounding boundary."""
    rounded = float(value)
    below = Fraction(math.nextafter(rounded, -math.inf))
    above = Fraction(math.nextafter(rounded, math.inf))
    middle_below = (below + Fraction(rounded)) / 2
    middle_above = (above + Fraction(rounded)) / 2
    margin = min(abs(value - middle_below), abs(value - middle_above))
    if margin <= boundary_margin:
        raise SystemExit(f"{float(value)!r} lies within {float(margin)} of a rounding boundary")
    return rounded


def coordinate_queries(tt):
    """TT, TDB, TCG and TCB J2000 seconds of the instant at TT `tt`."""
    tdb = tt + tdb_minus_tt(tt)
    tcg = tt + (tt - T0) * L_G / (1 - L_G)
    tcb = tdb + (tdb - T0 - TDB0) * L_B / (1 - L_B) - TDB0
    return [("tt", tt), ("tdb", tdb), ("tcg", tcg), ("tcb", tcb)]


def tt_of_tdb(tdb):
    """The TT whose TDB is `tdb`."""
    tt = tdb
    for _ in range(20):
        following = tdb - tdb_minus_tt(tt)
        if abs(following - tt) < Fraction(1, 10**60):
            return following
        tt = following
    raise SystemExit(f"TT of TDB {float(tdb)!r} did not converge")


def tt_of_label(scale, label):
    """The TT of a label stated in `scale`, J2000 seconds."""
    if scale == "TT":
        return label
    if scale == "TCG":
        return label - (label - T0) * L_G
    if scale == "TDB":
        return tt_of_tdb(label)
    if scale == "TCB":
        return tt_of_tdb(label - (label - T0) * L_B + TDB0)
    raise SystemExit(f"no inverse for {scale}")


def day_arguments(gps):
    """Second of the GPS day and day of year of the GPS instant `gps`."""
    from_midnight_2000 = gps + 43200
    day = math.floor(from_midnight_2000 / DAY_S)
    date = datetime.date(2000, 1, 1) + datetime.timedelta(days=day)
    january_first = (datetime.date(date.year, 1, 1) - datetime.date(2000, 1, 1)).days
    second_of_day = from_midnight_2000 - day * DAY_S
    day_of_year = 1 + (from_midnight_2000 - january_first * DAY_S) / DAY_S
    return second_of_day, day_of_year


def label_cases():
    out = []
    for scale, label, second in LABEL_CASES:
        stated = label_seconds(label, float(second))
        if stated != label_seconds(label, 0) + Fraction(second):
            raise SystemExit(f"{second} does not read back as its decimal")
        tt = tt_of_label(scale, stated)
        gps = tt - TT_MINUS_GPS
        second_of_day, day_of_year = day_arguments(gps)
        row = {
            "scale": scale,
            "label": list(label),
            "second": to_hex(float(second)),
            "gps_j2000_s": to_hex(nearest(gps)),
            "gps_sod_s": to_hex(nearest(second_of_day, LABEL_MARGIN_S)),
            "gps_doy": to_hex(nearest(day_of_year, LABEL_MARGIN_S / DAY_S)),
        }
        for key, value in coordinate_queries(tt):
            row[f"{key}_j2000_s"] = to_hex(nearest(value))
        out.append(row)
    return out


def print_rows(rows):
    print("[")
    print(",\n".join(json.dumps(row, separators=(",", ":")) for row in rows))
    print("]")


def main():
    if sys.argv[1] == "--labels":
        print_rows(label_cases())
        return
    cases = json.load(open(sys.argv[1]))
    gps_instants = {}
    for case in cases:
        if case["scale"] != "GPS":
            continue
        second = struct_double(case["second"])
        gps = label_seconds(case["label"], second)
        if struct_double(case["gps_j2000_s"]) != float(gps):
            raise SystemExit(f"RTKLIB GPS seconds differ from the label of {case}")
        gps_instants[case["gps_j2000_s"]] = gps
    out = []
    for case in cases:
        gps = gps_instants[case["gps_j2000_s"]]
        row = dict(case)
        for key, value in coordinate_queries(gps + TT_MINUS_GPS):
            row[f"{key}_j2000_s"] = to_hex(nearest(value))
        out.append(row)
    print_rows(out)


if __name__ == "__main__":
    main()
