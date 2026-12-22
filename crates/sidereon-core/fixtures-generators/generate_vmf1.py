#!/usr/bin/env python3
"""Reference values of the site-wise VMF1 mapping factors (mpmath).

Run from the repository root with mpmath 1.4.1:

    python3 crates/sidereon-core/fixtures-generators/generate_vmf1.py

Writes `tests/fixtures/vmf1_mpmath.json`: epochs and arguments with the
hydrostatic and the wet factor, each the exact value of the published equations
rounded once. The published constants are exact decimals and the day count is
an exact fraction.
"""

import hashlib
import json
import math
import random
import struct
from datetime import date
from fractions import Fraction
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "tests/fixtures/vmf1_mpmath.json"
MPMATH_VERSION = "1.4.1"
PRECISION_BITS = 400

J2000 = Fraction(2451545)
# 1980-01-28 00:00:00, where d - 28 vanishes.
ORIGIN = Fraction(4888533, 2)
TOP = 1.7976931348623157e308


def hexed(x):
    return struct.pack(">d", x).hex()


def nearest(value):
    """The double nearest to `value`, ties to even."""
    _, man, exp, _ = value._mpf_
    return float(Fraction(int(man)) * Fraction(2) ** exp)


def number(fraction):
    return mp.mpf(fraction.numerator) / fraction.denominator


def factors(days, elevation, latitude, ah, aw):
    """Hydrostatic and wet factor for `days` since the origin."""
    turns = days / Fraction(1461, 4)
    if latitude < 0:
        c10, c11, psi = mp.mpf("0.002"), mp.mpf("0.007"), mp.pi
    else:
        c10, c11, psi = mp.mpf("0.001"), mp.mpf("0.005"), mp.mpf(0)
    season = mp.cos(2 * mp.pi * number(turns - math.floor(turns)) + psi)
    ch = mp.mpf("0.062") + ((season + 1) * c11 / 2 + c10) * (1 - mp.cos(mp.mpf(latitude)))
    s = mp.sin(mp.mpf(elevation))

    def factor(a, b, c):
        a, b = mp.mpf(a), mp.mpf(b)
        return (1 + a / (1 + b / (1 + c))) / (s + a / (s + b / (s + c)))

    return [nearest(factor(ah, "0.0029", ch)), nearest(factor(aw, "0.00146", mp.mpf("0.04391")))]


def civil(year, month, day, fraction):
    """The same epoch in the three forms of the interface."""
    days = Fraction(date(year, month, day).toordinal() - date(1980, 1, 28).toordinal())
    seconds = (days + Fraction(fraction) + ORIGIN - J2000) * 86400
    assert seconds.denominator == 1
    midnight = float(days + ORIGIN)
    return [["seconds", int(seconds), 0.0], ["nanoseconds", int(seconds) * 10**9],
            ["julian", midnight, fraction]]


def days_since_origin(epoch):
    kind, first, *rest = epoch
    if kind == "seconds":
        return (first + Fraction(rest[0])) / 86400 + J2000 - ORIGIN
    if kind == "nanoseconds":
        return Fraction(first, 86400 * 10**9) + J2000 - ORIGIN
    return Fraction(first) + Fraction(rest[0]) - ORIGIN


def degrees(x):
    return math.pi / 180.0 * x


def cases():
    zenith = math.pi / 2
    lowest = degrees(3.0)
    named = [
        ((2026, 5, 13, 0.0), 46.8771, 3.0, 0.00121738, 0.00058796),
        ((2026, 5, 13, 0.25), 46.8771, 5.0, 0.00121738, 0.00058796),
        ((2026, 5, 13, 0.5), 46.8771, 15.0, 0.00121738, 0.00058796),
        ((2026, 5, 13, 0.75), 46.8771, 45.0, 0.00121738, 0.00058796),
        ((2026, 5, 13, 0.0), 46.8771, 90.0, 0.00121738, 0.00058796),
        ((1980, 1, 28, 0.0), 60.0, 3.0, 0.00125, 0.0006),
        ((1980, 1, 28, 0.0), -60.0, 3.0, 0.00125, 0.0006),
        ((1980, 7, 29, 0.625), 60.0, 5.0, 0.00119, 0.00052),
        ((1980, 7, 29, 0.625), -60.0, 5.0, 0.00119, 0.00052),
        ((2024, 2, 29, 0.5), 0.0, 3.0, 0.00122, 0.00055),
        ((2024, 2, 29, 0.5), -1e-12, 3.0, 0.00122, 0.00055),
        ((2024, 12, 31, 0.5), 90.0, 3.0, 0.00115, 0.0004),
        ((2024, 12, 31, 0.5), -90.0, 3.0, 0.00115, 0.0004),
        ((2024, 12, 31, 0.75), -89.5, 3.0, 0.00121738, 0.00058796),
        ((2025, 1, 1, 0.0), -89.5, 3.0, 0.00121738, 0.00058796),
        ((2025, 1, 1, 0.25), -89.5, 3.0, 0.00121738, 0.00058796),
        ((2025, 4, 28, 0.0), -89.5, 3.0, 0.00121738, 0.00058796),
        ((2025, 1, 1, 0.0), -35.28, 10.0, 0.00123, 0.00058),
        ((2025, 12, 31, 0.75), -35.28, 30.0, 0.00123, 0.00058),
        ((1850, 10, 15, 0.0), 60.0, 3.0, 0.00122, 0.00055),
        ((2104, 12, 31, 0.5), 60.0, 3.0, 0.00122, 0.00055),
        ((2250, 4, 15, 0.0), -60.0, 3.0, 0.00122, 0.00055),
        ((2500, 4, 15, 0.0), -60.0, 3.0, 0.00122, 0.00055),
        ((9999, 12, 31, 0.5), 60.0, 3.0, 0.00122, 0.00055),
        ((2026, 6, 15, 0.0), 45.0, 3.0, 1e-12, 1e-12),
        ((2026, 6, 15, 0.0), 45.0, 3.0, 1e308, 1e308),
        ((2026, 6, 15, 0.0), -45.0, 45.0, 1e308, 1e308),
        ((2000, 1, 1, 0.5), 0.0, 3.0, 1.4e307, 1.4e307),
        ((1980, 7, 29, 0.625), -90.0, 86.96, TOP, TOP),
        ((2026, 6, 15, 0.0), 45.0, 20.0, 5e-324, 1e-300),
    ]
    for epoch, latitude, elevation, ah, aw in named:
        for form in civil(*epoch):
            yield form, zenith if elevation == 90.0 else degrees(elevation), degrees(latitude), ah, aw
    r = random.Random(1980)
    for i in range(420):
        elevation, latitude = degrees(r.uniform(3.0, 90.0)), math.asin(r.uniform(-1.0, 1.0))
        ah, aw = r.uniform(0.0010, 0.0014), r.uniform(0.0002, 0.0009)
        epoch = [
            ["seconds", r.randint(-6 * 10**8, 15 * 10**8), r.random()],
            ["nanoseconds", r.randint(-6 * 10**17, 15 * 10**17)],
            ["julian", 2444239.5 + r.randint(0, 25000), r.random()],
        ][i % 3]
        kind = i // 3 % 7
        if kind == 1:
            elevation = zenith - r.choice([1e-3, 1e-6, 1e-8, 1e-9, 2.220446049250313e-16])
        if kind == 2:
            elevation = lowest * (1 + r.uniform(0.0, 1e-9))
        if kind == 3:
            latitude = r.choice([1.0, -1.0]) * r.choice([zenith, zenith - 1e-9, 1e-9, 1e-300, 5e-324])
        if kind == 4:
            ah, aw = 10.0 ** r.uniform(-300, 300), 10.0 ** r.uniform(-300, 300)
        if kind == 5:
            epoch = [["seconds", r.randint(-6 * 10**10, 25 * 10**10), r.random()],
                     ["nanoseconds", r.randint(-6 * 10**19, 25 * 10**19)],
                     ["julian", r.uniform(1721426.0, 5373484.0), r.uniform(-1.0, 1.0)]][i % 3]
        yield epoch, elevation, latitude, ah, aw


def main():
    assert mp.__version__ == MPMATH_VERSION, mp.__version__
    mp.mp.prec = PRECISION_BITS
    provenance = {
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": "python3 crates/sidereon-core/fixtures-generators/generate_vmf1.py",
        "mpmath_version": MPMATH_VERSION,
        "precision_bits": PRECISION_BITS,
        "row": "epoch, [elevation_rad, lat_rad, ah, aw], [hydrostatic, wet]; doubles as hexadecimal bits",
    }
    rows = []
    for epoch, *arguments in cases():
        expected = factors(days_since_origin(epoch), *arguments)
        # Nanoseconds can exceed 64 bits.
        form = [epoch[0], str(epoch[1])] if epoch[0] == "nanoseconds" else [
            epoch[0], *(hexed(v) if isinstance(v, float) else v for v in epoch[1:])]
        rows.append(json.dumps([form, [hexed(v) for v in arguments], [hexed(v) for v in expected]]))
    text = "\n".join(["{", ' "provenance": ' + json.dumps(provenance) + ",", ' "cases": [',
                      ",\n".join("  " + row for row in rows), " ]", "}"]) + "\n"
    json.loads(text)
    FIXTURE.write_text(text)


if __name__ == "__main__":
    main()
