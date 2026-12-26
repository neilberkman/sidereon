#!/usr/bin/env python3
"""Generate 60-digit two-body references for nearly parabolic elliptic orbits.

The orbits are three objects of the Minor Planet Center's MPCORB catalogue with
eccentricities of 0.985 to 0.996, epoch 2026-06-09, carried to 2029-07-10 and to
other epochs up to half a period away. Every reference starts from the binary64
inputs stored next to it:

- `anomalies`: Kepler's equation M = E - e sin E and
  tan(nu / 2) = sqrt((1 + e) / (1 - e)) tan(E / 2);
- `elements`: the classical elements advanced by sqrt(mu / a^3) dt, and the
  state r = p / (1 + e cos nu) in the perifocal frame rotated by the angles;
- `states`: a Cartesian state advanced with the Lagrange coefficients in the
  difference of the eccentric anomalies (Battin 1999, section 4.3);
- `periapsis`: the state a given time after periapsis from p, e and mu.

Usage, from the repository root:
    python3 crates/sidereon-core/fixtures-generators/generate_near_parabolic_orbits_mpmath.py \
        --output crates/sidereon-core/tests/fixtures/astrodynamics/near_parabolic_orbits.json
"""

import argparse
import datetime
import json
import pathlib
import struct

import mpmath as mp

mp.mp.dps = 60

# Sun's GM in km^3/s^2 and the astronomical unit in km, as in the crate.
MU = 132712440041.93938
AU_KM = 149597870.7

# Designation, M, argument of perihelion, node, inclination (deg), e, a (AU).
MPCORB = [
    ("~0CeZ", 0.17891, 195.18162, 341.36656, 78.02336, 0.9851862, 979.8572853),
    ("~0NHL", 0.11127, 166.30126, 180.22293, 98.55224, 0.9932534, 1247.350484),
    ("K02RA9N", 0.45612, 212.46090, 170.46660, 57.91790, 0.9961326, 698.9919493),
]
EPOCH = datetime.date(2026, 6, 9)
TARGET = datetime.date(2029, 7, 10)


def bits(value):
    return struct.pack(">d", float(value)).hex()


def bits_all(values):
    return [bits(value) for value in values]


def eccentric(mean, ecc):
    """E of M = E - e sin E in the turn of M, by bisection and Newton steps."""
    turn = mp.nint(mean / (2 * mp.pi)) * 2 * mp.pi
    m = mean - turn
    low, high = -mp.pi, mp.pi
    for _ in range(80):
        middle = (low + high) / 2
        if middle - ecc * mp.sin(middle) < m:
            low = middle
        else:
            high = middle
    x = (low + high) / 2
    for _ in range(6):
        x -= (x - ecc * mp.sin(x) - m) / (1 - ecc * mp.cos(x))
    assert abs(x - ecc * mp.sin(x) - m) < mp.mpf(10) ** -52
    return x


def true_anomaly(x, ecc):
    """nu in (-pi, pi] of an E in (-pi, pi]."""
    return 2 * mp.atan2(mp.sqrt(1 + ecc) * mp.sin(x / 2), mp.sqrt(1 - ecc) * mp.cos(x / 2))


def eccentric_of_true(nu, ecc):
    return 2 * mp.atan2(mp.sqrt(1 - ecc) * mp.sin(nu / 2), mp.sqrt(1 + ecc) * mp.cos(nu / 2))


def perifocal(p, ecc, nu, mu):
    r = p / (1 + ecc * mp.cos(nu))
    s = mp.sqrt(mu / p)
    return (r * mp.cos(nu), r * mp.sin(nu)), (-s * mp.sin(nu), s * (ecc + mp.cos(nu)))


def combine(first, second, pair):
    return [a * pair[0] + b * pair[1] for a, b in zip(first, second)]


def axes(argp, raan, incl):
    co, so, cn, sn = mp.cos(argp), mp.sin(argp), mp.cos(raan), mp.sin(raan)
    ci, si = mp.cos(incl), mp.sin(incl)
    first = (cn * co - sn * so * ci, sn * co + cn * so * ci, so * si)
    second = (-cn * so - sn * co * ci, -sn * so + cn * co * ci, co * si)
    return first, second


def advance_state(state, mu, dt):
    r, v = state[:3], state[3:]
    r0 = mp.sqrt(sum(x * x for x in r))
    a = 1 / (2 / r0 - sum(x * x for x in v) / mu)
    assert a > 0
    sigma = sum(x * y for x, y in zip(r, v)) / mp.sqrt(mu)
    ec, es = 1 - r0 / a, sigma / mp.sqrt(a)
    ecc, start = mp.sqrt(ec * ec + es * es), mp.atan2(es, ec)
    mean = start - es + mp.sqrt(mu / a**3) * dt
    d = eccentric(mean, ecc) - start
    c, s = mp.cos(d), mp.sin(d)
    r1 = a * (1 - ec * c + es * s)
    f = 1 - a / r0 * (1 - c)
    g = a * sigma / mp.sqrt(mu) * (1 - c) + r0 * mp.sqrt(a / mu) * s
    fd = -mp.sqrt(mu * a) / (r1 * r0) * s
    gd = 1 - a / r1 * (1 - c)
    assert abs(f * gd - fd * g - 1) < mp.mpf(10) ** -45
    return [f * x + g * y for x, y in zip(r, v)] + [fd * x + gd * y for x, y in zip(r, v)]


def object_rows(row):
    name, mean_deg, argp_deg, raan_deg, incl_deg, ecc, a_au = row
    mean, argp, raan, incl = (
        float(mp.radians(mp.mpf(str(x)))) for x in (mean_deg, argp_deg, raan_deg, incl_deg)
    )
    a = float(mp.mpf(str(a_au)) * mp.mpf(str(AU_KM)))
    p = float(mp.mpf(a) * (1 - mp.mpf(ecc) ** 2))
    e, mu = mp.mpf(ecc), mp.mpf(MU)
    nu = float(true_anomaly(eccentric(mp.mpf(mean), e), e))

    step = (TARGET - EPOCH).days * 86400.0
    half = float(mp.pi * mp.sqrt(mp.mpf(a) ** 3 / mu))
    steps = [step, -step, 3155760000.0, -3155760000.0, 0.3 * half, half, -half]

    # The mean anomaly at the start is the one of the binary64 true anomaly.
    x0 = eccentric_of_true(mp.mpf(nu), e)
    m0 = x0 - e * mp.sin(x0)
    first, second = axes(mp.mpf(argp), mp.mpf(raan), mp.mpf(incl))

    def element_state(at):
        position, velocity = perifocal(mp.mpf(p), e, at, mu)
        return combine(first, second, position) + combine(first, second, velocity)

    start_state = [float(x) for x in element_state(mp.mpf(nu))]
    # Perifocal axes as an SPK type 15 record takes them.
    axis = [float(x) for x in first]
    pole = [
        float(first[1] * second[2] - first[2] * second[1]),
        float(first[2] * second[0] - first[0] * second[2]),
        float(first[0] * second[1] - first[1] * second[0]),
    ]
    unit = lambda v: [mp.mpf(x) / mp.sqrt(sum(mp.mpf(y) ** 2 for y in v)) for x in v]
    pa, tp = unit(axis), unit(pole)
    side = [
        tp[1] * pa[2] - tp[2] * pa[1],
        tp[2] * pa[0] - tp[0] * pa[2],
        tp[0] * pa[1] - tp[1] * pa[0],
    ]

    anomalies, elements, states, periapsis = [], [], [], []
    for scale in (0.0, 1e-12, 1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0):
        m = mean * scale
        x = eccentric(mp.mpf(m), e)
        # Each conversion starts from the binary64 value stored next to it.
        x64 = mp.mpf(float(x))
        nu64 = mp.mpf(float(true_anomaly(x, e)))
        from_true = eccentric_of_true(nu64, e)
        anomalies.append(
            {
                "mean": bits(m),
                "eccentric": bits(x64),
                "true": bits(nu64),
                "true_of_eccentric": bits(true_anomaly(x64, e)),
                "mean_of_eccentric": bits(x64 - e * mp.sin(x64)),
                "eccentric_of_true": bits(from_true),
                "mean_of_true": bits(from_true - e * mp.sin(from_true)),
            }
        )
    for dt in steps:
        x = eccentric(m0 + mp.sqrt(mu / mp.mpf(a) ** 3) * dt, e)
        at = true_anomaly(x, e)
        elements.append({"dt_s": bits(dt), "nu": bits(at), "state": bits_all(element_state(at))})
        moved = advance_state([mp.mpf(x) for x in start_state], mu, mp.mpf(dt))
        states.append({"dt_s": bits(dt), "state": bits_all(moved)})
        x = eccentric(mp.sqrt(mu / (mp.mpf(p) / (1 - e * e)) ** 3) * dt, e)
        position, velocity = perifocal(mp.mpf(p), e, true_anomaly(x, e), mu)
        periapsis.append(
            {
                "dt_s": bits(dt),
                "state": bits_all(combine(pa, side, position) + combine(pa, side, velocity)),
            }
        )
    return {
        "designation": name,
        "ecc": bits(ecc),
        "a_km": bits(a),
        "p_km": bits(p),
        "incl": bits(incl),
        "raan": bits(raan),
        "argp": bits(argp),
        "nu": bits(nu),
        "state": bits_all(start_state),
        "periapsis_axis": bits_all(axis),
        "orbit_pole": bits_all(pole),
        "anomalies": anomalies,
        "elements": elements,
        "states": states,
        "periapsis": periapsis,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    data = {
        "source": "mpmath %s, %d digits" % (mp.__version__, mp.mp.dps),
        "mu_km3_s2": bits(MU),
        "epoch": EPOCH.isoformat(),
        "target": TARGET.isoformat(),
        "objects": [object_rows(row) for row in MPCORB],
    }
    args.output.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
