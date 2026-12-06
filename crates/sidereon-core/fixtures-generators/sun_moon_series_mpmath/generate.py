#!/usr/bin/env python3
"""Generate 80-digit mpmath reference positions and TT time derivatives for
sidereon-core's analytic GCRS Sun and Moon series.

Usage:
    python3 generate.py > ../../tests/fixtures/orbit_determination/sun_moon_series_mpmath.json
"""

import json
import struct
import mpmath as mp

mp.mp.dps = 80

MONTENBRUCK_AU_M = mp.mpf("149597870691.0")
WGS84_A_M = mp.mpf("6378137.0")
J2000_JD = mp.mpf("2451545.0")
DAYS_PER_JULIAN_CENTURY = mp.mpf("36525.0")
SECONDS_PER_DAY = mp.mpf("86400.0")
CENTURY_SECONDS = DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY
DEG_TO_RAD = mp.pi / mp.mpf("180.0")
ARCSEC_TO_RAD = mp.mpf("4.848136811095359935899141e-6")


class Dual:
    """First-order dual number (v, dv) in high-precision mpmath arithmetic."""

    __slots__ = ("v", "dv")

    def __init__(self, v, dv=0):
        self.v = mp.mpf(v)
        self.dv = mp.mpf(dv)

    def __add__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v + o.v, self.dv + o.dv)
        return Dual(self.v + mp.mpf(o), self.dv)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v - o.v, self.dv - o.dv)
        return Dual(self.v - mp.mpf(o), self.dv)

    def __rsub__(self, o):
        return Dual(mp.mpf(o) - self.v, -self.dv)

    def __neg__(self):
        return Dual(-self.v, -self.dv)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v * o.v, self.dv * o.v + self.v * o.dv)
        c = mp.mpf(o)
        return Dual(self.v * c, self.dv * c)

    def __rmul__(self, o):
        return self.__mul__(o)

    def __truediv__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v / o.v, (self.dv * o.v - self.v * o.dv) / (o.v * o.v))
        c = mp.mpf(o)
        return Dual(self.v / c, self.dv / c)

    def __rtruediv__(self, o):
        c = mp.mpf(o)
        return Dual(c / self.v, -c * self.dv / (self.v * self.v))


def dsin(x: Dual) -> Dual:
    return Dual(mp.sin(x.v), mp.cos(x.v) * x.dv)


def dcos(x: Dual) -> Dual:
    return Dual(mp.cos(x.v), -mp.sin(x.v) * x.dv)


def tdb_minus_tt_series(t: Dual) -> Dual:
    return (
        mp.mpf("0.001657") * dsin(mp.mpf("628.3076") * t + mp.mpf("6.2401"))
        + mp.mpf("0.000022") * dsin(mp.mpf("575.3385") * t + mp.mpf("4.2970"))
        + mp.mpf("0.000014") * dsin(mp.mpf("1256.6152") * t + mp.mpf("6.1969"))
        + mp.mpf("0.000005") * dsin(mp.mpf("606.9777") * t + mp.mpf("4.0212"))
        + mp.mpf("0.000005") * dsin(mp.mpf("52.9691") * t + mp.mpf("0.4444"))
        + mp.mpf("0.000002") * dsin(mp.mpf("21.3299") * t + mp.mpf("5.5431"))
        + mp.mpf("0.000010") * t * dsin(mp.mpf("628.3076") * t + mp.mpf("4.2490"))
    )


def tdb_minus_tt_seconds(s: Dual) -> Dual:
    return tdb_minus_tt_series(s / CENTURY_SECONDS)


def ast_args(t: Dual):
    fc = [
        ["134.96340251", "1717915923.2178", "31.8792", "0.051635", "-0.00024470"],
        ["357.52910918", "129596581.0481", "-0.5532", "0.000136", "-0.00001149"],
        ["93.27209062", "1739527262.8478", "-12.7512", "-0.001037", "0.00000417"],
        ["297.85019547", "1602961601.2090", "-6.3706", "0.006593", "-0.00003169"],
        ["125.04455501", "-6962890.2665", "7.4722", "0.007702", "-0.00005939"],
    ]
    tt = [t, t * t, t * t * t, t * t * t * t]
    two_pi = 2 * mp.pi
    out = []
    for row in fc:
        v = Dual(mp.mpf(row[0]) * mp.mpf("3600.0"), 0)
        for j in range(4):
            v = v + mp.mpf(row[j + 1]) * tt[j]
        rad = v * ARCSEC_TO_RAD
        reduced = rad.v - mp.floor(rad.v / two_pi) * two_pi
        out.append(Dual(reduced, rad.dv))
    return out


def mean_sun_position(t: Dual):
    eps = mp.mpf("23.439291") - mp.mpf("0.0130042") * t
    sine = dsin(eps * DEG_TO_RAD)
    cose = dcos(eps * DEG_TO_RAD)
    ms = mp.mpf("357.5277233") + mp.mpf("35999.05034") * t
    ls = (
        mp.mpf("280.460")
        + mp.mpf("36000.770") * t
        + mp.mpf("1.914666471") * dsin(ms * DEG_TO_RAD)
        + mp.mpf("0.019994643") * dsin(2 * ms * DEG_TO_RAD)
    )
    rs = MONTENBRUCK_AU_M * (
        mp.mpf("1.000140612")
        - mp.mpf("0.016708617") * dcos(ms * DEG_TO_RAD)
        - mp.mpf("0.000139589") * dcos(2 * ms * DEG_TO_RAD)
    )
    sinl = dsin(ls * DEG_TO_RAD)
    cosl = dcos(ls * DEG_TO_RAD)
    return [rs * cosl, rs * cose * sinl, rs * sine * sinl]


def sun_moon_gcrs_dual(tt_seconds_f64: float):
    tt_sec = Dual(mp.mpf(tt_seconds_f64), mp.mpf("1.0"))
    tdb_sec = tt_sec + tdb_minus_tt_seconds(tt_sec)
    first = tdb_sec - tdb_minus_tt_seconds(tdb_sec)
    tt_from_tdb = tdb_sec - tdb_minus_tt_seconds(first)
    t = tt_from_tdb / CENTURY_SECONDS
    jd_tdb = J2000_JD + tdb_sec / SECONDS_PER_DAY

    f = ast_args(t)
    eps = mp.mpf("23.439291") - mp.mpf("0.0130042") * t
    sine = dsin(eps * DEG_TO_RAD)
    cose = dcos(eps * DEG_TO_RAD)

    mean_sun = mean_sun_position(t)

    lm = (
        mp.mpf("218.32")
        + mp.mpf("481267.883") * t
        + mp.mpf("6.29") * dsin(f[0])
        - mp.mpf("1.27") * dsin(f[0] - 2 * f[3])
        + mp.mpf("0.66") * dsin(2 * f[3])
        + mp.mpf("0.21") * dsin(2 * f[0])
        - mp.mpf("0.19") * dsin(f[1])
        - mp.mpf("0.11") * dsin(2 * f[2])
    )
    pm = (
        mp.mpf("5.13") * dsin(f[2])
        + mp.mpf("0.28") * dsin(f[0] + f[2])
        - mp.mpf("0.28") * dsin(f[2] - f[0])
        - mp.mpf("0.17") * dsin(f[2] - 2 * f[3])
    )
    parallax = (
        mp.mpf("0.9508")
        + mp.mpf("0.0518") * dcos(f[0])
        + mp.mpf("0.0095") * dcos(f[0] - 2 * f[3])
        + mp.mpf("0.0078") * dcos(2 * f[3])
        + mp.mpf("0.0028") * dcos(2 * f[0])
    )
    rm = WGS84_A_M / dsin(parallax * DEG_TO_RAD)
    sinlm = dsin(lm * DEG_TO_RAD)
    coslm = dcos(lm * DEG_TO_RAD)
    sinp = dsin(pm * DEG_TO_RAD)
    cosp = dcos(pm * DEG_TO_RAD)
    mean_moon = [
        rm * cosp * coslm,
        rm * (cose * cosp * sinlm - sine * sinp),
        rm * (sine * cosp * sinlm + cose * sinp),
    ]

    eps0 = Dual(mp.mpf("84381.406") * ARCSEC_TO_RAD, 0)
    psia = (
        (
            (
                (mp.mpf("-0.0000000951") * t + mp.mpf("0.000132851")) * t
                - mp.mpf("0.00114045")
            )
            * t
            - mp.mpf("1.0790069")
        )
        * t
        + mp.mpf("5038.481507")
    ) * t
    omegaa = (
        (
            (
                (mp.mpf("0.0000003337") * t - mp.mpf("0.000000467")) * t
                - mp.mpf("0.00772503")
            )
            * t
            + mp.mpf("0.0512623")
        )
        * t
        - mp.mpf("0.025754")
    ) * t + mp.mpf("84381.406")
    chia = (
        (
            (
                (mp.mpf("-0.0000000560") * t + mp.mpf("0.000170663")) * t
                - mp.mpf("0.00121197")
            )
            * t
            - mp.mpf("2.3814292")
        )
        * t
        + mp.mpf("10.556403")
    ) * t

    def q_axis(axis: int, angle: Dual):
        half = angle * mp.mpf("0.5")
        q = [Dual(0, 0)] * 4
        q[0] = dcos(half)
        q[axis + 1] = dsin(half)
        return q

    def q_compose(a, b):
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return [
            b0 * a0 - (b1 * a1 + b2 * a2 + b3 * a3),
            b1 * a0 + b0 * a1 + (b2 * a3 - b3 * a2),
            b2 * a0 + b0 * a2 + (b3 * a1 - b1 * a3),
            b3 * a0 + b0 * a3 + (b1 * a2 - b2 * a1),
        ]

    def q_revert(q):
        return [-q[0], q[1], q[2], q[3]]

    def q_apply(q, v):
        q0, q1, q2, q3 = q
        x, y, z = v
        s = q1 * x + q2 * y + q3 * z
        return [
            mp.mpf("2") * (q0 * (x * q0 - (q2 * z - q3 * y)) + s * q1) - x,
            mp.mpf("2") * (q0 * (y * q0 - (q3 * x - q1 * z)) + s * q2) - y,
            mp.mpf("2") * (q0 * (z * q0 - (q1 * y - q2 * x)) + s * q3) - z,
        ]

    # EME2000 frame bias (IERS 2010, Orekit MOD frame)
    eps_bias = mp.mpf("84381.448") * ARCSEC_TO_RAD
    xi = Dual(mp.mpf("-0.041775") * ARCSEC_TO_RAD * mp.sin(eps_bias), 0)
    eta = Dual(mp.mpf("-0.0068192") * ARCSEC_TO_RAD, 0)
    alpha = Dual(mp.mpf("-0.0146") * ARCSEC_TO_RAD, 0)
    bias = q_compose(q_axis(0, -eta), q_compose(q_axis(1, xi), q_axis(2, alpha)))

    # EME2000 to MOD precession at TT
    prec = q_compose(
        q_compose(
            q_compose(q_axis(2, chia * ARCSEC_TO_RAD), q_axis(0, -(omegaa * ARCSEC_TO_RAD))),
            q_axis(2, -(psia * ARCSEC_TO_RAD)),
        ),
        q_axis(0, eps0),
    )
    mod_to_gcrs = q_revert(q_compose(prec, bias))

    return q_apply(mod_to_gcrs, mean_sun), q_apply(mod_to_gcrs, mean_moon)


def bits(x: mp.mpf) -> str:
    return struct.pack(">d", float(x)).hex()


def main():
    # Epochs spanning 1990 through 2050, J2000.0, and the 2020-06-25 G03 arc.
    epochs = [
        -315576000.0,       # ~1990-01-01 TT
        0.0,                # J2000.0 TT
        646272069.184,      # 2020-06-25 00:00:00 GPS
        646300869.184,      # +8 h
        646329669.184,      # +16 h
        646358469.184,      # +24 h
        646272069.12345679, # fractional eclipse epoch
        1577880000.0,       # ~2050-01-01 TT
    ]
    samples = []
    for tt_s in epochs:
        sun, moon = sun_moon_gcrs_dual(tt_s)
        samples.append(
            {
                "tt_j2000_s": bits(mp.mpf(tt_s)),
                "sun_m": [bits(c.v) for c in sun],
                "sun_rate_m_s": [bits(c.dv) for c in sun],
                "moon_m": [bits(c.v) for c in moon],
                "moon_rate_m_s": [bits(c.dv) for c in moon],
            }
        )
    doc = {
        "provenance": {
            "generator": "fixtures-generators/sun_moon_series_mpmath/generate.py",
            "oracle": f"mpmath {mp.__version__} ({mp.mp.dps} decimal digits), exact dual-number differentiation of Montenbruck & Gill 3.3.2/3.3.3 + IAU 1980 Delaunay + IAU 2006 precession/bias",
            "mpmath": mp.__version__,
            "dps": mp.mp.dps,
        },
        "samples": samples,
    }
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
