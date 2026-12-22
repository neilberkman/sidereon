#!/usr/bin/env python3
"""Correctly rounded reference values of the two-body conversions.

Each value is the exact result of the conversion for the given doubles, computed
with 1400-bit mpmath arithmetic and rounded once to the nearest double, ties to
even. An angle that rounds to the double 2*pi is zero. The generator stops when a
value lies too close to a midpoint of two doubles to be rounded with certainty.

The halfway cases have an exact result that lies midway between two doubles, which
no number of digits can tell from its neighbourhood. Their outputs come from
rational arithmetic on closed forms.

One line per case: the conversion, its inputs, "=", and its outputs, as the
hexadecimal bits of the doubles, "-" for an element that the orbit type leaves
undefined. A conversion that ends in "-" uses the retrograde factor I = -1.

Usage:
    python3 twobody_rounded.py > ../../tests/fixtures/astrodynamics/twobody_rounded.bits
"""

import math
import platform
import random
import struct
from fractions import Fraction as Q

import mpmath as mp

mp.mp.prec = 1400
PI, TAU = +mp.pi, 2 * mp.pi
DTAU, DPI = 2 * math.pi, math.pi
MU_E = 398600.4418
M = mp.mpf


def bits(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def rnd(x):
    """Nearest double, ties to even, from the integer mantissa."""
    x = M(x)
    if x == 0:
        return 0.0
    s, man, e, bc = x._mpf_
    man = int(man)
    drop = bc - 53
    if drop > 0:
        q, r = divmod(man, 1 << drop)
        half = 1 << (drop - 1)
        if r > half or (r == half and q & 1):
            q += 1
        # a value this close to a midpoint without being one needs more digits
        if r != half and abs(r - half) < (half >> 700 if half >> 700 else 1):
            raise ArithmeticError("midpoint not resolved")
        man, e = q, e + drop
    v = math.ldexp(man, e)
    return -v if s else v


def turn(x):
    x = M(x)
    k = mp.floor(x / TAU)
    x = x - k * TAU
    r = rnd(x)
    return 0.0 if r >= DTAU else r


def centered(x):
    return x - TAU * mp.nint(x / TAU)


def par(e):
    return abs(e - 1.0) < 1e-10


def newton(f, df, lo, hi, x):
    for _ in range(4000):
        fx = f(x)
        if fx == 0:
            return x
        if fx < 0:
            lo = x
        else:
            hi = x
        c = x - fx / df(x)
        if not lo < c < hi:
            c = (lo + hi) / 2
        if abs(c - x) <= abs(c) * M(2) ** -1200:
            return c
        x = c
    raise ArithmeticError("no convergence")


def xsin(x):
    """x - sin x without cancellation"""
    if abs(x) > 1e-3:
        return x - mp.sin(x)
    t, s, k = x ** 3 / 6, M(0), 3
    while abs(t) > abs(x) ** 3 * M(2) ** -1390:
        s += t
        t = -t * x * x / ((k + 1) * (k + 2))
        k += 2
    return s


def sinhx(x):
    if abs(x) > 1e-3:
        return mp.sinh(x) - x
    t, s, k = x ** 3 / 6, M(0), 3
    while abs(t) > abs(x) ** 3 * M(2) ** -1390:
        s += t
        t = t * x * x / ((k + 1) * (k + 2))
        k += 2
    return s


def mid_of_mean(m, e, parab):
    if m == 0:
        return M(0)
    s, a = (1, m) if m > 0 else (-1, -m)
    if parab:
        return s * 2 * mp.sinh(mp.asinh(M(1.5) * a) / 3)
    if e < 1:
        if e == 0:
            return s * a
        x0 = min(a / (1 - e), mp.cbrt(6 * a / e), a + e)
        return s * newton(lambda x: (1 - e) * x + e * xsin(x) - a, lambda x: 1 - e * mp.cos(x), M(0), M(8), x0)
    hi = mp.log(2 * a / e + 2) + 2 if a / e > 1 else 2 * min(a / (e - 1), mp.cbrt(6 * a / e))
    return s * newton(lambda x: (e - 1) * mp.sinh(x) + sinhx(x) - a, lambda x: e * mp.cosh(x) - 1, M(0), hi, hi / 2)


def nu_of_mid(x, e, parab):
    if parab:
        return 2 * mp.atan(x)
    if e == 0:
        return x
    if e < 1:
        return 2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(x / 2), mp.sqrt(1 - e) * mp.cos(x / 2))
    return 2 * mp.atan(mp.sqrt((e + 1) / (e - 1)) * mp.tanh(x / 2))


def mean_of_mid(x, e, parab):
    if parab:
        return x + x ** 3 / 3
    if e < 1:
        return (1 - e) * x + e * xsin(x)
    return (e - 1) * mp.sinh(x) + sinhx(x)


def mid_of_nu(nu, e, parab):
    if parab:
        return mp.tan(centered(nu) / 2)
    if e == 0:
        return centered(nu)
    if e < 1:
        nu = centered(nu)
        return 2 * mp.atan2(mp.sqrt(1 - e) * mp.sin(nu / 2), mp.sqrt(1 + e) * mp.cos(nu / 2))
    return mp.asinh(mp.sqrt((e - 1) * (e + 1)) * mp.sin(nu) / (1 + e * mp.cos(nu)))


def z1(x):
    return 0.0 if abs(x) < 1e-20 else x


def pair(x, y):
    n = math.hypot(x, y)
    if n < 1e-20:
        return 0.0, 0.0
    return (0.0 if abs(x) < 1e-20 * n else x), (0.0 if abs(y) < 1e-20 * n else y)


def ang_or(x, e):
    return turn(x) if e < 1 and not par(e) else rnd(x)


# ---- scalar conversions ---------------------------------------------------


def f_mean_to_eccentric(a):
    m, e = z1(a[0]), z1(a[1])
    if e < 1 and not par(e):
        return [turn(mid_of_mean(centered(M(m)), M(e), False))]
    return [rnd(mid_of_mean(M(m), M(e), par(e)))]


def f_mean_to_true(a):
    m, e = z1(a[0]), z1(a[1])
    ell = e < 1 and not par(e)
    x = mid_of_mean(centered(M(m)) if ell else M(m), M(e), par(e))
    return [turn(nu_of_mid(x, M(e), par(e)))]


def f_eccentric_to_mean(a):
    x, e = z1(a[0]), z1(a[1])
    ell = e < 1 and not par(e)
    return [ang_or(mean_of_mid(centered(M(x)) if ell else M(x), M(e), par(e)), e)]


def f_eccentric_to_true(a):
    x, e = z1(a[0]), z1(a[1])
    ell = e < 1 and not par(e)
    return [turn(nu_of_mid(centered(M(x)) if ell else M(x), M(e), par(e)))]


def f_true_to_eccentric(a):
    nu, e = z1(a[0]), z1(a[1])
    return [ang_or(mid_of_nu(M(nu), M(e), par(e)), e)]


def f_true_to_mean(a):
    nu, e = z1(a[0]), z1(a[1])
    return [ang_or(mean_of_mid(mid_of_nu(M(nu), M(e), par(e)), M(e), par(e)), e)]


def f_propagate_kepler(a):
    p, sma, e, incl, raan, argp, nu, mu, dt = a
    e, nu = z1(e), z1(nu)
    q = par(e)
    m0 = mean_of_mid(mid_of_nu(M(nu), M(e), q), M(e), q)
    dm = 2 * mp.sqrt(M(mu) / M(p) ** 3) * M(dt) if q else mp.sqrt(M(mu) / abs(M(sma)) ** 3) * M(dt)
    m1 = m0 + dm
    if e < 1 and not q:
        if abs(dm) > 1e9:
            return None
        m1 = centered(m1)
    elif abs(m1) > 1e24:
        return None
    return [turn(nu_of_mid(mid_of_mean(m1, M(e), q), M(e), q))]


def f_semi_major_axis(a):
    p, e = a
    return [math.inf if par(e) else rnd(M(p) / ((1 - M(e)) * (1 + M(e))))]


# ---- states ---------------------------------------------------------------


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def clean(v):
    n = math.hypot(*v)
    return [M(0.0 if abs(c) < 1e-20 * n else c) for c in v]


def state(a):
    r, v, mu = clean(a[:3]), clean(a[3:6]), M(a[6])
    rm, vm = mp.sqrt(dot(r, r)), mp.sqrt(dot(v, v))
    h = cross(r, v)
    hm = mp.sqrt(dot(h, h))
    if hm < 1.0001e-15 * rm * vm:
        return None
    c, rv = dot(v, v) - mu / rm, dot(r, v)
    ev = [(c * r[k] - rv * v[k]) / mu for k in range(3)]
    e = mp.sqrt(dot(ev, ev))
    return r, v, mu, rm, h, hm, ev, e


NAN = math.nan


def coe_type(e, i):
    return e < 1e-10, i < 1e-10 or abs(DPI - i) < 1e-10


def f_rv2coe(a):
    s = state(a)
    if s is None:
        return None
    r, v, mu, rm, h, hm, ev, e = s
    ed = rnd(e)
    incl = mp.atan2(mp.sqrt(h[0] ** 2 + h[1] ** 2), h[2])
    i = rnd(incl)
    energy = 2 * mu / rm - dot(v, v)
    sma = math.inf if energy == 0 else rnd(mu / energy)
    circ, eq = coe_type(ed, i)
    raan = argp = nu = arglat = truelon = lonper = NAN
    node = lambda u: turn(mp.atan2(u[2] * hm, h[0] * u[1] - h[1] * u[0]))
    lon = lambda u: turn(mp.atan2(-u[1] if h[2] < 0 else u[1], u[0]))
    if not circ:
        nu = turn(mp.atan2(dot(h, cross(ev, r)) / hm, dot(ev, r)))
    if not eq:
        raan = turn(mp.atan2(h[0], -h[1]))
        if circ:
            arglat = node(r)
        else:
            argp = node(ev)
    elif circ:
        truelon = lon(r)
    else:
        lonper = lon(ev)
    return [rnd(hm * hm / mu), sma, ed, i, raan, argp, nu, arglat, truelon, lonper]


def eqstate(a, I):
    s = state(a)
    if s is None:
        return None
    r, v, mu, rm, h, hm, ev, e = s
    i = rnd(mp.atan2(mp.sqrt(h[0] ** 2 + h[1] ** 2), h[2]))
    if (I == 1 and abs(DPI - i) < 1e-10) or (I == -1 and i < 1e-10):
        return None
    d = (hm - I * h[2]) / (h[0] ** 2 + h[1] ** 2) if I * h[2] < 0 else 1 / (hm + I * h[2])
    hi, ki = -h[1] * d, h[0] * d
    px = lambda u: (u[0] - I * u[2] * ki, I * u[1] + u[2] * hi)
    return s, hi, ki, px


def f_rv2mee(a, I=1):
    q = eqstate(a, I)
    if q is None:
        return None
    (r, v, mu, rm, h, hm, ev, e), hi, ki, px = q
    f, g = px(ev)
    x, y = px(r)
    return [rnd(hm * hm / mu), rnd(f), rnd(g), rnd(hi), rnd(ki), turn(mp.atan2(y, x))]


def f_rv2eq(a, I=1):
    q = eqstate(a, I)
    if q is None:
        return None
    (r, v, mu, rm, h, hm, ev, e), hi, ki, px = q
    ed = rnd(e)
    if par(ed):
        return None
    f, g = px(ev)
    x, y = px(r)
    c = dot(v, v) - mu / rm
    rv = dot(r, v)
    sma = mu / (2 * mu / rm - dot(v, v))
    if ed < 1:
        if e == 0:
            lam = mp.atan2(y, x)
        else:
            es, ec = rv / mp.sqrt(mu * sma), rm * c / mu
            lam = mp.atan2(g, f) + mp.atan2(es, ec) - es
        return [rnd(sma), rnd(g), rnd(f), rnd(ki), rnd(hi), turn(lam)]
    sh = mp.sqrt(e * e - 1) / e * rv / hm
    hh, kk = pair(rnd(g), rnd(f))
    gg, ff = (g if hh != 0 else M(0)), (f if kk != 0 else M(0))
    lam = mp.atan2(gg, ff) + e * sh - mp.asinh(sh)
    return [rnd(sma), hh, kk, rnd(ki), rnd(hi), rnd(lam)]


def f_coe2rv(a):
    p, sma, e, incl, raan, argp, nu, mu = a
    e, incl, raan, argp, nu = (M(z1(x)) for x in (e, incl, raan, argp, nu))
    p, mu = M(p), M(mu)
    w = 1 + e * mp.cos(nu)
    if (e > 1 or par(float(e))) and w < 1.0000001e-9:
        return None
    r, s = p / w, mp.sqrt(mu / p)
    out = []
    for x, y in ((r * mp.cos(nu), r * mp.sin(nu)), (-s * mp.sin(nu), s * (e + mp.cos(nu)))):
        A = x * mp.cos(argp) - y * mp.sin(argp)
        B = x * mp.sin(argp) + y * mp.cos(argp)
        out += [rnd(A * mp.cos(raan) - B * mp.cos(incl) * mp.sin(raan)), rnd(A * mp.sin(raan) + B * mp.cos(incl) * mp.cos(raan)), rnd(B * mp.sin(incl))]
    return out


def inertial(X, Y, h, k, I):
    z = 2 * (h * Y - I * k * X) / (1 + h * h + k * k)
    return [rnd(X + I * k * z), rnd(I * (Y - h * z)), rnd(z)]


def pole(t, I):
    """rounded inclination, or None at the singular pole"""
    i = rnd(2 * mp.atan(t) if I == 1 else (2 * mp.atan2(1, t)))
    if (I == 1 and abs(DPI - i) < 1e-10) or (I == -1 and i < 1e-10):
        return None
    return i


def eqin(a, I):
    sma, h, k, p, q, lam = a[:6]
    h, k = pair(h, k)
    p, q = pair(p, q)
    lam = z1(lam)
    e = mp.sqrt(M(h) ** 2 + M(k) ** 2)
    ed = rnd(e)
    i = pole(mp.sqrt(M(p) ** 2 + M(q) ** 2), I)
    if par(ed) or i is None or (ed > 1) != (sma < 0):
        return None
    varpi = mp.atan2(M(h), M(k)) if e != 0 else M(0)
    m = M(lam) - varpi
    x = mid_of_mean(centered(m) if ed < 1 else m, e, False)
    return M(sma), M(h), M(k), M(p), M(q), e, ed, i, varpi, x


def f_eq2rv(a, I=1):
    q = eqin(a, I)
    if q is None:
        return None
    sma, h, k, p, q_, e, ed, i, varpi, x = q
    mu = M(a[6])
    cw, sw = (k / e, h / e) if e != 0 else (M(1), M(0))
    if ed < 1:
        b = mp.sqrt(1 - e * e)
        X, Y = sma * (mp.cos(x) - e), sma * b * mp.sin(x)
        s = mp.sqrt(mu / sma) / (1 - e * mp.cos(x))
        VX, VY = -s * mp.sin(x), s * b * mp.cos(x)
    else:
        b, A = mp.sqrt(e * e - 1), -sma
        X, Y = A * (e - mp.cosh(x)), A * b * mp.sinh(x)
        s = mp.sqrt(mu / A) / (e * mp.cosh(x) - 1)
        VX, VY = -s * mp.sinh(x), s * b * mp.cosh(x)
    return inertial(X * cw - Y * sw, X * sw + Y * cw, q_, p, I) + inertial(VX * cw - VY * sw, VX * sw + VY * cw, q_, p, I)


def f_eq2mee(a, I=1):
    q = eqin(a, I)
    if q is None:
        return None
    sma, h, k, p, q_, e, ed, i, varpi, x = q
    return [rnd(sma * (1 - h * h - k * k)), float(k), float(h), float(q_), float(p), turn(varpi + nu_of_mid(x, e, False))]


def coe_out(p, sma, ed, i, node, varpi, L, I):
    circ, eq = coe_type(ed, i)
    raan = argp = nu = arglat = truelon = lonper = NAN
    if not circ:
        nu = turn(L - varpi)
    if not eq:
        raan = turn(node)
        if circ:
            arglat = turn(L - I * node)
        else:
            argp = turn(varpi - I * node)
    elif circ:
        truelon = turn(L)
    else:
        lonper = turn(varpi)
    return [p, sma, ed, i, raan, argp, nu, arglat, truelon, lonper]


def f_eq2coe(a, I=1):
    q = eqin(a, I)
    if q is None:
        return None
    sma, h, k, p, q_, e, ed, i, varpi, x = q
    node = mp.atan2(p, q_) if (p, q_) != (0, 0) else M(0)
    return coe_out(rnd(sma * (1 - h * h - k * k)), a[0], ed, i, node, varpi, varpi + nu_of_mid(x, e, False), I)


def meein(a, I):
    p, f, g, h, k, l = a[:6]
    f, g = pair(f, g)
    h, k = pair(h, k)
    l = M(z1(l))
    p, f, g, h, k = map(M, (p, f, g, h, k))
    e = mp.sqrt(f * f + g * g)
    ed = rnd(e)
    i = pole(mp.sqrt(h * h + k * k), I)
    w = 1 + f * mp.cos(l) + g * mp.sin(l)
    if i is None or w <= 0 or ((ed > 1 or par(ed)) and w < 1.0000001e-9):
        return None
    return p, f, g, h, k, l, e, ed, i, w


def f_mee2rv(a, I=1):
    q = meein(a, I)
    if q is None:
        return None
    p, f, g, h, k, l, e, ed, i, w = q
    s = mp.sqrt(M(a[6]) / p)
    sl, cl = mp.sin(l), mp.cos(l)
    return inertial(p / w * cl, p / w * sl, h, k, I) + inertial(-s * (sl + g), s * (cl + f), h, k, I)


def f_mee2coe(a, I=1):
    q = meein(a, I)
    if q is None:
        return None
    p, f, g, h, k, l, e, ed, i, w = q
    node = mp.atan2(k, h) if (h, k) != (0, 0) else M(0)
    varpi = mp.atan2(g, f) if e != 0 else M(0)
    sma = math.inf if par(ed) else rnd(p / (1 - f * f - g * g))
    return coe_out(a[0], sma, ed, i, node, varpi, l, I)


def f_mee2eq(a, I=1):
    q = meein(a, I)
    if q is None:
        return None
    p, f, g, h, k, l, e, ed, i, w = q
    if par(ed):
        return None
    varpi = mp.atan2(g, f) if e != 0 else M(0)
    nu = centered(l - varpi)
    lam = varpi + mean_of_mid(mid_of_nu(nu, e, False), e, False)
    return [rnd(p / (1 - f * f - g * g)), float(g), float(f), float(k), float(h), turn(lam) if ed < 1 else rnd(lam)]


def coein(a, I):
    p, sma, e, incl, raan, argp, nu = a[:7]
    e, incl, raan, argp, nu = (z1(x) for x in (e, incl, raan, argp, nu))
    if (I == 1 and abs(DPI - incl) < 1e-10) or (I == -1 and incl < 1e-10):
        return None
    t = mp.tan(M(incl) / 2)
    t = t if I == 1 else 1 / t
    return M(e), t, M(raan), I * M(raan) + M(argp), M(nu)


def f_coe2mee(a, I=1):
    q = coein(a, I)
    if q is None:
        return None
    e, t, raan, varpi, nu = q
    if (e > 1 or par(float(e))) and 1 + e * mp.cos(nu) < 1.0000001e-9:
        return None
    return [a[0], rnd(e * mp.cos(varpi)), rnd(e * mp.sin(varpi)), rnd(t * mp.cos(raan)), rnd(t * mp.sin(raan)), turn(varpi + nu)]


def f_coe2eq(a, I=1):
    q = coein(a, I)
    if q is None or par(a[2]):
        return None
    e, t, raan, varpi, nu = q
    if e > 1 and 1 + e * mp.cos(nu) < 1.0000001e-9:
        return None
    m = mean_of_mid(mid_of_nu(nu, e, False), e, False)
    h, k = rnd(e * mp.sin(varpi)), rnd(e * mp.cos(varpi))
    if e < 1:
        lam = turn(varpi + m)
    else:
        h, k = pair(h, k)
        v = centered(varpi)
        if h == 0:
            v = PI if k < 0 else M(0)
        lam = rnd(v + m)
    return [a[1], h, k, rnd(t * mp.sin(raan)), rnd(t * mp.cos(raan)), lam]


FN = {k[2:]: v for k, v in globals().items() if k.startswith("f_")}
for _n in ("rv2mee", "rv2eq", "eq2rv", "eq2mee", "eq2coe", "mee2rv", "mee2coe", "mee2eq", "coe2mee", "coe2eq"):
    FN[_n + "-"] = (lambda g: lambda a: g(a, -1))(FN[_n])

# ---- inputs ----------------------------------------------------------------


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def logu(self, lo, hi):
        return 10 ** self.r.uniform(math.log10(lo), math.log10(hi))

    def sgn(self):
        return self.r.choice((-1.0, 1.0))

    def angle(self, kind):
        """[0, 2 pi) for ordinary orbits, else edges and the whole range"""
        r = self.r
        if kind == "ord":
            return r.uniform(0, DTAU)
        c = r.random()
        if c < 0.3:
            return r.uniform(-DTAU, DTAU)
        if c < 0.45:
            return self.sgn() * self.logu(1e-20, 1.0)
        if c < 0.6:
            return self.sgn() * self.logu(1.0, 1e9)
        if c < 0.8:
            return r.choice([0.0, DPI / 2, DPI, 1.5 * DPI, DTAU, DPI / 3, DPI / 4, 1.0, 2.0, 0.5]) * self.sgn()
        return r.choice([DPI / 2, DPI, DTAU]) * self.sgn() + self.sgn() * self.logu(1e-15, 1e-1)

    def ecc(self, kind, conic=None):
        r = self.r
        conic = conic or r.choice(("ell", "ell", "par", "hyp"))
        if kind == "ord":
            return {"ell": r.uniform(0.0005, 0.05) if r.random() < 0.7 else r.uniform(0.0, 0.9), "par": 1.0, "hyp": r.uniform(1.05, 5.0)}[conic]
        if conic == "ell":
            c = r.random()
            if c < 0.15:
                return r.choice([0.0, 0.0, 0.5, 0.25, 0.1, 0.01, 0.001])
            return r.uniform(0, 1 - 1e-9) if c < 0.4 else 1 - self.logu(1.1e-10, 0.5) if c < 0.7 else self.logu(1e-20, 1e-1)
        if conic == "par":
            return r.choice([1.0, 1.0, 1 - 5e-11, 1 + 5e-11])
        return 1 + self.logu(1.1e-10, 1.0) if r.random() < 0.5 else self.logu(2.0, 1e6) if r.random() < 0.7 else r.uniform(1.0001, 5.0)

    def incl(self, kind):
        r = self.r
        if kind == "ord":
            return r.uniform(0.02, 3.1)
        return r.choice([r.uniform(0.0, DPI), r.uniform(0.0, DPI), 0.0, DPI, DPI / 2, self.logu(1e-19, 1e-3), DPI - self.logu(1e-15, 1e-3), DPI / 2 + self.sgn() * self.logu(1e-15, 1e-3)])

    def size(self, kind):
        return self.r.uniform(6600.0, 45000.0) if kind == "ord" else self.logu(1e-9, 1e15) if self.r.random() < 0.6 else self.r.choice([7000.0, 6778.137, 26560.0, 42164.0, 1.0, 384400.0])

    def mu(self, kind):
        return MU_E if kind == "ord" or self.r.random() < 0.4 else self.r.choice([1.0, 398600.5, 132712440018.0]) if self.r.random() < 0.3 else self.logu(1e-9, 1e15)

    def open_nu(self, e, kind):
        lim = math.acos(-1.0 / e) if e > 1 + 1e-10 else DPI
        if kind == "ord" or self.r.random() < 0.4:
            nu = self.sgn() * self.r.uniform(0, 0.97) * lim
        elif self.r.random() < 0.3:
            nu = self.r.choice([0.0, self.sgn() * self.logu(1e-20, 1e-1)])
        else:
            w = self.logu(1.01e-9, 1.0 + e)
            nu = self.sgn() * math.acos(max(-1.0, min(1.0, (w - 1.0) / e)))
        return nu + DTAU if nu < 0 and self.r.random() < 0.3 and kind == "edge" else nu

    def nu(self, e, kind):
        return self.open_nu(e, kind) if e > 1 or par(e) else self.angle(kind)

    def coe(self, kind, conic=None):
        e = self.ecc(kind, conic)
        p = self.size(kind)
        a = math.inf if par(e) else p / ((1 - e) * (1 + e))
        return [p, a, e, self.incl(kind), self.angle(kind), self.angle(kind), self.nu(e, kind)]

    def state(self, kind):
        r = self.r
        while True:
            if kind == "edge" and r.random() < 0.25:
                # short decimal numbers: circular, equatorial, polar, at an apsis
                R = r.choice([7000.0, 6778.137, 42164.0, 1.0, 10000.0])
                mu = r.choice([MU_E, 1.0]) if R != 1.0 else 1.0
                s = math.sqrt(mu / R) * r.choice([1.0, 1.0, r.uniform(0.6, 1.8), math.sqrt(2.0), 1 + self.sgn() * self.logu(1e-15, 1e-2)])
                i = r.choice([0.0, DPI / 2, DPI, r.uniform(0, DPI), self.logu(1e-12, 1e-2)])
                g = r.choice([0.0, 0.0, r.uniform(-1, 1), self.logu(1e-18, 1e-3)])
                v = [s * math.sin(g), s * math.cos(g) * math.cos(i), s * math.cos(g) * math.sin(i)]
                x = [R, 0.0, 0.0]
                if r.random() < 0.3:
                    x, v = [x[1], x[0], x[2]], [v[1], v[0], v[2]]
                return x + v + [mu]
            c = self.coe(kind)
            mu = self.mu(kind)
            with mp.workprec(200):
                s = f_coe2rv(c + [mu])
            if s is None:
                continue
            rn, vn = math.hypot(*s[:3]), math.hypot(*s[3:])
            if 1e-9 <= rn <= 1e15 and 1e-9 <= vn <= 1e9:
                return s + [mu]

    def tan(self, kind):
        r = self.r
        return math.tan(r.uniform(0.01, 1.5)) if kind == "ord" else r.choice([0.0, 1.0, math.tan(r.uniform(0, 1.55)), self.logu(1e-19, 1e-2), self.logu(1.0, 1.9e10)])

    def eqm(self, kind, form):
        r = self.r
        while True:
            conic = r.choice(("ell", "ell", "ell", "hyp") if form == "eq" else ("ell", "ell", "par", "hyp"))
            e = self.ecc(kind, conic)
            w = r.uniform(-DPI, DPI) if kind == "ord" or r.random() < 0.7 else r.choice([0.0, DPI / 2, DPI, self.logu(1e-19, 1e-2)])
            n = r.uniform(-DPI, DPI) if kind == "ord" or r.random() < 0.7 else r.choice([0.0, DPI / 2, DPI, self.logu(1e-19, 1e-2)])
            t = self.tan(kind)
            s, c = e * math.sin(w), e * math.cos(w)
            y, x = t * math.sin(n), t * math.cos(n)
            size, mu = self.size(kind), self.mu(kind)
            if form == "eq":
                if e < 1:
                    lam = self.angle(kind)
                else:
                    lam = math.atan2(s, c) + self.sgn() * (self.logu(1e-3, 1e3) if kind == "ord" else self.logu(1e-20, 0.99e24))
                return [size if e < 1 else -size, s, c, y, x, lam, mu]
            l = math.atan2(s, c) + self.nu(e, kind)
            if abs(l) > 1e9:
                continue
            return [size, c, s, x, y, l, mu]

    def make(self, fn, kind):
        r = self.r
        base = fn.rstrip("-")
        if base in ("mean_to_eccentric", "mean_to_true", "eccentric_to_mean", "eccentric_to_true", "true_to_eccentric", "true_to_mean"):
            conic = r.choice(("ell", "ell", "par", "hyp"))
            e = self.ecc(kind, conic)
            if base.startswith("true"):
                return [self.nu(e, kind), e]
            if conic == "ell":
                return [self.angle(kind), e]
            if kind == "ord":
                return [self.sgn() * self.logu(1e-3, 5.0 if base.startswith("eccentric") else 1e3), e]
            top = 0.99e24 if base.startswith("mean") else 0.99e12 if conic == "par" else 56.0
            return [r.choice([0.0, 1.0, self.sgn() * top]) if r.random() < 0.05 else self.sgn() * self.logu(1e-20, top), e]
        if base == "propagate_kepler":
            c = self.coe(kind)
            mu = self.mu(kind)
            q = par(c[2])
            n = 2 * math.sqrt(mu / c[0]) / c[0] if q else math.sqrt(mu / abs(c[1])) / abs(c[1])
            c[3] = min(max(c[3], 1e-3), 3.1)
            if kind == "ord":
                dt = self.sgn() * self.logu(1.0, 1e5)
            else:
                dt = self.sgn() * self.logu(1e-18, 0.9e9 if c[2] < 1 and not q else 1e22) / n
                dt = min(max(abs(dt), 1e-9), 1e15) * math.copysign(1.0, dt)
            if not 1e-9 <= abs(c[1]) <= 1e15 and not q:
                return self.make(fn, kind)
            return c + [mu, dt]
        if base == "semi_major_axis":
            return [self.size(kind), self.ecc(kind)]
        if base in ("rv2coe", "rv2mee", "rv2eq"):
            return self.state(kind)
        if base == "coe2rv":
            return self.coe(kind) + [self.mu(kind)]
        if base in ("coe2mee", "coe2eq"):
            while True:
                c = self.coe(kind, None if base == "coe2mee" else r.choice(("ell", "ell", "hyp")))
                if base == "coe2mee" or 1e-9 <= abs(c[1]) <= 1e15:
                    return c
        return self.eqm(kind, "eq" if base.startswith("eq") else "mee")


def bits_or_dash(x):
    return "-" if math.isnan(x) else f"{bits(x):016x}"


# Inputs with an exact answer that rounding errors hide: apsides on an axis, a
# difference of angles just below -2 pi, and sums halfway between two doubles.
SPECIAL = [
    ("rv2eq", [7000.0, 0.0, 0.0, 0.0, 5.5, 4.5, MU_E]),
    ("rv2eq", [7000.0, 0.0, 0.0, 0.0, 8.5, 0.0, MU_E]),
    ("rv2coe", [0.0, 7000.0, 0.0, -7.0, 0.0, 0.0, MU_E]),
    ("mee2eq", [7000.0, -0.25, 0.0, 0.5, 0.25, 0.0, MU_E]),
    ("eq2mee", [7000.0, 0.0, -0.25, 0.25, 0.5, 0.0, MU_E]),
    ("mee2coe", [7000.0, -0.7378472373820708, -0.674961389523417, 0.5402287051342738, -1.1467014702095937, -8.68386166498712, MU_E]),
    ("coe2mee", [7000.0, 7070.707070707071, 0.1, 0.5, 0.7000000000000001, 1.3, 2.9000000000000004]),
    ("coe2mee", [7000.0, 7070.707070707071, 0.1, 0.5, 1.1, 2.3000000000000003, 0.30000000000000004]),
    ("coe2eq", [7000.0, 7000.0, 0.0, 0.5, 0.7000000000000001, 1.3, 2.9000000000000004]),
]


# ---- halfway cases ----------------------------------------------------------


def halfway(x):
    """whether the fraction x lies midway between two doubles"""
    n, d = abs(x.numerator), x.denominator
    while n % 2 == 0:
        n //= 2
    return d & (d - 1) == 0 and n.bit_length() == 54


def root(x):
    """the double nearest to the square root of the fraction x, ties to even"""
    shift = 2 * (200 + max(0, x.denominator.bit_length() - x.numerator.bit_length()))
    scaled = x * 2**shift
    s = math.isqrt(scaled.numerator // scaled.denominator)
    # a digit below the last of s stands for the remainder
    return float(Q(2 * s + (s * s != scaled), 2 ** (shift // 2 + 1)))


def odd(gen, low, high):
    return gen.r.randrange(low, high) | 1


def at_apsis(gen, polar):
    """r = (R, 0, 0) and a speed of 1/2 across it with mu = 1: e = 1 - R / 4"""
    R = Q(odd(gen, 2**52, 2**53), 2**52)
    p, a, e = R * R / 4, R / (2 - R / 4), 1 - R / 4
    v = [0.0, 0.0, 0.5] if polar else [0.0, 0.5, 0.0]
    return [float(R), 0.0, 0.0, *v, 1.0], float(p), float(a), e


def half_rv2coe(gen):
    a, p, sma, e = at_apsis(gen, False)
    return a, e, [p, sma, float(e), 0.0, NAN, NAN, DPI, NAN, NAN, DPI]


def half_rv2coe_axis(gen):
    """a = m (2 m - 3), e = 1 - 3 / m, and p = 27 (2 m - 3)^2 / 9 m"""
    m = odd(gen, 2**26, int(2**26.5))
    R, mu = Q(3 * (2 * m - 3)), Q(3 * m)
    scale = Q(2) ** gen.r.randrange(-30, 21)
    sma, e, p = m * (2 * m - 3) * scale, 1 - Q(3, m), R * R / mu * scale
    a = [float(R * scale), 0.0, 0.0, 0.0, 1.0, 0.0, float(mu * scale)]
    return a, sma, [float(p), float(sma), float(e), 0.0, NAN, NAN, 0.0, NAN, NAN, 0.0]


def half_rv2mee(gen):
    a, p, sma, e = at_apsis(gen, True)
    return a, e, [p, -float(e), 0.0, 1.0, 0.0, 0.0]


def half_rv2eq(gen):
    a, p, sma, e = at_apsis(gen, True)
    return a, e, [sma, 0.0, -float(e), 0.0, 1.0, 0.0]


def half_coe2rv(gen):
    """periapsis on the x axis with p = 9 and mu = 1: v_y = (1 + e) / 3"""
    while True:
        e = Q(odd(gen, 2**52, 2**53), 2**55)
        if (1 + e) * 2**55 % 3 == 0:
            break
    sma = 9 / ((1 - e) * (1 + e))
    a = [9.0, float(sma), float(e), 0.0, 0.0, 0.0, 0.0, 1.0]
    return a, (1 + e) / 3, [float(9 / (1 + e)), 0.0, 0.0, 0.0, float((1 + e) / 3), 0.0]


def half_eq2rv(gen):
    """periapsis at mean longitude zero with a = mu = 1: r_x = 1 - k and a speed
    of sqrt((1 + k) / (1 - k)), turned by the inclination component q"""
    k = Q(odd(gen, 2**52, 2**53), 2**54)
    q = Q(math.tan(gen.r.uniform(0.05, 1.4)))
    speed = (1 + k) / (1 - k)
    y, z = (1 - q * q) / (1 + q * q), 2 * q / (1 + q * q)
    out = [float(1 - k), 0.0, 0.0, 0.0, math.copysign(root(speed * y * y), y), root(speed * z * z)]
    return [1.0, 0.0, float(k), 0.0, float(q), 0.0, 1.0], 1 - k, out


def half_mee2rv(gen):
    """periapsis at true longitude zero with p = mu = 1: r = 1 / (1 + f) and
    v_y = 1 + f"""
    f = Q(odd(gen, 2**52, 2**53), 2**53)
    k = Q(math.tan(gen.r.uniform(0.05, 1.4)))
    r = 1 / (1 + f)
    x, z = r * (1 - k * k) / (1 + k * k), -2 * k * r / (1 + k * k)
    return [1.0, float(f), 0.0, 0.0, float(k), 0.0, 1.0], 1 + f, [float(x), 0.0, float(z), 0.0, float(1 + f), 0.0]


def half_propagate_kepler(gen):
    """a circle of a = 9 and mu = 1 turns by one radian in 27 s"""
    u = Q(odd(gen, 2**51, 2**52), 2**53)
    return [9.0, 9.0, 0.0, 1.0, 0.5, 0.25, float(u), 1.0, 27.0], u + 1, [float(u + 1)]


HALFWAY = [
    ("rv2coe", half_rv2coe),
    ("rv2coe", half_rv2coe_axis),
    ("rv2mee", half_rv2mee),
    ("rv2mee-", half_rv2mee),
    ("rv2eq", half_rv2eq),
    ("rv2eq-", half_rv2eq),
    ("coe2rv", half_coe2rv),
    ("eq2rv", half_eq2rv),
    ("mee2rv", half_mee2rv),
    ("propagate_kepler", half_propagate_kepler),
]


def halfway_rows():
    gen = Gen(54)
    # a value that rounds down at 1280 bits and up by the even last bit
    R = Q(1.9647577811255668)
    e = 1 - R / 4
    out = [float(R * R / 4), float(R / (2 - R / 4)), float(e), 0.0, NAN, NAN, DPI, NAN, NAN, DPI]
    yield "rv2coe", [float(R), 0.0, 0.0, 0.0, 0.5, 0.0, 1.0], e, out
    for fn, make in HALFWAY:
        for _ in range(24):
            yield fn, *make(gen)


def main():
    print(f"# mpmath {mp.__version__}, Python {platform.python_version()}, {mp.mp.prec} bits")
    for index, fn in enumerate(FN):
        gen = Gen(1000 + index)
        rows = [a for f, a in SPECIAL if f == fn]
        rows += [gen.make(fn, "ord") for _ in range(12)]
        rows += [gen.make(fn, "edge") for _ in range(28)]
        for a in rows:
            out = FN[fn](a)
            if out is not None:
                print(fn, *map(bits_or_dash, a), "=", *map(bits_or_dash, out))
    for fn, a, value, out in halfway_rows():
        assert halfway(value), (fn, a)
        print(fn, *map(bits_or_dash, a), "=", *map(bits_or_dash, out))


if __name__ == "__main__":
    main()
