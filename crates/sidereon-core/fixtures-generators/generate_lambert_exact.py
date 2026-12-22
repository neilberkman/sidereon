#!/usr/bin/env python3
"""Exact solutions of Lambert's problem, rounded once to doubles.

Usage: python3 generate_lambert_exact.py OUTPUT.json

Requires mpmath 1.4.1; gmpy2 makes it faster. The random inputs use no function
of the platform's mathematics library, so the output is the same everywhere.

Method: universal variables with the Stumpff functions C and S. With
A = +-sqrt(|r1||r2| + r1.r2), minus for the long way, and

    y(z) = |r1| + |r2| + A (z S(z) - 1)/sqrt(C(z)),
    sqrt(GM) t(z) = (y/C)^(3/2) S + A sqrt(y),

the orbit is the root of t(z) = dt, where sqrt(z) is the change of the eccentric
anomaly: between 2 pi n and 2 pi (n + 1) for n full revolutions. The velocities
follow from the Lagrange coefficients. For a transfer angle of 180 degrees,
where A = 0, they follow from the radius after a change of the universal
variable and from the parameter p = 2 |r1||r2|/(|r1| + |r2|).

GM is the decimal 398600.4415 km^3/s^2.

Checks of every solution: the same doubles with 160 and with 260 digits, and the
position reached from r1 and v1 by a solution of Kepler's equation in universal
variables.
"""

import json
import math
import random
import struct
import sys
from fractions import Fraction

import mpmath
from mpmath import mp, mpf

GM = "398600.4415"
DIGITS = (160, 260)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def norm(a):
    return mp.sqrt(dot(a, a))


def stumpff(z):
    """C(z) and S(z)."""
    if abs(z) < 0.05:
        c, s, k = mpf(0), mpf(0), 0
        term_c, term_s = mpf(1) / 2, mpf(1) / 6
        while abs(term_c) > mp.eps / 1000:
            c += term_c
            s += term_s
            k += 1
            term_c *= -z / ((2 * k + 1) * (2 * k + 2))
            term_s *= -z / ((2 * k + 2) * (2 * k + 3))
        return c, s
    if z > 0:
        q = mp.sqrt(z)
        return 2 * mp.sin(q / 2) ** 2 / z, (q - mp.sin(q)) / (z * q)
    q = mp.sqrt(-z)
    return 2 * mp.sinh(q / 2) ** 2 / -z, (mp.sinh(q) - q) / (-z * q)


def find_root(f, a, b):
    """The root of f between a and b, where f has opposite signs
    (T. R. Chandrupatla, Advances in Engineering Software 28, 1997)."""
    fa, fb = f(a), f(b)
    assert (fa < 0) != (fb < 0), "no sign change"
    t = mpf(1) / 2
    for _ in range(3000):
        x = a + t * (b - a)
        fx = f(x)
        if (fx < 0) == (fa < 0):
            c, fc = a, fa
        else:
            c, b, fc, fb = b, a, fb, fa
        a, fa = x, fx
        best, fbest = (a, fa) if abs(fa) < abs(fb) else (b, fb)
        width = abs(b - a)
        limit = abs(best) * mp.eps * 1000 / width if width else mpf(1)
        if limit > 0.5 or fbest == 0:
            return best
        xi, phi = (a - b) / (c - b), (fa - fb) / (fc - fb)
        if phi * phi < xi and (1 - phi) ** 2 < 1 - xi:
            t = fa / (fb - fa) * fc / (fb - fc)
            t += (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb)
        else:
            t = mpf(1) / 2
        t = min(1 - limit, max(limit, t))
    raise RuntimeError("no convergence")


def without_negligible(v):
    """Components below 1e-20 of the length are zero."""
    square = sum(Fraction(x) ** 2 for x in v)
    return [0.0 if Fraction(x) ** 2 * 10**40 < square else x for x in v]


def is_same_line(a, b):
    """Whether the sine of the angle is below 1e-15."""
    a, b = [Fraction(x) for x in a], [Fraction(x) for x in b]
    w = cross(a, b)
    return dot(w, w) * 10**30 < dot(a, a) * dot(b, b)


def solve(r1, r2, v1, long, high, n, dt):
    """The velocities in the current precision, or the name of the error."""
    r1, r2, v1 = map(without_negligible, (r1, r2, v1))
    opposite = is_same_line(r1, r2)
    if opposite and dot([Fraction(x) for x in r1], [Fraction(x) for x in r2]) > 0:
        return "DegenerateGeometry"
    if opposite and (not any(v1) or is_same_line(r1, v1)):
        return "DegenerateGeometry"
    r1, r2, v1 = [[mpf(x) for x in v] for v in (r1, r2, v1)]
    gm, dt = mpf(GM), mpf(dt)
    n1, n2 = norm(r1), norm(r2)
    root_gm = mp.sqrt(gm)
    if opposite:
        a = mpf(0)
    else:
        along = dot(r1, r2)
        if along >= 0:
            a = mp.sqrt(n1 * n2 + along)
        else:
            a = norm(cross(r1, r2)) / mp.sqrt(n1 * n2 - along)
        if long:
            a = -a

    def shape(z):
        c, s = stumpff(z)
        return n1 + n2 + a * (z * s - 1) / mp.sqrt(c), c, s

    def time(z):
        y, c, s = shape(z)
        if y <= 0:
            return mpf(0)
        return ((y / c) ** 1.5 * s + a * mp.sqrt(y)) / root_gm

    # The square of the time is nearly linear for fast transfers.
    def miss(z):
        return time(z) ** 2 - dt**2

    if n == 0:
        end = 4 * mp.pi**2
        low = mpf(-1)
        while miss(low) > 0:
            low *= 2
        room = end / 2
        while miss(end - room) < 0:
            room /= 4
        z = find_root(miss, low, end - room)
    else:
        low, end = (2 * mp.pi * n) ** 2, (2 * mp.pi * (n + 1)) ** 2

        def rate(z):
            y, c, s = shape(z)
            chi = mp.sqrt(y / c)
            slope_c = (1 - z * s - 2 * c) / (2 * z)
            slope_s = (c - 3 * s) / (2 * z)
            return chi**3 * (slope_s - 3 * s * slope_c / (2 * c)) + a / 8 * (
                3 * s * mp.sqrt(y) / c + a / chi
            )

        room = (end - low) / 4
        while rate(low + room) > 0 or rate(end - room) < 0:
            room /= 4
        least = find_root(rate, low + room, end - room)
        if time(least) > dt:
            return "NoConvergence"
        solutions = []
        for border in (low, end):
            room = (least - border) / 2
            while miss(border + room) < 0:
                room /= 4
            z = find_root(miss, border + room, least)
            y, c, s = shape(z)
            solutions.append((y / (c * z), z))
        # The low-energy orbit has the smaller semi-major axis.
        solutions.sort()
        z = solutions[1 if high else 0][1]
    y, c, s = shape(z)
    if not opposite:
        f, g, rate_g = 1 - y / n1, a * mp.sqrt(y / gm), 1 - y / n2
        first = [(r2[i] - f * r1[i]) / g for i in range(3)]
        second = [(rate_g * r2[i] - r1[i]) / g for i in range(3)]
    else:
        # r(chi) = chi^2 C + (r.v/sqrt(GM)) chi (1 - z S) + r (1 - z C).
        chi = mp.sqrt(y / c)
        span, sine = chi**2 * c, chi * (1 - z * s)
        radial1 = root_gm / n1 * (n2 - n1 * (1 - z * c) - span) / sine
        radial2 = -root_gm / n2 * (n1 - n2 * (1 - z * c) - span) / sine
        moment = mp.sqrt(gm * 2 * n1 * n2 / (n1 + n2))
        w = cross(r1, v1)
        ahead = [x / (norm(w) * n1) for x in cross(w, r1)]
        first = [radial1 * r1[i] / n1 + moment / n1 * ahead[i] for i in range(3)]
        second = [-radial2 * r1[i] / n1 - moment / n2 * ahead[i] for i in range(3)]
        r2 = [-n2 / n1 * x for x in r1]
    check_by_propagation(r1, first, r2, second, n, dt, gm)
    return first + second


def check_by_propagation(r1, v1, r2, v2, n, dt, gm):
    """Kepler's equation in universal variables from r1 and v1."""
    n1, root_gm = norm(r1), mp.sqrt(gm)
    inverse_axis = 2 / n1 - dot(v1, v1) / gm
    sigma = dot(r1, v1) / root_gm

    def late(chi):
        z = inverse_axis * chi**2
        c, s = stumpff(z)
        path = sigma * chi**2 * c + (1 - inverse_axis * n1) * chi**3 * s + n1 * chi
        return path - root_gm * dt

    low, high = mpf(0), root_gm * dt / n1
    while late(high) < 0:
        high *= 2
    chi = find_root(late, low, high)
    z = inverse_axis * chi**2
    c, s = stumpff(z)
    f, g = 1 - chi**2 * c / n1, dt - chi**3 * s / root_gm
    reached = [f * r1[i] + g * v1[i] for i in range(3)]
    n2 = norm(reached)
    rate_f = root_gm / (n1 * n2) * chi * (z * s - 1)
    rate_g = 1 - chi**2 * c / n2
    speed = [rate_f * r1[i] + rate_g * v1[i] for i in range(3)]
    miss = norm([reached[i] - r2[i] for i in range(3)]) / norm(r2)
    miss += norm([speed[i] - v2[i] for i in range(3)]) / norm(v2)
    assert miss < mpf(10) ** -40, ("propagation", mp.nstr(miss, 5))
    turns = mp.sqrt(z) / (2 * mp.pi) if z > 0 else mpf(0)
    assert n == int(mp.floor(turns)), ("revolutions", n, turns)


def rounded(values):
    """Nearest doubles, ties to even. Rounding to fewer digits first restores a
    tie or a zero that the last digits hide."""
    largest = max(abs(x) for x in values)
    doubles = []
    for x in values:
        if abs(x) < largest * mpf(10) ** (-mp.dps // 2):
            doubles.append(0.0)
            continue
        with mp.workdps(mp.dps - 50):
            doubles.append(float(+x) + 0.0)
    return doubles


def exact(case):
    """The six doubles, or the name of the error."""
    results = []
    for digits in DIGITS:
        with mp.workdps(digits):
            result = solve(*case)
            results.append(result if isinstance(result, str) else rounded(result))
    assert results[0] == results[1], (case, results)
    return results[0]


def least_time(case):
    """The largest double below the least time and the next one."""
    r1, r2, v1, long, high, n, _ = case
    low, up = 1e-9, 1e15
    while True:
        middle = math.sqrt(low * up) if up > 2 * low else (low + up) / 2
        if middle <= low or middle >= up:
            return low, up
        with mp.workdps(130 if up > low * (1 + 1e-12) else DIGITS[0]):
            if solve(r1, r2, v1, long, high, n, middle) == "NoConvergence":
                low = middle
            else:
                up = middle


def word(x):
    return struct.pack(">d", x).hex()


def sine(x):
    return float(mp.sin(x))


def cosine(x):
    return float(mp.cos(x))


def direction(rng):
    while True:
        v = [rng.uniform(-1, 1) for _ in range(3)]
        length = math.sqrt(sum(x * x for x in v))
        if 0.1 < length < 1:
            return [x / length for x in v]


def positions(rng, a, b, angle):
    """Two positions of lengths a and b with that angle between them."""
    u, w = direction(rng), direction(rng)
    along = sum(x * y for x, y in zip(u, w))
    w = [y - along * x for x, y in zip(u, w)]
    length = math.sqrt(sum(x * x for x in w))
    r1 = [a * x for x in u]
    with mp.workdps(60):
        c, s = mp.cos(mpf(angle)), mp.sin(mpf(angle))
        scale = mpf(b) / a
        r2 = [
            float(scale * c * x + b * s * y / mpf(length))
            for x, y in zip(r1, w)
        ]
    return r1, r2


def period(a, b, angle):
    """That of the orbit of least energy."""
    chord = math.sqrt((a - b) * (a - b) + 4 * a * b * sine(angle / 2) * sine(angle / 2))
    axis = (a + b + chord) / 4
    return 2 * math.pi * math.sqrt(axis * axis * axis / float(GM))


def parabolic_time(r1, r2, long):
    with mp.workdps(80):
        a, b = [mpf(x) for x in r1], [mpf(x) for x in r2]
        chord = norm([x - y for x, y in zip(a, b)])
        s = (norm(a) + norm(b) + chord) / 2
        sign = -1 if long else 1
        t = mp.sqrt(2 / mpf(GM)) / 3 * (s**1.5 - sign * (s - chord) ** 1.5)
        return t


KINDS = [
    "direct",
    "revolutions",
    "parabola",
    "fast",
    "small_angle",
    "near_180",
    "exact_180",
    "ratio",
    "many_revolutions",
    "least_time",
    "slow",
    "lunar",
    "plane",
    "scale",
    "range",
    "turning",
    "mixed",
    "neighbors",
]


def mixed_case(rng, log, long, high, v1):
    """Any lengths, angle and number of revolutions, with a time for which
    x = sqrt(1 - s/(2 a)) with the sign of the branch, s being half of the
    circumference of the triangle, is next to -1, 0, 1 or infinity."""
    while True:
        angle = rng.choice([log(-14.9, 0), rng.uniform(0.1, 3), math.pi - log(-14.9, 0)])
        a = log(-8.999, 14.999)
        b = min(9.99e14, max(1.001e-9, a * rng.choice([1.0, log(-0.3, 0.3), log(-8.9, 8.9)])))
        n = rng.choice([0, 0, rng.randint(1, 5), int(log(0, 9.3))])
        r1, r2 = positions(rng, a, b, angle)
        place = rng.randrange(4)
        with mp.workdps(80):
            if place == 0:
                x = -1 + mpf(10) ** rng.uniform(-14, 0)
            elif place == 1:
                x = rng.choice([-1, 1]) * mpf(10) ** rng.uniform(-17, 0)
            elif place == 2 or n > 0:
                x = 1 - mpf(10) ** rng.uniform(-17 if n == 0 else -14, 0)
                x = 2 - x if n == 0 and rng.random() < 0.5 else x
            else:
                x = mpf(10) ** rng.uniform(0, 25)
            m1, m2 = [mpf(c) for c in r1], [mpf(c) for c in r2]
            n1, n2, along = norm(m1), norm(m2), dot(m1, m2)
            chord = norm([p - q for p, q in zip(m1, m2)])
            s = (n1 + n2 + chord) / 2
            size = mp.sqrt((n1 * n2 + along) / 2) / s * (-1 if long else 1)
            z = 1 - x * x
            y = mp.sqrt(1 - size**2 * z)
            if z > 0:
                t = mp.acos(x * y + size * z) + mp.pi * n
            elif z < 0:
                t = mp.acosh(x * y - size * -z)
            else:
                continue
            t = (t / mp.sqrt(abs(z)) - x + size * y) / z
            dt = float(t * mp.sqrt(s**3 / (2 * mpf(GM))))
        if 1e-9 <= dt <= 1e15:
            return r1, r2, v1, long, high, n, dt


def neighbors_case(rng, log, long, high, v1):
    """Positions up to 1e-13 of their length apart, with revolutions and a time
    from the least one to 1e-6 above it, or just below it. There the time of
    flight has a bend that is as narrow as sqrt(1 - lambda^2)."""
    while True:
        a = rng.uniform(6600, 45000)
        size = a * log(-14.98, -13)
        r1, r2 = positions(rng, a, a * (1 + rng.choice([0, 0.5e-15, 3e-15])), size / a)
        if rng.random() < 0.3:
            r1, r2 = [a, 0.0, 0.0], [a, size, 0.0]
        if not is_same_line(r1, r2):
            break
    n = rng.choice([rng.randint(1, 5), rng.randint(1, 5), int(log(0, 6))])
    below, above = least_time((r1, r2, v1, long, high, n, 1.0))
    dt = above * (1 + rng.choice([0.0, log(-16, -12), log(-12, -6), log(-12, -6)]))
    if rng.random() < 0.1:
        dt = below
    return r1, r2, v1, long, high, n, dt


def random_case(rng, kind):
    """A transfer (r1, r2, v1, long, high, n, dt) of that kind."""
    log = lambda low, high: float(mpf(10) ** rng.uniform(low, high))
    a = rng.choice([rng.uniform(6600, 8500), rng.uniform(6600, 45000)])
    b = rng.choice([rng.uniform(6600, 8500), rng.uniform(6600, 45000)])
    angle = math.radians(rng.uniform(1, 179))
    long, high = rng.random() < 0.5, rng.random() < 0.5
    v1 = [7 * x for x in direction(rng)]
    if kind == "mixed":
        return mixed_case(rng, log, long, high, v1)
    if kind == "neighbors":
        return neighbors_case(rng, log, long, high, v1)
    n, share = 0, rng.uniform(0.05, 1.5)
    if kind == "revolutions":
        n = rng.randint(1, 5)
        share = n + rng.uniform(0.75, 2.5)
    elif kind == "fast":
        share = log(-7, -2)
    elif kind == "small_angle":
        angle, b = log(-14.9, -2), a * rng.choice([1.0, rng.uniform(0.9, 1.1)])
        n = rng.choice([0, 0, 1, 3])
        share = n + rng.uniform(0.8, 1.5) if n else log(-4, 0.3)
    elif kind == "near_180":
        angle = math.pi - log(-14.9, -2)
        n = rng.choice([0, 0, 1, 3])
        share = n + rng.uniform(0.8, 1.5) if n else share
    elif kind == "ratio":
        b = a * log(1, 8.9)
    elif kind == "many_revolutions":
        n = rng.choice([rng.randint(6, 60), int(log(2, 6))])
        share = n * rng.uniform(1.01, 2)
    elif kind == "least_time":
        n = rng.randint(1, 5)
    elif kind == "slow":
        share = log(0.5, 6)
    elif kind == "lunar":
        a, b = rng.uniform(6600, 7000), rng.uniform(350000, 400000)
        angle = math.radians(rng.uniform(100, 179.9))
    elif kind == "scale":
        a = log(-8, 14)
        b = a * rng.uniform(0.2, 5)
    elif kind == "range":
        a = log(-8.999, 14.999)
        b = min(9.99e14, max(1.001e-9, a * log(-8.9, 8.9)))
        angle = rng.choice([log(-14.9, 0), math.pi - log(-14.9, 0)])
    elif kind == "turning":
        # x next to zero with lambda next to +-1.
        angle, b = log(-14.9, -3), a
    dt = share * period(a, b, angle)
    r1, r2 = positions(rng, a, b, angle)
    if kind == "exact_180":
        ratio = rng.choice([0.25, 0.5, 1.0, 1.0, 2.0, 4.0])
        r2 = [-ratio * x for x in r1]
        n = rng.choice([0, 0, 1, 2])
        share = n + rng.uniform(0.8, 2) if n else rng.uniform(0.05, 1.5)
        dt = share * period(a, ratio * a, math.pi)
    elif kind == "plane":
        r1 = [a, 0.0, 0.0]
        r2 = [b * cosine(angle), b * sine(angle), 0.0]
        turn = rng.randrange(3)
        r1, r2 = r1[turn:] + r1[:turn], r2[turn:] + r2[:turn]
    elif kind == "parabola":
        change = rng.choice([0, rng.choice([-1, 1]) * log(-17, -1)])
        dt = float(parabolic_time(r1, r2, long) * (1 + mpf(change)))
    elif kind == "range":
        dt = log(-9, 15)
        if rng.random() < 0.5:
            fraction = dt / period(a, b, angle)
            if fraction > 2:
                n = min(2**31 - 1, int(fraction * rng.uniform(0.01, 0.9)))
    elif kind == "turning":
        # The time at x = 0 is acos(lambda) + lambda sqrt(1 - lambda^2) in the
        # unit sqrt(s^3/(2 GM)).
        with mp.workdps(60):
            c = norm([mpf(x) - mpf(y) for x, y in zip(r1, r2)])
            s = (norm([mpf(x) for x in r1]) + norm([mpf(x) for x in r2]) + c) / 2
            root = mp.sqrt(c / s)
            size = mp.sqrt(1 - c / s) * (-1 if long else 1)
            n = rng.choice([0, 0, 1])
            t = mp.atan2(root, size) + size * root + mp.pi * n
            t -= 2 * root * rng.uniform(-3, 3)
            dt = float(max(t, root / 100) * mp.sqrt(s**3 / (2 * mpf(GM))))
    elif kind == "least_time":
        case = (r1, r2, v1, long, high, n, 1.0)
        below, above = least_time(case)
        change = rng.choice([0.0, log(-15, -2)])
        dt = above * (1 + change) if rng.random() < 0.9 else below
    return r1, r2, v1, long, high, n, min(1e15, max(1e-9, dt))


def special_cases():
    """Transfers without a result, those next to the limits of the rules for
    directions and small components, the ends of the range, and parabolas."""
    z = [0.0, 0.0, 0.0]
    x_axis = [7000.0, 0.0, 0.0]
    parabola = float(parabolic_time(x_axis, [0.0, 14000.0, 0.0], False))
    geo = [15945.34, 0.0, 0.0], [12214.83899, 10249.46731, 0.0]
    cases = [
        (x_axis, [14000.0, 0.0, 0.0], [0.0, 7.5, 0.0], False, False, 0, 1000.0),
        (x_axis, [-7000.0, 0.0, 0.0], z, False, False, 0, 2900.0),
        (x_axis, [-7000.0, 0.0, 0.0], [5.0, 0.0, 0.0], False, False, 0, 2900.0),
        (x_axis, [-7000.0, 1e-13, 0.0], [0.0, 7.5, 0.0], False, False, 0, 2914.0),
        (x_axis, [0.0, 7000.0, 0.0], z, False, False, 2, 100.0),
        (x_axis, [0.0, 7000.0, 0.0], z, False, False, 0, 1457.097),
        # Around the limits of the rules for directions and small components.
        (x_axis, [7000.0, 7.0e-12, 0.0], z, False, False, 0, 1000.0),
        (x_axis, [7000.0, math.nextafter(7.0e-12, 0), 0.0], z, False, False, 0, 1000.0),
        (x_axis, [7000.0, math.nextafter(7.0e-12, 1), 0.0], z, False, False, 0, 1000.0),
        ([7000.0, 0.0, 7e-17], [0.0, 7000.0, 0.0], z, False, False, 0, 1000.0),
        ([7000.0, 0.0, math.nextafter(7e-17, 0)], [0.0, 7000.0, 0.0], z, False, False, 0, 1000.0),
        ([7000.0, 0.0, math.nextafter(7e-17, 1)], [0.0, 7000.0, 0.0], z, False, False, 0, 1000.0),
        # A circular orbit of 90 degrees and both sides of a parabola.
        (x_axis, [0.0, 7000.0, 0.0], z, True, False, 0, 4371.291),
        (x_axis, [0.0, 14000.0, 0.0], z, False, False, 0, parabola),
        (x_axis, [0.0, 14000.0, 0.0], z, False, False, 0, parabola * 1.00001),
        (x_axis, [0.0, 14000.0, 0.0], z, False, False, 0, parabola * 0.99999),
        # Ordinary transfers.
        (*geo, z, False, False, 0, 4560.0),
        (*geo, z, True, False, 0, 4560.0),
        (*geo, z, False, False, 1, 35000.0),
        (*geo, z, False, True, 1, 35000.0),
        (x_axis, [0.0, 10000.0, 3000.0], z, False, False, 0, 300.0),
        ([7000.0, 1000.0, -500.0], [-3000.0, 6500.0, 2000.0], z, False, False, 0, 1800.0),
        ([8000.0, 0.0, 0.0], [4000.0, -7000.0, 0.0], z, False, False, 0, 2200.0),
        (x_axis, [-7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], False, False, 0, 2914.0),
        # Nearly one direction, with x next to zero.
        (x_axis, [7000.0, 2e-11, 0.0], z, False, False, 0, 1000.0),
        (x_axis, [7000.0, 2e-11, 0.0], z, False, False, 0, 8.445815e-5),
        (x_axis, [7000.0, 2e-11, 0.0], z, False, False, 0, 8.445815030079939e-5),
        (x_axis, [7000.0, 2e-11, 0.0], z, True, False, 0, 2060.691735700526),
        (x_axis, [7000.0, 2e-11, 0.0], z, True, False, 0, 2060.691756289159),
        (x_axis, [7000.0, 2e-11, 0.0], z, False, False, 1000, 2060691.8203688953),
        (x_axis, [7000.0, 0.01, 0.0], z, False, False, 0, 1.568007),
        ([1e15, 0.0, 0.0], [1e15, 2.0, 0.0], z, False, False, 0, 3.954401e12),
        # Ends of the range.
        ([1e15, 0.0, 0.0], [0.0, 1e15, 0.0], z, False, False, 0, 1e-9),
        ([1e15, 0.0, 0.0], [0.0, 1e15, 0.0], z, True, False, 0, 1e-9),
        ([1e15, 0.0, 0.0], [1e15, 2.0, 0.0], z, False, False, 0, 1e-9),
        ([1e15, 0.0, 0.0], [1e15, 2.0, 0.0], z, True, False, 0, 1e15),
        ([1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], z, False, False, 0, 1e15),
        ([1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], z, True, True, 1, 1e15),
        ([1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], z, False, False, 2**31 - 1, 1e15),
        ([1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], z, True, True, 2**31 - 1, 1e15),
        ([1.0, 0.0, 0.0], [0.0, 1e9, 0.0], z, False, False, 0, 1e6),
        ([1.0, 0.0, 0.0], [1e9, 2e-6, 0.0], z, False, False, 0, 1e6),
        ([1.0, 0.0, 0.0], [-1e9, 2e-6, 0.0], z, True, False, 0, 1e15),
    ]
    # Exactly a parabola: for opposite positions with |r1| + |r2| = 2 GM q^2 the
    # time is 4 GM q^3/3 = 797200883 q^3/1500. With q = 75 2^k it is a double, and
    # 2 GM/(|r1| + |r2|) = 1/q^2.
    gm = Fraction("398600.4415")
    for k in (-6, -3, 0, 2):
        q = 75 * Fraction(2) ** k
        both, dt = 2 * gm * q**2, 4 * gm * q**3 / 3
        for share in (Fraction(1, 2), Fraction(3, 8), Fraction(1, 32)):
            a, b = both * share, both * (1 - share)
            assert all(Fraction(float(x)) == x for x in (a, b, dt))
            a, b, dt = float(a), float(b), float(dt)
            cases.append(([a, 0.0, 0.0], [-b, 0.0, 0.0], [0.0, 1.0, 0.0], False, False, 0, dt))
            cases.append(([0.0, a, 0.0], [0.0, -b, 0.0], [3.0, 1.0, 4.0], True, False, 0, dt))
    return cases


# Transfers next to the least time between positions 1e-15 to 1e-13 of their
# length apart: r1 r2 dt, long, revolutions.
CLOSE_POSITIONS = [
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3da5fd7fe1796495 0000000000000000 "
        "40a019623651d6c2",
        False,
        1,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3da5fd7fe1796495 0000000000000000 "
        "40a01962364b6ddd",
        False,
        1,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3da5fd7fe1796495 0000000000000000 "
        "40b0196236476289",
        False,
        2,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3db5fd7fe1796495 0000000000000000 "
        "40b01962364b6ddd",
        False,
        2,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3dc07e1fe91b0b70 0000000000000000 "
        "40b01962365bff64",
        False,
        2,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3da5fd7fe1796495 0000000000000000 "
        "40b82613517124cc",
        False,
        3,
    ),
    (
        "40bb580000000000 0000000000000000 0000000000000000 "
        "40bb580000000000 3db5fd7fe1796495 0000000000000000 "
        "40b82613516b13cd",
        False,
        3,
    ),
    (
        "c0dacf542035d5ff 40cbbbe53c912016 c0d7c10cf3bab6cc "
        "c0dacf542035d5f7 40cbbbe53c912046 c0d7c10cf3bab6c8 "
        "40eacd8664a44382",
        False,
        2,
    ),
    (
        "40ce23d24487ecc3 0000000000000000 0000000000000000 "
        "40ce23d24487ecc3 3dc6dc2cf62fcec6 0000000000000000 "
        "40d3c2c6c6f0d55e",
        False,
        3,
    ),
    (
        "40dd664681c5335e 0000000000000000 0000000000000000 "
        "40dd664681c5335d 3dc68a29bbd684f4 0000000000000000 "
        "40d1f2cb87823f4e",
        False,
        1,
    ),
    (
        "0000000000000000 0000000000000000 40dbe17a2e4f328e "
        "3dc2bc0ccd87f652 0000000000000000 40dbe17a2e4f328e "
        "40d0936431a7f9b3",
        False,
        1,
    ),
    (
        "40db516871dfe1de 0000000000000000 0000000000000000 "
        "40db516871dfe1de 3de4368445b9ee75 0000000000000000 "
        "40e01390314bc3fe",
        False,
        2,
    ),
    (
        "0000000000000000 0000000000000000 40decfe3ff95dafc "
        "3dc3d397aa6ab575 0000000000000000 40decfe3ff95dafc "
        "40f8125d10e7bdb1",
        False,
        5,
    ),
    (
        "40ca6e2c25c4ccec c0cc39f49835ac41 c0c07ee4792d4d48 "
        "40ca6e2c25c4cd0e c0cc39f49835ac0a c0c07ee4792d4d72 "
        "40d5b3be1b2f2351",
        False,
        2,
    ),
    (
        "40e4361c8ecddd57 0000000000000000 0000000000000000 "
        "40e4361c8ecddd57 3dd333235e81d07b 0000000000000000 "
        "40fcefe46c0f6bf9",
        False,
        4,
    ),
    (
        "c0bafaa2fd5b2a8b c0a9bced9c7f37f2 c0d4e8c116aae671 "
        "c0bafaa2fd5b2a93 c0a9bced9c7f3841 c0d4e8c116aae66f "
        "41ea86bf264c8861",
        True,
        295128,
    ),
    (
        "c0c5acdd23c8157e 40d8293ed8bdaf67 40b856dcb9f959c6 "
        "c0c5acdd23c81a54 40d8293ed8bdae22 40b856dcb9f95caf "
        "41f63c1926b4853e",
        True,
        365517,
    ),
    (
        "c0d6c9381e81e1e6 40d3a3c2bb8dba6c c0af84c1a83e5c2b "
        "c0d6c9381e81e220 40d3a3c2bb8dba91 c0af84c1a83e5b68 "
        "420016b00730f6a7",
        True,
        448306,
    ),
    (
        "40c839ca5e8219d0 40d08ef0ece9d6e8 40b3b3eebd2cc783 "
        "40c839ca5e8219de 40d08ef0ece9d6df 40b3b3eebd2cc7c4 "
        "41f858cee67c2d0b",
        True,
        584894,
    ),
]


def main():
    rng = random.Random(398600)
    cases = [("special", case) for case in special_cases()]
    for kind in KINDS:
        cases += [(kind, random_case(rng, kind)) for _ in range(20)]
    for words, long, n in CLOSE_POSITIONS:
        x = [struct.unpack(">d", bytes.fromhex(word))[0] for word in words.split()]
        cases.append(("neighbors", (x[:3], x[3:6], [0.0] * 3, long, False, n, x[6])))
    rows = []
    for kind, (r1, r2, v1, long, high, n, dt) in cases:
        result = exact((r1, r2, v1, long, high, n, dt))
        inputs = " ".join(word(x) for x in r1 + r2 + v1 + [dt])
        way = ("long" if long else "short") + (" high " if high else " low ") + str(n)
        if not isinstance(result, str):
            result = " ".join(word(x) for x in result)
        rows.append([kind, inputs, way, result])
    with open(sys.argv[1], "w", encoding="utf-8") as output:
        output.write('{\n"generator": "generate_lambert_exact.py, mpmath %s",\n' % mpmath.__version__)
        output.write('"columns": ["kind", "r1 r2 v1 dt", "way", "v1 v2 or error"],\n"rows": [\n')
        output.write(",\n".join(json.dumps(row) for row in rows))
        output.write("\n]\n}\n")
    print(len(rows), "transfers")


if __name__ == "__main__":
    main()
