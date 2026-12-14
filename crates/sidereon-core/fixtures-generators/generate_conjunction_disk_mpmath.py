"""Disk integrals of bivariate normal densities for collision probability.

For miss (xm, ym) and principal deviations (sx, sy) in metres, the
probability over a disk of radius R is

    P = integral of phi(u) C(xm + sx u) du,
    C(x) = (erf((h - ym) / (sqrt(2) sy)) - erf((-h - ym) / (sqrt(2) sy))) / 2,
    h = sqrt(R^2 - x^2),

over |xm + sx u| < R, with phi the standard normal density. The x factor of
the density is written in the standardized variable u, and the y factor is
integrated in closed form along each chord. Beyond |u| = 40 the omitted mass
is below 1e-349. With sx = 0 the probability is C(xm). Inputs are exact
binary64 values and the integrals are taken at 40 digits with tanh-sinh
quadrature, which keeps the square-root endpoint behaviour at a tangent
chord. Each integral's error estimate is checked below 1e-30.

Rank-one rows: the primary's position covariance is u u^T km^2 with
u = (0.6 cos t, 0.6 sin t, 0.8), the secondary's is zero, the relative
velocity is along +Z and the miss is zero, so the encounter-plane covariance
holds the binary64 entries a = u0 u0 1e6, b = u0 u1 1e6 and d = u1 u1 1e6 m^2.
The eigenvalues of that stored matrix are taken at 60 digits, a negative
minor eigenvalue is a zero dispersion, and the probability for R = 20 m is
the disk integral above with zero miss.

Edge rows put the mean on, just inside and just outside the disk edge along
a 1e-4 m minor axis, at x = R and at x = -R.

Tangent rows use equal variances c in km^2 and a mean along the x axis.
With sigma in metres and u the inward distance from the edge in deviations,
the integrand is phi(u - (R - xm) / sigma) times
erf(sqrt(sigma u (2 R - sigma u)) / (sqrt(2) sigma)). The integration
window is within 40 deviations of xm and inside the disk. At xm = R
it is [0, 40]. The 60-digit integral divides the window near sigma / R.

Offset rows allow both principal-axis mean components to be nonzero. The
60-digit integral subdivides at chord ends near the second Gaussian's mean.
The far-tail integral scales the density to keep its error estimate
significant at subnormal probabilities. Its result bounds the 1024-interval
rule's relative discretization error by 1e-12 for that row.
Encounter rows also use 60 digits for the eigensystem of the input covariance.

Foster rows use an aligned diagonal covariance in km^2. The 60-digit
disk integrals cover the polar grid's one-deviation cell limit and a
nearly full disk, plus a centred disk below the deviation floor. The
sine-substituted rule's discretization error is checked on the rows
where conditional integration applies. Foster tangencies use the exact
difference of the supplied positions in km.

For disk rows with 5 R / sx >= 100000, the 1024-interval Simpson rule in t of the
substitution u = lo + span (1 - cos t), t in [0, pi], over the window
[lo, hi] = [max(-39, (-R - xm) / sx), min(39, (R - xm) / sx)], is evaluated
here at 40 digits and checked within 1e-30 relative of the integral. That
bounds the discretization error of the conditional integral these rows
test; the printed values are the tanh-sinh integrals.

Line rows: the primary's position covariance is w w^T km^2 and the
secondary's is zero, so the encounter-plane Gaussian is supported on the
line through the projected miss p along the projection of w, with deviation
|w_perp|, or at p where w is along the relative velocity. All inputs are
binary64 values whose metre conversions and differences are exact. With
s the offset of the mean along the line and d its distance from the disk
centre, the probability is

    (erf((h - s) / (sqrt(2) sigma)) - erf((-h - s) / (sqrt(2) sigma))) / 2,
    h = sqrt(R^2 - d^2),

or 1 inside and 0 outside the disk for a point.

Usage, from the repository root:
python3 crates/sidereon-core/fixtures-generators/generate_conjunction_disk_mpmath.py \
    > crates/sidereon-core/tests/fixtures/conjunction_disk_mpmath.hex
The grid-22 and grid-24 geometries are read from orekit_conjunction.hex.
"""
import math
import struct
from pathlib import Path

import mpmath as mp

mp.mp.dps = 40
ORACLE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "orekit_conjunction.hex"


def hexbits(x):
    return "%016x" % struct.unpack(">Q", struct.pack(">d", float(x)))[0]


def unhex(s):
    return struct.unpack(">d", struct.pack(">Q", int(s, 16)))[0]


def chord(x, ym, sy, radius):
    if abs(x) >= radius:
        return mp.mpf(0)
    h = mp.sqrt(radius * radius - x * x)
    hi, lo = (h - abs(ym)) / (mp.sqrt(2) * sy), (-h - abs(ym)) / (mp.sqrt(2) * sy)
    if hi < 0:
        return (mp.erfc(-hi) - mp.erfc(-lo)) / 2
    return (mp.erf(hi) - mp.erf(lo)) / 2


def disk(xm, ym, sx, sy, radius, scale=1):
    xm, ym, sx, sy, radius = map(mp.mpf, (xm, ym, sx, sy, radius))
    if sx == 0:
        return chord(xm, ym, sy, radius)
    lo = max(mp.mpf(-40), (-radius - xm) / sx)
    hi = min(mp.mpf(40), (radius - xm) / sx)
    if lo >= hi:
        return mp.mpf(0)
    density = lambda u: mp.exp(-u * u / 2) / mp.sqrt(2 * mp.pi)
    points = set(mp.linspace(lo, hi, 41))
    if ym != 0:
        for k in (-12, -4, -1, 0, 1, 4, 12):
            y = abs(ym) + k * sy
            if 0 <= y < radius:
                x = mp.sqrt(radius * radius - y * y)
                points.update(u for u in ((x - xm) / sx, (-x - xm) / sx) if lo < u < hi)
    value, error = mp.quad(lambda u: scale * density(u) * chord(xm + sx * u, ym, sy, radius),
                           sorted(points), error=True)
    assert error < mp.mpf("1e-30"), error
    return value / scale


def rule(xm, ym, sx, sy, radius, intervals=1024):
    xm, ym, sx, sy, radius = map(mp.mpf, (xm, ym, sx, sy, radius))
    lo = max(mp.mpf(-39), (-radius - xm) / sx)
    hi = min(mp.mpf(39), (radius - xm) / sx)
    span = (hi - lo) / 2
    total = mp.mpf(0)
    for i in range(1, intervals):
        t = mp.pi * i / intervals
        u = lo + span * (1 - mp.cos(t))
        weight = 2 if i % 2 == 0 else 4
        total += weight * mp.sin(t) * mp.exp(-u * u / 2) * chord(xm + sx * u, ym, sy, radius)
    return span * mp.pi / (3 * intervals * mp.sqrt(2 * mp.pi)) * total


def tangent_disk(xm, c, radius):
    with mp.workdps(60):
        xm, c, radius = map(mp.mpf, (xm, c, radius))
        sigma = 1000 * mp.sqrt(c)
        mean = (radius - xm) / sigma
        lo = max(0, mean - 40)
        hi = min(2 * radius / sigma, mean + 40)
        if lo >= hi:
            return mp.mpf(0)

        def integrand(u):
            h = mp.sqrt(sigma * u * (2 * radius - sigma * u))
            return mp.exp(-(u - mean)**2 / 2) * mp.erf(h / (mp.sqrt(2) * sigma)) / mp.sqrt(2 * mp.pi)

        layer = sigma / radius
        points = set(mp.linspace(lo, hi, 41))
        points.update(u for u in (layer, 16 * layer, 256 * layer) if lo < u < hi)
        value, error = mp.quad(integrand, sorted(points), error=True)
        assert error < mp.mpf("1e-45"), error
        return value


def line_integral(r1, v1, r2, v2, w, radius):
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    along = lambda a, unit: [x - dot(a, unit) * y for x, y in zip(a, unit)]
    dr = [mp.mpf(b) - mp.mpf(a) for a, b in zip(r1, r2)]
    dv = [mp.mpf(b) - mp.mpf(a) for a, b in zip(v1, v2)]
    unit = [x / mp.sqrt(dot(dv, dv)) for x in dv]
    p = along(dr, unit)
    w = along([mp.mpf(x) for x in w], unit)
    sigma = mp.sqrt(dot(w, w))
    radius = mp.mpf(radius)
    # The 40-digit unit vector leaves w_perp within 1e-38 of zero for a point.
    if sigma < mp.mpf("1e-30"):
        return mp.mpf(1 if dot(p, p) < radius * radius else 0)
    s = dot(p, w) / sigma
    d2 = dot(p, p) - s * s
    if d2 >= radius * radius:
        return mp.mpf(0)
    h = mp.sqrt(radius * radius - d2)
    return (mp.erf((h - s) / (mp.sqrt(2) * sigma)) - mp.erf((-h - s) / (mp.sqrt(2) * sigma))) / 2


grid = {}
for line in ORACLE.read_text().splitlines():
    if line.startswith("#"):
        continue
    fields = line.split()
    if fields[0] in ("grid-22", "grid-24"):
        values = [unhex(f) for f in fields[1:61]]
        # radius km, then the rotated miss and ascending sigmas in metres
        grid[fields[0]] = (values[30] * 1000.0, values[56], values[57], values[58], values[59])

print("# disk name xm ym sx sy R (m) and P; rank name u0 u1 (km), minor eigenvalue (m^2) and P for R = 20 m;")
print("# line name r1 v1 r2 v2 w (km, km/s), R (km) and P")
print("# mpmath %s, 40-digit disk integrals, 60-digit eigenvalues" % mp.__version__)
print("# tangent name xm R (m), variance (km^2) and P; 60-digit integrals subdivided near sigma / R")
print("# offset name xm ym sx sy R (m) and P; encounter name x Cxx Cxy Cyy R (km, km^2) and P; 60 digits")
rows = []
for name in ("grid-22", "grid-24"):
    radius, xm, ym, sx, sy = grid[name]
    rows.append((name, xm, ym, sx, sy, radius))
radius, xm, ym, _, sy = grid["grid-22"]
# Minor deviations on both sides of 5 R / sx = 100000 (sx = 4e-3 m).
for sx in (1e-2, 5e-3, 4.0001e-3, 4e-3, 3.9999e-3, 1e-3, 1e-4, 3e-5, 1e-5, 7e-6, 6.8e-6,
           6.75e-6, 1e-6):
    rows.append(("sx-%r" % sx, xm, ym, sx, sy, radius))
# Miss along the minor axis at sx = 1e-4 m.
for miss in (0.01, 0.0101, 0.0102, 0.0104):
    rows.append(("miss-%r" % miss, miss, 0.0, 1e-4, sy, radius))
sx = math.sqrt(1e-8)
for xm in (80.0, 79.9995, 80.0003, -79.9995, 79.99, 79.9):
    rows.append(("edge-%r" % xm, xm, 0.0, sx, 1000.0, 80.0))
for name, xm, ym, sx, sy, radius in rows:
    value = disk(xm, ym, sx, sy, radius)
    if 5 * radius / min(sx, sy) >= 100000:
        assert abs(rule(xm, ym, sx, sy, radius) - value) <= mp.mpf("1e-30") * value, name
    print("disk", name, *(hexbits(v) for v in (xm, ym, sx, sy, radius, value)))

radius = 80.0
for c in (1e-38, 1e-32, 1e-26, 1e-20, 1e-14):
    offset = max(0.5 * math.sqrt(c) * 1000, math.ulp(radius))
    for side, xm in (("on", radius), ("inside", radius - offset), ("outside", radius + offset)):
        print("tangent", f"{side}-{c:.0e}", *(hexbits(v) for v in (xm, radius, c, tangent_disk(xm, c, radius))))

with mp.workdps(60):
    for name, row in (
        ("off-axis", (79.99, 1.2730033006084482, 1e-4, 2e-4, 80.0)),
        ("major-edge", (0.0, 80.0, 1e-8, 1.1e-8, 80.0)),
        ("oblique-edge", (63.0, 16.0, 1e-16, 1.1e-16, 65.0)),
        ("steep-oblique-edge", (52.5, 44.0, 1e-16, 1.1e-16, 68.5)),
        ("oblique-major-spread", (52.5, 44.0, 1e-16, 8.8e-16, 68.5)),
        ("oblique-narrow-minor", (63.0, 16.0, 1e-18, 1e-17, 65.0)),
    ):
        print("offset", name, *(hexbits(v) for v in (*row, disk(*row))))
    row = (80.0, 0.9, 1e-4, 9e-3, 80.0)
    value = disk(*row, scale=mp.mpf("1e320"))
    assert abs(rule(*row) - value) <= mp.mpf("1e-12") * value
    print("offset", "subnormal-tail", *(hexbits(v) for v in (*row, value)))
    for name, row in (
        ("off-axis", (0.08000012898366701, 1.0007596244583446e-14,
                      4.773150265511503e-16, 3.999240375541657e-14, 0.08)),
        ("major-edge", (0.08, (1.1e-11)**2, 0.0, 1e-22, 0.08)),
    ):
        x, a, b, d, r = map(mp.mpf, row)
        variances, axes = mp.eigsy(mp.matrix([[a, b], [b, d]]))
        value = disk(1000 * x * axes[0, 0], 1000 * x * axes[0, 1],
                     1000 * mp.sqrt(variances[0]), 1000 * mp.sqrt(variances[1]), 1000 * r)
        print("encounter", name, *(hexbits(v) for v in (*row, value)))

print("# foster name x Cxx Cyy R (km, km^2) and P; 60 digits")
with mp.workdps(60):
    radius = 0.02
    miss = 0.019439888007795995
    limit = mp.mpf(radius) * mp.sqrt((mp.mpf(1) / 20)**2 + (mp.pi / 20)**2)
    for name, x, cxx, cyy in (
        ("peak", miss, 1e-12, 0.01),
        ("narrow-1cm", miss, 1e-10, 0.01),
        ("narrow-10cm", miss, 1e-8, 0.01),
        ("narrow-1m", miss, 1e-6, 0.01),
        ("below-limit", miss, float((mp.mpf("0.9999") * limit)**2), 0.01),
        ("above-limit", miss, float((mp.mpf("1.0001") * limit)**2), 0.01),
        ("wide", miss, 2.5e-5, 0.01),
        ("nearly-full", 0.0, 1.6e-5, 1.6e-5),
        ("line", miss, 0.0, 0.01),
    ):
        xm, sx, sy, r = mp.mpf(x), mp.sqrt(mp.mpf(cxx)), mp.sqrt(mp.mpf(cyy)), mp.mpf(radius)
        value = disk(xm, 0, sx, sy, r)
        if sx > 0 and (sx < limit or name == "nearly-full"):
            assert abs(rule(xm, 0, sx, sy, r) - value) < mp.mpf("1e-15"), name
        print("foster", name, *(hexbits(v) for v in (x, cxx, cyy, radius, value)))

    radius, variance = 1e-12, 2.5e-25
    r, sigma = mp.mpf(radius), mp.sqrt(mp.mpf(variance))
    value = -mp.expm1(-r**2 / (2 * sigma**2))
    assert abs(rule(0, 0, sigma, sigma, r) - value) < mp.mpf("1e-15")
    print("# foster-centred name R (km), variance (km^2) and P; 60 digits")
    print("foster-centred", "small", *(hexbits(v) for v in (radius, variance, value)))

    print("# foster-tangent name primary x, secondary x, R (km), variance (km^2) and P; 60 digits")
    for name, a, b, variance in (
        ("aligned", 0.0, 0.7000000000000005, 1e-32),
        ("translated-20m", 7000.0, 7000.02, 1e-30),
        ("translated-30m", 7000.0, 7000.03, 1e-30),
    ):
        r = 1000 * (mp.mpf(b) - mp.mpf(a))
        radius = b - a
        assert r == 1000 * mp.mpf(radius)
        value = tangent_disk(r, variance, r)
        print("foster-tangent", name, *(hexbits(v) for v in (a, b, radius, variance, value)))

radius = 0.02 * 1000.0
for k in range(30, 41):
    t = k / 100
    u0, u1 = 0.6 * math.cos(t), 0.6 * math.sin(t)
    a, b, d = (u0 * u0) * 1e6, (u0 * u1) * 1e6, (u1 * u1) * 1e6
    with mp.workdps(60):
        a, b, d = map(mp.mpf, (a, b, d))
        mid = (a + d) / 2
        half = mp.sqrt(((a - d) / 2) ** 2 + b * b)
        high, low = mid + half, (a * d - b * b) / (mid + half)
    pc = disk(0.0, 0.0, mp.sqrt(max(low, 0)), mp.sqrt(high), radius)
    print("rank", "t-%.2f" % t, hexbits(u0), hexbits(u1), hexbits(low), hexbits(pc))

# Orthogonal directions: the relative velocity along A, the projected miss
# along B, and covariance directions B (the frame's x axis), C (its z axis)
# and A (the relative velocity, a point in the plane). Miss 3 * 2^-8 km
# inside R = 0.02 km, or 3 * 2^-7 km outside it for the second point row.
A, B, C = (1, 2, 2), (2, 1, -2), (2, -2, 1)
primaries = [
    ((-4521.25390625, 5102.875, 1873.4375), (-5.25, -3.125, 4.5)),
    ((6378.5, -1024.125, 2047.75), (1.0, 7.25, 0.5)),
    ((1234.5673828125, 6543.2109375, -2109.875), (-6.875, 1.5, -2.25)),
    ((-3000.0009765625, -4000.5, 4500.25), (3.5, -2.75, 6.0)),
]
for n, (r1, v1) in enumerate(primaries):
    for axis, direction, scale in (("x", B, 2**-8), ("z", C, 2**-8), ("y", A, 2**-8), ("y-out", A, 2**-7)):
        dr = [b * scale + a * 2**-9 for a, b in zip(A, B)]
        r2 = [x + d for x, d in zip(r1, dr)]
        v2 = [x + 2.5 * a for x, a in zip(v1, A)]
        w = [x / 4 for x in direction]
        for first, second, difference in ((r1, r2, dr), (v1, v2, [2.5 * a for a in A])):
            for a, b, d in zip(first, second, difference):
                metres = [mp.mpf(x) * 1000 for x in (a, b)]
                assert mp.mpf(b) - mp.mpf(a) == d
                assert metres == [mp.mpf(a * 1000), mp.mpf(b * 1000)]
                assert mp.mpf(b * 1000 - a * 1000) == metres[1] - metres[0]
        values = (*r1, *v1, *r2, *v2, *w, 0.02, line_integral(r1, v1, r2, v2, w, 0.02))
        print("line", "%s-%d" % (axis, n), *(hexbits(v) for v in values))
