#!/usr/bin/env python3
"""Generate 250-digit mpmath high-precision fixtures from published IOD and Lambert equations.

Imports only the Python standard library and mpmath.
"""

import json
import math
import os
import random
import struct
import sys
import mpmath as mp

mp.mp.dps = 250
MU = mp.mpf("398600.4415")
SECONDS_PER_DAY = mp.mpf("86400")
GAUSS_GIBBS_MIN_ANGLE_RAD = mp.radians(mp.mpf("0.15"))
GAUSS_HGIBBS_MAX_ANGLE_RAD = mp.radians(mp.mpf("1.0"))


def to_hex(x):
    f = float(x)
    bits = struct.unpack(">Q", struct.pack(">d", f))[0]
    return f"0x{bits:016x}"


def vec_hex(v):
    return [to_hex(x) for x in v]


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def vnorm(a):
    return mp.sqrt(vdot(a, a))


def vadd(a, b):
    return [a[i] + b[i] for i in range(3)]


def vsub(a, b):
    return [a[i] - b[i] for i in range(3)]


def vscale(a, s):
    return [a[i] * s for i in range(3)]


def vangle(a, b):
    return mp.atan2(vnorm(vcross(a, b)), vdot(a, b))


def propagate_kepler_universal(r0, v0, dt):
    """Exact universal-variable two-body propagation at 250-digit precision
    (R. R. Bate, D. D. Mueller, and J. E. White, Fundamentals of Astrodynamics,
    1971; R. H. Battin, An Introduction to the Mathematics and Methods of
    Astrodynamics, 1999, universal-variable Kepler formulation)."""
    if dt == 0:
        return r0, v0
    r0_mag = vnorm(r0)
    v0_sq = vdot(v0, v0)
    alpha = 2 / r0_mag - v0_sq / MU
    rv0 = vdot(r0, v0) / mp.sqrt(MU)

    def stumpff(z):
        if abs(z) < mp.mpf("1e-20"):
            c2 = mp.mpf(1) / 2 - z / 24 + z**2 / 720 - z**3 / 40320
            c3 = mp.mpf(1) / 6 - z / 120 + z**2 / 5040 - z**3 / 362880
            return c2, c3
        elif z > 0:
            sz = mp.sqrt(z)
            return (1 - mp.cos(sz)) / z, (sz - mp.sin(sz)) / (sz**3)
        else:
            sz = mp.sqrt(-z)
            return (mp.cosh(sz) - 1) / (-z), (mp.sinh(sz) - sz) / (sz**3)

    # Solve sqrt(mu) * dt = rv0 * chi^2 * C(z) + (1 - alpha * r0) * chi^3 * S(z) + r0 * chi
    rhs = mp.sqrt(MU) * dt
    chi = rhs / r0_mag if abs(alpha) < mp.mpf("1e-12") else rhs * abs(alpha)
    if alpha < 0:
        chi = mp.sign(dt) * mp.sqrt(-1 / alpha) * mp.log(
            -2 * MU * alpha * dt
            / (vdot(r0, v0) + mp.sign(dt) * mp.sqrt(-MU / alpha) * (1 - r0_mag * alpha))
        )
    for _ in range(80):
        z = alpha * chi * chi
        c2, c3 = stumpff(z)
        f = rv0 * chi * chi * c2 + (1 - alpha * r0_mag) * chi**3 * c3 + r0_mag * chi - rhs
        df = rv0 * chi * (1 - z * c3) + (1 - alpha * r0_mag) * chi * chi * c2 + r0_mag
        dchi = f / df
        chi -= dchi
        if abs(dchi) < mp.mpf("1e-70") * (1 + abs(chi)):
            break

    z = alpha * chi * chi
    c2, c3 = stumpff(z)
    f = 1 - chi * chi * c2 / r0_mag
    g = dt - chi**3 * c3 / mp.sqrt(MU)
    r = vadd(vscale(r0, f), vscale(v0, g))
    r_mag = vnorm(r)
    fdot = mp.sqrt(MU) / (r_mag * r0_mag) * chi * (z * c3 - 1)
    gdot = 1 - chi * chi * c2 / r_mag
    v = vadd(vscale(r0, fdot), vscale(v0, gdot))
    return r, v


def gibbs_mp(r1, r2, r3):
    """Exact Gibbs velocity equation (J. W. Gibbs, On the Determination of
    Elliptic Orbits from Three Complete Observations, 1889; P. R. Escobal,
    Methods of Orbit Determination, 1965; R. R. Bate, D. D. Mueller, and
    J. E. White, Fundamentals of Astrodynamics, 1971)."""
    n1, n2, n3 = vnorm(r1), vnorm(r2), vnorm(r3)
    c12, c23, c31 = vcross(r1, r2), vcross(r2, r3), vcross(r3, r1)
    d = vadd(c12, vadd(c23, c31))
    n = vadd(vadd(vscale(c23, n1), vscale(c31, n2)), vscale(c12, n3))
    s = vadd(
        vscale(r1, n2 - n3),
        vadd(vscale(r2, n3 - n1), vscale(r3, n1 - n2)),
    )
    b = vcross(d, r2)
    l = mp.sqrt(MU / (vnorm(n) * vnorm(d)))
    v2 = vadd(vscale(b, l / n2), vscale(s, l))
    u1 = vscale(r1, 1 / n1)
    uz23 = vscale(c23, 1 / vnorm(c23))
    copa = mp.asin(vdot(u1, uz23))
    return v2, vangle(r1, r2), vangle(r2, r3), copa


def hgibbs_mp(r1, r2, r3, jd1, jd2, jd3):
    """Exact Herrick-Gibbs Taylor equation (S. Herrick, Astrodynamics, 1971;
    P. R. Escobal, Methods of Orbit Determination, 1965)."""
    dt32 = (jd3 - jd2) * SECONDS_PER_DAY
    dt31 = (jd3 - jd1) * SECONDS_PER_DAY
    dt21 = (jd2 - jd1) * SECONDS_PER_DAY
    return hgibbs_dts_mp(r1, r2, r3, dt21, dt32, dt31)


def hgibbs_dts_mp(r1, r2, r3, dt21, dt32, dt31):
    """Exact Herrick-Gibbs Taylor equation given second intervals."""
    n1, n2, n3 = vnorm(r1), vnorm(r2), vnorm(r3)
    t1 = -dt32 * (1 / (dt21 * dt31) + MU / (12 * n1**3))
    t2 = (dt32 - dt21) * (1 / (dt21 * dt32) + MU / (12 * n2**3))
    t3 = dt21 * (1 / (dt32 * dt31) + MU / (12 * n3**3))
    v2 = vadd(vadd(vscale(r1, t1), vscale(r2, t2)), vscale(r3, t3))
    c23 = vcross(r2, r3)
    copa = mp.asin(vdot(vscale(r1, 1 / n1), vscale(c23, 1 / vnorm(c23))))
    return v2, vangle(r1, r2), vangle(r2, r3), copa


def gauss_mp(dec, ra, jd, jdf, sites):
    """Exact single-pass Gauss angles-only equations (C. F. Gauss, Theoria
    Motus Corporum Coelestium in Sectionibus Conicis Solem Ambientium, 1809;
    P. R. Escobal, Methods of Orbit Determination, 1965) with middle-epoch
    velocity from Gibbs (switching to Herrick-Gibbs on short arcs below
    0.15 deg or negligible gravitational curvature)."""
    tau1 = ((jd[0] - jd[1]) + (jdf[0] - jdf[1])) * SECONDS_PER_DAY
    tau3 = ((jd[2] - jd[1]) + (jdf[2] - jdf[1])) * SECONDS_PER_DAY
    tau = tau3 - tau1
    a1 = tau3 / tau
    a3 = -tau1 / tau
    a1u = tau3 * (tau**2 - tau3**2) / (6 * tau)
    a3u = -tau1 * (tau**2 - tau1**2) / (6 * tau)
    los = [
        [mp.cos(dec[i]) * mp.cos(ra[i]), mp.cos(dec[i]) * mp.sin(ra[i]), mp.sin(dec[i])]
        for i in range(3)
    ]
    L = mp.matrix([[los[j][i] for j in range(3)] for i in range(3)])
    R = mp.matrix([[sites[j][i] for j in range(3)] for i in range(3)])
    M = L ** (-1) * R
    d1 = M[1, 0] * a1 - M[1, 1] + M[1, 2] * a3
    d2 = M[1, 0] * a1u + M[1, 2] * a3u
    C = vdot(los[1], sites[1])
    ro2 = vnorm(sites[1])
    w = vadd(vscale(los[1], d1), sites[1])
    w_sq = vdot(w, w)
    c6 = -w_sq
    c3 = -2 * MU * d2 * vdot(w, los[1])
    c0 = -(MU**2) * d2**2
    if abs(d2) <= mp.mpf("1e-200") * max(abs(x) for x in M) * (abs(a1u) + abs(a3u)):
        r2_root = mp.sqrt(w_sq)
    else:
        scale = max(mp.sqrt(w_sq), (MU * abs(d2)) ** (mp.mpf(1) / 4))
        p6 = c6 / scale**2
        p3 = c3 / scale**5
        p0 = c0 / scale**8
        roots = mp.polyroots([1, 0, p6, 0, 0, p3, 0, 0, p0], maxsteps=500, extraprec=60)
        pos = [z.real * scale for z in roots if abs(z.imag) < mp.mpf("1e-60") and z.real > 0]
        r2_root = max(pos)
    u = MU / r2_root**3
    c1 = a1 + a1u * u
    c3c = a3 + a3u * u
    rhs = M * mp.matrix([[-c1], [1], [-c3c]])
    rho = [rhs[0] / c1, -rhs[1], rhs[2] / c3c]
    pos_vec = [vadd(vscale(los[i], rho[i]), sites[i]) for i in range(3)]
    r2_vec = pos_vec[1]
    th12 = vangle(pos_vec[0], pos_vec[1])
    th23 = vangle(pos_vec[1], pos_vec[2])
    th31 = vangle(pos_vec[2], pos_vec[0])
    net_curv = abs(mp.mpf("0.5") * tau1 * tau3) * u
    c_scale = 1 + abs(c1) + abs(c3c)
    if (
        min(th12, th23, th31) < GAUSS_GIBBS_MIN_ANGLE_RAD
        and max(th12, th23, th31) < GAUSS_HGIBBS_MAX_ANGLE_RAD
    ) or net_curv < mp.mpf(1e-10) * c_scale:
        v2_vec = hgibbs_dts_mp(pos_vec[0], pos_vec[1], pos_vec[2], -tau1, tau3, tau)[0]
    else:
        v2_vec = gibbs_mp(pos_vec[0], pos_vec[1], pos_vec[2])[0]
        if (-tau1) * tau3 * tau < 0:
            v2_vec = vscale(v2_vec, -1)
    return r2_vec, v2_vec


def lambert_mp(r1, r2, v1_ref, short_way, low_energy, nrev, dt):
    """Exact 250-digit universal Lambert solution (E. R. Lancaster and
    R. C. Blanchard, A Unified Form of Lambert's Theorem, 1969; R. H. Gooding,
    A Procedure for the Solution of Lambert's Orbital Boundary-Value Problem,
    1990; R. H. Battin, An Introduction to the Mathematics and Methods of
    Astrodynamics, 1999; D. Izzo, Revisiting Lambert's Problem, 2015)."""
    n1, n2 = vnorm(r1), vnorm(r2)
    u1, u2 = vscale(r1, 1 / n1), vscale(r2, 1 / n2)
    w = vcross(u1, u2)
    nw = vnorm(w)
    c = vnorm(vsub(r2, r1))
    s = (n1 + n2 + c) / 2
    if nw == 0:
        assert vdot(u1, u2) < 0
        h = vcross(u1, v1_ref)
        h = vscale(h, 1 / vnorm(h))
        lam = mp.mpf(0)
        sigma = 2 * mp.sqrt(n1 * n2) / c
    else:
        h = vscale(w, 1 / nw)
        if not short_way:
            h = vscale(h, -1)
        cos_dth = vdot(u1, u2)
        if cos_dth >= 0:
            half = mp.atan2(nw, cos_dth) / 2
            sin_h, cos_h = mp.sin(half), mp.cos(half)
        else:
            comp = mp.atan2(nw, -cos_dth) / 2
            sin_h, cos_h = mp.cos(comp), mp.sin(comp)
        lam = mp.sqrt(n1 * n2) * cos_h / s
        if not short_way:
            lam = -lam
        sigma = 2 * mp.sqrt(n1 * n2) * sin_h / c

    T_target = mp.sqrt(2 * MU / s**3) * dt
    one_minus_lam2 = c / s

    def tof(x):
        if nrev == 0 and abs(x - 1) < mp.mpf("1e-35"):
            return mp.mpf(2) / 3 * (1 - lam**3)
        elif x < 1:
            alpha = 2 * mp.acos(x)
            beta = 2 * mp.asin(lam * mp.sqrt(1 - x * x))
            return ((alpha - mp.sin(alpha)) - (beta - mp.sin(beta)) + 2 * mp.pi * nrev) / (
                2 * (1 - x * x) ** (mp.mpf(3) / 2)
            )
        else:
            alpha = 2 * mp.acosh(x)
            beta = 2 * mp.asinh(lam * mp.sqrt(x * x - 1))
            return ((mp.sinh(alpha) - alpha) - (mp.sinh(beta) - beta)) / (
                2 * (x * x - 1) ** (mp.mpf(3) / 2)
            )

    def dtof(x):
        y = mp.sqrt(one_minus_lam2 + lam * lam * x * x)
        return (3 * tof(x) * x - 2 + 2 * lam**3 * x / y) / (1 - x * x)

    def bisect(f, a, b, iters=700):
        fa = f(a)
        for _ in range(iters):
            m = (a + b) / 2
            fm = f(m)
            if fm == 0:
                return m
            if (fa < 0) == (fm < 0):
                a, fa = m, fm
            else:
                b = m
        return (a + b) / 2

    if nrev == 0:
        T_parab = mp.mpf(2) / 3 * (1 - lam**3)
        if abs(T_target - T_parab) < mp.mpf("1e-200"):
            x = mp.mpf(1)
        elif T_target > T_parab:
            lo = mp.mpf("-0.5")
            while tof(lo) < T_target:
                lo = -1 + (1 + lo) / 10
            x = bisect(lambda z: tof(z) - T_target, lo, mp.mpf(1) - mp.mpf("1e-120"))
        else:
            c_inf = one_minus_lam2 if lam >= 0 else (1 + lam * lam)
            q_est = T_target / c_inf
            if q_est < mp.mpf("1e-10"):
                # Solve directly in q = 1 / x for fast hyperbolic transfers.
                lo_q = q_est / 4
                hi_q = min(mp.mpf("0.5"), q_est * 4)
                while tof(1 / lo_q) > T_target:
                    lo_q /= 4
                while tof(1 / hi_q) < T_target:
                    hi_q = min(mp.mpf("0.5"), hi_q * 4)
                q_sol = bisect(lambda qv: tof(1 / qv) - T_target, lo_q, hi_q)
                x = 1 / q_sol
            else:
                hi = mp.mpf("2")
                while tof(hi) > T_target:
                    hi = 1 + 2 * (hi - 1)
                x = bisect(lambda z: tof(z) - T_target, mp.mpf(1) + mp.mpf("1e-120"), hi)
        t_min_val = None
    else:
        hi_d = mp.mpf("0.5")
        while dtof(hi_d) < 0:
            hi_d = 1 - (1 - hi_d) / 2
        xmin = bisect(dtof, mp.mpf("0"), hi_d)
        t_min_val = tof(xmin)
        assert T_target >= t_min_val, (float(T_target), float(t_min_val))
        if low_energy:
            lo = xmin - (1 + xmin) / 2
            while tof(lo) < T_target:
                lo = -1 + (1 + lo) / 10
            x = bisect(lambda z: tof(z) - T_target, lo, xmin)
        else:
            hi = xmin + (1 - xmin) / 2
            while tof(hi) < T_target:
                hi = 1 - (1 - hi) / 10
            x = bisect(lambda z: tof(z) - T_target, xmin, hi)

    gamma = mp.sqrt(MU * s / 2)
    rho = (n1 - n2) / c
    y = mp.sqrt(one_minus_lam2 + lam * lam * x * x)
    vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / n1
    vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / n2
    vt1 = gamma * sigma * (y + lam * x) / n1
    vt2 = gamma * sigma * (y + lam * x) / n2
    it1 = vcross(h, u1)
    it2 = vcross(h, u2)
    v1 = vadd(vscale(u1, vr1), vscale(it1, vt1))
    v2 = vadd(vscale(u2, vr2), vscale(it2, vt2))
    return v1, v2, t_min_val


def f64_mp(x):
    """Round an mpmath value to exact binary64 and return it as exact mpmath mpf."""
    return mp.mpf(float(x))


def vec_f64_mp(v):
    return [f64_mp(x) for x in v]


def from_hex(word):
    return mp.mpf(struct.unpack(">d", bytes.fromhex(word[2:]))[0])


def exact_hex(v):
    """Bits of the nearest binary64 values of a vector with exact zeros and ties."""
    size = max(abs(x) for x in v)
    with mp.workdps(180):
        return [to_hex(0.0 if abs(x) < size * mp.mpf("1e-150") else +x) for x in v]


def limit_error(kind, x):
    """Name of the error that the documented limits give, or None."""
    if kind == "gauss":
        los = [
            [mp.cos(d) * mp.cos(a), mp.cos(d) * mp.sin(a), mp.sin(d)]
            for d, a in zip(x[0:3], x[3:6])
        ]
        cofactors = [vnorm(vcross(los[i], los[j])) for i, j in ((1, 2), (2, 0), (0, 1))]
        det = abs(vdot(los[0], vcross(los[1], los[2])))
        if min(cofactors) < mp.mpf(1e-15) or det < mp.mpf(1e-11) * max(cofactors):
            return "DeterminantTooSmall"
        return None
    r = [x[0:3], x[3:6], x[6:9]]
    normal = vcross(r[1], r[2])
    if vnorm(normal) < mp.mpf(1e-15) * vnorm(r[1]) * vnorm(r[2]):
        return "CollinearVectors"
    if abs(vdot(r[0], normal)) > mp.sin(mp.radians(5)) * vnorm(r[0]) * vnorm(normal):
        return "NotCoplanar"
    return None


def main():
    out_path = sys.argv[1]
    data = {
        "meta": {
            "reference": f"mpmath {mp.__version__}, {mp.mp.dps} decimal digits, published equations",
            "python_version": sys.version.split()[0],
            "mpmath_version": mp.__version__,
            "dps": mp.mp.dps,
            "mu_km3_s2": float(MU),
        },
        "gibbs": [],
        "hgibbs": [],
        "gauss": [],
        "lambert": [],
        "limits": [],
    }
    with open(os.path.join(os.path.dirname(__file__), "edge_inputs.json"), encoding="utf-8") as f:
        edges = json.load(f)

    # --- Gibbs mpmath cases (all regimes including parabolic, hyperbolic, extreme scales) ---
    gibbs_inputs = []
    # Circular equatorial
    r0 = [mp.mpf(7000), mp.mpf(0), mp.mpf(0)]
    v0 = [mp.mpf(0), mp.sqrt(MU / 7000), mp.mpf(0)]
    gibbs_inputs.append(("circular_equatorial", *[propagate_kepler_universal(r0, v0, mp.mpf(t))[0] for t in (0, 1200, 2400)]))
    # Parabolic (e = 1 exactly: v_p = sqrt(2*mu/r_p))
    rp = mp.mpf(7000)
    r0p = [rp, mp.mpf(0), mp.mpf(0)]
    v0p = [mp.mpf(0), mp.sqrt(2 * MU / rp), mp.mpf(0)]
    gibbs_inputs.append(("parabolic_exact", *[propagate_kepler_universal(r0p, v0p, mp.mpf(t))[0] for t in (-600, 0, 900)]))
    # Hyperbolic (e = 1.6)
    r0h = [mp.mpf(7000), mp.mpf(0), mp.mpf(0)]
    v0h = [mp.mpf(0), mp.sqrt(MU * mp.mpf("2.6") / 7000), mp.mpf(0)]
    gibbs_inputs.append(("hyperbolic_e1p6", *[propagate_kepler_universal(r0h, v0h, mp.mpf(t))[0] for t in (-500, 0, 700)]))
    # Retrograde inclined
    r0r = [mp.mpf(8000), mp.mpf(500), mp.mpf(-1200)]
    v0r = [mp.mpf(0.4), mp.mpf(-7.1), mp.mpf(-1.9)]
    gibbs_inputs.append(("retrograde_inclined", *[propagate_kepler_universal(r0r, v0r, mp.mpf(t))[0] for t in (0, 1600, 3500)]))
    # Large scale at range boundary (1e15 km circular)
    scale_big = mp.mpf("1e15")
    r1b = [scale_big, mp.mpf(0), mp.mpf(0)]
    r2b = [mp.mpf(0), scale_big, mp.mpf(0)]
    r3b = [-scale_big, mp.mpf(0), mp.mpf(0)]
    gibbs_inputs.append(("large_scale_1e15", r1b, r2b, r3b))
    # Tiny scale at range boundary (1e-9 km circular)
    scale_small = mp.mpf("1e-9")
    r1s = [scale_small, mp.mpf(0), mp.mpf(0)]
    r2s = [mp.mpf(0), scale_small, mp.mpf(0)]
    r3s = [-scale_small, mp.mpf(0), mp.mpf(0)]
    gibbs_inputs.append(("tiny_scale_1e-9", r1s, r2s, r3s))
    # In-range large radius ratios (up to 1e9), cancelling D, convex near-straight-line, and antipodal conics
    gibbs_inputs.append(("inclined_elliptic_high_lat", [mp.mpf("-294.32"), mp.mpf("4265.1"), mp.mpf("5986.7")], [mp.mpf("-1365.5"), mp.mpf("3637.6"), mp.mpf("6346.8")], [mp.mpf("-2940.3"), mp.mpf("2473.7"), mp.mpf("6555.8")]))
    gibbs_inputs.append(("large_ratio_1e9", [mp.mpf("-7e8"), mp.mpf("7e8"), mp.mpf(0)], [mp.mpf(1), mp.mpf(0), mp.mpf(0)], [mp.mpf(0), mp.mpf(1), mp.mpf(0)]))
    gibbs_inputs.append(("large_ratio_1e9_tiny", [mp.mpf("-7e-1"), mp.mpf("7e-1"), mp.mpf(0)], [mp.mpf("1e-9"), mp.mpf(0), mp.mpf(0)], [mp.mpf(0), mp.mpf("1e-9"), mp.mpf(0)]))
    gibbs_inputs.append(("large_ratio_1e9_parallel_diff", [mp.mpf("3e8"), mp.mpf("7e8"), mp.mpf(0)], [mp.mpf("1.3"), mp.mpf("1.7"), mp.mpf(0)], [mp.mpf("4.3"), mp.mpf("8.7"), mp.mpf(0)]))
    gibbs_inputs.append(("large_ratio_1e9_small_chord", [mp.mpf("3e8"), mp.mpf("7e8"), mp.mpf(0)], [mp.mpf("1.0"), mp.mpf("0.0"), mp.mpf(0)], [mp.mpf("1.0") + mp.mpf("3e-8"), mp.mpf("7e-8"), mp.mpf(0)]))
    # Convex near-straight-line rotated triplets (comparable norms, cancelling D)
    ang_rot = 0.37
    ca_r, sa_r = math.cos(ang_rot), math.sin(ang_rot)
    def rot2d(x, y):
        return [mp.mpf(x * ca_r - y * sa_r), mp.mpf(x * sa_r + y * ca_r), mp.mpf(0)]
    gibbs_inputs.append(("convex_near_straight_1e-13", rot2d(1000.0, 1000.0), rot2d(1000.0 + 1e-13, 0.0), rot2d(1000.0, -1000.0)))
    gibbs_inputs.append(("convex_near_straight_1e-12", rot2d(1000.0, 1000.0), rot2d(1000.0 + 1e-12, 0.0), rot2d(1000.0, -1000.0)))
    # Near-same-ray (2.2e-15 rad) with distinct radii where N cancels ~14 digits
    gibbs_inputs.append(("near_same_ray_2e-15_rad_cancelling_n", [mp.mpf(7000), mp.mpf(0), mp.mpf(0)], [mp.mpf(9100), mp.mpf("2e-11"), mp.mpf(0)], [mp.mpf(-3000), mp.mpf(7000), mp.mpf(0)]))
    gibbs_inputs.append(("antipodal_r3_r1_circular", [mp.mpf(7000), mp.mpf(0), mp.mpf(0)], [mp.mpf(0), mp.mpf(7000), mp.mpf(0)], [mp.mpf(-7000), mp.mpf(0), mp.mpf(0)]))
    gibbs_inputs.append(("antipodal_r1_r2_circular", [mp.mpf(7000), mp.mpf(0), mp.mpf(0)], [mp.mpf(-7000), mp.mpf(0), mp.mpf(0)], [mp.mpf(0), mp.mpf(-7000), mp.mpf(0)]))

    for name, r1_raw, r2_raw, r3_raw in gibbs_inputs:
        r1, r2, r3 = vec_f64_mp(r1_raw), vec_f64_mp(r2_raw), vec_f64_mp(r3_raw)
        v2, t12, t23, copa = gibbs_mp(r1, r2, r3)
        data["gibbs"].append({
            "name": name,
            "r1": vec_hex(r1),
            "r2": vec_hex(r2),
            "r3": vec_hex(r3),
            "v2": vec_hex(v2),
            "theta12": to_hex(t12),
            "theta23": to_hex(t23),
            "copa": to_hex(copa),
        })

    # --- Herrick-Gibbs mpmath cases ---
    hg_specs = [
        ("circular_short", r0, v0, (-45, 0, 45)),
        ("parabolic_short", r0p, v0p, (-30, 0, 35)),
        ("hyperbolic_short", r0h, v0h, (-25, 0, 30)),
        ("retrograde_short", r0r, v0r, (-60, 0, 75)),
        ("reversed_epochs", r0, v0, (45, 0, -45)),
    ]
    for name, ra0, va0, (dt1, dt2, dt3) in hg_specs:
        r1 = vec_f64_mp(propagate_kepler_universal(ra0, va0, mp.mpf(dt1))[0])
        r2 = vec_f64_mp(propagate_kepler_universal(ra0, va0, mp.mpf(dt2))[0])
        r3 = vec_f64_mp(propagate_kepler_universal(ra0, va0, mp.mpf(dt3))[0])
        jd0 = mp.mpf("2451545.0")
        jd1 = f64_mp(jd0 + mp.mpf(dt1) / SECONDS_PER_DAY)
        jd2 = f64_mp(jd0 + mp.mpf(dt2) / SECONDS_PER_DAY)
        jd3 = f64_mp(jd0 + mp.mpf(dt3) / SECONDS_PER_DAY)
        v2, t12, t23, copa = hgibbs_mp(r1, r2, r3, jd1, jd2, jd3)
        data["hgibbs"].append({
            "name": name,
            "r1": vec_hex(r1),
            "r2": vec_hex(r2),
            "r3": vec_hex(r3),
            "jd": [to_hex(jd1), to_hex(jd2), to_hex(jd3)],
            "v2": vec_hex(v2),
            "theta12": to_hex(t12),
            "theta23": to_hex(t23),
            "copa": to_hex(copa),
        })

    # In-range boundary and near-collinear (just above 1e-15 rad) Herrick-Gibbs cases
    hg_boundary_specs = [
        (
            "large_scale_1e15_dt_1e15",
            [0.99e15, 0.0, 0.0],
            [0.99 * 0.999e15, 0.99 * 0.0447e15, 0.0],
            [0.99 * 0.996e15, 0.99 * 0.0894e15, 0.0],
            [0.0, 4e14 / 86400.0, 8e14 / 86400.0],
        ),
        (
            "tiny_scale_1e-9_dt_1e-9",
            [1.01e-9, 0.0, 0.0],
            [1.01 * 0.999e-9, 1.01 * 0.0447e-9, 0.0],
            [1.01 * 0.996e-9, 1.01 * 0.0894e-9, 0.0],
            [0.0, 1.01e-9 / 86400.0, 2.02e-9 / 86400.0],
        ),
        (
            "mixed_scale_1e15_dt_1e-9",
            [0.99e15, 0.0, 0.0],
            [0.99 * 0.999e15, 0.99 * 0.0447e15, 0.0],
            [0.99 * 0.996e15, 0.99 * 0.0894e15, 0.0],
            [0.0, 1.01e-9 / 86400.0, 2.02e-9 / 86400.0],
        ),
        (
            "mixed_scale_1e-9_dt_1e15",
            [1.01e-9, 0.0, 0.0],
            [1.01 * 0.999e-9, 1.01 * 0.0447e-9, 0.0],
            [1.01 * 0.996e-9, 1.01 * 0.0894e-9, 0.0],
            [0.0, 4e14 / 86400.0, 8e14 / 86400.0],
        ),
        (
            "near_collinear_2e-15_rad_axis",
            [7000.0, 0.0, 100.0],
            [7000.0, 0.0, 0.0],
            [7000.0, 2.0e-11, 0.0],
            [0.0, 1e-4, 2e-4],
        ),
        (
            "near_collinear_2e-15_rad_diag",
            [7000.0, 0.0, 100.0],
            [7000.0, 7001.0, 0.0],
            [7000.0, 7001.0 + 3.0e-11, 0.0],
            [0.0, 1e-4, 2e-4],
        ),
    ]
    for name, r1i, r2i, r3i, jdi in hg_boundary_specs:
        r1 = [f64_mp(x) for x in r1i]
        r2 = [f64_mp(x) for x in r2i]
        r3 = [f64_mp(x) for x in r3i]
        jd1, jd2, jd3 = [f64_mp(x) for x in jdi]
        v2, t12, t23, copa = hgibbs_mp(r1, r2, r3, jd1, jd2, jd3)
        data["hgibbs"].append({
            "name": name,
            "r1": vec_hex(r1),
            "r2": vec_hex(r2),
            "r3": vec_hex(r3),
            "jd": [to_hex(jd1), to_hex(jd2), to_hex(jd3)],
            "v2": vec_hex(v2),
            "theta12": to_hex(t12),
            "theta23": to_hex(t23),
            "copa": to_hex(copa),
        })

    # --- Gauss angles-only mpmath cases (including HEO > 50,000 km, lunar, hyperbolic, huge scale) ---
    we = mp.mpf("7.292115e-5")
    gauss_specs = [
        ("leo_circular", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], -90, 90, 5500, 3200, 0.0),
        ("leo_short_arc_1s", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], -1, 1, 5500, 3200, 0.0),
        ("leo_reversed_30s", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], 30, -30, 5500, 3200, 0.0),
        ("leo_odd_perm_t1_t3_t2", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], -60, -30, 5500, 3200, 0.0),
        ("leo_odd_perm_t2_t1_t3", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], 30, 60, 5500, 3200, 0.0),
        ("leo_even_perm_t2_t3_t1", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], 60, 30, 5500, 3200, 0.0),
        ("leo_even_perm_t3_t1_t2", [mp.mpf(6400), mp.mpf(1500), mp.mpf(3500)], [mp.mpf(-2.5), mp.mpf(6.8), mp.mpf(1.9)], -30, -60, 5500, 3200, 0.0),
        ("heo_65000km", [mp.mpf(35000), mp.mpf(48000), mp.mpf(22000)], [mp.mpf(-1.6), mp.mpf(1.1), mp.mpf(0.9)], -900, 900, 5000, 3900, 1.0),
        ("cislunar_384000km", [mp.mpf(250000), mp.mpf(260000), mp.mpf(120000)], [mp.mpf(-0.7), mp.mpf(0.6), mp.mpf(0.2)], -3600, 3600, 5200, 3600, 0.3),
        ("hyperbolic_flyby", [mp.mpf(8000), mp.mpf(3000), mp.mpf(4000)], [mp.mpf(-4.0), mp.mpf(9.5), mp.mpf(4.2)], -60, 60, 5400, 3300, -0.2),
        ("retrograde_meo", [mp.mpf(15000), mp.mpf(8000), mp.mpf(4000)], [mp.mpf(2.3), mp.mpf(-3.5), mp.mpf(1.7)], -300, 300, 6000, 2150, 0.4),
    ]
    for name, r0g, v0g, dt1, dt3, rxy, rz, phi0 in gauss_specs:
        ts = [mp.mpf(dt1), mp.mpf(0), mp.mpf(dt3)]
        sites = [
            vec_f64_mp([rxy * mp.cos(phi0 + we * t), rxy * mp.sin(phi0 + we * t), mp.mpf(rz)])
            for t in ts
        ]
        pos = [propagate_kepler_universal(r0g, v0g, t)[0] for t in ts]
        dec, ra = [], []
        for i in range(3):
            rho = vsub(pos[i], sites[i])
            rm = vnorm(rho)
            dec.append(f64_mp(mp.asin(rho[2] / rm)))
            ra.append(f64_mp(mp.atan2(rho[1], rho[0])))
        jd = [mp.mpf("2451545.0")] * 3
        jdf = [f64_mp(t / SECONDS_PER_DAY) for t in ts]
        r2_g, v2_g = gauss_mp(dec, ra, jd, jdf, sites)
        data["gauss"].append({
            "name": name,
            "decl": [to_hex(x) for x in dec],
            "rtasc": [to_hex(x) for x in ra],
            "jd": [to_hex(x) for x in jd],
            "jdf": [to_hex(x) for x in jdf],
            "rseci": [vec_hex(s) for s in sites],
            "r2": vec_hex(r2_g),
            "v2": vec_hex(v2_g),
        })

    # Mid-latitude optical arc (4-minute spacing)
    mid_dec = [f64_mp(math.radians(x)) for x in (-8.783, -12.074, -15.105)]
    mid_ra = [f64_mp(math.radians(x)) for x in (43.537, 54.420, 64.318)]
    mid_jd = [mp.mpf("2451545.0")] * 3
    mid_jdf = [f64_mp(mp.mpf(t) / SECONDS_PER_DAY) for t in ("0", "118.104", "237.577")]
    mid_sites = [
        vec_f64_mp([mp.mpf("3489.8"), mp.mpf("3430.2"), mp.mpf("4078.5")]),
        vec_f64_mp([mp.mpf("3460.1"), mp.mpf("3460.1"), mp.mpf("4078.5")]),
        vec_f64_mp([mp.mpf("3429.9"), mp.mpf("3490.1"), mp.mpf("4078.5")]),
    ]
    r2_mid, v2_mid = gauss_mp(mid_dec, mid_ra, mid_jd, mid_jdf, mid_sites)
    data["gauss"].append({
        "name": "mid_latitude_optical_arc",
        "decl": [to_hex(x) for x in mid_dec],
        "rtasc": [to_hex(x) for x in mid_ra],
        "jd": [to_hex(x) for x in mid_jd],
        "jdf": [to_hex(x) for x in mid_jdf],
        "rseci": [vec_hex(s) for s in mid_sites],
        "r2": vec_hex(r2_mid),
        "v2": vec_hex(v2_mid),
    })

    # In-range boundary, sub-km, and asymmetric-interval Gauss cases across
    # [1e-9, 1e15] km, [1e-9, 1e15] s, time ratio up to 1e9, and angles up to 1e9 rad
    for gname, gscale, gdt1, gdt3, ang_shift, zero_site2 in [
        ("sub_km_0p01", mp.mpf("0.01"), mp.mpf("-1e-6"), mp.mpf("1e-6"), mp.mpf("0"), False),
        ("large_scale_1e15_dt_1e15", mp.mpf("1e15"), mp.mpf("-4e14"), mp.mpf("4e14"), mp.mpf("0"), False),
        ("tiny_scale_1e-9_dt_1e-9", mp.mpf("1.01e-9"), mp.mpf("-1.01e-9"), mp.mpf("1.01e-9"), mp.mpf("0"), False),
        ("large_scale_1e15_dt_1e-9", mp.mpf("1e15"), mp.mpf("-1.01e-9"), mp.mpf("1.01e-9"), mp.mpf("0"), False),
        ("tiny_scale_1e-9_dt_1e15", mp.mpf("1.01e-9"), mp.mpf("-4e14"), mp.mpf("4e14"), mp.mpf("0"), False),
        ("large_angle_1e9_rad", mp.mpf("6378"), mp.mpf("-100"), mp.mpf("100"), mp.mpf("1e9") - mp.mpf("10"), False),
        ("asymmetric_tau_1e8", mp.mpf("6378"), mp.mpf("-1"), mp.mpf("1e8"), mp.mpf("0"), False),
        ("asymmetric_tau_1e8_mirror", mp.mpf("6378"), mp.mpf("-1e8"), mp.mpf("1"), mp.mpf("0"), False),
        ("asymmetric_tau_1e8_zero_site2", mp.mpf("6378"), mp.mpf("-1"), mp.mpf("1e8"), mp.mpf("0"), True),
        ("asymmetric_tau_5e8", mp.mpf("6378"), mp.mpf("-1"), mp.mpf("5e8"), mp.mpf("0"), False),
        ("out_of_order_cancelling_tau_sum", mp.mpf("6378"), mp.mpf("2e8"), mp.mpf("1e8") + mp.mpf("1"), mp.mpf("0"), False),
    ]:
        sites_sc = [
            vec_f64_mp([gscale, mp.mpf(0), mp.mpf(0)]),
            vec_f64_mp([gscale * mp.mpf("0.99"), gscale * mp.mpf("0.14"), mp.mpf(0)]),
            [mp.mpf(0), mp.mpf(0), mp.mpf(0)]
            if zero_site2
            else vec_f64_mp([gscale * mp.mpf("0.96"), gscale * mp.mpf("0.28"), mp.mpf(0)]),
        ]
        # Shift angles by a multiple of 2*pi near ang_shift when testing large angles
        # so the geometric line-of-sight directions remain well-conditioned.
        k2pi = mp.floor(ang_shift / (2 * mp.pi)) * (2 * mp.pi) if ang_shift != 0 else mp.mpf("0")
        dec_sc = [f64_mp(mp.mpf(x) + k2pi) for x in ("0.1", "0.25", "0.42")]
        ra_sc = [f64_mp(mp.mpf(x) + k2pi) for x in ("0.05", "0.35", "0.70")]
        jd_sc = [mp.mpf("0")] * 3 if abs(gdt3 - gdt1) > mp.mpf("1e6") else [mp.mpf("2451545.0")] * 3
        jdf_sc = [f64_mp(gdt1 / SECONDS_PER_DAY), mp.mpf("0"), f64_mp(gdt3 / SECONDS_PER_DAY)]
        r2_sc, v2_sc = gauss_mp(dec_sc, ra_sc, jd_sc, jdf_sc, sites_sc)
        data["gauss"].append({
            "name": gname,
            "decl": [to_hex(x) for x in dec_sc],
            "rtasc": [to_hex(x) for x in ra_sc],
            "jd": [to_hex(x) for x in jd_sc],
            "jdf": [to_hex(x) for x in jdf_sc],
            "rseci": [vec_hex(s) for s in sites_sc],
            "r2": vec_hex(r2_sc),
            "v2": vec_hex(v2_sc),
        })

    # Large-scale 3-root and asymmetric single-root Gauss cases where unscaled
    # Laguerre |im| < 1e-10 discards the largest positive real root.
    for gname, dec_in, ra_in, jd_in, jdf_in, sites_in in [
        (
            "sym_3root_1e7",
            [-0.85, 1.15, 0.99],
            [0.95, -2.83, 1.86],
            [0.0, 0.0, 0.0],
            [-22_000_000.0 / 86400.0, 0.0, 22_000_000.0 / 86400.0],
            [
                [181_000.0, -427_000.0, -342_000.0],
                [-960_000.0, -529_000.0, 439_000.0],
                [-156_000.0, 694_000.0, -250_000.0],
            ],
        ),
        (
            "asym_earth_5e13",
            [0.1, 0.25, 0.42],
            [0.05, 0.35, 0.70],
            [0.0, 0.0, 0.0],
            [-9.0e8 / 86400.0, 0.0, -8.99999999e8 / 86400.0],
            [
                [6378.0, 0.0, 0.0],
                [6378.0 * 0.99, 6378.0 * 0.14, 0.0],
                [6378.0 * 0.96, 6378.0 * 0.28, 0.0],
            ],
        ),
        (
            "asym_1e10_single_root_8e19",
            [0.1, 0.25, 0.42],
            [0.05, 0.35, 0.70],
            [0.0, 0.0, 0.0],
            [-9.0e8 / 86400.0, 0.0, -8.99999999e8 / 86400.0],
            [
                [1.0e10, 0.0, 0.0],
                [1.0e10 * 0.99, 1.0e10 * 0.14, 0.0],
                [1.0e10 * 0.96, 1.0e10 * 0.28, 0.0],
            ],
        ),
        # Zenith-cancellation Gauss cases where d1^2 + 2*C*d1 + |R2|^2 cancels
        # completely in binary64 while |d1*L2 + R2|^2 stays well-conditioned.
        (
            "zenith_cancel_s1e10_h10",
            [0.0, 0.0, math.pi / 2.0],
            [0.0, math.pi / 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [1.0e10, 40.0, 1.0e9],
                [0.0, 1.0e10, 0.0],
                [1.0e9, -50.0, 1.0e10],
            ],
        ),
        (
            "zenith_cancel_axis_s1e10_h10",
            [0.0, 0.0, math.pi / 2.0],
            [math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [40.0, 1.0e10, 1.0e9],
                [1.0e10, 0.0, 0.0],
                [-50.0, 1.0e9, 1.0e10],
            ],
        ),
        (
            "zenith_cancel_axis_s1e12_h1000",
            [0.0, 0.0, math.pi / 2.0],
            [math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [4000.0, 1.0e12, 1.0e11],
                [1.0e12, 0.0, 0.0],
                [-5000.0, 1.0e11, 1.0e12],
            ],
        ),
        (
            "zenith_cancel_axis_s1e14_h1e5",
            [0.0, 0.0, math.pi / 2.0],
            [math.pi / 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [4.0e5, 1.0e14, 1.0e13],
                [1.0e14, 0.0, 0.0],
                [-5.0e5, 1.0e13, 1.0e14],
            ],
        ),
        (
            "zenith_cancel_s1e10_h1",
            [0.0, 0.0, math.pi / 2.0],
            [0.0, math.pi / 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [1.0e10, 4.0, 1.0e9],
                [0.0, 1.0e10, 0.0],
                [1.0e9, -5.0, 1.0e10],
            ],
        ),
        (
            "zenith_cancel_s1e8_h0p1",
            [0.0, 0.0, math.pi / 2.0],
            [0.0, math.pi / 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [1.0e8, 0.4, 1.0e7],
                [0.0, 1.0e8, 0.0],
                [1.0e7, -0.5, 1.0e8],
            ],
        ),
        (
            "zenith_cancel_nonzero_d2",
            [0.0, 0.0, math.pi / 2.0],
            [0.0, math.pi / 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [1.0e10, 40.0, 1.0e9],
                [0.0, 1.0e10, 0.0],
                [1.0e9, -49.0, 1.0e10],
            ],
        ),
        (
            "zenith_cancel_rotated_3d_s1e10_h10",
            [0.0, 0.3, math.pi / 2.0 - 0.3],
            [0.7 - math.pi / 2.0, 0.7, 0.7 + math.pi],
            [0.0, 0.0, 0.0],
            [-1.0e-3 / 86400.0, 0.0, 2.0e-3 / 86400.0],
            [
                [
                    1.0e10 * math.sin(0.7) + 40.0 * math.cos(0.3) * math.cos(0.7) - 1.0e9 * math.sin(0.3) * math.cos(0.7),
                    -1.0e10 * math.cos(0.7) + 40.0 * math.cos(0.3) * math.sin(0.7) - 1.0e9 * math.sin(0.3) * math.sin(0.7),
                    40.0 * math.sin(0.3) + 1.0e9 * math.cos(0.3),
                ],
                [
                    1.0e10 * math.cos(0.3) * math.cos(0.7),
                    1.0e10 * math.cos(0.3) * math.sin(0.7),
                    1.0e10 * math.sin(0.3),
                ],
                [
                    1.0e9 * math.sin(0.7) - 50.0 * math.cos(0.3) * math.cos(0.7) - 1.0e10 * math.sin(0.3) * math.cos(0.7),
                    -1.0e9 * math.cos(0.7) - 50.0 * math.cos(0.3) * math.sin(0.7) - 1.0e10 * math.sin(0.3) * math.sin(0.7),
                    -50.0 * math.sin(0.3) + 1.0e10 * math.cos(0.3),
                ],
            ],
        ),
    ]:
        dec_m = [f64_mp(x) for x in dec_in]
        ra_m = [f64_mp(x) for x in ra_in]
        jd_m = [f64_mp(x) for x in jd_in]
        jdf_m = [f64_mp(x) for x in jdf_in]
        sites_m = [vec_f64_mp(s) for s in sites_in]
        r2_m, v2_m = gauss_mp(dec_m, ra_m, jd_m, jdf_m, sites_m)
        data["gauss"].append({
            "name": gname,
            "decl": [to_hex(x) for x in dec_m],
            "rtasc": [to_hex(x) for x in ra_m],
            "jd": [to_hex(x) for x in jd_m],
            "jdf": [to_hex(x) for x in jdf_m],
            "rseci": [vec_hex(s) for s in sites_m],
            "r2": vec_hex(r2_m),
            "v2": vec_hex(v2_m),
        })

    # --- Ordinary Earth orbits with random size, shape, orientation, and epoch ---
    rng = random.Random(1809)
    for i in range(40):
        name = f"random_orbit_{i}"
        a = math.exp(rng.uniform(math.log(6800.0), math.log(45000.0)))
        e, inc, raan, argp = (rng.uniform(0.0, x) for x in (0.6, 3.1, 6.28, 6.28))
        co, so, ci, si = math.cos(raan), math.sin(raan), math.cos(inc), math.sin(inc)
        cw, sw = math.cos(argp), math.sin(argp)
        perigee = [co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si]
        ahead = [-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si]
        r0_i = [mp.mpf(a * (1 - e) * x) for x in perigee]
        v0_i = [mp.sqrt(MU / mp.mpf(a) * (1 + e) / (1 - e)) * mp.mpf(x) for x in ahead]
        t2 = rng.uniform(0.0, 5000.0)
        before = math.exp(rng.uniform(math.log(30.0), math.log(900.0)))
        after = before * rng.uniform(0.5, 2.0)

        def orbit(dt1, dt3):
            return [
                vec_f64_mp(propagate_kepler_universal(r0_i, v0_i, mp.mpf(t))[0])
                for t in (t2 - dt1, t2, t2 + dt3)
            ]

        pos = orbit(before, after)
        v2, t12, t23, copa = gibbs_mp(*pos)
        row = {"name": name, "r1": vec_hex(pos[0]), "r2": vec_hex(pos[1]), "r3": vec_hex(pos[2])}
        angles = {"theta12": to_hex(t12), "theta23": to_hex(t23), "copa": to_hex(copa)}
        data["gibbs"].append({**row, "v2": vec_hex(v2), **angles})

        near = orbit(before / 10, after / 10)
        jd = [f64_mp(mp.mpf("2460000.5") + mp.mpf(t) / 864000) for t in (-before, 0.0, after)]
        v2, t12, t23, copa = hgibbs_mp(*near, *jd)
        row = {"name": name, "r1": vec_hex(near[0]), "r2": vec_hex(near[1]), "r3": vec_hex(near[2])}
        angles = {"theta12": to_hex(t12), "theta23": to_hex(t23), "copa": to_hex(copa)}
        data["hgibbs"].append({**row, "jd": vec_hex(jd), "v2": vec_hex(v2), **angles})

        up = vscale(pos[1], 6378 / vnorm(pos[1]))
        site = [x + rng.uniform(-800.0, 800.0) for x in up]
        sites, dec, ra = [], [], []
        for t, r in zip((-before, 0.0, after), pos):
            turn = mp.mpf("7.292115e-5") * t
            c, d = mp.cos(turn), mp.sin(turn)
            sites.append(vec_f64_mp([c * site[0] - d * site[1], d * site[0] + c * site[1], site[2]]))
            rho = vsub(r, sites[-1])
            dec.append(f64_mp(mp.asin(rho[2] / vnorm(rho))))
            ra.append(f64_mp(mp.atan2(rho[1], rho[0])))
        jd = [mp.mpf("2460000.5")] * 3
        jdf = [f64_mp(mp.mpf(t) / SECONDS_PER_DAY) for t in (-before, 0.0, after)]
        r2_i, v2_i = gauss_mp(dec, ra, jd, jdf, sites)
        data["gauss"].append({
            "name": name,
            "decl": vec_hex(dec),
            "rtasc": vec_hex(ra),
            "jd": vec_hex(jd),
            "jdf": vec_hex(jdf),
            "rseci": [vec_hex(s) for s in sites],
            "r2": vec_hex(r2_i),
            "v2": vec_hex(v2_i),
        })

    # --- Inputs on both sides of a change of method, exact zeros and ties, and limits ---
    for name, kind, words in [[n, "gauss", w] for n, w in edges["switches"]] + edges["exact"]:
        x = [from_hex(w) for w in words]
        if kind == "gauss":
            sites = [x[12:15], x[15:18], x[18:21]]
            r2_e, v2_e = gauss_mp(x[0:3], x[3:6], x[6:9], x[9:12], sites)
            data["gauss"].append({
                "name": name,
                "decl": words[0:3],
                "rtasc": words[3:6],
                "jd": words[6:9],
                "jdf": words[9:12],
                "rseci": [words[12:15], words[15:18], words[18:21]],
                "r2": exact_hex(r2_e),
                "v2": exact_hex(v2_e),
            })
            continue
        r = [x[0:3], x[3:6], x[6:9]]
        v2, t12, t23, copa = gibbs_mp(*r) if kind == "gibbs" else hgibbs_mp(*r, *x[9:12])
        row = {"name": name, "r1": words[0:3], "r2": words[3:6], "r3": words[6:9]}
        if kind == "hgibbs":
            row["jd"] = words[9:12]
        t12, t23, copa = exact_hex([t12, t23, copa])
        angles = {"theta12": t12, "theta23": t23, "copa": copa}
        data[kind].append({**row, "v2": exact_hex(v2), **angles})
    for name, kind, words in edges["limits"]:
        error = limit_error(kind, [from_hex(w) for w in words])
        data["limits"].append({"name": name, "kind": kind, "inputs": words, "error": error})

    # --- Lambert mpmath cases (every regime, especially all forms Orekit lacks) ---
    # Exact parabolic time of flight for r1=[7000,0,0], r2=[0,14000,0]:
    r1_p = [mp.mpf(7000), mp.mpf(0), mp.mpf(0)]
    r2_p = [mp.mpf(0), mp.mpf(14000), mp.mpf(0)]
    c_p = vnorm(vsub(r2_p, r1_p))
    s_p = (vnorm(r1_p) + vnorm(r2_p) + c_p) / 2
    lam_p = mp.sqrt(1 - c_p / s_p)
    dt_parab = f64_mp((mp.mpf(2) / 3) * (1 - lam_p**3) * mp.sqrt(s_p**3 / (2 * MU)))

    lambert_specs = [
        # Inclined elliptic 3600 s transfer
        ("inclined_elliptic_3600s", [5000, 10000, 2100], [-14600, 2500, 7000], [0, 0, 0], True, True, 0, mp.mpf(3600)),
        # Zero-rev parabolic & near-parabolic
        ("parabolic_exact", [7000, 0, 0], [0, 14000, 0], [0, 0, 0], True, True, 0, dt_parab),
        ("near_parabolic_ellip", [7000, 0, 0], [0, 14000, 0], [0, 0, 0], True, True, 0, f64_mp(dt_parab * mp.mpf("1.00001"))),
        ("near_parabolic_hyper", [7000, 0, 0], [0, 14000, 0], [0, 0, 0], True, True, 0, f64_mp(dt_parab * mp.mpf("0.99999"))),
        # Exact 180-deg (using v1 for plane) & near-180 & near-0
        ("exact_180_short", [7000, 0, 0], [-7000, 0, 0], [0, 7.5, 0], True, True, 0, mp.mpf(2914)),
        ("exact_180_long", [7000, 0, 0], [-7000, 0, 0], [0, 7.5, 0], False, True, 0, mp.mpf(2914)),
        ("exact_180_inclined", [7000, 0, 0], [-9000, 0, 0], [0, 5.0, 5.0], True, True, 0, mp.mpf(3600)),
        ("near_180_1e-4", [7000, 0, 0], [-7000, 1e-4, 0], [0, 0, 0], True, True, 0, mp.mpf(2900)),
        ("near_180_1e-9", [7000, 0, 0], [-7000, 1e-9, 0], [0, 0, 0], True, True, 0, mp.mpf(2900)),
        ("near_0_small_angle", [7000, 0, 0], [7000, 0.5, 0], [0, 0, 0], True, True, 0, mp.mpf(10)),
        # Deep elliptic (x -> -1+) and high-energy hyperbolic
        ("deep_elliptic", [7000, 0, 0], [0, 7000, 0], [0, 0, 0], True, True, 0, mp.mpf(1e8)),
        ("strong_hyperbolic", [7000, 0, 0], [0, 10000, 3000], [0, 0, 0], True, True, 0, mp.mpf(120)),
        ("strong_hyperbolic_long", [7000, 0, 0], [0, 10000, 3000], [0, 0, 0], False, True, 0, mp.mpf(200)),
        # Multi-revolution: nrev = 1, 2, 3, 5, BOTH Low and High, BOTH Short and Long
        ("nrev1_short_low", [15945.34, 0, 0], [12214.83899, 10249.46731, 0], [0, 0, 0], True, True, 1, mp.mpf(35000)),
        ("nrev1_short_high", [15945.34, 0, 0], [12214.83899, 10249.46731, 0], [0, 0, 0], True, False, 1, mp.mpf(35000)),
        ("nrev1_long_low", [15945.34, 0, 0], [12214.83899, 10249.46731, 0], [0, 0, 0], False, True, 1, mp.mpf(35000)),
        ("nrev1_long_high", [15945.34, 0, 0], [12214.83899, 10249.46731, 0], [0, 0, 0], False, False, 1, mp.mpf(35000)),
        ("nrev2_inclined_low", [7000, 1000, -500], [-3000, 6500, 2000], [0, 0, 0], True, True, 2, mp.mpf(20000)),
        ("nrev2_inclined_high", [7000, 1000, -500], [-3000, 6500, 2000], [0, 0, 0], True, False, 2, mp.mpf(20000)),
        ("nrev3_long_low", [7000, 0, 0], [0, 8000, 1500], [0, 0, 0], False, True, 3, mp.mpf(32000)),
        ("nrev3_long_high", [7000, 0, 0], [0, 8000, 1500], [0, 0, 0], False, False, 3, mp.mpf(32000)),
        ("nrev5_high_very_long", [7000, 0, 0], [0, 7000, 0], [0, 0, 0], True, False, 5, mp.mpf(5e6)),
        ("nrev5_low_very_long", [7000, 0, 0], [0, 7000, 0], [0, 0, 0], True, True, 5, mp.mpf(5e6)),
        # In-range boundary cases: [1e-9, 1e15] km, [1e-9, 1e15] s, [1e-9, 1e9] km/s, ratio 1e9, near-collinear (>= 1e-15 rad)
        ("large_scale_1e15_dt_1e15", [1e15, 0, 0], [0, 1e15, 0], [0, 0, 0], True, True, 0, mp.mpf("1e15")),
        ("tiny_scale_1e-9_dt_1e-9", [1e-9, 0, 0], [0, 1e-9, 0], [0, 0, 0], True, True, 0, mp.mpf("1e-9")),
        ("corner_r1e15_dt1e-9_short", [1e15, 0, 0], [0, 1e15, 0], [0, 0, 0], True, True, 0, mp.mpf("1e-9")),
        ("corner_r1e15_dt1e-9_long", [1e15, 0, 0], [0, 1e15, 0], [0, 0, 0], False, True, 0, mp.mpf("1e-9")),
        ("corner_r1e-9_dt1e15_short", [1e-9, 0, 0], [0, 1e-9, 0], [0, 0, 0], True, True, 0, mp.mpf("1e15")),
        ("large_ratio_1e9_short", [1.0, 0, 0], [0, 1e9, 0], [0, 0, 0], True, True, 0, mp.mpf("1e6")),
        ("large_ratio_1e9_long", [1.0, 0, 0], [0, 1e9, 0], [0, 0, 0], False, True, 0, mp.mpf("1e6")),
        ("large_ratio_1e9_tiny", [1e-9, 0, 0], [0, 1.0, 0], [0, 0, 0], True, True, 0, mp.mpf("1e-4")),
        ("high_eccentricity_fast", [7000, 0, 0], [0, 7000, 0], [0, 0, 0], True, True, 0, mp.mpf("1e-3")),
        ("exact_180_min_speed_1e-9", [7000, 0, 0], [-7000, 0, 0], [0, 1e-9, 0], True, True, 0, mp.mpf(2914)),
        ("exact_180_max_speed_1e9", [7000, 0, 0], [-7000, 0, 0], [0, 1e9, 0], True, True, 0, mp.mpf(2914)),
        ("near_collinear_2e-15_rad_short", [7000.0, 0.0, 0.0], [7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf(1000)),
        ("near_collinear_2e-15_rad_long", [7000.0, 0.0, 0.0], [7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], False, True, 0, mp.mpf(1000)),
        ("near_collinear_2e-15_rad_3d_long", [4000.0, -5000.0, 3000.0], [4000.0 + 1.0e-11, -5000.0 - 2.0e-11, 3000.0 + 3.0e-11], [0.0, 0.0, 0.0], False, True, 0, mp.mpf(3000)),
        ("near_collinear_2e-15_rad_nrev1_low", [7000.0, 0.0, 0.0], [7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], True, True, 1, mp.mpf(20000)),
        ("near_collinear_2e-15_rad_nrev1_high", [7000.0, 0.0, 0.0], [7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], True, False, 1, mp.mpf(20000)),
        ("near_collinear_2e-15_rad_max_len_fast", [1e15, 0.0, 0.0], [1e15, 2.0, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1e-9")),
        ("near_collinear_2e-15_rad_max_len_parab", [1e15, 0.0, 0.0], [1e15, 2.0, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1e5")),
        ("near_collinear_2e-15_rad_ratio_1e9_short", [1.0, 0.0, 0.0], [1e9, 2e-6, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1e6")),
        ("near_180_2e-15_rad_ratio_1e9_short", [1.0, 0.0, 0.0], [-1e9, 2e-6, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1e6")),
        ("near_180_2e-15_rad_short", [7000.0, 0.0, 0.0], [-7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf(2900)),
        ("corner_r1e-9_dt1e15_nrev1_low", [1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 0.0], True, True, 1, mp.mpf("1e15")),
        ("corner_r1e-9_dt1e15_nrev1_high", [1e-9, 0.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 0.0], True, False, 1, mp.mpf("1e15")),
        # Near-zero x near-collinear transfers (Short) and large-ratio elliptic fallback
        ("near_zero_x_leo_2e-11_short", [7000.0, 0.0, 0.0], [7000.0, 2.0e-11, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("8.445815e-5")),
        ("near_zero_x_scale1e15_short", [1e15, 0.0, 0.0], [1e15, 2.0, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("3.954401e12")),
        ("near_zero_x_leo_10m_rendezvous", [7000.0, 0.0, 0.0], [7000.0, 0.01, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1.568007")),
        ("ratio_9p99e5_ellip_short", [1.0, 0.0, 0.0], [0.0, 9.99e5, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("2e6")),
        # Nominal zero-rev transfers (covering the full orbital regime set)
        ("equatorial_ellip_short", [15945.34, 0.0, 0.0], [12214.83899, 10249.46731, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf(4560)),
        ("equatorial_ellip_long", [15945.34, 0.0, 0.0], [12214.83899, 10249.46731, 0.0], [0.0, 0.0, 0.0], False, True, 0, mp.mpf(4560)),
        ("circular_90_short", [7000.0, 0.0, 0.0], [0.0, 7000.0, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("1457.097")),
        ("circular_90_long", [7000.0, 0.0, 0.0], [0.0, 7000.0, 0.0], [0.0, 0.0, 0.0], False, True, 0, mp.mpf("4371.291")),
        ("hyperbolic_short", [15945.34, 0.0, 0.0], [12214.83899, 10249.46731, 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf(600)),
        ("hyperbolic_long", [7000.0, 0.0, 0.0], [0.0, 9000.0, 2000.0], [0.0, 0.0, 0.0], False, True, 0, mp.mpf(900)),
        ("geo_transfer", [6678.0, 0.0, 0.0], [-38000.0, 18000.0, 5000.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf(18500)),
        # Large-ratio near-apoapsis transfers where Keplerian propagation loses v2
        ("large_ratio_apoapsis_1p5e5_ang0p001001", [7000.0, 0.0, 0.0], [1.05e9 * math.cos(0.001001), 1.05e9 * math.sin(0.001001), 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("59857690540.0")),
        ("large_ratio_apoapsis_1p5e5_ang0p00101", [7000.0, 0.0, 0.0], [1.05e9 * math.cos(0.00101), 1.05e9 * math.sin(0.00101), 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("59857690540.0")),
        ("large_ratio_apoapsis_1p5e5_ang0p00099", [7000.0, 0.0, 0.0], [1.05e9 * math.cos(0.00099), 1.05e9 * math.sin(0.00099), 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("59857690540.0")),
        ("large_ratio_apoapsis_1p2e5_ang0p0012", [7000.0, 0.0, 0.0], [8.4e8 * math.cos(0.0012), 8.4e8 * math.sin(0.0012), 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("42830657500.0")),
        ("large_ratio_apoapsis_5e5_ang0p002", [1.0, 0.0, 0.0], [5.0e5 * math.cos(0.002), 5.0e5 * math.sin(0.002), 0.0], [0.0, 0.0, 0.0], True, True, 0, mp.mpf("622000.0")),
    ]
    for name, r1_in, r2_in, v1_in, sw, le, nr, dt_in in lambert_specs:
        r1 = [f64_mp(x) for x in r1_in]
        r2 = [f64_mp(x) for x in r2_in]
        v1r = [f64_mp(x) for x in v1_in]
        dt = f64_mp(dt_in)
        v1, v2, tmin = lambert_mp(r1, r2, v1r, sw, le, nr, dt)
        entry = {
            "name": name,
            "r1": vec_hex(r1),
            "r2": vec_hex(r2),
            "v1_ref": vec_hex(v1r),
            "short_way": sw,
            "low_energy": le,
            "nrev": nr,
            "dt": to_hex(dt),
            "v1": vec_hex(v1),
            "v2": vec_hex(v2),
        }
        if tmin is not None:
            c_v = vnorm(vsub(r2, r1))
            s_v = (vnorm(r1) + vnorm(r2) + c_v) / 2
            entry["dt_min_s"] = to_hex(tmin * mp.sqrt(s_v**3 / (2 * MU)))
        data["lambert"].append(entry)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"Wrote {out_path} ({len(data['gibbs'])} gibbs, {len(data['hgibbs'])} hgibbs, {len(data['gauss'])} gauss, {len(data['lambert'])} lambert)")


if __name__ == "__main__":
    main()
