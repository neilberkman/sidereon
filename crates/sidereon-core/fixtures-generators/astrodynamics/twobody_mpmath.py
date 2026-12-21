#!/usr/bin/env python3
"""80-digit mpmath reference generator for two-body orbital mechanics:
anomaly conversions, Kepler's equation, classical elements, Keplerian
propagation, equinoctial elements, and modified equinoctial elements.

Every equation is evaluated directly from published orbital-mechanics formulas
at 80 decimal digits (mp.dps = 80):
- Battin, "An Introduction to the Mathematics and Methods of Astrodynamics" (1999)
- Montenbruck & Gill, "Satellite Orbits" (2000)
- Broucke & Cefola, "On the Equinoctial Orbit Elements" (1972)
- Walker, Ireland & Owens, "A Set of Modified Equinoctial Orbit Elements" (1985)

Usage:
    python3 twobody_mpmath.py > ../../tests/fixtures/astrodynamics/twobody_mpmath.json
"""

import json
import math
import platform
import struct
import sys

import mpmath as mp

mp.mp.dps = 80

MU_EARTH = mp.mpf("398600.4418")
MU_EARTH_ROUND = mp.mpf("398600.0")
DEG = mp.pi / 180
TAU = 2 * mp.pi


def f64_bits(x: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', float(x)))[0]:016x}"


def mp_to_f64_bits(x: mp.mpf) -> str:
    return f64_bits(float(x))


def norm2pi_mp(x: mp.mpf) -> mp.mpf:
    r = mp.fmod(x, TAU)
    if r < 0:
        r += TAU
    return r


def near_pi_angle(turns: int, w: str) -> float:
    """Binary64 angle (2 turns + 1) pi - delta with 1 + cos(angle) near w,
    checked to keep 1 + cos(angle) >= 1e-9 for the rounded angle."""
    delta = mp.acos(1 - mp.mpf(w))
    angle = float((2 * turns + 1) * mp.pi - delta)
    assert 1 + mp.cos(mp.mpf(angle)) >= mp.mpf("1e-9")
    return angle


def solve_elliptic_mp(m_in: mp.mpf, e: mp.mpf) -> mp.mpf:
    m = norm2pi_mp(m_in)
    if e == 0 or m == 0:
        return m
    # Guaranteed monotone bracketed Newton-bisection on [0, 2*pi] at 80 digits.
    lo, hi = mp.mpf(0), TAU
    E = m if m < mp.pi else (m - e * mp.mpf("0.5"))
    if E <= lo or E >= hi:
        E = (lo + hi) / 2
    for _ in range(300):
        f = E - e * mp.sin(E) - m
        if abs(f) < mp.mpf("1e-72"):
            return E
        if f < 0:
            lo = E
        else:
            hi = E
        fp = 1 - e * mp.cos(E)
        cand = E - f / fp if fp != 0 else (lo + hi) / 2
        if lo < cand < hi:
            E = cand
        else:
            E = (lo + hi) / 2
    return E


def solve_barker_mp(m: mp.mpf) -> mp.mpf:
    # Exact hyperbolic Cardano inversion of D + D^3/3 = M (Battin 1999).
    if m == 0:
        return mp.mpf(0)
    return 2 * mp.sinh(mp.asinh(mp.mpf("1.5") * m) / 3)


def solve_hyperbolic_mp(m: mp.mpf, e: mp.mpf) -> mp.mpf:
    if m == 0:
        return mp.mpf(0)
    sign = mp.mpf(-1) if m < 0 else mp.mpf(1)
    am = abs(m)
    # Monotone bracketed Newton-bisection on [0, hi] at 80 digits.
    lo = mp.mpf(0)
    if am / e > 1:
        hi = mp.log(2 * am / e + 2) + 2
    else:
        hi = 2 * min(am / (e - 1), mp.cbrt(6 * am / e))
        if hi == 0:
            hi = mp.mpf("1e-300")
    while e * mp.sinh(hi) - hi < am:
        hi *= 2
    H = (lo + hi) / 2
    for _ in range(400):
        f = e * mp.sinh(H) - H - am
        if abs(f) <= mp.mpf("1e-72") * am:
            return sign * H
        if f < 0:
            lo = H
        else:
            hi = H
        fp = e * mp.cosh(H) - 1
        cand = H - f / fp if fp != 0 else (lo + hi) / 2
        if lo < cand < hi:
            H = cand
        else:
            H = (lo + hi) / 2
    return sign * H


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross3(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def norm3(a):
    return mp.sqrt(dot3(a, a))


def rv2coe_mp(r_f, v_f, mu_f):
    r = [mp.mpf(x) for x in r_f]
    v = [mp.mpf(x) for x in v_f]
    mu = mp.mpf(mu_f)
    r_mag = norm3(r)
    v2 = dot3(v, v)
    h = cross3(r, v)
    h_mag = norm3(h)
    p = h_mag ** 2 / mu
    vh = cross3(v, h)
    e_vec = [vh[i] / mu - r[i] / r_mag for i in range(3)]
    ecc = norm3(e_vec)
    eps = v2 / 2 - mu / r_mag
    parabolic = abs(ecc - 1) < mp.mpf("1e-10")
    a = mp.inf if parabolic else -mu / (2 * eps)
    incl = mp.acos(max(mp.mpf(-1), min(mp.mpf(1), h[2] / h_mag)))
    circular = ecc < mp.mpf("1e-10")
    equatorial = incl < mp.mpf("1e-10") or abs(mp.pi - incl) < mp.mpf("1e-10")

    h_hat = [h[i] / h_mag for i in range(3)]
    n_vec = [-h[1], h[0], mp.mpf(0)]
    n_mag = norm3(n_vec)

    if not circular:
        nu = norm2pi_mp(mp.atan2(dot3(h_hat, cross3(e_vec, r)), dot3(e_vec, r)))
    else:
        nu = None

    if not circular and not equatorial:
        otype = "EllipticalInclined"
        raan = norm2pi_mp(mp.atan2(n_vec[1], n_vec[0]))
        n_hat = [n_vec[i] / n_mag for i in range(3)]
        u = mp.atan2(dot3(r, cross3(h_hat, n_hat)), dot3(r, n_hat))
        argp = norm2pi_mp(u - nu)
        return dict(orbit_type=otype, p=p, a=a, ecc=ecc, incl=incl, raan=raan, argp=argp, nu=nu)
    if circular and not equatorial:
        otype = "CircularInclined"
        raan = norm2pi_mp(mp.atan2(n_vec[1], n_vec[0]))
        n_hat = [n_vec[i] / n_mag for i in range(3)]
        arglat = norm2pi_mp(mp.atan2(dot3(r, cross3(h_hat, n_hat)), dot3(r, n_hat)))
        return dict(orbit_type=otype, p=p, a=a, ecc=ecc, incl=incl, raan=raan, arglat=arglat)
    if not circular and equatorial:
        otype = "EllipticalEquatorial"
        lonper = norm2pi_mp(
            mp.atan2(e_vec[1], e_vec[0]) if h[2] >= 0 else mp.atan2(-e_vec[1], e_vec[0])
        )
        return dict(orbit_type=otype, p=p, a=a, ecc=ecc, incl=incl, lonper=lonper, nu=nu)
    otype = "CircularEquatorial"
    truelon = norm2pi_mp(
        mp.atan2(r[1], r[0]) if h[2] >= 0 else mp.atan2(-r[1], r[0])
    )
    return dict(orbit_type=otype, p=p, a=a, ecc=ecc, incl=incl, truelon=truelon)


def coe2rv_mp(p, ecc, incl, raan, argp, nu, mu):
    p, ecc, incl, raan, argp, nu, mu = [mp.mpf(x) for x in (p, ecc, incl, raan, argp, nu, mu)]
    co, so = mp.cos(raan), mp.sin(raan)
    cw, sw = mp.cos(argp), mp.sin(argp)
    ci, si = mp.cos(incl), mp.sin(incl)
    P = [co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si]
    Q = [-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si]
    r_mag = p / (1 + ecc * mp.cos(nu))
    c = mp.sqrt(mu / p)
    x, y = r_mag * mp.cos(nu), r_mag * mp.sin(nu)
    vx, vy = -c * mp.sin(nu), c * (ecc + mp.cos(nu))
    r_vec = [x * P[i] + y * Q[i] for i in range(3)]
    v_vec = [vx * P[i] + vy * Q[i] for i in range(3)]
    return r_vec, v_vec


def eq_axes_mp(hx, hy, I):
    s2 = 1 + hx * hx + hy * hy
    f_ax = [(1 + hx * hx - hy * hy) / s2, 2 * hx * hy / s2, -2 * I * hy / s2]
    g_ax = [2 * I * hx * hy / s2, I * (1 - hx * hx + hy * hy) / s2, 2 * hx / s2]
    return f_ax, g_ax


def rv2mee_mp(r_f, v_f, mu_f, I):
    r = [mp.mpf(x) for x in r_f]
    v = [mp.mpf(x) for x in v_f]
    mu = mp.mpf(mu_f)
    r_mag = norm3(r)
    v2 = dot3(v, v)
    h = cross3(r, v)
    h_mag = norm3(h)
    p = h_mag ** 2 / mu
    w = [h[i] / h_mag for i in range(3)]
    d = 1 / (1 + I * w[2])
    h_inc = -d * w[1]
    k_inc = d * w[0]
    f_ax, g_ax = eq_axes_mp(h_inc, k_inc, I)
    L = norm2pi_mp(mp.atan2(dot3(r, g_ax), dot3(r, f_ax)))
    vh = cross3(v, h)
    e_vec = [vh[i] / mu - r[i] / r_mag for i in range(3)]
    f = dot3(e_vec, f_ax)
    g = dot3(e_vec, g_ax)
    return p, f, g, h_inc, k_inc, L


def rv2eq_mp(r_f, v_f, mu_f, I):
    p_mee, f, g, h_inc, k_inc, L = rv2mee_mp(r_f, v_f, mu_f, I)
    e = mp.hypot(f, g)
    a = p_mee / ((1 - e) * (1 + e))
    if e < 1:
        eps = mp.sqrt(1 - f * f - g * g)
        sL, cL = mp.sin(L), mp.cos(L)
        le = L + 2 * mp.atan((g * cL - f * sL) / (eps + 1 + f * cL + g * sL))
        lam = norm2pi_mp(le - f * mp.sin(le) + g * mp.cos(le))
    else:
        varpi = mp.atan2(g, f)
        nu = norm2pi_mp(L - varpi)
        if nu > mp.pi:
            nu -= TAU
        H = mp.asinh(mp.sqrt(e * e - 1) * mp.sin(nu) / (1 + e * mp.cos(nu)))
        mh = e * mp.sinh(H) - H
        lam = varpi + mh
    # EquinoctialElements: (a, h=e sin w, k=e cos w, p=tan sin O, q=tan cos O, lambda)
    return a, g, f, k_inc, h_inc, lam


def eq2rv_hyp_mp(a_f, h_f, k_f, p_f, q_f, lam_f, mu_f, I):
    a = mp.mpf(a_f)
    h = mp.mpf(h_f)
    k = mp.mpf(k_f)
    p = mp.mpf(p_f)
    q = mp.mpf(q_f)
    lam = mp.mpf(lam_f)
    mu = mp.mpf(mu_f)
    e = mp.hypot(h, k)
    a_pos = -a
    varpi = mp.atan2(h, k)
    m_h = lam - varpi
    H = solve_hyperbolic_mp(m_h, e)
    f_ax, g_ax = eq_axes_mp(q, p, I)
    cw, sw = k / e, h / e
    p_hat = [cw * f_ax[i] + sw * g_ax[i] for i in range(3)]
    q_hat = [-sw * f_ax[i] + cw * g_ax[i] for i in range(3)]
    sh = mp.sinh(H)
    ch = mp.cosh(H)
    se = mp.sqrt((e - 1) * (e + 1))
    xp = a_pos * (e - ch)
    yp = a_pos * se * sh
    c = mp.sqrt(mu / a_pos)
    denom = e * ch - 1
    vxp = -c * sh / denom
    vyp = c * se * ch / denom
    r_vec = [xp * p_hat[i] + yp * q_hat[i] for i in range(3)]
    v_vec = [vxp * p_hat[i] + vyp * q_hat[i] for i in range(3)]
    return r_vec, v_vec


def mee2rv_mp(p_f, f_f, g_f, h_f, k_f, l_f, mu_f, I):
    p, f, g, h, k, l, mu = [mp.mpf(x) for x in (p_f, f_f, g_f, h_f, k_f, l_f, mu_f)]
    f_ax, g_ax = eq_axes_mp(h, k, I)
    sl, cl = mp.sin(l), mp.cos(l)
    w = 1 + f * cl + g * sl
    r_mag = p / w
    c = mp.sqrt(mu / p)
    r_vec = [r_mag * (cl * f_ax[i] + sl * g_ax[i]) for i in range(3)]
    v_vec = [c * (-(sl + g) * f_ax[i] + (cl + f) * g_ax[i]) for i in range(3)]
    return r_vec, v_vec


def mee2eq_hyp_lambda_mp(f_f, g_f, l_f):
    f, g, l = mp.mpf(f_f), mp.mpf(g_f), mp.mpf(l_f)
    e = mp.hypot(f, g)
    varpi = mp.atan2(g, f)
    sl, cl = mp.sin(l), mp.cos(l)
    w = 1 + f * cl + g * sl
    sh = mp.sqrt((e - 1) * (e + 1)) / e * (f * sl - g * cl) / w
    H = mp.asinh(sh)
    return varpi + (e * sh - H)


def build_fixture():
    data = {
        "_source": {
            "generator": "crates/sidereon-core/fixtures-generators/astrodynamics/twobody_mpmath.py",
            "mpmath": mp.__version__,
            "python": platform.python_version(),
            "dps": 80,
        }
    }

    # 1. Elliptic anomalies (moderate, near-parabolic, near-2pi, large M, and the
    # smallest nonzero M of the input range, 1e-20).
    ell_cases = [
        (0.0, 1.23456789),
        (1e-12, 2.5),
        (1e-20, 2.5),
        (0.37255, 3.6029),
        (0.5, 0.001),
        (0.5, 1e9),
        (0.5, 1e-20),
        (0.5, 3e-20),
        (0.5, 1e-15),
        (0.85, 3.14),
        (0.999, 2.0 * math.pi - 1e-7),
        (0.999999, 1e-6),
        (0.999999, 3.14159),
        (0.9999999, 1e-20),
        (1.0 - 1e-8, math.pi - 1e-4),
        (1.0 - 1e-8, 2.0 * math.pi - 1e-7),
        (1.0 - 2e-10, 1e-20),
        (1.0 - 2e-10, math.pi - 1e-6),
        (1.0 - 2e-10, 2.0 * math.pi - 1e-7),
    ]
    data["elliptic"] = []
    for e_f, m_f in ell_cases:
        e, m = mp.mpf(e_f), mp.mpf(m_f)
        if abs(m) < mp.mpf("1e-6"):
            # Newton from M / (1 - e) on the cancellation-free form
            # (1 - e) E + e (E - sin(E)) = M, which converges monotonically.
            E = m / (1 - e)
            for _ in range(60):
                f = (1 - e) * E + e * (E - mp.sin(E)) - m
                fp = 1 - e * mp.cos(E)
                E -= f / fp
        else:
            E = solve_elliptic_mp(m, e)
        nu = norm2pi_mp(2 * mp.atan2(mp.sqrt(1 + e) * mp.sin(E / 2), mp.sqrt(1 - e) * mp.cos(E / 2)))
        data["elliptic"].append(
            {
                "e": f64_bits(e_f),
                "m": f64_bits(m_f),
                "E": mp_to_f64_bits(E),
                "nu": mp_to_f64_bits(nu),
            }
        )

    # Large-angle elliptic true-anomaly conversions inside the 1e9 rad range.
    nu_large_near_pi = struct.unpack(">d", bytes.fromhex("4198192058f6215d"))[0]
    ell_large_true_specs = [
        ("ell_near_para_1e8", 1.0 - 1e-9, nu_large_near_pi),
        ("ell_mod_9p9e8", 0.5, 9.9e8),
    ]
    data["elliptic_large_true"] = []
    for name, e_f, nu_f in ell_large_true_specs:
        e, nu = mp.mpf(e_f), mp.mpf(nu_f)
        nu_w = norm2pi_mp(nu)
        if nu_w > mp.pi:
            nu_w -= TAU
        E = norm2pi_mp(2 * mp.atan2(mp.sqrt(1 - e) * mp.sin(nu_w / 2), mp.sqrt(1 + e) * mp.cos(nu_w / 2)))
        M = norm2pi_mp(E - e * mp.sin(E))
        data["elliptic_large_true"].append(
            {
                "name": name,
                "e": f64_bits(e_f),
                "nu": f64_bits(nu_f),
                "E": mp_to_f64_bits(E),
                "m": mp_to_f64_bits(M),
            }
        )

    # 2. Parabolic Barker's equation (including six-hour trajectory with r_p = 6678 km,
    # large M, and the largest open-orbit mean anomaly of the input range, 1e24).
    para_six_hour_m = float(2 * mp.sqrt(MU_EARTH_ROUND / mp.mpf(13356) ** 3) * mp.mpf(21600))
    para_ms = [
        0.0,
        1e-12,
        -1e-12,
        0.5,
        -0.5,
        para_six_hour_m,
        10.0,
        -10.0,
        1e6,
        -1e6,
        1e20,
        -1e20,
        1e24,
        -1e24,
    ]
    data["parabolic"] = []
    for m_f in para_ms:
        m = mp.mpf(m_f)
        D = solve_barker_mp(m)
        nu = norm2pi_mp(2 * mp.atan(D))
        data["parabolic"].append(
            {
                "m": f64_bits(m_f),
                "D": mp_to_f64_bits(D),
                "nu": mp_to_f64_bits(nu),
            }
        )

    # Large D -> M up to the Barker-anomaly limit 1e12 (M ~ 3.3e35).
    para_large_d = [4.5e4, 1.44e8, 1.0e12, -1.0e12]
    data["parabolic_large_d"] = []
    for d_f in para_large_d:
        D = mp.mpf(d_f)
        M = D + D ** 3 / 3
        data["parabolic_large_d"].append({"D": f64_bits(d_f), "m": mp_to_f64_bits(M)})

    # 3. Hyperbolic anomalies (moderate, large M up to the limit 1e24, eccentricity
    # up to the limit 1e6, near-asymptote nu).
    hyp_mean_cases = [
        (2.7696, 40.690),
        (1.000001, 1e-8),
        (1.000001, 100.0),
        (1.0 + 2e-10, 1e-12),
        (1.5, -12.345),
        (2.0, 1e9),
        (2.0, -1e9),
        (2.0, 1e24),
        (2.0, -1e24),
        (1e6, 1e20),
        (1e6, 1e24),
    ]
    data["hyperbolic_mean"] = []
    for e_f, m_f in hyp_mean_cases:
        e, m = mp.mpf(e_f), mp.mpf(m_f)
        H = solve_hyperbolic_mp(m, e)
        nu = norm2pi_mp(2 * mp.atan(mp.sqrt((e + 1) / (e - 1)) * mp.tanh(H / 2)))
        data["hyperbolic_mean"].append(
            {
                "e": f64_bits(e_f),
                "m": f64_bits(m_f),
                "H": mp_to_f64_bits(H),
                "nu": mp_to_f64_bits(nu),
            }
        )

    # Near-asymptote and high-eccentricity true_to_eccentric checks (e <= 1e6):
    # binary64 true anomalies where 1 + e cos(nu) is near 1e-3, 1e-6, and 2e-9,
    # the last just inside the limit 1e-9 (radius at most 1e9 times p).
    hyp_near_asymp = []
    for e_f in [1.0001, 1.0 + 2e-10, 1.5, 2.0, 10.0, 1e6]:
        e = mp.mpf(e_f)
        candidates = []
        for w_target in ["1e-3", "1e-6", "2e-9"]:
            nu_f = float(mp.acos((mp.mpf(w_target) - 1) / e))
            candidates += [nu_f, -nu_f]
        for nu_f in candidates:
            nu = mp.mpf(nu_f)
            denom = 1 + e * mp.cos(nu)
            if denom < mp.mpf("1e-9"):
                continue
            H = mp.asinh(mp.sqrt(e * e - 1) * mp.sin(nu) / denom)
            M = e * mp.sinh(H) - H
            hyp_near_asymp.append(
                {
                    "e": f64_bits(e_f),
                    "nu": f64_bits(nu_f),
                    "H": mp_to_f64_bits(H),
                    "m": mp_to_f64_bits(M) if abs(M) < mp.mpf("1.7e308") else None,
                }
            )
    data["hyperbolic_near_asymptote"] = hyp_near_asymp

    # 4. rv2coe / coe2rv (retrograde inclined, parabolic, retrograde equatorial, boundary scales).
    rv_cases = [
        ("retrograde_inclined_leo", [-6045.0, -3490.0, 2500.0], [-3.457, 6.618, 2.533], 398600.0),
        ("parabolic_inclined", [6678.0, 0.0, 0.0], [0.0, math.sqrt(2 * 398600.4418 / 6678.0) * math.cos(0.7), math.sqrt(2 * 398600.4418 / 6678.0) * math.sin(0.7)], 398600.4418),
        ("parabolic_equatorial", [7000.0, 0.0, 0.0], [0.0, math.sqrt(2 * 398600.4418 / 7000.0), 0.0], 398600.4418),
        ("retrograde_equatorial_circular", [0.0, 7000.0, 0.0], [math.sqrt(398600.4418 / 7000.0), 0.0, 0.0], 398600.4418),
        ("retrograde_equatorial_eccentric", [0.0, 7000.0, 0.0], [8.5, 0.0, 0.0], 398600.4418),
        ("hyperbolic_equatorial_retrograde", [7000.0, 0.0, 0.0], [0.0, -13.0, 0.0], 398600.4418),
        ("upper_scale_elliptic", [1.0e15, 0.0, 0.0], [0.0, 0.6, 0.4], 1.0e15),
        ("lower_scale_elliptic", [1.0e-9, 0.0, 0.0], [0.0, 0.6, 0.4], 1.0e-9),
        ("mixed_scale_hyperbolic", [1.0e15, 0.0, 0.0], [0.0, 1.0e-9, 0.0], 1.0e-9),
        ("high_v_ratio_hyperbolic", [1.0e15, 0.0, 0.0], [1.0e9, 1.0e-5, 0.0], 1.0e-9),
        ("near_radial_2e-15", [7000.0, 0.0, 0.0], [7.5, 7.5 * 2e-15, 0.0], 398600.4418),
        ("near_circ_1e-9", [7000.0, 0.0, 0.0], [0.0, math.sqrt(398600.4418 / 7000.0 * (1.0 + 1e-9)) * math.cos(0.9), math.sqrt(398600.4418 / 7000.0 * (1.0 + 1e-9)) * math.sin(0.9)], 398600.4418),
        ("near_para_ell", [7000.0, 0.0, 0.0], [0.0, math.sqrt(398600.4418 / 7000.0 * (2.0 - 1e-6)) * math.cos(0.5), math.sqrt(398600.4418 / 7000.0 * (2.0 - 1e-6)) * math.sin(0.5)], 398600.4418),
        ("near_para_hyp", [7000.0, 0.0, 0.0], [0.0, math.sqrt(398600.4418 / 7000.0 * (2.0 + 1e-6)) * math.cos(0.5), math.sqrt(398600.4418 / 7000.0 * (2.0 + 1e-6)) * math.sin(0.5)], 398600.4418),
    ]
    data["rv2coe"] = []
    for name, r_f, v_f, mu_f in rv_cases:
        coe = rv2coe_mp(r_f, v_f, mu_f)
        entry = {
            "name": name,
            "r": [f64_bits(x) for x in r_f],
            "v": [f64_bits(x) for x in v_f],
            "mu": f64_bits(mu_f),
            "orbit_type": coe["orbit_type"],
            "p": mp_to_f64_bits(coe["p"]),
            "a": "7ff0000000000000" if mp.isinf(coe["a"]) else mp_to_f64_bits(coe["a"]),
            "ecc": mp_to_f64_bits(coe["ecc"]),
            "incl": mp_to_f64_bits(coe["incl"]),
        }
        for opt in ("raan", "argp", "nu", "arglat", "truelon", "lonper"):
            if opt in coe:
                entry[opt] = mp_to_f64_bits(coe[opt])
        data["rv2coe"].append(entry)

    # Inclined hyperbolic flyby (h = 80000 km^2/s, e = 1.4, i = 30 deg,
    # raan = 40 deg, argp = 60 deg, nu = 30 deg, mu = 398600 km^3/s^2).
    p_hyp_flyby = float(mp.mpf(80000) ** 2 / MU_EARTH_ROUND)
    r_hf, v_hf = coe2rv_mp(p_hyp_flyby, 1.4, 30 * DEG, 40 * DEG, 60 * DEG, 30 * DEG, MU_EARTH_ROUND)
    # Parabolic coe2rv
    rp, vp = coe2rv_mp(12000.0, 1.0, 45 * DEG, 30 * DEG, 60 * DEG, 120 * DEG, MU_EARTH)
    # High-eccentricity coe2rv with wrapped angle TAU + PI/2, and large-angle
    # parabolic coe2rv near pi with 1 + cos(nu) near 1e-8 and 2e-9 (radius up to
    # 5e8 times p, inside the limit 1e9).
    nu_tau_half_pi = float(2.0 * math.pi + math.pi / 2.0)
    r_he, v_he = coe2rv_mp(1.0e4, 1.0e6, 0.5, 0.1, 0.2, nu_tau_half_pi, MU_EARTH)
    nu_para_1e8_a = near_pi_angle(16_000_000, "1e-8")
    r_pa, v_pa = coe2rv_mp(1.0e4, 1.0, 0.5, 0.1, 0.2, nu_para_1e8_a, MU_EARTH)
    nu_para_1e8_b = near_pi_angle(16_100_000, "2e-9")
    r_pb, v_pb = coe2rv_mp(1.0e-9, 1.0, 0.5, 0.1, 0.2, nu_para_1e8_b, MU_EARTH)
    nu_3pi = 3.0 * math.pi - 1e-3
    r_p3pi, v_p3pi = coe2rv_mp(1.0e4, 1.0 - 5e-11, 0.5, 0.1, 0.2, nu_3pi, MU_EARTH)
    data["coe2rv"] = [
        {
            "name": "hyperbolic_flyby_inclined",
            "p": f64_bits(p_hyp_flyby),
            "ecc": f64_bits(1.4),
            "incl": f64_bits(float(30 * DEG)),
            "raan": f64_bits(float(40 * DEG)),
            "argp": f64_bits(float(60 * DEG)),
            "nu": f64_bits(float(30 * DEG)),
            "mu": f64_bits(398600.0),
            "r": [mp_to_f64_bits(x) for x in r_hf],
            "v": [mp_to_f64_bits(x) for x in v_hf],
        },
        {
            "name": "parabolic_inclined",
            "p": f64_bits(12000.0),
            "ecc": f64_bits(1.0),
            "incl": f64_bits(float(45 * DEG)),
            "raan": f64_bits(float(30 * DEG)),
            "argp": f64_bits(float(60 * DEG)),
            "nu": f64_bits(float(120 * DEG)),
            "mu": f64_bits(398600.4418),
            "r": [mp_to_f64_bits(x) for x in rp],
            "v": [mp_to_f64_bits(x) for x in vp],
        },
        {
            "name": "hyperbolic_high_ecc_wrapped_nu",
            "p": f64_bits(1.0e4),
            "ecc": f64_bits(1.0e6),
            "incl": f64_bits(0.5),
            "raan": f64_bits(0.1),
            "argp": f64_bits(0.2),
            "nu": f64_bits(nu_tau_half_pi),
            "mu": f64_bits(398600.4418),
            "r": [mp_to_f64_bits(x) for x in r_he],
            "v": [mp_to_f64_bits(x) for x in v_he],
        },
        {
            "name": "parabolic_large_nu_near_pi_a",
            "p": f64_bits(1.0e4),
            "ecc": f64_bits(1.0),
            "incl": f64_bits(0.5),
            "raan": f64_bits(0.1),
            "argp": f64_bits(0.2),
            "nu": f64_bits(nu_para_1e8_a),
            "mu": f64_bits(398600.4418),
            "r": [mp_to_f64_bits(x) for x in r_pa],
            "v": [mp_to_f64_bits(x) for x in v_pa],
        },
        {
            "name": "parabolic_large_nu_near_pi_b",
            "p": f64_bits(1.0e-9),
            "ecc": f64_bits(1.0),
            "incl": f64_bits(0.5),
            "raan": f64_bits(0.1),
            "argp": f64_bits(0.2),
            "nu": f64_bits(nu_para_1e8_b),
            "mu": f64_bits(398600.4418),
            "r": [mp_to_f64_bits(x) for x in r_pb],
            "v": [mp_to_f64_bits(x) for x in v_pb],
        },
        {
            "name": "parabolic_band_wrapped_3pi",
            "p": f64_bits(1.0e4),
            "ecc": f64_bits(1.0 - 5e-11),
            "incl": f64_bits(0.5),
            "raan": f64_bits(0.1),
            "argp": f64_bits(0.2),
            "nu": f64_bits(nu_3pi),
            "mu": f64_bits(398600.4418),
            "r": [mp_to_f64_bits(x) for x in r_p3pi],
            "v": [mp_to_f64_bits(x) for x in v_p3pi],
        },
    ]

    # Large-angle and near-pi MEE cases inside the input range: eccentricity up
    # to 1e6, angles up to 1e9 rad, and open orbits with 1 + f cos(L) + g sin(L)
    # (= p / r) at least 1e-9.
    l_hyp_large = 9.9e8
    l_hyp_red = mp.atan2(mp.sin(l_hyp_large), mp.cos(l_hyp_large))
    f_hyp_large = float(mp.mpf("3.5e5") * mp.cos(l_hyp_red - mp.mpf("0.5")))
    g_hyp_large = float(mp.mpf("3.5e5") * mp.sin(l_hyp_red - mp.mpf("0.5")))
    l_para_large = near_pi_angle(16_100_000, "2e-9")
    g_below_08 = math.nextafter(0.8, 0.0)
    l_near_para_rot = float(
        mp.mpf(near_pi_angle(16_110_000, "1e-6")) + mp.atan2(g_below_08, mp.mpf(0.6))
    )
    mee_large_specs = [
        ("hyp_mee_large_l_9p9e8", 1.0e4, f_hyp_large, g_hyp_large, 0.0, 0.0, l_hyp_large, 398600.4418, 1, True),
        ("para_mee_large_l_1e8", 1.0e-9, 1.0, 0.0, 0.0, 0.0, l_para_large, 398600.4418, 1, False),
        ("near_para_mee_large_l_rot", 1.0e4, 0.6, g_below_08, 0.0, 0.0, l_near_para_rot, 398600.4418, 1, False),
        ("para_band_mee_l_4p5e_5", 1.0e4, -(1.0 - 5e-11), 0.0, 0.0, 0.0, 4.5e-5, 398600.4418, 1, False),
        ("para_band_mee_l_1e_4", 1.0e4, -(1.0 - 5e-11), 0.0, 0.0, 0.0, 1.0e-4, 398600.4418, 1, False),
        ("para_band_mee_l_1e_3", 1.0e4, -(1.0 - 5e-11), 0.0, 0.0, 0.0, 1.0e-3, 398600.4418, 1, False),
        ("para_exact_mee_l_1e_3", 1.0e-9, -1.0, 0.0, 0.0, 0.0, 1.0e-3, 398600.4418, 1, False),
    ]
    data["mee_large_and_near_pi"] = []
    for name, p_f, f_f, g_f, h_f, k_f, l_f, mu_f, I, has_eq_lam in mee_large_specs:
        w = 1 + mp.mpf(f_f) * mp.cos(mp.mpf(l_f)) + mp.mpf(g_f) * mp.sin(mp.mpf(l_f))
        assert w >= mp.mpf("1e-9"), name
        r_vec, v_vec = mee2rv_mp(p_f, f_f, g_f, h_f, k_f, l_f, mu_f, I)
        row = {
            "name": name,
            "p": f64_bits(p_f),
            "f": f64_bits(f_f),
            "g": f64_bits(g_f),
            "h": f64_bits(h_f),
            "k": f64_bits(k_f),
            "l": f64_bits(l_f),
            "mu": f64_bits(mu_f),
            "factor": I,
            "r": [mp_to_f64_bits(x) for x in r_vec],
            "v": [mp_to_f64_bits(x) for x in v_vec],
        }
        if has_eq_lam:
            row["eq_lambda"] = mp_to_f64_bits(mee2eq_hyp_lambda_mp(f_f, g_f, l_f))
        data["mee_large_and_near_pi"].append(row)

    # Open-orbit wrapped angles in (PI, TAU), the last 1e-8 rad inside the
    # wrapped asymptote of e = 2 (1 + e cos(nu) near 1.7e-8).
    nu_below_tau = math.nextafter(2.0 * math.pi, 0.0)
    nu_hyp_wrap = 2.0 * math.pi - math.acos(-0.5) + 1e-8
    wrap_d_para = mp.tan((mp.mpf(nu_below_tau) - TAU) / 2)
    nu_w_e2 = mp.mpf(nu_below_tau) - TAU
    wrap_h_e2 = mp.asinh(mp.sqrt(3) * mp.sin(nu_w_e2) / (1 + 2 * mp.cos(nu_w_e2)))
    nu_w_asymp = mp.mpf(nu_hyp_wrap) - TAU
    wrap_h_asymp = mp.asinh(mp.sqrt(3) * mp.sin(nu_w_asymp) / (1 + 2 * mp.cos(nu_w_asymp)))
    wrap_m_asymp = 2 * mp.sinh(wrap_h_asymp) - wrap_h_asymp
    data["open_orbit_wrapped_nu"] = [
        {
            "name": "parabolic_below_tau",
            "e": f64_bits(1.0),
            "nu": f64_bits(nu_below_tau),
            "mid": mp_to_f64_bits(wrap_d_para),
            "m": mp_to_f64_bits(wrap_d_para + wrap_d_para ** 3 / 3),
        },
        {
            "name": "hyperbolic_e2_below_tau",
            "e": f64_bits(2.0),
            "nu": f64_bits(nu_below_tau),
            "mid": mp_to_f64_bits(wrap_h_e2),
            "m": mp_to_f64_bits(2 * mp.sinh(wrap_h_e2) - wrap_h_e2),
        },
        {
            "name": "hyperbolic_e2_near_wrapped_asymptote",
            "e": f64_bits(2.0),
            "nu": f64_bits(nu_hyp_wrap),
            "mid": mp_to_f64_bits(wrap_h_asymp),
            "m": mp_to_f64_bits(wrap_m_asymp),
        },
    ]

    # Hyperbolic eq2rv with large mean longitude (H from 21 to 55) up to the
    # mean-anomaly limit 1e24, and eccentricity at the limit 1e6.
    hyp_eq2rv_specs = [
        ("hyp_eq2rv_lam_1e9", -1.0e4, 0.0, 2.0, 0.0, 0.0, 1.0e9, 398600.4418, 1),
        ("hyp_eq2rv_lam_1e16", -1.0e4, 0.0, 2.0, 0.0, 0.0, 1.0e16, 398600.4418, 1),
        ("hyp_eq2rv_lam_1e24", -1.0e4, 0.0, 2.0, 0.0, 0.0, 1.0e24, 398600.4418, 1),
        ("hyp_eq2rv_high_ecc", -1.0e-9, 0.0, 1.0e6, 0.0, 0.0, 1.0e24, 398600.4418, 1),
        ("hyp_eq2rv_retro_tilted", -1.0e4, 1.2, 1.6, 0.3, -0.4, -1.0e18, 398600.4418, -1),
    ]
    data["eq2rv_hyperbolic_large_lambda"] = []
    for name, a_f, h_f, k_f, p_f, q_f, lam_f, mu_f, I in hyp_eq2rv_specs:
        r_vec, v_vec = eq2rv_hyp_mp(a_f, h_f, k_f, p_f, q_f, lam_f, mu_f, I)
        data["eq2rv_hyperbolic_large_lambda"].append(
            {
                "name": name,
                "a": f64_bits(a_f),
                "h": f64_bits(h_f),
                "k": f64_bits(k_f),
                "p": f64_bits(p_f),
                "q": f64_bits(q_f),
                "lambda": f64_bits(lam_f),
                "mu": f64_bits(mu_f),
                "factor": I,
                "r": [mp_to_f64_bits(x) for x in r_vec],
                "v": [mp_to_f64_bits(x) for x in v_vec],
            }
        )

    # 5. Parabolic & hyperbolic propagate_kepler checks.
    data["propagate_parabolic"] = []
    for p_f, nu0_f, dt_f in [(12000.0, 0.3, 500.0), (13356.0, 0.0, 21600.0), (15000.0, 5.5, 3600.0)]:
        p, nu0, dt = mp.mpf(p_f), mp.mpf(nu0_f), mp.mpf(dt_f)
        nu0_s = nu0 - TAU if nu0 > mp.pi else nu0
        D0 = mp.tan(nu0_s / 2)
        M0 = D0 + D0 ** 3 / 3
        np_rate = 2 * mp.sqrt(MU_EARTH / p) / p
        M1 = M0 + np_rate * dt
        D1 = solve_barker_mp(M1)
        nu1 = norm2pi_mp(2 * mp.atan(D1))
        data["propagate_parabolic"].append(
            {
                "p": f64_bits(p_f),
                "nu0": f64_bits(nu0_f),
                "dt": f64_bits(dt_f),
                "mu": f64_bits(398600.4418),
                "nu1": mp_to_f64_bits(nu1),
            }
        )

    # 6. Equinoctial & MEE (prograde + retrograde, incl. i=pi, parabolic MEE, hyperbolic).
    eq_cases = [
        ("elliptic_inclined_prograde", [6524.834, 6862.875, 6448.296], [4.901327, 5.533756, -1.976341], 398600.4418, 1),
        ("elliptic_inclined_retrograde", [6524.834, 6862.875, 6448.296], [4.901327, 5.533756, -1.976341], 398600.4418, -1),
        ("retrograde_equatorial_circular", [0.0, 7000.0, 0.0], [math.sqrt(398600.4418 / 7000.0), 0.0, 0.0], 398600.4418, -1),
        ("retrograde_equatorial_eccentric", [0.0, 7000.0, 0.0], [8.5, 0.0, 0.0], 398600.4418, -1),
        ("hyperbolic_prograde", [7000.0, -1200.0, 3100.0], [5.2, 9.8, 4.1], 398600.4418, 1),
        ("hyperbolic_retrograde", [7000.0, -1200.0, 3100.0], [5.2, 9.8, 4.1], 398600.4418, -1),
        ("hyperbolic_retro_equat", [7000.0, 0.0, 0.0], [0.0, -13.0, 0.0], 398600.4418, -1),
        # lambda = varpi + M_h = 0.0023 from varpi = -0.599 and M_h = 0.602.
        ("hyperbolic_small_lambda", [3793.7882364835305, 1957.8709566350515, -7694.749373460175], [5.3127573751779, 11.762089911799249, -0.2647803685741674], 398600.4418, 1),
    ]
    data["equinoctial"] = []
    for name, r_f, v_f, mu_f, I in eq_cases:
        a, h, k, p, q, lam = rv2eq_mp(r_f, v_f, mu_f, I)
        mp_p, mp_f, mp_g, mp_h, mp_k, mp_l = rv2mee_mp(r_f, v_f, mu_f, I)
        data["equinoctial"].append(
            {
                "name": name,
                "r": [f64_bits(x) for x in r_f],
                "v": [f64_bits(x) for x in v_f],
                "mu": f64_bits(mu_f),
                "factor": I,
                "eq": {
                    "a": mp_to_f64_bits(a),
                    "h": mp_to_f64_bits(h),
                    "k": mp_to_f64_bits(k),
                    "p": mp_to_f64_bits(p),
                    "q": mp_to_f64_bits(q),
                    "lambda": mp_to_f64_bits(lam),
                },
                "mee": {
                    "p": mp_to_f64_bits(mp_p),
                    "f": mp_to_f64_bits(mp_f),
                    "g": mp_to_f64_bits(mp_g),
                    "h": mp_to_f64_bits(mp_h),
                    "k": mp_to_f64_bits(mp_k),
                    "l": mp_to_f64_bits(mp_l),
                },
            }
        )

    # Parabolic MEE cases (prograde & retrograde)
    data["mee_parabolic"] = []
    for name, r_f, v_f, mu_f, I in [
        ("parabolic_prograde", [6678.0, 0.0, 0.0], [0.0, math.sqrt(2 * 398600.4418 / 6678.0) * math.cos(0.7), math.sqrt(2 * 398600.4418 / 6678.0) * math.sin(0.7)], 398600.4418, 1),
        ("parabolic_retrograde", [6678.0, 0.0, 0.0], [0.0, -math.sqrt(2 * 398600.4418 / 6678.0), 0.0], 398600.4418, -1),
    ]:
        mp_p, mp_f, mp_g, mp_h, mp_k, mp_l = rv2mee_mp(r_f, v_f, mu_f, I)
        data["mee_parabolic"].append(
            {
                "name": name,
                "r": [f64_bits(x) for x in r_f],
                "v": [f64_bits(x) for x in v_f],
                "mu": f64_bits(mu_f),
                "factor": I,
                "mee": {
                    "p": mp_to_f64_bits(mp_p),
                    "f": mp_to_f64_bits(mp_f),
                    "g": mp_to_f64_bits(mp_g),
                    "h": mp_to_f64_bits(mp_h),
                    "k": mp_to_f64_bits(mp_k),
                    "l": mp_to_f64_bits(mp_l),
                },
            }
        )

    # Hyperbolic MEE near the asymptote (e = 1e6, 1 + g sin(L) near 1e-3, 1e-6,
    # and 2e-9): mee2eq lambda, the mee2rv state, and rv2eq lambda of that
    # rounded state.
    data["mee_hyperbolic_near_asymptote"] = []
    g_big = 1.0e6
    for w_target in ["1e-3", "1e-6", "2e-9"]:
        l_f = float(mp.asin((mp.mpf(w_target) - 1) / g_big))
        assert 1 + g_big * mp.sin(mp.mpf(l_f)) >= mp.mpf("1e-9")
        r_vec, v_vec = mee2rv_mp(1.0e4, 0.0, g_big, 0.0, 0.0, l_f, 398600.4418, 1)
        r_f = [float(x) for x in r_vec]
        v_f = [float(x) for x in v_vec]
        data["mee_hyperbolic_near_asymptote"].append(
            {
                "p": f64_bits(1.0e4),
                "f": f64_bits(0.0),
                "g": f64_bits(g_big),
                "l": f64_bits(l_f),
                "mu": f64_bits(398600.4418),
                "lambda": mp_to_f64_bits(mee2eq_hyp_lambda_mp(0.0, g_big, l_f)),
                "r": [f64_bits(x) for x in r_f],
                "v": [f64_bits(x) for x in v_f],
                "rv2eq_lambda": mp_to_f64_bits(rv2eq_mp(r_f, v_f, 398600.4418, 1)[5]),
            }
        )

    # Near-parabolic size conversions: p = a (1 - h^2 - k^2) and
    # a = p / (1 - f^2 - g^2) from the binary64 components (e = 1 -+ 1.6e-9).
    data["near_parabolic_sizes"] = []
    for x_f, y_f in [(0.6, 0.8 - 2e-9), (0.6, 0.8 + 2e-9), (-0.28, 0.96 - 3e-9)]:
        x, y = mp.mpf(x_f), mp.mpf(y_f)
        one_m_e2 = 1 - x * x - y * y
        a_f = 7.0e9 if one_m_e2 > 0 else -7.0e9
        data["near_parabolic_sizes"].append(
            {
                "x": f64_bits(x_f),
                "y": f64_bits(y_f),
                "a": f64_bits(a_f),
                "p_from_a": mp_to_f64_bits(mp.mpf(a_f) * one_m_e2),
                "a_from_p": mp_to_f64_bits(mp.mpf(1.0e4) / one_m_e2),
            }
        )

    # Near-singular-pole states inside the accepted domain (delta_i >= 1e-10 rad)
    # where 1 + I * w_z approaches 5e-21.
    data["near_pole_equinoctial"] = []
    p_near_pole = 7000.0 * (1.0 - 0.25 * 0.25)
    near_pole_specs = [
        ("retrograde_incl_1p0001e_10", 1.0001e-10, 0.7, 1.1, 0.9, -1),
        ("retrograde_incl_1p01e_10", 1.01e-10, 0.7, 1.1, 0.9, -1),
        ("prograde_incl_pi_minus_1p0001e_10", float(mp.pi - mp.mpf("1.0001e-10")), 0.7, 1.1, 0.9, 1),
        ("prograde_x_node_delta_1p01e_10", float(mp.pi - mp.mpf("1.01e-10")), 0.0, 1.1, 0.9, 1),
        ("prograde_diag_delta_1p01e_10", float(mp.pi - mp.mpf("1.01e-10")), float(mp.pi / 4), 0.0, 0.0, 1),
        ("retrograde_diag_incl_1p01e_10", 1.01e-10, float(mp.pi / 4), 0.0, 0.0, -1),
    ]
    for name, incl_f, raan_f, argp_f, nu_f, I in near_pole_specs:
        r_vec, v_vec = coe2rv_mp(p_near_pole, 0.25, incl_f, raan_f, argp_f, nu_f, 398600.4418)
        r_f = [float(x) for x in r_vec]
        v_f = [float(x) for x in v_vec]
        a, h, k, p, q, lam = rv2eq_mp(r_f, v_f, 398600.4418, I)
        mp_p, mp_f, mp_g, mp_h, mp_k, mp_l = rv2mee_mp(r_f, v_f, 398600.4418, I)
        data["near_pole_equinoctial"].append(
            {
                "name": name,
                "r": [f64_bits(x) for x in r_f],
                "v": [f64_bits(x) for x in v_f],
                "mu": f64_bits(398600.4418),
                "factor": I,
                "eq": {
                    "a": mp_to_f64_bits(a),
                    "h": mp_to_f64_bits(h),
                    "k": mp_to_f64_bits(k),
                    "p": mp_to_f64_bits(p),
                    "q": mp_to_f64_bits(q),
                    "lambda": mp_to_f64_bits(lam),
                },
                "mee": {
                    "p": mp_to_f64_bits(mp_p),
                    "f": mp_to_f64_bits(mp_f),
                    "g": mp_to_f64_bits(mp_g),
                    "h": mp_to_f64_bits(mp_h),
                    "k": mp_to_f64_bits(mp_k),
                    "l": mp_to_f64_bits(mp_l),
                },
            }
        )

    return data


if __name__ == "__main__":
    json.dump(build_fixture(), sys.stdout, indent=2)
    sys.stdout.write("\n")
