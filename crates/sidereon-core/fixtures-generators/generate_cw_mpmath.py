#!/usr/bin/env python3
"""Generate 80-digit Clohessy-Wiltshire reference fixtures with mpmath.

Derives both the 6x6 Clohessy-Wiltshire state-transition matrix Phi(n, dt) and
propagated relative states X(dt) = Phi(n, dt) X(0) directly from the linearized
Hill / Clohessy-Wiltshire differential equations:

    x'' - 2 n y' - 3 n^2 x = 0
    y'' + 2 n x'           = 0
    z'' + n^2 z            = 0

in the chief LVLH / RSW frame (x radial outward, y transverse in-plane, z along
the positive orbit normal). Cross-checks the closed-form solution against both
high-precision matrix exponentiation exp(dt * A) and direct Taylor ODE
integration of the linearized equations via mpmath.odefun.

References:
- G. W. Hill, "Researches in the Lunar Theory" (1878), linearized
  rotating-frame relative-motion equations.
- W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for Satellite
  Rendezvous" (1960), closed-form linearized relative-motion equations and
  state-transition solution for circular chief orbits.
- H. D. Curtis, "Orbital Mechanics for Engineering Students" (2020),
  Clohessy-Wiltshire relative-motion equations and state-transition matrix.
- H. Schaub and J. L. Junkins, "Analytical Mechanics of Space Systems" (2018),
  Hill-Clohessy-Wiltshire relative-motion equations and closed-form solution.

Usage, from the repository root:
    python3 crates/sidereon-core/fixtures-generators/generate_cw_mpmath.py \
        --output crates/sidereon-core/tests/fixtures/relative_frames/cw_mpmath.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import platform
import struct
import sys
from fractions import Fraction

import mpmath as mp


DEFAULT_DPS = 80
EXTREME_DPS = 900
WGS84_A_KM = 6378.137
MU_EARTH_KM3_S2 = 398600.4418


def f64_to_hex(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"{bits:016x}"


def hex_to_f64(text: str) -> float:
    return struct.unpack(">d", struct.pack(">Q", int(text, 16)))[0]


def f64_to_mpf(value: float) -> mp.mpf:
    """Convert a finite binary64 value to an exact mpmath mpf without decimal drift."""
    frac = Fraction(value)
    return mp.mpf(frac.numerator) / mp.mpf(frac.denominator)


def mpf_to_f64(value: mp.mpf) -> float:
    """Convert an mpf (evaluated at high precision) to the nearest IEEE-754 binary64 value."""
    return float(value)


def cw_stm_mp(n: mp.mpf, dt: mp.mpf) -> mp.matrix:
    """Closed-form 6x6 Clohessy-Wiltshire state-transition matrix Phi(n, dt)."""
    theta = n * dt
    s = mp.sin(theta)
    c = mp.cos(theta)
    one_minus_c = 2 * mp.sin(theta / 2) ** 2

    e00 = 4 - 3 * c
    e03 = s / n
    e04 = 2 * one_minus_c / n
    e10 = 6 * (s - theta)
    e14 = 4 * s / n - 3 * dt
    e22 = c
    e30 = 3 * n * s
    e34 = 2 * s
    e40 = -6 * n * one_minus_c
    e44 = 4 * c - 3
    e52 = -n * s

    z = mp.mpf(0)
    one = mp.mpf(1)
    return mp.matrix(
        [
            [e00, z, z, e03, e04, z],
            [e10, one, z, -e04, e14, z],
            [z, z, e22, z, z, e03],
            [e30, z, z, e22, e34, z],
            [e40, z, z, -e34, e44, z],
            [z, z, e52, z, z, e22],
        ]
    )


def cw_system_matrix_mp(n: mp.mpf) -> mp.matrix:
    """Linearized CW ODE matrix A such that dX/dt = A X."""
    z = mp.mpf(0)
    one = mp.mpf(1)
    n2 = n * n
    return mp.matrix(
        [
            [z, z, z, one, z, z],
            [z, z, z, z, one, z],
            [z, z, z, z, z, one],
            [3 * n2, z, z, z, 2 * n, z],
            [z, z, z, -2 * n, z, z],
            [z, z, -n2, z, z, z],
        ]
    )


def cw_propagate_closed_mp(
    state: list[mp.mpf], n: mp.mpf, dt: mp.mpf
) -> list[mp.mpf]:
    phi = cw_stm_mp(n, dt)
    vec = mp.matrix(state)
    out = phi * vec
    return [out[i] for i in range(6)]


def cw_integrate_ode_mp(
    state: list[mp.mpf], n: mp.mpf, dt: mp.mpf
) -> list[mp.mpf]:
    """Integrate the linearized CW ODEs from t = 0 to t = dt via mpmath.odefun.

    Uses dimensionless orbital phase tau = n * t (with scaled velocity v_tilde = v / n)
    so full-orbit and multi-hour arcs span O(1) units of tau while solving the exact
    same linearized differential equations:
        dx/dtau = vx_tilde,   dvx_tilde/dtau = 3 x + 2 vy_tilde
        dy/dtau = vy_tilde,   dvy_tilde/dtau = -2 vx_tilde
        dz/dtau = vz_tilde,   dvz_tilde/dtau = -z
    """
    if dt == 0:
        return list(state)
    theta = n * dt
    sign = mp.mpf(1) if theta > 0 else mp.mpf(-1)
    y0 = [
        state[0],
        state[1],
        state[2],
        state[3] / n,
        state[4] / n,
        state[5] / n,
    ]

    def rhs(_tau: mp.mpf, y: list[mp.mpf]) -> list[mp.mpf]:
        x, _y, z, vx, vy, vz = y
        return [
            sign * vx,
            sign * vy,
            sign * vz,
            sign * (3 * x + 2 * vy),
            sign * (-2 * vx),
            sign * (-z),
        ]

    sol = mp.odefun(rhs, mp.mpf(0), y0, tol=mp.mpf("1e-55"))
    yf = list(sol(abs(theta)))
    return [yf[0], yf[1], yf[2], yf[3] * n, yf[4] * n, yf[5] * n]


def max_vec_rel_diff(a: list[mp.mpf], b: list[mp.mpf]) -> mp.mpf:
    scale = max((abs(v) for v in a), default=mp.mpf(1))
    if scale == 0:
        scale = mp.mpf(1)
    return max(abs(x - y) / max(abs(x), scale * mp.mpf("1e-30")) for x, y in zip(a, b))


def max_mat_rel_diff(a: mp.matrix, b: mp.matrix) -> mp.mpf:
    worst = mp.mpf(0)
    for i in range(6):
        for j in range(6):
            scale = max(abs(a[i, j]), mp.mpf(1))
            err = abs(a[i, j] - b[i, j]) / scale
            if err > worst:
                worst = err
    return worst


def build_fixture(dps: int, extreme_dps: int) -> dict:
    mp.mp.dps = dps

    n_leo_400 = math.sqrt(MU_EARTH_KM3_S2 / (WGS84_A_KM + 400.0) ** 3)
    n_leo_590 = math.sqrt(MU_EARTH_KM3_S2 / (WGS84_A_KM + 590.0) ** 3)
    n_meo_gps = math.sqrt(MU_EARTH_KM3_S2 / 26560.0**3)
    n_geo = math.sqrt(MU_EARTH_KM3_S2 / 42164.0**3)
    t_leo = 2.0 * math.pi / n_leo_400
    t_meo = 2.0 * math.pi / n_meo_gps
    t_geo = 2.0 * math.pi / n_geo

    # Exact roots in theta for cancellation-sensitive STM entries:
    # 4 cos(theta) - 3 = 0  =>  theta = acos(3/4)
    theta_root_e44 = float(mp.acos(mp.mpf(3) / mp.mpf(4)))
    # 4 sin(theta) - 3 theta = 0  (positive root near 1.275698109)
    theta_root_e14 = float(mp.findroot(lambda x: 4 * mp.sin(x) - 3 * x, mp.mpf("1.2757")))

    stm_specs: list[tuple[str, float, float]] = [
        ("zero_dt_leo", n_leo_400, 0.0),
        ("leo_tiny_1e-12s", n_leo_400, 1.0e-12),
        ("leo_tiny_1e-9s", n_leo_400, 1.0e-9),
        ("leo_tiny_1e-6s", n_leo_400, 1.0e-6),
        ("leo_small_1e-3s", n_leo_400, 1.0e-3),
        ("leo_short_1s", n_leo_400, 1.0),
        ("leo_5min", n_leo_400, 300.0),
        ("leo_quarter_orbit", n_leo_400, 0.25 * t_leo),
        ("leo_half_orbit", n_leo_400, 0.5 * t_leo),
        ("leo_full_orbit", n_leo_400, t_leo),
        ("leo_negative_quarter", n_leo_400, -0.25 * t_leo),
        ("leo_ten_orbits", n_leo_400, 10.0 * t_leo),
        ("leo_thousand_orbits", n_leo_400, 1000.0 * t_leo),
        ("leo_590km_5min", n_leo_590, 300.0),
        ("leo_590km_20min", n_leo_590, 1200.0),
        ("meo_quarter_orbit", n_meo_gps, 0.25 * t_meo),
        ("meo_negative_arc", n_meo_gps, -7200.0),
        ("geo_one_hour", n_geo, 3600.0),
        ("geo_full_orbit", n_geo, t_geo),
        ("geo_negative_half", n_geo, -0.5 * t_geo),
        ("root_phi44_exact", 1.0, theta_root_e44),
        ("root_phi44_leo", n_leo_400, theta_root_e44 / n_leo_400),
        ("root_phi14_exact", 1.0, theta_root_e14),
        ("root_phi14_leo", n_leo_400, theta_root_e14 / n_leo_400),
        ("near_root_e44_neg24", hex_to_f64("411d1564703a4e0d"), hex_to_f64("bf0aec2efc7aabfd")),
        ("near_root_e44_6p95", 0.7, hex_to_f64("4023e0750e161d77")),
        ("near_root_e44_9p99e7", 0.7, hex_to_f64("41a10368e66fecb7")),
        ("near_root_e44_lt1", 1.0, hex_to_f64("3fe55031d277c5f5")),
        ("near_root_e14_1544", 0.7, hex_to_f64("4001a54d880bb3ef")),
        ("near_root_e14_1524", 0.7, hex_to_f64("40016ac9dfd13047")),
        ("phase_half_pi", 1.0, math.pi / 2.0),
        ("phase_pi", 1.0, math.pi),
        ("phase_two_pi", 1.0, 2.0 * math.pi),
        ("phase_threshold_below_1", 1.0, 0.9999999),
        ("phase_threshold_exact_1", 1.0, 1.0),
        ("phase_threshold_above_1", 1.0, 1.0000001),
        ("high_n_small_dt", 1.0e4, 1.0e-4),
        ("low_n_large_dt", 1.0e-7, 1.0e6),
        ("large_phase_1e7", 1.0, 1.0e7),
        ("large_phase_2e8", 1.0, 2.0e8),
    ]

    stm_cases = []
    for name, n_f, dt_f in stm_specs:
        n_mp = f64_to_mpf(n_f)
        dt_mp = f64_to_mpf(dt_f)
        phi = cw_stm_mp(n_mp, dt_mp)
        # Cross-check against matrix exponential exp(dt * A_cw) for moderate phases.
        expm_err_str = None
        if abs(n_f * dt_f) <= 1.0e4:
            a_mat = cw_system_matrix_mp(n_mp)
            phi_exp = mp.expm(dt_mp * a_mat)
            diff = max_mat_rel_diff(phi, phi_exp)
            assert diff < mp.mpf("1e-55"), f"expm mismatch on {name}: {diff}"
            expm_err_str = mp.nstr(diff, 6)
        stm_cases.append(
            {
                "name": name,
                "n": f64_to_hex(n_f),
                "dt": f64_to_hex(dt_f),
                "expm_max_rel_diff": expm_err_str,
                "stm": [
                    [f64_to_hex(mpf_to_f64(phi[i, j])) for j in range(6)]
                    for i in range(6)
                ],
            }
        )

    # Propagation and ODE-integration verification cases.
    prop_specs: list[tuple[str, float, float, list[float], list[float], bool]] = [
        (
            "leo_general_300s",
            n_leo_400,
            300.0,
            [0.5, -1.2, 0.3],
            [0.0004, -0.0007, 0.0002],
            True,
        ),
        (
            "leo_periodic_closed_ellipse",
            n_leo_400,
            t_leo,
            [1.5, 0.0, 0.4],
            [0.0, -2.0 * n_leo_400 * 1.5, 0.0001],
            True,
        ),
        (
            "leo_periodic_quarter_orbit",
            n_leo_400,
            0.25 * t_leo,
            [1.5, 0.0, 0.4],
            [0.0, -2.0 * n_leo_400 * 1.5, 0.0001],
            True,
        ),
        (
            "leo_retrograde_time_neg600s",
            n_leo_400,
            -600.0,
            [-0.8, 2.4, -0.6],
            [-0.0003, 0.0009, -0.00015],
            True,
        ),
        (
            "leo_tiny_dt_1e-8s",
            n_leo_400,
            1.0e-8,
            [2.0, -5.0, 1.0],
            [0.001, -0.002, 0.0005],
            True,
        ),
        (
            "leo_small_dt_1e-4s",
            n_leo_400,
            1.0e-4,
            [2.0, -5.0, 1.0],
            [0.001, -0.002, 0.0005],
            True,
        ),
        (
            "leo_radial_drift_half_orbit",
            n_leo_400,
            0.5 * t_leo,
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            True,
        ),
        (
            "leo_out_of_plane_harmonic",
            n_leo_400,
            1234.5,
            [0.0, 0.0, 3.25],
            [0.0, 0.0, -0.0012],
            True,
        ),
        (
            "leo_590km_release_5min",
            n_leo_590,
            300.0,
            [0.0, 0.0, 0.0],
            [-0.0001, -0.00004, -0.00002],
            True,
        ),
        (
            "leo_590km_release_20min",
            n_leo_590,
            1200.0,
            [0.0, 0.0, 0.0],
            [-0.0001, -0.00004, -0.00002],
            True,
        ),
        (
            "meo_general_3600s",
            n_meo_gps,
            3600.0,
            [5.0, -12.0, 3.5],
            [-0.0005, 0.0012, -0.0003],
            True,
        ),
        (
            "geo_general_10800s",
            n_geo,
            10800.0,
            [-10.0, 25.0, -4.0],
            [0.0002, -0.0004, 0.0001],
            True,
        ),
        (
            "leo_zero_dt_exact",
            n_leo_400,
            0.0,
            [1.234567890123456, -9.876543210987654, 0.123456789012345],
            [1.0e-5, -2.0e-5, 3.0e-5],
            False,
        ),
        (
            "leo_multi_orbit_50",
            n_leo_400,
            50.0 * t_leo,
            [0.25, 1.0, -0.5],
            [0.0001, -0.0005, 0.0002],
            False,
        ),
        (
            "near_cancellation_secular_drift",
            1.5,
            1.0e5,
            [float(2**54 + 12), 0.0, 0.0],
            [0.0, -float(3 * (2**54) + 32), 0.0],
            False,
        ),
        (
            "large_phase_beyond_fast_path",
            1.0,
            2.5e8,
            [0.1, -0.2, 0.3],
            [0.01, -0.2, 0.02],
            False,
        ),
        (
            "cancel_row4_6p95",
            0.7,
            hex_to_f64("4023e0750e161d77"),
            [0.0, 0.0, 0.0],
            [1.0, hex_to_f64("402987637a09ddc0"), 0.0],
            True,
        ),
        (
            "cancel_row4_9p99e7",
            0.7,
            hex_to_f64("41a10368e66fecb7"),
            [0.0, 0.0, 0.0],
            [1.0, hex_to_f64("40272b614a3c9faf"), 0.0],
            False,
        ),
        (
            "cancel_row4_exact_phase",
            1.0,
            hex_to_f64("401bd26716deb1c5"),
            [0.0, 0.0, 0.0],
            [1.0, hex_to_f64("4028cbb456c2ba48"), 0.0],
            True,
        ),
        (
            "cancel_row1_1528",
            1.0,
            hex_to_f64("3ff872b020c49ba6"),
            [1.0, 0.0, 0.0],
            [0.0, hex_to_f64("c01bdd72044e1196"), 0.0],
            True,
        ),
        (
            "cancel_row4_lt1",
            1.0,
            hex_to_f64("3fe57b241cba0682"),
            [0.0, 0.0, 0.0],
            [1.0, hex_to_f64("40284bb6c7cc8d40"), 0.0],
            True,
        ),
        (
            "leo_periodic_theta2",
            hex_to_f64("3f528957c8e8dcfd"),
            hex_to_f64("409b9f060ec290a3"),
            [1.5, 0.0, 0.4],
            [0.0, hex_to_f64("bf6bce03ad5d4b7c"), 0.0001],
            True,
        ),
    ]

    prop_cases = []
    for name, n_f, dt_f, r0_f, v0_f, check_ode in prop_specs:
        n_mp = f64_to_mpf(n_f)
        dt_mp = f64_to_mpf(dt_f)
        s0_mp = [f64_to_mpf(v) for v in (r0_f + v0_f)]
        out_closed = cw_propagate_closed_mp(s0_mp, n_mp, dt_mp)
        ode_err_str = None
        if check_ode:
            out_ode = cw_integrate_ode_mp(s0_mp, n_mp, dt_mp)
            diff = max_vec_rel_diff(out_closed, out_ode)
            assert diff < mp.mpf("1e-45"), f"ODE mismatch on {name}: {diff}"
            ode_err_str = mp.nstr(diff, 6)
        prop_cases.append(
            {
                "name": name,
                "n": f64_to_hex(n_f),
                "dt": f64_to_hex(dt_f),
                "r0": [f64_to_hex(v) for v in r0_f],
                "v0": [f64_to_hex(v) for v in v0_f],
                "ode_max_rel_diff": ode_err_str,
                "r": [f64_to_hex(mpf_to_f64(out_closed[i])) for i in range(3)],
                "v": [f64_to_hex(mpf_to_f64(out_closed[i + 3])) for i in range(3)],
            }
        )

    # Extreme-scale cases requiring >700 digits for exact phase/cancellation.
    mp.mp.dps = extreme_dps
    extreme_specs: list[tuple[str, float, float, list[float], list[float]]] = [
        (
            "subnormal_vz_and_large_vx",
            2.0,
            0.75,
            [0.0, 0.0, 0.0],
            [hex_to_f64("7fe0000000000000"), 0.0, hex_to_f64("0000000000000003")],
        ),
        (
            "underflowed_phase_large_vy",
            hex_to_f64("0000000000000001"),
            0.5,
            [0.0, 0.0, 0.0],
            [0.0, 3.0 * (2.0**1022), 0.0],
        ),
        (
            "small_angle_degree_6_residual",
            1.0,
            2.0**-14,
            [0.0, -hex_to_f64("7fd67fffffe20000") * (2.0**-14), 0.0],
            [hex_to_f64("feedffffffe80000"), hex_to_f64("7fd67fffffe20000"), 0.0],
        ),
        (
            "overflowing_phase_out_of_plane",
            sys.float_info.max,
            -sys.float_info.max,
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ),
        (
            "normal_position_just_inside_max",
            0.5,
            1.0498046875,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, hex_to_f64("7fefed8d652f6b48")],
        ),
        (
            "min_positive_n_cancellation",
            sys.float_info.min,
            1.0,
            [0.0, -4.0, 0.0],
            [4.0, 4.0, 0.0],
        ),
        (
            "underflowed_e03_vz",
            2.0**1023,
            math.ldexp(math.pi, -1023),
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0**1021],
        ),
        (
            "underflowed_e03_sign_flip",
            2.0**1023,
            math.ldexp(math.pi, -1023),
            [0.0, 0.0, 1.0e-17],
            [0.0, 0.0, 2.0**1021],
        ),
        (
            "underflowed_e04_vy",
            2.0**975,
            math.ldexp(2.0 * math.pi, -975),
            [0.0, 0.0, 0.0],
            [0.0, 2.0**1021, 0.0],
        ),
        (
            "underflowed_e04_sign_flip",
            2.0**975,
            math.ldexp(2.0 * math.pi, -975),
            [-1.0e-18, 0.0, 0.0],
            [0.0, 2.0**1021, 0.0],
        ),
        (
            "underflowed_e30_e40_e52_xz",
            2.0**-1020,
            math.ldexp(2.0 * math.pi, 1020),
            [2.0**1018, 0.0, 2.0**1021],
            [0.0, 0.0, 0.0],
        ),
        (
            "underflowed_e40_sign_flip",
            2.0**-1020,
            math.ldexp(2.0 * math.pi, 1020),
            [2.0**1018, 0.0, 0.0],
            [0.0, 1.0e-32, 0.0],
        ),
    ]

    extreme_cases = []
    for name, n_f, dt_f, r0_f, v0_f in extreme_specs:
        n_mp = f64_to_mpf(n_f)
        dt_mp = f64_to_mpf(dt_f)
        s0_mp = [f64_to_mpf(v) for v in (r0_f + v0_f)]
        out = cw_propagate_closed_mp(s0_mp, n_mp, dt_mp)
        extreme_cases.append(
            {
                "name": name,
                "n": f64_to_hex(n_f),
                "dt": f64_to_hex(dt_f),
                "r0": [f64_to_hex(v) for v in r0_f],
                "v0": [f64_to_hex(v) for v in v0_f],
                "r": [f64_to_hex(mpf_to_f64(out[i])) for i in range(3)],
                "v": [f64_to_hex(mpf_to_f64(out[i + 3])) for i in range(3)],
            }
        )

    return {
        "metadata": {
            "generator": "crates/sidereon-core/fixtures-generators/generate_cw_mpmath.py",
            "command": (
                "python3 crates/sidereon-core/fixtures-generators/generate_cw_mpmath.py "
                "--output crates/sidereon-core/tests/fixtures/relative_frames/cw_mpmath.json"
            ),
            "python_version": platform.python_version(),
            "mpmath_version": mp.__version__,
            "precision_dps": dps,
            "extreme_precision_dps": extreme_dps,
            "references": [
                "G. W. Hill, Researches in the Lunar Theory (1878), linearized rotating-frame relative-motion equations",
                "W. H. Clohessy and R. S. Wiltshire, Terminal Guidance System for Satellite Rendezvous (1960), closed-form linearized relative-motion equations",
                "H. D. Curtis, Orbital Mechanics for Engineering Students (2020), Clohessy-Wiltshire relative-motion equations and state-transition matrix",
                "H. Schaub and J. L. Junkins, Analytical Mechanics of Space Systems (2018), Hill-Clohessy-Wiltshire relative-motion equations",
            ],
        },
        "stm_cases": stm_cases,
        "propagate_cases": prop_cases,
        "extreme_cases": extreme_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        required=True,
        help="Output JSON fixture path",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=DEFAULT_DPS,
        help=f"Decimal digits for standard and ODE cases (default: {DEFAULT_DPS})",
    )
    parser.add_argument(
        "--extreme-dps",
        type=int,
        default=EXTREME_DPS,
        help=f"Decimal digits for extreme-phase/cancellation cases (default: {EXTREME_DPS})",
    )
    args = parser.parse_args()

    fixture = build_fixture(args.dps, args.extreme_dps)
    text = json.dumps(fixture, indent=2) + "\n"
    if str(args.output) == "-":
        sys.stdout.write(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
