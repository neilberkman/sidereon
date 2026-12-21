#!/usr/bin/env python3
"""Generate 120-digit mpmath reference fixture for RTCM 1264 / IGS SSR 4076-201 VTEC.

Implements the published thin-shell spherical-harmonic VTEC equations directly
from:
  - IGS State Space Representation (SSR) Format Version 1.00 (2020-10-05),
    Section 4.5.1 "Ionosphere Vertical TEC", pp. 15-18, and Section 7.1
    Table 7 (IDF035-IDF041), pp. 32-33.
  - RTCM Standard 10403.3, Message Type 1264 (DF472-DF478).
  - IS-GPS-200N (2022), speed of light c = 299792458 m/s and WGS 84 Earth
    rotation rate omega_E = 7.2921151467e-5 rad/s.
  - Heiskanen & Moritz (1967), Physical Geodesy, fully normalized real
    associated Legendre functions without Condon-Shortley phase via explicit
    Rodrigues sums.
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
from typing import Any

import mpmath as mp

mp.mp.dps = 120

RE_M = mp.mpf(6_370_000)
C_M_S = mp.mpf(299_792_458)
# Exact IEEE 754 binary64 value of IS-GPS-200N WGS 84 omega_E so high-range
# Sagnac phase reduction is consistent with binary64 constants.
OMEGA_E_F64 = 7.292_115_146_7e-5
OMEGA_E_MP = mp.mpf(OMEGA_E_F64)
COEFF_SCALE = mp.mpf("0.005")
IONO_K = mp.mpf("40.3e16")
SUN_SHIFT_S = mp.mpf(50_400)
HALF_DAY_S = mp.mpf(43_200)


def f64_hex(x: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"


def mp_from_f64(x: float) -> mp.mpf:
    # Exact binary conversion of an IEEE 754 binary64 value.
    m, e = math.frexp(x)
    return mp.ldexp(mp.mpf(int(m * (1 << 53))), e - 53)


def ecef_wgs84(lat_deg: float, lon_deg: float, h_m: float) -> list[float]:
    a = 6_378_137.0
    f = 1.0 / 298.257_223_563
    e2 = f * (2.0 - f)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    n = a / math.sqrt(1.0 - e2 * sl * sl)
    return [
        (n + h_m) * cl * math.cos(lon),
        (n + h_m) * cl * math.sin(lon),
        (n * (1.0 - e2) + h_m) * sl,
    ]


def ecef_sphere(lat_deg: float, lon_deg: float, r_m: float) -> list[float]:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return [
        r_m * math.cos(lat) * math.cos(lon),
        r_m * math.cos(lat) * math.sin(lon),
        r_m * math.sin(lat),
    ]


def normalized_legendre_rodrigues(n: int, m: int, t: mp.mpf, u: mp.mpf) -> mp.mpf:
    """Fully normalized real associated Legendre function Pbar_nm(t) without
    Condon-Shortley phase, from the explicit Rodrigues polynomial
    (Heiskanen & Moritz, Physical Geodesy, 1967).
    """
    if m > n:
        return mp.mpf(0)
    if u == 0 and m > 0:
        return mp.mpf(0)
    k_max = (n - m) // 2
    poly = mp.mpf(0)
    for k in range(k_max + 1):
        sign = -1 if (k % 2) else 1
        num = mp.factorial(2 * n - 2 * k)
        den = mp.factorial(k) * mp.factorial(n - k) * mp.factorial(n - m - 2 * k)
        poly += sign * (num / den) * (t ** (n - m - 2 * k))
    p_nm = (u**m) / (mp.mpf(2) ** n) * poly
    norm = mp.sqrt(
        mp.mpf(1 if m == 0 else 2)
        * mp.mpf(2 * n + 1)
        * mp.factorial(n - m)
        / mp.factorial(n + m)
    )
    return norm * p_nm


def verify_rodrigues_against_legenp() -> None:
    """Cross-check Rodrigues Pbar_nm(t) against mpmath.legenp and the spherical
    harmonics addition theorem sum_{m=0}^n Pbar_nm(t)^2 = 2n + 1 through n=16.
    """
    t = mp.mpf("0.37")
    u = mp.sqrt(1 - t * t)
    for n in range(17):
        sq_sum = mp.mpf(0)
        for m in range(n + 1):
            val = normalized_legendre_rodrigues(n, m, t, u)
            sq_sum += val * val
            norm = mp.sqrt(
                mp.mpf(1 if m == 0 else 2)
                * mp.mpf(2 * n + 1)
                * mp.factorial(n - m)
                / mp.factorial(n + m)
            )
            ref = norm * ((-1) ** m) * mp.legenp(n, m, t)
            assert abs(val - ref) < mp.mpf("1e-95"), f"legenp mismatch ({n},{m})"
        assert abs(sq_sum - (2 * n + 1)) < mp.mpf("1e-95"), f"addition theorem mismatch n={n}"


def make_layer(height: int, degree: int, order: int, seed: int, c00: int = 4000) -> dict[str, Any]:
    cosine: list[int] = []
    sine: list[int] = []
    idx = 0
    for m in range(order + 1):
        for n in range(m, degree + 1):
            if n == 0 and m == 0:
                cosine.append(c00)
            else:
                raw = ((seed * 31 + n * 17 + m * 13 + idx * 7) % 401) - 200
                cosine.append(int(raw / (1 + n // 3)))
            idx += 1
    for m in range(1, order + 1):
        for n in range(m, degree + 1):
            raw = ((seed * 29 + n * 19 - m * 11 + idx * 5) % 301) - 150
            sine.append(int(raw / (1 + n // 3)))
            idx += 1
    return {
        "height": height,
        "degree": degree,
        "order": order,
        "cosine": cosine,
        "sine": sine,
    }


def evaluate_mpmath(
    layers: list[dict[str, Any]],
    rx_f64: list[float],
    sat_f64: list[float],
    sod_f64: float,
    freq_f64: float,
) -> dict[str, Any]:
    rx = [mp_from_f64(v) for v in rx_f64]
    sat = [mp_from_f64(v) for v in sat_f64]
    sod = mp_from_f64(sod_f64)
    freq = mp_from_f64(freq_f64)

    # Sagnac rotation from transmission to reception frame (IGS SSR v1.00 §4.5.1, p. 16).
    # Use 320-digit working precision so huge ranges (up to 1e200 m) retain >120
    # fractional digits after modulo 2*pi reduction.
    with mp.workdps(320):
        rx_hi = [mp_from_f64(v) for v in rx_f64]
        sat_hi = [mp_from_f64(v) for v in sat_f64]
        omega_hi = mp_from_f64(OMEGA_E_F64)
        diff_tx = [sat_hi[i] - rx_hi[i] for i in range(3)]
        rho_tx = mp.sqrt(sum(c * c for c in diff_tx))
        alpha = (omega_hi / mp.mpf(299_792_458)) * rho_tx
        sa_hi, ca_hi = mp.sin(alpha), mp.cos(alpha)
        sat_rx_hi = [
            sat_hi[0] * ca_hi + sat_hi[1] * sa_hi,
            -sat_hi[0] * sa_hi + sat_hi[1] * ca_hi,
            sat_hi[2],
        ]
        d_hi = [sat_rx_hi[i] - rx_hi[i] for i in range(3)]
        d_norm_hi = mp.sqrt(sum(c * c for c in d_hi))
        d_hat = [+ (c / d_norm_hi) for c in d_hi]
        d = [+c for c in d_hi]

    r_rx = mp.sqrt(sum(c * c for c in rx))
    rho_rx = mp.hypot(rx[0], rx[1])
    on_pole = rho_rx == 0

    # Spherical Earth receiver coordinates (IGS SSR v1.00 §4.5.1, pp. 16-17).
    phi_r = mp.atan2(rx[2], rho_rx)
    lam_r = mp.mpf(0) if on_pole else mp.atan2(rx[1], rx[0])

    # Local spherical ENU and (E, A) when off the polar axis.
    if not on_pole:
        sphi, cphi = mp.sin(phi_r), mp.cos(phi_r)
        slam, clam = mp.sin(lam_r), mp.cos(lam_r)
        e_vec = [-slam, clam, mp.mpf(0)]
        n_vec = [-sphi * clam, -sphi * slam, cphi]
        u_vec = [cphi * clam, cphi * slam, sphi]
        d_e = sum(e_vec[i] * d[i] for i in range(3))
        d_n = sum(n_vec[i] * d[i] for i in range(3))
        d_u = sum(u_vec[i] * d[i] for i in range(3))
        elev = mp.atan2(d_u, mp.hypot(d_e, d_n))
        az = mp.atan2(d_e, d_n)
    else:
        elev = mp.asin(sum(rx[i] * d_hat[i] for i in range(3)) / r_rx)
        az = mp.mpf(0)

    assert sum(rx[i] * d[i] for i in range(3)) >= 0, f"below horizon: elev={elev}"

    out_layers = []
    total_stec = mp.mpf(0)

    for layer in layers:
        r_shell = RE_M + mp.mpf(layer["height"]) * mp.mpf(10_000)
        assert r_rx < r_shell

        # Method B: exact 3D ray-sphere intersection (IGS SSR v1.00 §4.5.1, p. 17).
        b = sum(rx[i] * d_hat[i] for i in range(3))
        delta_r2 = r_shell * r_shell - r_rx * r_rx
        sqrt_disc = mp.sqrt(b * b + delta_r2)
        s_dist = delta_r2 / (sqrt_disc + b)
        p_pp = [rx[i] + s_dist * d_hat[i] for i in range(3)]
        rho_pp = mp.hypot(p_pp[0], p_pp[1])
        r_pp = mp.hypot(rho_pp, p_pp[2])
        phi_pp_3d = mp.atan2(p_pp[2], rho_pp)
        lam_pp_3d = mp.mpf(0) if rho_pp == 0 else mp.atan2(p_pp[1], p_pp[0])
        sin_ep_3d = sqrt_disc / r_shell

        # Method A: IGS SSR v1.00 §4.5.1 pp. 17-18 explicit spherical-trig equations.
        if not on_pole and rho_pp > mp.mpf("1e-50"):
            psi_pp = mp.pi / 2 - elev - mp.asin((r_rx / r_shell) * mp.cos(elev))
            sin_phi_pp = mp.sin(phi_r) * mp.cos(psi_pp) + mp.cos(phi_r) * mp.sin(psi_pp) * mp.cos(az)
            phi_pp_trig = mp.asin(sin_phi_pp)
            q = mp.sin(psi_pp) * mp.sin(az) / mp.cos(phi_pp_trig)
            q = max(mp.mpf(-1), min(mp.mpf(1), q))
            polar_cross = (
                (phi_r >= 0 and mp.tan(psi_pp) * mp.cos(az) > mp.tan(mp.pi / 2 - phi_r))
                or (phi_r < 0 and -mp.tan(psi_pp) * mp.cos(az) > mp.tan(mp.pi / 2 + phi_r))
            )
            if polar_cross:
                lam_pp_trig = lam_r + mp.pi - mp.asin(q)
            else:
                lam_pp_trig = lam_r + mp.asin(q)
            # Wrap to [-pi, pi]
            two_pi = 2 * mp.pi
            lam_pp_trig = mp.fmod(lam_pp_trig + mp.pi, two_pi)
            if lam_pp_trig < 0:
                lam_pp_trig += two_pi
            lam_pp_trig -= mp.pi
            sin_ep_trig = mp.sin(elev + psi_pp)

            # Assert spherical-trig equations and 3D intersection agree to 10^-95!
            assert abs(phi_pp_trig - phi_pp_3d) < mp.mpf("1e-95"), "phi mismatch"
            dlam = abs(lam_pp_trig - lam_pp_3d)
            dlam = min(dlam, abs(dlam - 2 * mp.pi))
            assert dlam < mp.mpf("1e-95"), f"lam mismatch: {lam_pp_trig} vs {lam_pp_3d}"
            assert abs(sin_ep_trig - sin_ep_3d) < mp.mpf("1e-95"), "sin_ep mismatch"

            phi_pp = mp.mpf(0) if p_pp[2] == 0 else phi_pp_trig
            lam_pp = lam_pp_trig
            sin_ep = sin_ep_trig
        else:
            phi_pp = phi_pp_3d
            lam_pp = lam_pp_3d
            sin_ep = sin_ep_3d

        # Sun-fixed longitude modulo 2*pi in [0, 2*pi) (IGS SSR v1.00 §4.5.1, p. 16).
        two_pi = 2 * mp.pi
        raw_sun = lam_pp + (sod - SUN_SHIFT_S) * (mp.pi / HALF_DAY_S)
        sun_lon = raw_sun - two_pi * mp.floor(raw_sun / two_pi)
        if sun_lon >= two_pi:
            sun_lon = mp.mpf(0)

        # Spherical harmonic expansion (IGS SSR v1.00 §4.5.1, p. 16).
        t = p_pp[2] / r_pp
        u = rho_pp / r_pp
        deg = layer["degree"]
        order = layer["order"]
        c_idx = 0
        s_idx = 0
        raw_vtec = mp.mpf(0)
        for m in range(order + 1):
            cos_ml = mp.cos(m * sun_lon)
            sin_ml = mp.sin(m * sun_lon)
            for n in range(m, deg + 1):
                p_nm = normalized_legendre_rodrigues(n, m, t, u)
                c_val = mp.mpf(layer["cosine"][c_idx]) * COEFF_SCALE
                c_idx += 1
                if m == 0:
                    raw_vtec += c_val * p_nm
                else:
                    s_val = mp.mpf(layer["sine"][s_idx]) * COEFF_SCALE
                    s_idx += 1
                    raw_vtec += (c_val * cos_ml + s_val * sin_ml) * p_nm

        vtec = raw_vtec if raw_vtec > 0 else mp.mpf(0)
        mapping = mp.mpf(1) / sin_ep
        layer_stec = vtec / sin_ep
        total_stec += layer_stec

        out_layers.append({
            "pierce_latitude_rad": float(phi_pp),
            "pierce_longitude_rad": float(lam_pp),
            "sun_fixed_longitude_rad": float(sun_lon),
            "vtec_tecu": float(vtec),
            "mapping_factor": float(mapping),
            "stec_tecu": float(layer_stec),
        })

    pr_delay = IONO_K * total_stec / (freq * freq)
    pr_f64 = float(pr_delay)
    ph_f64 = -pr_f64

    return {
        "layers": out_layers,
        "stec_tecu": float(total_stec),
        "pseudorange_delay_m": pr_f64,
        "phase_range_advance_m": ph_f64,
        "pseudorange_delay_bits": f64_hex(pr_f64),
        "phase_range_advance_bits": f64_hex(ph_f64),
    }


def build_cases() -> list[dict[str, Any]]:
    l1 = 1_575_420_000.0
    l2 = 1_227_600_000.0
    l5 = 1_176_450_000.0
    b1i = 1_561_098_000.0
    r_sat = 26_560_000.0
    r_e = 6_370_000.0
    r_shell_45 = 6_820_000.0

    raw_cases: list[tuple[str, int, int | None, list[dict[str, Any]], list[float], list[float], float, float]] = [
        ("rtcm1264_midlat_4x4_l1", 1264, None, [make_layer(45, 4, 4, 1)], ecef_wgs84(50.1, 8.7, 150.0), ecef_sphere(62.0, 28.0, r_sat), 50400.0, l1),
        ("igs4076_midlat_sphere_4x4_l1", 4076, 1, [make_layer(45, 4, 4, 1)], ecef_sphere(50.1, 8.7, r_e), ecef_sphere(62.0, 28.0, r_sat), 50400.0, l1),
        ("midlat_low_el_4x4_l2", 4076, 1, [make_layer(45, 4, 4, 2)], ecef_wgs84(45.0, -75.0, 50.0), ecef_sphere(10.0, -15.0, r_sat), 21600.0, l2),
        ("equator_zero_sod_l5", 1264, None, [make_layer(45, 4, 4, 3)], ecef_wgs84(0.0, 0.0, 0.0), ecef_sphere(20.0, 35.0, r_sat), 0.0, l5),
        ("southern_hemisphere_6x4_b1i", 4076, 1, [make_layer(35, 6, 4, 4)], ecef_wgs84(-35.3, 149.1, 600.0), ecef_sphere(-15.0, 170.0, r_sat), 75600.0, b1i),
        ("north_polar_crossing_4x4_l1", 4076, 1, [make_layer(45, 4, 4, 5)], ecef_wgs84(80.0, 15.0, 100.0), ecef_sphere(45.0, -165.0, r_sat), 43200.0, l1),
        ("south_polar_crossing_4x4_l1", 1264, None, [make_layer(45, 4, 4, 12)], ecef_wgs84(-82.0, -30.0, 200.0), ecef_sphere(-40.0, 150.0, r_sat), 18000.0, l1),
        ("antimeridian_east_to_west_l1", 4076, 1, [make_layer(45, 5, 5, 13)], ecef_sphere(15.0, 176.0, r_e), ecef_sphere(25.0, -165.0, r_sat), 60000.0, l1),
        ("antimeridian_west_to_east_l2", 4076, 1, [make_layer(45, 5, 5, 14)], ecef_sphere(-20.0, -177.0, r_e), ecef_sphere(-10.0, 165.0, r_sat), 30000.0, l2),
        ("north_pole_zenith_4x4_l1", 4076, 1, [make_layer(45, 4, 4, 6)], [0.0, 0.0, 6_356_752.3142], [0.0, 0.0, r_sat], 50400.0, l1),
        ("south_pole_oblique_4x4_l1", 4076, 1, [make_layer(45, 4, 4, 7)], [0.0, 0.0, -6_356_752.3142], ecef_sphere(-55.0, 120.0, r_sat), 10800.0, l1),
        ("midlat_16x16_l1", 4076, 1, [make_layer(45, 16, 16, 8)], ecef_wgs84(40.0, 116.4, 80.0), ecef_sphere(55.0, 130.0, r_sat), 36000.0, l1),
        ("nearpole_16x16_l1", 4076, 1, [make_layer(45, 16, 16, 9)], ecef_sphere(85.0, 20.0, r_e), ecef_sphere(88.0, 40.0, r_sat), 64800.0, l1),
        ("very_nearpole_16x16_l1", 4076, 1, [make_layer(45, 16, 16, 15)], ecef_sphere(89.5, -45.0, r_e), ecef_sphere(89.9, 135.0, r_sat), 72000.0, l1),
        ("multilayer_2layers_l1", 4076, 1, [make_layer(35, 5, 5, 10), make_layer(55, 3, 2, 11)], ecef_wgs84(35.7, 139.7, 40.0), ecef_sphere(15.0, 155.0, r_sat), 86399.5, l1),
        ("multilayer_4layers_with_clamp", 1264, None, [make_layer(25, 2, 2, 16, c00=-5000), make_layer(45, 3, 2, 17, c00=3000), make_layer(65, 2, 1, 18, c00=-4000), make_layer(85, 4, 3, 19, c00=2500)], ecef_sphere(30.0, -100.0, r_e), ecef_sphere(40.0, -85.0, r_sat), 54000.0, l1),
        ("all_negative_clamped_zero", 4076, 1, [make_layer(45, 3, 3, 20, c00=-10000)], ecef_sphere(25.0, 45.0, r_e), ecef_sphere(35.0, 55.0, r_sat), 40000.0, l1),
        ("exact_grazing_equator_east", 4076, 1, [make_layer(45, 2, 2, 21)], [r_e, 0.0, 0.0], [r_e, 20_000_000.0, 0.0], 50400.0, l1),
        ("just_inside_shell_zenith", 4076, 1, [make_layer(45, 1, 1, 22, c00=2000)], [math.nextafter(r_shell_45, 0.0), 0.0, 0.0], [26_000_000.0, 0.0, 0.0], 50400.0, l1),
        ("just_inside_shell_grazing", 4076, 1, [make_layer(45, 1, 1, 22, c00=2000)], [0.0, 0.0, math.nextafter(r_shell_45, 0.0)], [20_000_000.0, 0.0, math.nextafter(r_shell_45, 0.0)], 50400.0, l1),
        ("extreme_freq_1e160_no_overflow", 4076, 1, [make_layer(45, 1, 1, 23, c00=100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], 50400.0, 1.0e160),
        ("extreme_freq_1e200_underflow_zero", 4076, 1, [make_layer(45, 1, 1, 23, c00=100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], 50400.0, 1.0e200),
        ("extreme_freq_1e_neg130_finite", 4076, 1, [make_layer(45, 1, 1, 23, c00=100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], 50400.0, 1.0e-130),
        ("extreme_range_1e200_sagnac", 4076, 1, [make_layer(45, 2, 2, 24)], [0.0, 0.0, r_e], [1.0e200, 0.0, 1.0e200], 50400.0, l1),
        ("subnormal_receiver_direction", 4076, 1, [make_layer(45, 2, 2, 25)], [1.0e-320, 0.0, 0.0], [2.0e-320, 1.0e-320, 1.0e-320], 50400.0, l1),
        ("high_alpha_3p7e18_equator", 4076, 1, [make_layer(45, 2, 2, 26)], [r_e, 0.0, 0.0], [3.7e18, 0.0, 0.0], 50400.0, l1),
        ("near_shell_1m2e12_clearance", 4076, 1, [make_layer(45, 2, 2, 27)], [3937528.835865373] * 3, [-6062471.164134627, 13937528.835865373, 3937528.835865373], 50400.0, l1),
        ("height0_sealevel_wgs84_38p8n", 4076, 1, [make_layer(0, 3, 3, 28)], [4977408.933982137, 0.0, 3974864.887394978], [4977408.933982137, 20_000_000.0, 3974864.887394978], 50400.0, l1),
        ("near_shell_and_horizon_dot", 4076, 1, [make_layer(45, 2, 2, 29)], [4822468.247692254, 4822468.247692253, 0.06366676783589593], [-5177600.551040063, 14822468.247692253, 0.06366676783589593], 50400.0, l1),
    ]

    cases = []
    for name, msg_num, igs_ver, layers, rx, sat, sod, freq in raw_cases:
        expected = evaluate_mpmath(layers, rx, sat, sod, freq)
        cases.append({
            "name": name,
            "message_number": msg_num,
            "igs_ssr_version": igs_ver,
            "layers": layers,
            "receiver_ecef_m": rx,
            "satellite_transmit_ecef_m": sat,
            "gps_seconds_of_day": sod,
            "frequency_hz": freq,
            "expected": expected,
        })
    return cases


def main() -> None:
    verify_rodrigues_against_legenp()
    out_path = (
        pathlib.Path(sys.argv[1])
        if len(sys.argv) > 1
        else pathlib.Path(__file__).resolve().parent.parent
        / "tests/fixtures/rtcm/ssr_vtec_mpmath.json"
    )
    payload = {
        "provenance": {
            "specification": "IGS State Space Representation (SSR) Format Version 1.00 (2020-10-05) §4.5.1 pp. 15-18 and §7.1 Table 7 pp. 32-33; RTCM 10403.3 Message 1264; IS-GPS-200N (2022); Heiskanen & Moritz (1967), Physical Geodesy",
            "tool": f"mpmath {mp.__version__}",
            "precision_dps": mp.mp.dps,
            "generator": "fixtures-generators/generate_ssr_vtec_mpmath.py",
        },
        "cases": build_cases(),
    }
    out_text = json.dumps(payload, indent=2) + "\n"
    if len(sys.argv) > 1 and sys.argv[1] == "-":
        sys.stdout.write(out_text)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text, encoding="utf-8")
    print(f"Wrote {len(payload['cases'])} mpmath VTEC reference cases", file=sys.stderr)


if __name__ == "__main__":
    main()
