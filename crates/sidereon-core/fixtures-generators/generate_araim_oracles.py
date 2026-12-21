#!/usr/bin/env python3
"""Generate independent WG-C ADD v3.1 / v3.0 and SciPy ARAIM oracle values."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import mpmath as mp
import scipy
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import ncx2, norm
from generate_araim_add_matrix import (
    APP_D_G_ROWS,
    APP_D_V3_0_CACC,
    APP_D_V3_0_CINT,
    APP_D_V3_1_CACC,
    APP_D_V3_1_CINT,
    decimal,
    provenance as add_provenance,
    q_inv_mp,
    solve_case,
)
from statistics_arithmetic import bits, portable_math_provenance

SPECIFICATION = (
    "EU-US Working Group C, ARAIM Technical Subgroup, Reference Airborne Algorithm "
    "Description Document, Version 3.1 (June 20, 2019) and Version 3.0 (November 15, 2017); "
    "EU-U.S. Cooperation on Satellite Navigation, Working Group C, Milestone 3 Report, "
    "Final Version (February 25, 2016), Annex A"
)
OUT = Path(__file__).parents[1] / "tests/fixtures/araim_oracles.json"


def add_sigma_variance(elevation_deg: float, aad_b: bool) -> float:
    elevation = math.radians(elevation_deg)
    tropo = 0.12 * 1.001 / math.sqrt(0.002001 + math.sin(elevation) ** 2)
    b0, b1 = (0.11, 0.13) if aad_b else (0.15, 0.43)
    noise = b0 + b1 * math.exp(-elevation_deg / 6.9)
    multipath = 0.13 + 0.53 * math.exp(-elevation_deg / 10.0)
    gamma = (1575.42**4 + 1176.45**4) / (1575.42**2 - 1176.45**2) ** 2
    return tropo**2 + gamma * (noise**2 + multipath**2)


GALILEO_USER_SIGMA_M = {
    5.0: 0.4529, 10.0: 0.3553, 15.0: 0.3063, 20.0: 0.2638,
    25.0: 0.2593, 30.0: 0.2555, 35.0: 0.2504, 40.0: 0.2438,
    45.0: 0.2396, 50.0: 0.2359, 55.0: 0.2339, 60.0: 0.2302,
    65.0: 0.2295, 70.0: 0.2278, 75.0: 0.2297, 80.0: 0.2310,
    85.0: 0.2274, 90.0: 0.2277,
}


def synthetic_case(n: int, nc: int, p_sat: float, p_const: float) -> dict:
    elevations = [math.radians(15.0 + 60.0 * ((0.61803 * i) % 1.0)) for i in range(n)]
    local = [0.25 + 2.0 * math.exp(-math.degrees(value) / 15.0) for value in elevations]
    return {
        "n_sat": n, "n_const": nc, "p_sat": p_sat, "p_const": p_const,
        "ura_m": 0.75, "ure_m": 0.5, "bias_m": 0.75,
        "elevation_rad": elevations,
        "cint_m2": [0.75**2 + value for value in local],
        "cacc_m2": [0.5**2 + value for value in local],
        "max_fault_order": 2, "p_threshold_unmonitored": 8e-8,
    }


def appendix_case(nc: int, p_const: float, v3_1: bool = False) -> dict:
    system_index = [0] * 10 if nc == 1 else [0] * 5 + [1] * 5
    prn = list(range(1, 11)) if nc == 1 else [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    cint = APP_D_V3_1_CINT if v3_1 else APP_D_V3_0_CINT
    cacc = APP_D_V3_1_CACC if v3_1 else APP_D_V3_0_CACC
    design_matrix = [
        row + [float(system == clock) for clock in range(nc)]
        for row, system in zip(APP_D_G_ROWS, system_index)
    ]
    return {
        "n_sat": 10, "n_const": nc, "p_sat": 1e-5, "p_const": p_const,
        "ura_m": 0.75, "ure_m": 0.5, "bias_m": 0.5,
        "elevation_rad": [math.asin(-row[2]) for row in APP_D_G_ROWS],
        "cint_m2": cint,
        "cacc_m2": cacc,
        "design_matrix": design_matrix, "system_index": system_index, "prn": prn,
        "max_fault_order": 2, "p_threshold_unmonitored": 8e-8,
    }


def build_mpmath_sections() -> dict:
    # ADD Section 4.6 first selects the ten observable satellite-only modes.
    # The constellation-only mode is unobservable, so Eq. (20) charges it once;
    # it must not also be added to the residual Eq. (17) mass.
    getcontext().prec = 80
    p_sat = Decimal("1e-5")
    p_const = Decimal("1e-8")
    p0 = (1 - p_sat) ** 10 * (1 - p_const)
    p_sat_only = p0 * p_sat / (1 - p_sat)
    low_prior_unmonitored = float(1 - p0 - 10 * p_sat_only)

    appendix_v3_0 = solve_case(appendix_case(2, 1.0e-4, v3_1=False))
    appendix_v3_1 = solve_case(appendix_case(2, 1.0e-4, v3_1=True))
    synthetic_two = solve_case(synthetic_case(22, 2, 1.0e-5, 1.0e-4))
    synthetic_fifteen = solve_case(synthetic_case(15, 3, 1.0e-5, 1.0e-4))
    single_constellation = solve_case(appendix_case(1, 9.0e-8, v3_1=False))
    unobservable_constellation = solve_case(appendix_case(1, 1.0e-8, v3_1=False))
    varied_case = synthetic_case(24, 2, 1.2e-5, 1.0e-4)
    varied_case["cint_m2"] = [1.4**2] * 24
    varied_case["cacc_m2"] = [1.1**2] * 24
    varied = solve_case(varied_case)

    # Extreme edge-case mpmath references:
    # 1. Five satellites with p_sat = 2^-55, max_fault_order = 0 (exact 1 - p0).
    p_tiny = mp.mpf(2) ** -55
    p_unmon_tiny = 1 - (1 - p_tiny) ** 5

    # 2. Four-satellite geometry at the lower edge of the documented probability
    #    range: PHMI = 1e-100 per axis (p_sat = 0).
    four_los = [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.6, -0.8, 0.0], [0.6, 0.0, 0.8]]
    # At lat=0, lon=0, ECEF [x,y,z] maps to ENU [up, east, north]; G = [-e, -n, -u, 1].
    four_g = mp.matrix([[-y, -z, -x, mp.mpf(1)] for x, y, z in four_los])
    four_s = (four_g.T * four_g) ** -1 * four_g.T
    four_sig = [mp.sqrt(mp.fsum(four_s[q, i] ** 2 for i in range(4))) for q in range(3)]
    q_vert_min = q_inv_mp(mp.mpf(1.0e-100) / 2)
    q_hor_min = q_inv_mp(mp.mpf(1.0e-100) / 4)
    min_phmi_vpl = q_vert_min * four_sig[2]
    min_phmi_hpl = mp.sqrt((q_hor_min * four_sig[0]) ** 2 + (q_hor_min * four_sig[1]) ** 2)

    return {
        "appendix_d_v3_0": {
            "inputs": {"p_sat": 1.0e-5, "p_const": [1.0e-4, 1.0e-4]},
            "add_reference": appendix_v3_0,
            "published_pl_m": {"vertical": 19.2, "horizontal": 14.5},
            "mode_count": 12,
        },
        "appendix_d_v3_1": {
            "inputs": {"p_sat": 1.0e-5, "p_const": [1.0e-4, 1.0e-4]},
            "add_reference": appendix_v3_1,
            "published_pl_m": {
                "vertical": 18.3,
                "horizontal": 13.45,
                "emt": 7.2998,
                "sigma_acc_v": 1.3694,
            },
            "mode_count": 12,
        },
        "edge_cases": {
            "synthetic_two_constellations": synthetic_two,
            "synthetic_fifteen_satellites_three_constellations": synthetic_fifteen,
            "single_constellation_unmonitored_mass": single_constellation,
            "low_constellation_prior": {
                "mode_count": 10,
                "p_unmonitored": low_prior_unmonitored,
                "first_order_satellite_prior": float(p_sat_only),
                "emt_m": 0.0,
            },
            "unobservable_constellation": unobservable_constellation,
            "varied_prior_two_constellations": varied,
            "large_fault_prior": {
                "fault_free": 0.16807,
                "single_mode": 0.07203,
                "unmonitored": 0.47178,
            },
            "small_unenumerated_prior_2_neg55": {
                "p_unmonitored": decimal(p_unmon_tiny),
            },
            "four_sat_min_phmi_1e_100": {
                "sigma_enu_m": [decimal(s) for s in four_sig],
                "vpl_m": decimal(min_phmi_vpl),
                "hpl_m": decimal(min_phmi_hpl),
            },
        },
        "sigma_model": [
            {
                "elevation_deg": x,
                "v3_0_variance_m2": add_sigma_variance(x, False),
                "v3_1_variance_m2": add_sigma_variance(x, True),
            }
            for x in (5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0)
        ],
        "galileo_user_sigma_model": [
            {"elevation_deg": elevation, "user_sigma_m": sigma}
            for elevation, sigma in GALILEO_USER_SIGMA_M.items()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdout", action="store_true", help="Write JSON to stdout instead of OUT")
    args = parser.parse_args()

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mpmath_sections = build_mpmath_sections()

    alpha, beta = 1.0e-3, 0.2
    delta = norm.isf(alpha / 2.0) + norm.isf(beta)

    def jump_risk(x):
        return 2.0 * ndtr(-x) + 1e-6 * (1.0 if x <= 62.0 else ndtr(62.0 - x)) - 7.5e-7

    jump_root = brentq(
        jump_risk, 0.0, 64.0, xtol=5e-15, rtol=4.0 * math.ulp(1.0), maxiter=256
    )
    reliability_cases = []
    for case_alpha, case_beta in ((1.0e-3, 0.2), (1.0e-5, 0.1), (0.05, 0.4)):
        critical = norm.isf(case_alpha / 2.0)
        case_delta = critical + norm.isf(case_beta)
        case_lambda = case_delta * case_delta
        reliability_cases.append(
            {
                "alpha": case_alpha,
                "beta": case_beta,
                "delta0_bits": bits(case_delta),
                "lambda0_bits": bits(case_lambda),
                "chi_square_critical": critical * critical,
                "ncx2_cdf_df1": ncx2.cdf(critical * critical, 1, case_lambda),
                "ncx2_sf_df1": ncx2.sf(critical * critical, 1, case_lambda),
            }
        )
    data = {
        "provenance": {
            "scipy": scipy.__version__,
            "specification": SPECIFICATION,
            "generator_sha256": script_hash,
            "add_reference": add_provenance(),
            "references": {
                "implementation": ["SciPy normal quantiles and brentq"],
                "specification": [
                    "EU-US WG-C Reference ADD v3.1 (June 20, 2019)",
                    "EU-US WG-C Reference ADD v3.0 (November 15, 2017)",
                    "EU-US WG-C Milestone 3 Report Final Version (February 25, 2016) Annex A",
                ],
            },
            "float_format": "binary64 hexadecimal",
            **portable_math_provenance(),
        },
        "modified_q_jump_root_bits": bits(jump_root),
        **mpmath_sections,
        "reliability": {
            "inputs": {"alpha": alpha, "beta": beta},
            "delta0_bits": bits(delta),
            "lambda0_bits": bits(delta * delta),
            "ncx2_cdf_df1_at_lambda": ncx2.cdf(delta * delta, 1, delta * delta),
            "negative_delta_inputs": {"alpha": 0.9, "beta": 0.9},
            "noncentral_chi_square_cases": reliability_cases,
        },
    }

    text = json.dumps(data, indent=2, ensure_ascii=True) + "\n"
    if args.stdout:
        sys.stdout.write(text)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)


if __name__ == "__main__":
    main()
