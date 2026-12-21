#!/usr/bin/env python3
"""Evaluate WG-C Reference ADD v3.1 / v3.0 and Milestone 3 Annex A equations at 60 decimal digits."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import mpmath as mp
from scipy.optimize import brentq

from statistics_arithmetic import bits

PATH = Path(__file__).parents[1] / "tests/fixtures/araim_add_matrix.json"
mp.mp.dps = 60

APP_D_G_ROWS = [
    [0.0225, 0.9951, -0.0966],
    [0.6750, -0.6900, -0.2612],
    [0.0723, -0.6601, -0.7477],
    [-0.9398, 0.2553, -0.2269],
    [-0.5907, -0.7539, -0.2877],
    [-0.3236, -0.0354, -0.9455],
    [-0.6748, 0.4356, -0.5957],
    [0.0938, -0.7004, -0.7075],
    [0.5571, 0.3088, -0.7709],
    [0.6622, 0.6958, -0.2780],
]

APP_D_V3_1_CINT = [3.2899, 1.2792, 0.7901, 1.4430, 1.1847, 0.7737, 0.8233, 0.7962, 0.7871, 1.2166]
APP_D_V3_1_CACC = [2.9774, 0.9667, 0.4776, 1.1305, 0.8722, 0.4612, 0.5108, 0.4837, 0.4746, 0.9041]

APP_D_V3_0_CINT = [3.8865, 1.4377, 0.8604, 1.6383, 1.3229, 0.8434, 0.8963, 0.8669, 0.8573, 1.3616]
APP_D_V3_0_CACC = [3.5740, 1.1252, 0.5479, 1.3258, 1.0104, 0.5309, 0.5838, 0.5544, 0.5448, 1.0491]


def decimal(value):
    return mp.nstr(value, 60)


def provenance():
    return {
        "specification": (
            "EU-US WG-C Reference ADD v3.1 (June 20, 2019), Sections 3.1, 4.6-4.10, "
            "Appendices B-D; WG-C Milestone 3 Report Final Version (February 25, 2016), "
            "Annex A Sections A.III & A.VII-A.VIII"
        ),
        "mpmath_version": mp.__version__,
        "decimal_digits": mp.mp.dps,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "statistics_arithmetic_sha256": hashlib.sha256(
            Path(__file__).with_name("statistics_arithmetic.py").read_bytes()
        ).hexdigest(),
    }


def design(case):
    if "design_matrix" in case:
        return case["design_matrix"]
    rows = []
    systems = case.get("system_index", [i % case["n_const"] for i in range(case["n_sat"])])
    azimuths = case.get(
        "azimuth_rad", [math.radians(137.50776 * i) for i in range(case["n_sat"])]
    )
    for i, (elevation, azimuth) in enumerate(zip(case["elevation_rad"], azimuths)):
        clocks = [float(systems[i] == system) for system in range(case["n_const"])]
        rows.append([
            -math.cos(elevation) * math.sin(azimuth),
            -math.cos(elevation) * math.cos(azimuth),
            -math.sin(elevation),
            *clocks,
        ])
    return rows


def canonical_event_order(n: int, nc: int, systems: list[int], prns: list[int]):
    """Canonical event list: satellites sorted by (system, prn), then constellations by system."""
    sat_order = sorted(range(n), key=lambda i: (systems[i], prns[i]))
    # Each entry is ("sat", row_idx) or ("const", const_idx).
    return [("sat", i) for i in sat_order] + [("const", c) for c in range(nc)]


def exact_order_masses(probs: list[mp.mpf]) -> list[mp.mpf]:
    dist = [mp.mpf(0)] * (len(probs) + 1)
    dist[0] = mp.mpf(1)
    active = 0
    for p in probs:
        if p == 0:
            continue
        active += 1
        q = 1 - p
        for r in range(active, 0, -1):
            dist[r] = dist[r] * q + dist[r - 1] * p
        dist[0] *= q
    return dist[: active + 1]


def enumerate_modes(case, systems, prns, automatic_order: bool = False):
    n, nc = case["n_sat"], case["n_const"]
    raw_events = canonical_event_order(n, nc, systems, prns)
    p_sat_default = mp.mpf(str(case["p_sat"]))
    p_const_default = mp.mpf(str(case["p_const"]))
    p_sats = [mp.mpf(str(v)) for v in case.get("p_sat_list", [p_sat_default] * n)]
    p_consts = [mp.mpf(str(v)) for v in case.get("p_const_list", [p_const_default] * nc)]
    raw_probs = [p_sats[idx] if kind == "sat" else p_consts[idx] for kind, idx in raw_events]

    masses = exact_order_masses(raw_probs)
    fault_free = masses[0]
    modes = [(set(), set(), fault_free)]
    remaining = mp.fsum(masses[1:])
    limit = mp.mpf(str(case["p_threshold_unmonitored"]))

    # Order positive-probability events descending by prior probability, breaking
    # ties by canonical GNSS identity (matching the solver's heap index order).
    pos_items = [
        (prob, pos, event)
        for pos, (event, prob) in enumerate(zip(raw_events, raw_probs))
        if prob > 0
    ]
    pos_items.sort(key=lambda item: (-item[0], item[1]))
    events = [item[2] for item in pos_items]
    probabilities = [item[0] for item in pos_items]

    if automatic_order:
        max_order = len(masses) - 1
        for r in range(len(masses) - 1):
            if mp.fsum(masses[r + 1 :]) <= limit:
                max_order = r
                break
    else:
        max_order = min(case["max_fault_order"], len(masses) - 1)

    for order in range(1, max_order + 1):
        if remaining <= limit:
            break
        candidates = []
        for selected in itertools.combinations(range(len(events)), order):
            selected_set = set(selected)
            # Multiply sorted (1 - p) factors first, then sorted p factors so
            # identical probability multisets produce identical 60-digit bits.
            unselected_factors = sorted(
                1 - probabilities[pos] for pos in range(len(events)) if pos not in selected_set
            )
            selected_factors = sorted(probabilities[pos] for pos in selected)
            prior = mp.fprod(unselected_factors) * mp.fprod(selected_factors)
            satellites = {events[pos][1] for pos in selected if events[pos][0] == "sat"}
            constellations = {events[pos][1] for pos in selected if events[pos][0] == "const"}
            candidates.append((satellites, constellations, prior, selected))
        # Sort descending by prior, breaking ties by ascending sorted-event index tuple.
        candidates.sort(key=lambda item: (-item[2], item[3]))
        for satellites, constellations, prior, _ in candidates:
            if remaining <= limit:
                break
            remaining -= prior
            modes.append((satellites, constellations, prior))

    # ADD v3.1 Section 4.6 Eqs. (18)-(19): consolidate same-constellation
    # satellite fault modes into the constellation-only mode when their
    # combined prior is at most F_C = 0.01 times the constellation-only prior.
    removed = set()
    for index, (satellites, constellations, prior) in enumerate(modes):
        if index == 0 or satellites or len(constellations) != 1:
            continue
        members = [
            j
            for j, (other_sats, other_consts, _) in enumerate(modes)
            if j > 0
            and j != index
            and j not in removed
            and other_sats
            and other_consts <= constellations
            and {systems[i] for i in other_sats} <= constellations
        ]
        mass = mp.fsum(modes[j][2] for j in members)
        if members and mass <= mp.mpf("0.01") * prior:
            modes[index] = (satellites, constellations, prior + mass)
            removed.update(members)

    return [mode for index, mode in enumerate(modes) if index not in removed], max(
        mp.mpf(0), remaining
    )


def q_tail(u: mp.mpf) -> mp.mpf:
    return mp.erfc(u / mp.sqrt(2)) / 2


def modified_q(u: mp.mpf) -> mp.mpf:
    return mp.mpf(1) if u <= 0 else q_tail(u)


def q_inv_mp(p: mp.mpf) -> mp.mpf:
    """High-precision inverse upper standard-normal tail Q^-1(p), even for p ~ 1e-320."""
    if p <= 0 or p >= 1:
        raise ValueError(f"probability out of range: {p}")
    # Solve erfc(z) = 2*p via log-erfc Newton from asymptotic seed for deep tails.
    two_p = 2 * p
    if two_p >= mp.mpf("1e-50"):
        return mp.sqrt(2) * mp.erfinv(1 - two_p)
    log_y = mp.log(two_p)
    target = -log_y - mp.log(mp.pi) / 2
    z = mp.sqrt(target - mp.log(target) / 2)
    for _ in range(25):
        val = mp.erfc(z)
        f = mp.log(val) - log_y
        df = -2 * mp.exp(-(z**2)) / (mp.sqrt(mp.pi) * val)
        step = f / df
        z -= step
        if abs(step) < mp.mpf("1e-58") * abs(z):
            break
    return mp.sqrt(2) * z


def solve_axis_root_mp(terms, axis: int, target: mp.mpf):
    """Solve P_exceed(y) = target at 60-digit precision, returning (root, sensitivity)."""
    if len(terms) == 1:
        # Closed-form fault-free solution: 2 * Q((y - b0) / sigma0) = target.
        _, sigma0, nominal0, _ = terms[0]
        q_val = q_inv_mp(target / 2)
        value = max(mp.mpf(0), q_val * sigma0[axis] + nominal0[axis])
        arg = (value - nominal0[axis]) / sigma0[axis]
        density = 2 * mp.exp(-(arg**2) / 2) / (mp.sqrt(2 * mp.pi) * sigma0[axis])
        return value, target / density

    def terms_at(value):
        for index, (prior, sigma, nominal, threshold) in enumerate(terms):
            offset = nominal[axis] + threshold[axis]
            argument = (value - offset) / sigma[axis]
            yield (mp.mpf(2) if index == 0 else prior), argument, sigma[axis], index != 0

    def equation(value):
        return (
            mp.fsum(
                prior * (mp.mpf(1) if modified and argument <= 0 else q_tail(argument))
                for prior, argument, _, modified in terms_at(value)
            )
            - target
        )

    upper = mp.mpf(1)
    while equation(upper) > 0:
        upper *= 2

    if target >= mp.mpf("1e-280"):
        seed = brentq(lambda value: float(equation(mp.mpf(value))), 0.0, float(upper))
        try:
            value = mp.findroot(equation, mp.mpf(seed), solver="newton", verify=False)
        except ZeroDivisionError:
            value = mp.mpf(seed)
    else:
        value = upper / 2

    if abs(equation(value)) > mp.mpf("1e-55") * target:
        lo, hi = mp.mpf(0), upper
        for _ in range(230):
            mid = (lo + hi) / 2
            if equation(mid) > 0:
                lo = mid
            else:
                hi = mid
        value = hi

    density = mp.fsum(
        prior * mp.exp(-(argument**2) / 2) / (mp.sqrt(2 * mp.pi) * sigma)
        for prior, argument, sigma, modified in terms_at(value)
        if not modified or argument > 0
    )
    sensitivity = target / density if density > 0 else mp.mpf(0)
    return value, sensitivity


def solve_case(case, two_pass: bool = False, automatic_order: bool = False):
    n, nc = case["n_sat"], case["n_const"]
    systems = case.get("system_index", [i % nc for i in range(n)])
    if "prn" in case:
        prns = case["prn"]
    else:
        counts = [0] * nc
        prns = []
        for s in systems:
            counts[s] += 1
            prns.append(counts[s])

    design_rows = design(case)
    h = mp.matrix(design_rows)
    if "sigma_i" in case:
        sigma_i = [float(v) for v in case["sigma_i"]]
        sigma_a = [float(v) for v in case["sigma_a"]]
        variance_i = [mp.mpf(str(v)) ** 2 for v in case["sigma_i"]]
        variance_a = [mp.mpf(str(v)) ** 2 for v in case["sigma_a"]]
    else:
        sigma_i = [math.sqrt(value) for value in case["cint_m2"]]
        sigma_a = [math.sqrt(value) for value in case["cacc_m2"]]
        variance_i = [mp.mpf(value) ** 2 for value in sigma_i]
        variance_a = [mp.mpf(value) ** 2 for value in sigma_a]

    bias = mp.mpf(str(case["bias_m"]))
    phmi_v = mp.mpf(str(case.get("phmi_vert", "9.8e-8")))
    phmi_h = mp.mpf(str(case.get("phmi_hor", "2e-9")))
    pfa_v = mp.mpf(str(case.get("pfa_vert", "3.9e-6")))
    pfa_h = mp.mpf(str(case.get("pfa_hor", "9e-8")))
    p_emt = mp.mpf(str(case.get("p_emt", "1e-5")))

    modes, remaining = enumerate_modes(case, systems, prns, automatic_order=automatic_order)
    normal_condition = mp.mpf(1)

    def gain(satellites, constellations):
        nonlocal normal_condition
        kept = [i for i in range(n) if i not in satellites and systems[i] not in constellations]
        active_clocks = sorted({systems[i] for i in kept})
        columns = [0, 1, 2, *(3 + k for k in active_clocks)]
        if len(kept) < len(columns):
            return None
        design_subset = mp.matrix([[h[i, j] for j in columns] for i in kept])
        information = mp.diag([1 / variance_i[i] for i in kept])
        weighted_transpose = design_subset.T * information
        normal = weighted_transpose * design_subset
        try:
            inverse = normal**-1
        except ZeroDivisionError:
            return None
        normal_condition = max(
            normal_condition, mp.mnorm(normal, "inf") * mp.mnorm(inverse, "inf")
        )
        subset_gain = inverse * weighted_transpose
        result = mp.zeros(3, n)
        for column, i in enumerate(kept):
            result[:, i] = subset_gain[:3, column]
        return result

    gains = [gain(sats, consts) for sats, consts, _ in modes]
    full = gains[0]
    assert full is not None

    mode_sigmas = []
    mode_biases = []
    mode_ss = []
    statuses = ["Monitored"]
    unmonitored = remaining
    for idx, ((_, _, prior), matrix) in enumerate(zip(modes, gains, strict=True)):
        if matrix is None:
            if idx > 0:
                unmonitored += prior
                statuses.append("Unmonitorable")
            mode_sigmas.append([mp.mpf(0)] * 3)
            mode_biases.append([mp.mpf(0)] * 3)
            mode_ss.append([mp.mpf(0)] * 3)
            continue
        if idx > 0:
            statuses.append("Monitored")
        sigma = [
            mp.sqrt(mp.fsum(matrix[j, i] ** 2 * variance_i[i] for i in range(n)))
            for j in range(3)
        ]
        nominal = [bias * mp.fsum(abs(matrix[j, i]) for i in range(n)) for j in range(3)]
        ss = [
            mp.sqrt(mp.fsum((matrix[j, i] - full[j, i]) ** 2 * variance_a[i] for i in range(n)))
            for j in range(3)
        ]
        mode_sigmas.append(sigma)
        mode_biases.append(nominal)
        mode_ss.append(ss)

    def evaluate_pass(active_statuses, p_unmon):
        n_mon = sum(1 for st in active_statuses[1:] if st == "Monitored")
        kh = q_inv_mp(pfa_h / (4 * n_mon)) if (n_mon > 0 and pfa_h > 0) else mp.mpf(0)
        kv = q_inv_mp(pfa_v / (2 * n_mon)) if (n_mon > 0 and pfa_v > 0) else mp.mpf(0)

        thresholds = [[mp.mpf(0)] * 3 for _ in range(len(modes))]
        active_terms = [(modes[0][2], mode_sigmas[0], mode_biases[0], [mp.mpf(0)] * 3)]
        for k in range(1, len(modes)):
            if active_statuses[k] == "Monitored":
                thresholds[k] = [kh * mode_ss[k][0], kh * mode_ss[k][1], kv * mode_ss[k][2]]
                active_terms.append((modes[k][2], mode_sigmas[k], mode_biases[k], thresholds[k]))

        budget = phmi_v + phmi_h
        scale = 1 - p_unmon / budget
        if phmi_h > 0:
            east, east_cond = solve_axis_root_mp(active_terms, 0, phmi_h * scale / 2)
            north, north_cond = solve_axis_root_mp(active_terms, 1, phmi_h * scale / 2)
            hpl = mp.sqrt(east**2 + north**2)
        else:
            east = north = hpl = None
            east_cond = north_cond = mp.mpf(0)

        if phmi_v > 0:
            vertical, vertical_cond = solve_axis_root_mp(active_terms, 2, phmi_v * scale)
        else:
            vertical = None
            vertical_cond = mp.mpf(0)

        emt_candidates = [
            thresholds[k][2]
            for k in range(1, len(modes))
            if active_statuses[k] == "Monitored" and modes[k][2] >= p_emt
        ]
        emt = max(emt_candidates) if emt_candidates else mp.mpf(0)
        return (
            thresholds,
            active_terms,
            east,
            north,
            hpl,
            vertical,
            (east_cond, north_cond, vertical_cond),
            emt,
        )

    thresholds, active_terms, east, north, hpl, vertical, conds, emt = evaluate_pass(
        statuses, unmonitored
    )

    if two_pass:
        removed_pass2 = []
        for k in range(1, len(modes)):
            if statuses[k] != "Monitored":
                continue
            s_e = (
                mp.mpf(0)
                if east is None
                else modified_q((east - thresholds[k][0] - mode_biases[k][0]) / mode_sigmas[k][0])
            )
            s_n = (
                mp.mpf(0)
                if north is None
                else modified_q((north - thresholds[k][1] - mode_biases[k][1]) / mode_sigmas[k][1])
            )
            s_v = (
                mp.mpf(0)
                if vertical is None
                else modified_q(
                    (vertical - thresholds[k][2] - mode_biases[k][2]) / mode_sigmas[k][2]
                )
            )
            if s_e + s_n + s_v >= 1:
                removed_pass2.append(k)
        if removed_pass2:
            pass1_thresholds = thresholds
            unmonitored += mp.fsum(modes[k][2] for k in removed_pass2)
            for k in removed_pass2:
                statuses[k] = "RemovedInAllocation"
            thresholds, active_terms, east, north, hpl, vertical, conds, emt = evaluate_pass(
                statuses, unmonitored
            )
            for k in removed_pass2:
                thresholds[k] = pass1_thresholds[k]

    sigma_acc_e = mp.sqrt(mp.fsum(full[0, i] ** 2 * variance_a[i] for i in range(n)))
    sigma_acc_n = mp.sqrt(mp.fsum(full[1, i] ** 2 * variance_a[i] for i in range(n)))
    sigma_acc_h = mp.sqrt(sigma_acc_e**2 + sigma_acc_n**2)
    sigma_acc_v = mp.sqrt(mp.fsum(full[2, i] ** 2 * variance_a[i] for i in range(n)))

    out = {
        "sigma_acc_h_m": decimal(sigma_acc_h),
        "sigma_acc_v_m": decimal(sigma_acc_v),
        "emt_m": decimal(emt),
        "vpl_root_m": "inf" if vertical is None else decimal(vertical),
        "east_pl_root_m": "inf" if east is None else decimal(east),
        "north_pl_root_m": "inf" if north is None else decimal(north),
        "hpl_root_m": "inf" if hpl is None else decimal(hpl),
        "p_unmonitored": decimal(unmonitored),
        "p_fault": decimal(1 - modes[0][2]),
        "mode_count": len(modes),
        "monitorable_mode_count": sum(1 for m in gains if m is not None),
        "active_monitored_count": sum(1 for st in statuses if st == "Monitored"),
        "mode_statuses": statuses,
        "modes": [
            {
                "satellites": sorted(sats),
                "constellations": sorted(consts),
                "prior": decimal(prior),
                "monitorable": matrix is not None,
                "status": st,
            }
            for (sats, consts, prior), matrix, st in zip(modes, gains, statuses, strict=True)
        ],
        "sigma_int_enu_m": [
            [decimal(value) for value in mode_sigmas[k]]
            for k in range(len(modes))
            if gains[k] is not None
        ],
        "bias_enu_m": [
            [decimal(value) for value in mode_biases[k]]
            for k in range(len(modes))
            if gains[k] is not None
        ],
        "threshold_enu_m": [
            [decimal(value) for value in thresholds[k]]
            for k in range(len(modes))
            if gains[k] is not None
        ],
        "normal_condition_inf": float(normal_condition),
        "relative_risk_to_pl_m": [float(c) for c in conds],
        "design_bits": [[bits(value) for value in row] for row in design_rows],
        "elevation_bits": [bits(value) for value in case["elevation_rad"]],
        "sigma_i_bits": [bits(value) for value in sigma_i],
        "sigma_a_bits": [bits(value) for value in sigma_a],
    }
    return out


def extra_cases() -> list[dict]:
    """Additional worked-example and algorithm-coverage cases for the ADD matrix."""
    app_d_sys = [0] * 5 + [1] * 5
    app_d_prn = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    app_d_design = [
        row + [float(s == c) for c in range(2)] for row, s in zip(APP_D_G_ROWS, app_d_sys)
    ]
    app_d_el = [math.asin(-row[2]) for row in APP_D_G_ROWS]

    # 8-satellite single-constellation geometry with one high-elevation satellite
    # whose exclusion triggers Pass-2 double-counting removal (ADD v3.1 Eqs. 36-39).
    pass2_az_el = [
        (0.0, 12.0),
        (50.0, 13.0),
        (105.0, 11.0),
        (160.0, 12.5),
        (215.0, 11.5),
        (265.0, 13.0),
        (315.0, 12.0),
        (30.0, 82.0),
    ]

    # 12-satellite 3-constellation geometry where automatic order reaches order 3
    # (Milestone 3 Annex A Section A.III.7 Eq. 7 & Section A.VIII.2).
    auto_el = [math.radians(15.0 + 60.0 * ((0.61803 * i) % 1.0)) for i in range(12)]
    auto_local = [0.25 + 2.0 * math.exp(-math.degrees(v) / 15.0) for v in auto_el]

    return [
        {
            "name": "appendix_d_v3_1",
            "n_sat": 10,
            "n_const": 2,
            "system_index": app_d_sys,
            "prn": app_d_prn,
            "design_matrix": app_d_design,
            "elevation_rad": app_d_el,
            "cint_m2": APP_D_V3_1_CINT,
            "cacc_m2": APP_D_V3_1_CACC,
            "p_sat": 1e-5,
            "p_const": 1e-4,
            "bias_m": 0.5,
            "max_fault_order": 2,
            "p_threshold_unmonitored": 8e-8,
        },
        {
            "name": "appendix_d_v3_0",
            "n_sat": 10,
            "n_const": 2,
            "system_index": app_d_sys,
            "prn": app_d_prn,
            "design_matrix": app_d_design,
            "elevation_rad": app_d_el,
            "cint_m2": APP_D_V3_0_CINT,
            "cacc_m2": APP_D_V3_0_CACC,
            "p_sat": 1e-5,
            "p_const": 1e-4,
            "bias_m": 0.5,
            "max_fault_order": 2,
            "p_threshold_unmonitored": 8e-8,
        },
        {
            "name": "n08_c1_pass2_removal",
            "n_sat": 8,
            "n_const": 1,
            "system_index": [0] * 8,
            "prn": list(range(1, 9)),
            "azimuth_rad": [math.radians(az) for az, _ in pass2_az_el],
            "elevation_rad": [math.radians(el) for _, el in pass2_az_el],
            "cint_m2": [1.5] * 8,
            "cacc_m2": [1.0] * 8,
            "p_sat": 2e-8,
            "p_const": 0.0,
            "bias_m": 0.5,
            "max_fault_order": 1,
            "p_threshold_unmonitored": 1e-11,
        },
        {
            "name": "n12_c3_order3_automatic",
            "n_sat": 12,
            "n_const": 3,
            "elevation_rad": auto_el,
            "cint_m2": [0.75**2 + v for v in auto_local],
            "cacc_m2": [0.5**2 + v for v in auto_local],
            "p_sat": 3e-4,
            "p_const": 2e-3,
            "bias_m": 0.75,
            "max_fault_order": 2,
            "p_threshold_unmonitored": 8e-8,
            "include_automatic_order": True,
        },
        {
            "name": "n10_c2_rnp_horizontal_only",
            "n_sat": 10,
            "n_const": 2,
            "system_index": app_d_sys,
            "prn": app_d_prn,
            "design_matrix": app_d_design,
            "elevation_rad": app_d_el,
            "cint_m2": APP_D_V3_1_CINT,
            "cacc_m2": APP_D_V3_1_CACC,
            "p_sat": 1e-5,
            "p_const": 1e-4,
            "bias_m": 0.5,
            "max_fault_order": 2,
            "p_threshold_unmonitored": 4e-8,
            "phmi_vert": 0.0,
            "phmi_hor": 1e-7,
            "pfa_vert": 0.0,
            "pfa_hor": 5e-7,
        },
    ]


def build_document(existing_doc: dict) -> dict:
    # Keep the original 7 base matrix cases (dropping any previously generated extra cases before re-adding).
    base_names = {
        "n06_c1_nominal",
        "n12_c2_consolidation",
        "n10_c1_zero_probability",
        "n12_c2_low_prior",
        "n18_c3_milestone3",
        "n24_c2_varied",
        "n30_c3_low_prior",
    }
    cases = [c for c in existing_doc["cases"] if c["name"] in base_names]
    cases.extend(extra_cases())

    for case in cases:
        case["add_reference"] = solve_case(case, two_pass=False, automatic_order=False)
        case["two_pass_reference"] = solve_case(case, two_pass=True, automatic_order=False)
        if case.get("include_automatic_order"):
            case["automatic_reference"] = solve_case(case, two_pass=True, automatic_order=True)

    return {
        "provenance": {"add_reference": provenance()},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdout", action="store_true", help="Write JSON to stdout instead of PATH")
    args = parser.parse_args()

    existing = json.loads(PATH.read_text())
    document = build_document(existing)
    text = json.dumps(document, separators=(",", ":"), ensure_ascii=True) + "\n"
    if args.stdout:
        sys.stdout.write(text)
    else:
        PATH.write_text(text)


if __name__ == "__main__":
    main()
