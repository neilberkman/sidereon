#!/usr/bin/env python3
"""Evaluate the ADD v3.0 first-pass equations at 60 decimal digits."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import mpmath as mp
from scipy.optimize import brentq

from statistics_arithmetic import bits

PATH = Path(__file__).parents[1] / "tests/fixtures/araim_add_matrix.json"
mp.mp.dps = 60


def decimal(value):
    return mp.nstr(value, 60)


def provenance():
    return {
        "specification": "WG-C Reference ADD v3.0, Sections 4.6–4.9",
        "mpmath_version": mp.__version__,
        "decimal_digits": mp.mp.dps,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "statistics_arithmetic_sha256": hashlib.sha256(
            Path(__file__).with_name("statistics_arithmetic.py").read_bytes()).hexdigest(),
    }


def design(case):
    if "design_matrix" in case:
        return case["design_matrix"]
    rows = []
    for i, elevation in enumerate(case["elevation_rad"]):
        azimuth = math.radians(137.50776 * i)
        clocks = [float(i % case["n_const"] == system) for system in range(case["n_const"])]
        rows.append([
            -math.cos(elevation) * math.sin(azimuth),
            -math.cos(elevation) * math.cos(azimuth),
            -math.sin(elevation),
            *clocks,
        ])
    return rows


def enumerate_modes(case, systems):
    n, nc = case["n_sat"], case["n_const"]
    probabilities = [mp.mpf(case["p_sat"])] * n + [mp.mpf(case["p_const"])] * nc
    fault_free = mp.fprod(1 - probability for probability in probabilities)
    modes = [(set(), set(), fault_free)]
    remaining = 1 - fault_free
    limit = mp.mpf(case["p_threshold_unmonitored"])
    for order in range(1, case["max_fault_order"] + 1):
        candidates = []
        for selected in itertools.combinations(range(n + nc), order):
            if any(probabilities[i] == 0 for i in selected):
                continue
            prior = mp.fprod(sorted(p if i in selected else 1 - p
                                    for i, p in enumerate(probabilities)))
            satellites = {i for i in selected if i < n}
            constellations = {i - n for i in selected if i >= n}
            candidates.append((satellites, constellations, prior))
        candidates.sort(key=lambda mode: -mode[2])
        for candidate in candidates:
            if remaining <= limit:
                break
            remaining -= candidate[2]
            modes.append(candidate)

    # Eqs. (16) and (17) compare the combined mass of same-constellation
    # satellite events with the constellation-only prior.
    removed = set()
    for index, (satellites, constellations, prior) in enumerate(modes):
        if satellites or len(constellations) != 1:
            continue
        members = [j for j, (other_sats, other_consts, _) in enumerate(modes)
                   if other_sats and other_consts <= constellations
                   and {systems[i] for i in other_sats} <= constellations]
        mass = mp.fsum(modes[j][2] for j in members)
        if mass <= mp.mpf("0.01") * prior:
            modes[index] = (satellites, constellations, prior + mass)
            removed.update(members)
    return [mode for index, mode in enumerate(modes) if index not in removed], max(0, remaining)


def solve_case(case):
    n, nc = case["n_sat"], case["n_const"]
    systems = case.get("system_index", [i % nc for i in range(n)])
    design_rows = design(case)
    h = mp.matrix(design_rows)
    sigma_i = [math.sqrt(value) for value in case["cint_m2"]]
    sigma_a = [math.sqrt(value) for value in case["cacc_m2"]]
    variance_i = [mp.mpf(value)**2 for value in sigma_i]
    variance_a = [mp.mpf(value)**2 for value in sigma_a]
    bias = mp.mpf(case["bias_m"])
    phmi_v, phmi_h = map(mp.mpf, (9.8e-8, 2e-9))
    pfa_v, pfa_h = map(mp.mpf, (3.9e-6, 9e-8))
    modes, remaining = enumerate_modes(case, systems)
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
        normal_condition = max(normal_condition, mp.mnorm(normal, "inf") * mp.mnorm(inverse, "inf"))
        subset_gain = inverse * weighted_transpose
        result = mp.zeros(3, n)
        for column, i in enumerate(kept):
            result[:, i] = subset_gain[:3, column]
        return result

    gains = [gain(sats, consts) for sats, consts, _ in modes]
    observable = sum(value is not None for value in gains[1:])
    quantiles = [mp.sqrt(2) * mp.erfinv(1 - 2 * p)
                 for p in (pfa_h / (4 * observable), pfa_v / (2 * observable))] if observable else [0, 0]
    full = gains[0]
    terms = []
    unmonitored = remaining
    for (satellites, constellations, prior), matrix in zip(modes, gains, strict=True):
        if matrix is None:
            unmonitored += prior
            continue
        sigma = [mp.sqrt(mp.fsum(matrix[j, i]**2 * variance_i[i] for i in range(n)))
                 for j in range(3)]
        nominal = [bias * mp.fsum(abs(matrix[j, i]) for i in range(n)) for j in range(3)]
        threshold = [quantiles[j == 2] * mp.sqrt(mp.fsum(
            (matrix[j, i] - full[j, i])**2 * variance_a[i] for i in range(n))) for j in range(3)]
        terms.append((prior, sigma, nominal, threshold))

    scale = 1 - unmonitored / (phmi_v + phmi_h)

    def root(axis, target):
        def terms_at(value):
            for index, (prior, sigma, nominal, threshold) in enumerate(terms):
                offset = nominal[axis] + threshold[axis]
                argument = (value - offset) / sigma[axis]
                yield (2 if index == 0 else prior), argument, sigma[axis], index != 0

        def equation(value):
            return mp.fsum(prior * (1 if modified and argument <= 0
                                   else mp.erfc(argument / mp.sqrt(2)) / 2)
                           for prior, argument, _, modified in terms_at(value)) - target

        upper = 1.0
        while equation(upper) > 0:
            upper *= 2
        # The binary64 solve supplies a seed for the arbitrary-precision solve.
        seed = brentq(lambda value: float(equation(value)), 0, upper)
        value = mp.findroot(equation, mp.mpf(seed), solver="newton", verify=False)
        if abs(equation(value)) > mp.mpf("1e-55"):
            lower, upper = mp.mpf(0), mp.mpf(upper)
            for _ in range(220):
                middle = (lower + upper) / 2
                if equation(middle) > 0:
                    lower = middle
                else:
                    upper = middle
            value = upper
        density = mp.fsum(prior * mp.exp(-argument**2 / 2) / (mp.sqrt(2 * mp.pi) * sigma)
                          for prior, argument, sigma, modified in terms_at(value)
                          if not modified or argument > 0)
        return value, target / density

    east, east_condition = root(0, phmi_h * scale / 2)
    north, north_condition = root(1, phmi_h * scale / 2)
    vertical, vertical_condition = root(2, phmi_v * scale)
    emt = max(threshold[2] for prior, _, _, threshold in terms if prior >= mp.mpf(1e-5))
    sigma_acc_v = mp.sqrt(mp.fsum(full[2, i]**2 * variance_a[i] for i in range(n)))
    return {
        "sigma_acc_v_m": decimal(sigma_acc_v),
        "emt_m": decimal(emt),
        "vpl_root_m": decimal(vertical),
        "east_pl_root_m": decimal(east),
        "north_pl_root_m": decimal(north),
        "hpl_root_m": decimal(mp.sqrt(east**2 + north**2)),
        "p_unmonitored": decimal(unmonitored),
        "p_fault": decimal(1 - modes[0][2]),
        "mode_count": len(modes),
        "monitorable_mode_count": len(terms),
        "modes": [{"satellites": sorted(sats), "constellations": sorted(consts),
                   "prior": decimal(prior), "monitorable": matrix is not None}
                  for (sats, consts, prior), matrix in zip(modes, gains, strict=True)],
        "sigma_int_enu_m": [[decimal(value) for value in row] for _, row, _, _ in terms],
        "bias_enu_m": [[decimal(value) for value in row] for _, _, row, _ in terms],
        "threshold_enu_m": [[decimal(value) for value in row] for _, _, _, row in terms],
        "normal_condition_inf": float(normal_condition),
        "relative_risk_to_pl_m": list(map(float, (east_condition, north_condition, vertical_condition))),
        "design_bits": [[bits(value) for value in row] for row in design_rows],
        "elevation_bits": [bits(value) for value in case["elevation_rad"]],
        "sigma_i_bits": [bits(value) for value in sigma_i],
        "sigma_a_bits": [bits(value) for value in sigma_a],
    }


def main():
    document = json.loads(PATH.read_text())
    for case in document["cases"]:
        case["add_reference"] = solve_case(case)
    document["provenance"]["add_reference"] = provenance()
    PATH.write_text(json.dumps(document, separators=(",", ":"), ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
