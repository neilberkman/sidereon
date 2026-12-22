#!/usr/bin/env python3
"""Expected bits of every ARAIM output from an evaluation with 80 or more digits.

The equations are those of the EU-US Working Group C Reference Airborne Algorithm
Description Document, Version 3.1 (June 20, 2019): Eqs. (1)-(2), (8), (11)-(29),
(33)-(40) and (44). Every input double is taken as an exact number.

- Mode priors and unmonitored masses are exact fractions.
- Each subset is solved from its full normal matrix, clock columns included.
- The protection levels of the two-pass algorithms are the smallest doubles at
  which Eqs. (33)-(34) hold; HPL is the exact root of the sum of squares rounded
  up. The single pass and all other numbers are rounded to the nearest double.
- Two readings of the document: a satellite fault together with the fault of its
  own constellation belongs to the constellation mode in Eqs. (18)-(19), and in
  Eq. (37) a tail whose jump is the level counts with its limit from above, 1/2.
- A subset gives no position when the smallest eigenvalue of the unweighted
  scatter matrix of its lines of sight, centered per clock, is at most 2^-92.

The inputs are stored in the fixture itself, as the bits of every double, and this
program evaluates them again. To add a case, append its input fields to the list
of cases and run the program. The cases, by the beginning of their name:

- the entries of araim_add_matrix.json, which hold both published examples
- ordinary: one to four constellations at random places, sigmas from 0.6 to 4 m
- uneven: sigmas from 0.2 to 60 m and priors from 1e-12 to 1e-3
- small_budget: budgets from 1e-12 to 1e-80, with priors on their scale
- nearly_exhausted: a budget above the unmonitored probability by 1e-3 to 1e-15
- priors_near_target: the sum of the priors is a little below a target
- near_cone, on_cone, equal_elevation: without one satellite all others are close
  to one cone, or on it up to rounding
- on_jump: the level is the jump of a mode on both horizontal axes
- local_sigmas: the default local variance in place of effective sigmas
- one_satellite_clock, lone_satellite: a satellite alone on its clock
- far_sigmas, two_far_sigmas: satellites with integrity sigmas up to 1e12 m
- one_far_sigma: one integrity sigma of 1e5 or 1e6 m
- prior_fills_target, filled_target: one prior leaves 1e-9 to 1e-16 of a target
- exact_fill: the full priors take exactly a target, or all but a few units in
  the last place of it, or a little more
- small_clock: constellations with one to three satellites, whose modes have
  equal position solutions
- half_fill: half of one prior is exactly a target, so the level is just above
  the jump of its mode
- tiny_rest: the full priors leave about 1e-200 of a target, or exceed it by as
  much, or take it exactly only together with priors of 1e-106
- tiny_share: the budget exceeds the unmonitored probability by about 1e-200 of it
- mirrored, zero_separation: satellites in mirrored pairs, with equal jumps of
  different modes, and with a separation of exactly zero on one axis
- own_constellation: a constellation with and without the loss of one of its
  satellites
- small_priors: priors down to 1e-100, alone or next to usual ones
- tiny_tail: after the first pass the tails of a mode are 1/2 on two axes and
  far below 1e-155 on the third
- near_equal_jumps: jumps of different modes that differ by about 1e-170 or
  1e-200 of their value
- mirrored_uneven: satellites in mirrored pairs whose sigmas differ by up to 1e12
- range_ends: sigmas and biases at the ends of their accepted ranges
- smallest_components: line-of-sight components near the smallest doubles, so
  that jumps, or a sigma and the middle of two doubles, agree to over 1200 digits

Some levels lie closer to a jump than the digits show, and then the sum of the
tails in Eq. (37) can be 1 up to the last digit. Such cases are evaluated again
with four times as many digits, repeatedly if necessary. near_equal_jumps
starts with eight times as many, and smallest_components with 40 times.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import struct
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).parents[1] / "tests/fixtures/araim_exact_bits.json"
DIGITS = 80
# Times as many digits.
MORE_DIGITS = {"near_equal_jumps": 8, "smallest_components": 40}
# The order of the constellations in ties: GPS, GLONASS, Galileo, BeiDou.
SYSTEMS = "GREC"
BUDGETS = (
    "phmi_total",
    "phmi_vert",
    "phmi_hor",
    "pfa_vert",
    "pfa_hor",
    "p_threshold_unmonitored",
    "p_emt",
)


def bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def from_bits(text: str) -> float:
    return struct.unpack(">d", bytes.fromhex(text))[0]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class NeedsDigits(ArithmeticError):
    """A decision that these digits leave open."""


def mpf(value) -> mp.mpf:
    if isinstance(value, Fraction):
        return mp.mpf(value.numerator) / value.denominator
    return mp.mpf(value)


def tail(x):
    return mp.erfc(x / mp.sqrt(2)) / 2


def density(x):
    return mp.exp(-(x**2) / 2) / mp.sqrt(2 * mp.pi)


def exact(value) -> Fraction:
    """A finite mpmath number or a double as a fraction."""
    if isinstance(value, mp.mpf):
        sign, mantissa, exponent, _ = value._mpf_
        magnitude = Fraction(int(mantissa)) * Fraction(2) ** int(exponent)
        return -magnitude if sign else magnitude
    return Fraction(value)


def nearest(value) -> float:
    """The nearest double, ties to even (integer division rounds once)."""
    value = exact(value)
    return value.numerator / value.denominator


def round_up(value, strict: bool) -> float:
    """The smallest double not below `value`, or above it with `strict`."""
    result = math.nextafter(nearest(value), -math.inf)
    value = exact(value)
    while Fraction(result) < value or (strict and Fraction(result) == value):
        result = math.nextafter(result, math.inf)
    return result


def enumerate_modes(case, automatic: bool):
    satellites = case["satellites"]
    probability = {("sat", sat["id"]): sat["p_sat"] for sat in satellites}
    present = sorted({sat["id"][0] for sat in satellites}, key=SYSTEMS.index)
    for system in present:
        probability[("sys", system)] = case["p_const"][system]

    def identity(event):
        kind, name = event
        if kind == "sat":
            return (0, SYSTEMS.index(name[0]), int(name[1:]))
        return (1, SYSTEMS.index(name), 0)

    events = sorted(
        (event for event, p in probability.items() if p > 0),
        key=lambda event: (-probability[event], identity(event)),
    )
    p = [Fraction(probability[event]) for event in events]
    count = len(events)

    # Probability of exactly r simultaneous events.
    exactly = [Fraction(1)]
    for q in p:
        exactly = [
            (exactly[r] * (1 - q) if r < len(exactly) else 0)
            + (exactly[r - 1] * q if r > 0 else 0)
            for r in range(len(exactly) + 1)
        ]
    more_than = [sum(exactly[r + 1 :], Fraction(0)) for r in range(count + 1)]

    limit = Fraction(case["allocation"]["p_threshold_unmonitored"])
    remaining = more_than[0]
    modes = [{"events": (), "prior": exactly[0]}]
    if automatic:
        max_order = next((r for r in range(count) if more_than[r] <= limit), count)
    else:
        max_order = min(case["allocation"]["max_fault_order"], count)

    no_event = exactly[0]
    odds = [q / (1 - q) for q in p]
    for order in range(1, max_order + 1):
        if remaining <= limit:
            break
        combinations = []
        for chosen in itertools.combinations(range(count), order):
            prior = no_event
            for index in chosen:
                prior *= odds[index]
            combinations.append((-prior, chosen))
        combinations.sort()
        for negative_prior, chosen in combinations:
            if remaining <= limit:
                break
            remaining += negative_prior
            modes.append(
                {"events": tuple(events[index] for index in chosen), "prior": -negative_prior}
            )

    # Eqs. (18)-(19).
    removed = set()
    for index, mode in enumerate(modes):
        if len(mode["events"]) != 1 or mode["events"][0][0] != "sys":
            continue
        system = mode["events"][0][1]
        members = [
            other
            for other, candidate in enumerate(modes)
            if other not in removed
            and any(kind == "sat" for kind, _ in candidate["events"])
            and all(name[0] == system for _, name in candidate["events"])
        ]
        mass = sum((modes[other]["prior"] for other in members), Fraction(0))
        if members and 100 * mass <= mode["prior"]:
            mode["prior"] += mass
            removed.update(members)
    return [mode for index, mode in enumerate(modes) if index not in removed], remaining


def clock_of(case, sat) -> str:
    system = sat["id"][0]
    if system in case["clocks"]:
        return system
    raise ValueError(f"no clock for {sat['id']}")


def has_position(case, kept) -> bool:
    clocks = {clock_of(case, sat) for sat in kept}
    if len(kept) < 3 + len(clocks):
        return False
    scatter = mp.zeros(3, 3)
    for clock in clocks:
        rows = [[mp.mpf(v) for v in s["los"]] for s in kept if clock_of(case, s) == clock]
        mean = [mp.fsum(row[axis] for row in rows) / len(rows) for axis in range(3)]
        for row in rows:
            deviation = [row[axis] - mean[axis] for axis in range(3)]
            for i in range(3):
                for j in range(3):
                    scatter[i, j] += deviation[i] * deviation[j]
    smallest = min(mp.eigsy(scatter, eigvals_only=True))
    return smallest > mp.mpf(2) ** -92


def solve_subset(case, rows, kept_ids):
    """Gain of the kept rows and the diagonal of the ENU covariance."""
    kept = [row for row in rows if row["id"] in kept_ids]
    clocks = sorted({row["clock"] for row in kept})
    size = 3 + len(clocks)
    design = mp.zeros(len(kept), size)
    for i, row in enumerate(kept):
        for axis in range(3):
            design[i, axis] = row["enu"][axis]
        design[i, 3 + clocks.index(row["clock"])] = 1
    weighted = design.copy()
    for i, row in enumerate(kept):
        for j in range(size):
            weighted[i, j] /= row["variance_int"]
    covariance = (design.T * weighted) ** -1
    gain = covariance * weighted.T
    gains = {row["id"]: [gain[axis, i] for axis in range(3)] for i, row in enumerate(kept)}
    for row in kept:
        # A satellite alone on its clock has no part in the position.
        if sum(other["clock"] == row["clock"] for other in kept) == 1:
            assert all(abs(g) < mp.mpf(10) ** (-mp.mp.dps // 2) for g in gains[row["id"]])
            gains[row["id"]] = [mp.mpf(0)] * 3
    return gains, [covariance[axis, axis] for axis in range(3)]


def solve_level(terms, target):
    """The infimum of the levels at which the risk is at most the target.

    `terms` holds (weight, sigma, offset, mode); a mode of None is a plain Q. The
    weights and the target are fractions. The second result is the set of modes
    whose jump is the level, the third that of modes whose jump the digits do not
    separate from a level above it. Offsets that agree to all but the last 20
    digits are equal.
    """

    def same(a, b):
        return abs(a - b) <= mp.mpf(10) ** (20 - mp.mp.dps) * abs(b)

    def is_above_target(y, limit_from_above):
        """Whether the risk at `y`, or just above it, is above the target. The
        normal tails are never zero, so they are above a rest of zero."""
        rest = target
        tails = []
        for weight, sigma, offset, mode in terms:
            if mode is not None and same(y, offset):
                rest -= weight / 2 if limit_from_above else weight
            elif mode is not None and y < offset:
                rest -= weight
            else:
                tails.append(mpf(weight) * tail((y - offset) / sigma))
        return rest <= 0 or mp.fsum(tails) > mpf(rest)

    jumps = sorted({offset for _, _, offset, mode in terms if mode is not None})
    # The last jump that the level is not below.
    low, high = None, None
    first, last = 0, len(jumps)
    while first < last:
        middle = (first + last) // 2
        if is_above_target(jumps[middle], True):
            low = jumps[middle]
            first = middle + 1
        else:
            high = jumps[middle]
            last = middle
    if high is not None and is_above_target(high, False):
        members = {m for _, _, offset, m in terms if m is not None and same(offset, high)}
        return high, members, set()
    below = low

    # What the modes that count 1 between the two jumps leave of the target.
    is_full = [
        mode is not None and (below is None or (offset > below and not same(offset, below)))
        for _, _, offset, mode in terms
    ]
    tails = [term for term, full in zip(terms, is_full) if not full]
    rest = mpf(target - sum(term[0] for term, full in zip(terms, is_full) if full))
    tails = [(mpf(weight), sigma, offset, mode) for weight, sigma, offset, mode in tails]

    def smooth(y):
        """ln(tails / rest) and its derivative between the two jumps."""
        total, slope = mp.mpf(0), mp.mpf(0)
        for weight, sigma, offset, _ in tails:
            x = (y - offset) / sigma
            total += weight * tail(x)
            slope -= weight * density(x) / sigma
        return mp.log(total / rest), slope / total

    if low is None:
        low = mp.mpf(0)
    if high is None:
        step = max(sigma for _, sigma, _, _ in terms)
        high = max(offset for _, _, offset, _ in terms) + step
        while smooth(high)[0] > 0:
            step *= 2
            high += step
    y = (low + high) / 2
    accuracy = mp.mpf(10) ** (12 - mp.mp.dps)
    for _ in range(2000):
        value, slope = smooth(y)
        if value > 0:
            low = y
        else:
            high = y
        step = -value / slope if slope != 0 else mp.inf
        if abs(step) <= accuracy * abs(y):
            level = y + step
            return level, set(), {m for _, _, offset, m in tails if m is not None and same(offset, level)}
        y = y + step if low < y + step < high else (low + high) / 2
    raise ArithmeticError("no convergence")


def quantile(p):
    return solve_level([(Fraction(1), mp.mpf(1), mp.mpf(0), None)], p)[0]


def evaluate(case, algorithm: str):
    """The results of one algorithm."""
    allocation = case["allocation"]
    modes, unenumerated = enumerate_modes(case, algorithm == "automatic")
    lat, lon = (mp.mpf(value) for value in case["receiver"])
    axes = [
        [-mp.sin(lon), mp.cos(lon), mp.mpf(0)],
        [-mp.sin(lat) * mp.cos(lon), -mp.sin(lat) * mp.sin(lon), mp.cos(lat)],
        [mp.cos(lat) * mp.cos(lon), mp.cos(lat) * mp.sin(lon), mp.sin(lat)],
    ]
    rows = []
    for sat in case["satellites"]:
        if sat["sigma_int"] is None:
            local = mp.mpf(0.3) ** 2 + (mp.mpf(0.3) / mp.sin(mp.mpf(sat["elevation"]))) ** 2
            variances = [mp.mpf(sat[key]) ** 2 + local for key in ("ura", "ure")]
        else:
            variances = [mp.mpf(sat[key]) ** 2 for key in ("sigma_int", "sigma_acc")]
        rows.append(
            {
                "id": sat["id"],
                "clock": clock_of(case, sat),
                "los": sat["los"],
                "enu": [-mp.fsum(a * mp.mpf(e) for a, e in zip(axis, sat["los"])) for axis in axes],
                "variance_int": variances[0],
                "variance_acc": variances[1],
                "b_nom": mp.mpf(sat["b_nom"]),
            }
        )
    if not has_position(case, case["satellites"]):
        return {"error": "InsufficientGeometry"}

    unmonitored = unenumerated
    full_gain = None
    metrics = []
    for mode in modes:
        kept = {
            sat["id"]
            for sat in case["satellites"]
            if ("sat", sat["id"]) not in mode["events"] and ("sys", sat["id"][0]) not in mode["events"]
        }
        if not has_position(case, [sat for sat in case["satellites"] if sat["id"] in kept]):
            unmonitored += mode["prior"]
            metrics.append(None)
            continue
        gain, variances = solve_subset(case, rows, kept)
        if full_gain is None:
            full_gain = gain
        zero = [mp.mpf(0)] * 3
        # Whether the mode only removes satellites without a part in the
        # position: those of clocks whose satellites have one line of sight.
        same_position = all(
            row["id"] in kept
            or all(other["los"] == row["los"] for other in rows if other["clock"] == row["clock"])
            for row in rows
        )
        metrics.append(
            {
                "sigma": [mp.sqrt(value) for value in variances],
                "bias": [
                    mp.fsum(abs(gain[row["id"]][axis]) * row["b_nom"] for row in rows if row["id"] in kept)
                    for axis in range(3)
                ],
                "sigma_ss": [
                    mp.sqrt(
                        mp.fsum(
                            (gain.get(row["id"], zero)[axis] - full_gain[row["id"]][axis]) ** 2
                            * row["variance_acc"]
                            for row in rows
                        )
                    )
                    for axis in range(3)
                ],
            }
        )
        # A separation of zero shows as a residue of the last digits. A satellite
        # with the largest accepted sigma still gives one above 1e-31 sigma.
        separations = metrics[-1]["sigma_ss"]
        for axis, sigma in enumerate(metrics[-1]["sigma"]):
            if separations[axis] < mp.mpf(10) ** (-mp.mp.dps // 2) * sigma:
                separations[axis] = mp.mpf(0)
        assert not same_position or not any(separations), case["name"]

    budget = Fraction(allocation["phmi_vert"]) + Fraction(allocation["phmi_hor"])
    active = [allocation["phmi_hor"] > 0] * 2 + [allocation["phmi_vert"] > 0]

    def one_pass(monitored, unmonitored):
        factors = [mp.mpf(0)] * 3
        if monitored:
            count = len(monitored)
            if active[0]:
                factors[0] = factors[1] = quantile(Fraction(allocation["pfa_hor"]) / (4 * count))
            if active[2]:
                factors[2] = quantile(Fraction(allocation["pfa_vert"]) / (2 * count))
        thresholds = {
            k: [factor * s for factor, s in zip(factors, metrics[k]["sigma_ss"])] for k in monitored
        }
        share = 1 - unmonitored / budget
        if share <= 0:
            return thresholds, None
        levels = []
        for axis in range(3):
            if not active[axis]:
                levels.append(None)
                continue
            phmi = Fraction(allocation["phmi_vert"]) if axis == 2 else Fraction(allocation["phmi_hor"]) / 2
            terms = [(Fraction(2), metrics[0]["sigma"][axis], metrics[0]["bias"][axis], None)]
            terms += [
                (
                    modes[k]["prior"],
                    metrics[k]["sigma"][axis],
                    thresholds[k][axis] + metrics[k]["bias"][axis],
                    k,
                )
                for k in monitored
            ]
            levels.append(solve_level(terms, phmi * share))
        return thresholds, levels

    monitored = [k for k in range(1, len(modes)) if metrics[k] is not None]
    thresholds, levels = one_pass(monitored, unmonitored)
    removed = set()
    if algorithm != "first_pass" and levels is not None:
        for k in monitored:
            total = mp.mpf(0)
            is_less = False
            for axis, level in enumerate(levels):
                if level is None:
                    continue
                value, at_jump, above_jump = level
                x = (value - thresholds[k][axis] - metrics[k]["bias"][axis]) / metrics[k]["sigma"][axis]
                if k in at_jump or k in above_jump:
                    total += mp.mpf(1) / 2
                    is_less |= k in above_jump
                else:
                    total += 1 if x <= 0 else tail(x)
            # With two halves the third tail is what counts, however small.
            if abs(total - 1) < mp.mpf(10) ** (30 - mp.mp.dps) and (is_less or total != 1):
                raise NeedsDigits(case["name"])
            if total >= 1:
                removed.add(k)
        if removed:
            monitored = [k for k in monitored if k not in removed]
            unmonitored += sum(modes[k]["prior"] for k in removed)
            second, levels = one_pass(monitored, unmonitored)
            thresholds.update(second)

    if levels is None:
        hpl = vpl = math.inf
    else:
        up = algorithm != "first_pass"
        hpl = vpl = math.inf
        if active[0]:
            east, north = levels[:2]
            value = mp.sqrt(east[0] ** 2 + north[0] ** 2)
            strict = any(east[1:] + north[1:])
            hpl = round_up(value, strict) if up else nearest(value)
        if active[2]:
            value, at_jump, above_jump = levels[2]
            vpl = round_up(value, bool(at_jump or above_jump)) if up else nearest(value)

    accuracy = [
        mp.fsum(full_gain[row["id"]][axis] ** 2 * row["variance_acc"] for row in rows)
        for axis in range(3)
    ]
    emt = max(
        [thresholds[k][2] for k in monitored if modes[k]["prior"] >= Fraction(allocation["p_emt"])],
        default=mp.mpf(0),
    )
    values = [
        hpl,
        vpl,
        nearest(emt),
        nearest(mp.sqrt(accuracy[0] + accuracy[1])),
        nearest(mp.sqrt(accuracy[2])),
        nearest(unmonitored),
    ]
    lines, statuses = [], ""
    for k, mode in enumerate(modes):
        systems = sorted((name for kind, name in mode["events"] if kind == "sys"), key=SYSTEMS.index)
        excluded = {name for kind, name in mode["events"] if kind == "sat"}
        excluded |= {s["id"] for s in case["satellites"] if s["id"][0] in systems[1:]}
        names = ",".join(sorted(excluded, key=lambda s: (SYSTEMS.index(s[0]), int(s[1:])))) or "-"
        if metrics[k] is None:
            numbers = [math.inf] * 9
            statuses += "U"
        else:
            threshold = thresholds.get(k, [mp.mpf(0)] * 3)
            numbers = [nearest(v) for v in metrics[k]["sigma"] + metrics[k]["bias"] + threshold]
            statuses += "R" if k in removed else "M"
        numbers.insert(0, nearest(mode["prior"]))
        lines.append(f"{names} {systems[0] if systems else '-'} " + "".join(map(bits, numbers)))
    return {
        "available": levels is not None,
        "values": "".join(map(bits, values)),
        "statuses": statuses,
        "modes": lines,
    }


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


INPUTS = ("name", "receiver", "clocks", "p_const", "allocation", "max_fault_order", "satellites")
SATELLITE = ("elevation", "sigma_int", "sigma_acc", "ura", "ure", "b_nom", "p_sat")


def decode(entry):
    """A case from its input fields in the fixture."""

    def numbers(text):
        return [None if value == "-" else from_bits(value) for value in text.split()]

    satellites = []
    for line in entry["satellites"]:
        name, values = line.split(" ", 1)
        values = numbers(values)
        satellites.append({"id": name, "los": values[:3], **dict(zip(SATELLITE, values[3:]))})
    priors = (item.split(":") for item in entry["p_const"].split())
    return {
        "name": entry["name"],
        "receiver": numbers(entry["receiver"]),
        "clocks": list(entry["clocks"]),
        "p_const": {system: from_bits(prior) for system, prior in priors},
        "allocation": {
            **dict(zip(BUDGETS, numbers(entry["allocation"]))),
            "max_fault_order": entry["max_fault_order"],
        },
        "satellites": satellites,
    }


def solve(entry, digits=DIGITS):
    """The input fields of a case and the results of the three algorithms."""
    case = decode(entry)
    digits *= MORE_DIGITS.get(entry["name"].rsplit("_", 1)[0], 1)
    while True:
        try:
            return solve_with(entry, case, digits)
        except NeedsDigits:
            digits *= 4
            if digits > 6000:
                raise


def solve_with(entry, case, digits):
    mp.mp.dps = digits
    # The levels of a nearly exhausted budget and of a nearly singular subset
    # lose digits; half as many digits again must not change a bit.
    results = {name: evaluate(case, name) for name in ("first_pass", "conservative", "automatic")}
    mp.mp.dps = digits + digits // 2
    again = {name: evaluate(case, name) for name in results}
    assert again == results, case["name"]
    if results["automatic"] == results["conservative"]:
        results["automatic"] = "conservative"
    if results["conservative"] == results["first_pass"]:
        results["conservative"] = "first_pass"
    return {**{key: entry[key] for key in INPUTS}, **results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdout", action="store_true", help="write to stdout, not to the fixture")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()

    entries = json.loads(OUT.read_text())["cases"]
    names = [entry["name"] for entry in entries]
    assert len(set(names)) == len(names)
    with Pool(args.jobs) as pool:
        cases = pool.map(solve, entries, chunksize=1)

    document = {
        "provenance": {
            "specification": (
                "EU-US WG-C Reference ADD v3.1 (June 20, 2019), Eqs. (1)-(2), (8), "
                "(11)-(29), (33)-(40), (44)"
            ),
            "mpmath_version": mp.__version__,
            "decimal_digits": [DIGITS, DIGITS + DIGITS // 2],
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "cases": cases,
    }
    text = json.dumps(document, indent=0, separators=(",", ":"), ensure_ascii=True) + "\n"
    if args.stdout:
        sys.stdout.write(text)
    else:
        OUT.write_text(text)


if __name__ == "__main__":
    main()
