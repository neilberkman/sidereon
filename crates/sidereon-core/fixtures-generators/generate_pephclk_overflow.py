#!/usr/bin/env python3
"""Enclosures of RTKLIB `pephclk`'s clock interpolant where binary64 overflows.

`pephclk` interpolates biases `c0`, `c1` at a query `t0 > 0` s after the first
sample and `t1 < 0` s after the second as `(c1*t0 - c0*t1) / (t0 - t1)`. That
value is `w0*c0 + w1*c1` with `w0 = -t1/(t0 - t1)` and `w1 = t0/(t0 - t1)` in
(0, 1) summing to one, so it is finite for finite biases, but `c1*t0`, `c0*t1` or
their difference can leave the binary64 range and make RTKLIB's result infinite
or NaN. RTKLIB has no finite answer there, so the cases below are checked against
the interpolant evaluated with mpmath, not against a reference implementation.

Every case has finite binary64 biases and times for which the binary64
expression, evaluated as RTKLIB writes it, is not finite (`rtklib_finite` is
false). The interpolant `E` is evaluated with 4,400-bit mpmath arithmetic, in
which the products and their difference are exact, and only the division
rounds. Each case records the binary64 interval that `[E - B, E + B]` rounds out
to, intersected with `[min(c0, c1), max(c0, c1)]`, which holds `E`, with

    B = 5 * 2**-53 * max(|c0|, |c1|).

Derivation of B, for the evaluation of the same expression on the biases scaled
by `2**-p` (`a = c * 2**-p`, `|a| < 4`) and the times scaled by `2**-q`
(`s = t * 2**-q`, `|s| < 4`), clamped to `[min(a0, a1), max(a0, a1)]` and scaled
back by `2**p`. With `u = 2**-53`, each operation rounds by a factor
`1 + d`, `|d| <= u`. Let `M = max(|a0|, |a1|)` and `S = |a1|*s0 + |a0|*|s1|`,
which is at most `M*(s0 - s1)`. The rounded numerator is
`(a1*s0 - a0*s1) + e` with `|e| <= (2u + u**2) * S`, the rounded denominator is
`(s0 - s1)*(1 + d4)` with no cancellation (`s0 > 0 > s1`), and the quotient
rounds once more, so with `E' = E * 2**-p`, `|E'| <= M`:

    |q - E'| <= |E'| * 2u/(1 - u) + (2u + u**2) * M * (1 + u)/(1 - u)
             <= 4.0000001 * u * M.

`E'` lies in the clamp interval, so clamping does not move `q` further from it,
and the scalings by powers of two are exact for normal results. A scaled bias or
time below `2**-1022` rounds absolutely by at most `2**-1075` in the scaled
domain, under `u * M` for the `M >= 2` the scaling gives. Five units of `u * M`
cover the whole.

usage: generate_pephclk_overflow.py <output.json>
"""

import json
import math
import random
import struct
import sys

import mpmath as mp

mp.mp.prec = 4400
U = mp.mpf(2) ** -53
MAX = sys.float_info.max


def bits(value):
    return struct.pack(">d", value).hex()


def rtklib_expression(c0, c1, t0, t1):
    """The binary64 value of `pephclk`'s expression; Python floats are binary64
    and overflow to infinity in multiplication and subtraction."""
    return (c1 * t0 - c0 * t1) / (t0 - t1)


def round_down(value):
    result = float(value)
    if mp.mpf(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


def round_up(value):
    result = float(value)
    if mp.mpf(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def case(name, c0, c1, t0, t1):
    assert all(math.isfinite(x) for x in (c0, c1, t0, t1))
    assert t0 > 0.0 > t1
    rtklib = rtklib_expression(c0, c1, t0, t1)
    assert not math.isfinite(rtklib), name
    exact = (mp.mpf(c1) * mp.mpf(t0) - mp.mpf(c0) * mp.mpf(t1)) / (
        mp.mpf(t0) - mp.mpf(t1)
    )
    bound = 5 * U * max(abs(mp.mpf(c0)), abs(mp.mpf(c1)))
    lower = max(round_down(exact - bound), min(c0, c1))
    upper = min(round_up(exact + bound), max(c0, c1))
    assert math.isfinite(lower) and math.isfinite(upper)
    return {
        "name": name,
        "c0": bits(c0),
        "c1": bits(c1),
        "t0": bits(t0),
        "t1": bits(t1),
        "rtklib_finite": False,
        "interpolant": mp.nstr(exact, 25),
        "lower": bits(lower),
        "upper": bits(upper),
    }


def named_cases():
    yield case("equal_1e308_mid_30s", 1e308, 1e308, 15.0, -15.0)
    yield case("opposite_1e308_mid_30s", -1e308, 1e308, 15.0, -15.0)
    yield case("equal_1e307_mid_one_day", 1e307, 1e307, 43200.0, -43200.0)
    yield case("equal_max_third_30s", MAX, MAX, 10.0, -20.0)
    yield case("opposite_max_off_centre", -MAX, MAX, 7.25, -22.75)
    yield case("negative_max_quarter", -MAX, -MAX / 3.0, 7.5, -22.5)
    yield case("tiny_then_huge", 1e-300, 1e308, 2.0, -28.0)
    yield case("huge_then_tiny", 1e308, -1e-300, 27.5, -2.5)
    yield case("subnormal_then_max", 5e-324, MAX, 2.0, -898.0)
    yield case("max_near_first_sample", MAX, -MAX, 2.0**-20, -(30.0 - 2.0**-20))
    yield case("max_near_second_sample", MAX, MAX / 2.0, 30.0 - 2.0**-20, -(2.0**-20))


def random_cases(count):
    rng = random.Random(20261208)
    spans = [1.0, 30.0, 300.0, 900.0, 3600.0, 86400.0]
    produced = 0
    while produced < count:
        span = rng.choice(spans)
        t0 = span * rng.randrange(1, 1024) / 1024.0
        t1 = t0 - span
        log_low = math.log2(MAX / span) - 1.0
        def bias():
            magnitude = 2.0 ** rng.uniform(log_low, 1023.999)
            magnitude = min(magnitude, MAX)
            return math.copysign(magnitude, rng.choice((-1.0, 1.0)))
        c0, c1 = bias(), bias()
        if math.isfinite(rtklib_expression(c0, c1, t0, t1)):
            continue
        yield case(f"random_{produced:03}", c0, c1, t0, t1)
        produced += 1


def main():
    output = sys.argv[1]
    cases = list(named_cases()) + list(random_cases(400))
    document = {
        "generator": "fixtures-generators/generate_pephclk_overflow.py",
        "mpmath_version": mp.__version__,
        "precision_bits": mp.mp.prec,
        "bound": "5 * 2**-53 * max(|c0|, |c1|)",
        "cases": cases,
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=0)
        handle.write("\n")


if __name__ == "__main__":
    main()
