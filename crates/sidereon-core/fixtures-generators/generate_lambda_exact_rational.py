#!/usr/bin/env python3
"""Exact-rational reference residuals for LAMBDA recovery with non-power-of-two pivots.

Each case defines a positive-definite covariance matrix Q = L^T D L in binary64
and a float ambiguity vector a where the LAMBDA search runs on the exact
recovery path. Exact quadratic residuals (a - x)^T Q^-1 (a - x) are evaluated
with fractions.Fraction, and expected scores are the nearest binary64 values
(ties to even) produced by float(Fraction).
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import sys


FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/lambda_exact_rational.json"


def bits(value):
    return struct.pack(">d", value).hex()


def ltdl_f64(l_mat, d_vec):
    n = len(d_vec)
    q_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            acc = 0.0
            for k in range(n):
                acc += l_mat[k][i] * d_vec[k] * l_mat[k][j]
            q_mat[i][j] = acc
    return q_mat


def lam_ld_f64(q_mat):
    n = len(q_mat)
    a = [row[:] for row in q_mat]
    l_mat = [[0.0] * n for _ in range(n)]
    d_vec = [0.0] * n
    for i in range(n - 1, -1, -1):
        d_vec[i] = a[i][i]
        ai = math.sqrt(d_vec[i])
        for j in range(i + 1):
            l_mat[i][j] = a[i][j] / ai
        for j in range(i):
            for k in range(j + 1):
                a[j][k] -= l_mat[i][k] * l_mat[i][j]
        for j in range(i + 1):
            l_mat[i][j] /= l_mat[i][i]
    return l_mat, d_vec


def invert_exact(mat):
    n = len(mat)
    aug = [
        [Fraction(v) for v in row] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i, row in enumerate(mat)
    ]
    for col in range(n):
        pivot_row = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        aug[col] = [v / pivot for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def quadratic_residual(a_vec, x_vec, q_inv):
    delta = [Fraction(a) - Fraction(x) for a, x in zip(a_vec, x_vec, strict=True)]
    total = Fraction(0)
    for i, di in enumerate(delta):
        for j, dj in enumerate(delta):
            total += di * q_inv[i][j] * dj
    return total


def ltdl_residual(a_vec, x_vec, l_mat, d_vec):
    """Exact rational (a - x)^T (L^T D L)^-1 (a - x) via back-substitution L^T u = a - x."""
    delta = [Fraction(a) - Fraction(x) for a, x in zip(a_vec, x_vec, strict=True)]
    n = len(d_vec)
    u = [Fraction(0)] * n
    for k in range(n - 1, -1, -1):
        val = delta[k]
        for i in range(k + 1, n):
            val -= Fraction(l_mat[i][k]) * u[i]
        u[k] = val
    return sum((u[k] * u[k]) / Fraction(d_vec[k]) for k in range(n))


def integer_ratio(best, second):
    if best == 0.0 and second > 0.0:
        return sys.float_info.max
    if best == 0.0:
        return 0.0
    ratio = second / best
    if math.isinf(ratio) and math.isfinite(second):
        return math.copysign(sys.float_info.max, ratio)
    return ratio


def frac_str(value):
    return f"{value.numerator}/{value.denominator}"


def build_case(name, a_vec, l_mat, d_vec, expected_fixed, runner_up_fixed, wrong_branch, allow_tie=False):
    q_mat = ltdl_f64(l_mat, d_vec)
    l_rec, d_rec = lam_ld_f64(q_mat)
    assert l_rec == l_mat, f"{name}: L not recovered identically by LtDL"
    assert d_rec == d_vec, f"{name}: D not recovered identically by LtDL"

    q_inv = invert_exact(q_mat)
    best_q = quadratic_residual(a_vec, expected_fixed, q_inv)
    second_q = quadratic_residual(a_vec, runner_up_fixed, q_inv)
    best_ld = ltdl_residual(a_vec, expected_fixed, l_rec, d_rec)
    second_ld = ltdl_residual(a_vec, runner_up_fixed, l_rec, d_rec)

    if allow_tie:
        assert best_ld == second_ld, (name, best_ld, second_ld)
        assert best_q == second_q, (name, best_q, second_q)
    else:
        assert best_ld < second_ld, (name, best_ld, second_ld)
        assert best_q < second_q, (name, best_q, second_q)

    best_f64 = float(best_ld)
    second_f64 = float(second_ld)
    assert best_f64 == float(best_q), (name, bits(best_f64), bits(float(best_q)))
    assert second_f64 == float(second_q), (name, bits(second_f64), bits(float(second_q)))
    ratio_f64 = integer_ratio(best_f64, second_f64)

    record = {
        "name": name,
        "a_bits": [bits(v) for v in a_vec],
        "Q_bits": [[bits(v) for v in row] for row in q_mat],
        "expected_fixed": expected_fixed,
        "runner_up_fixed": runner_up_fixed,
        "exact_q_inv_best_residual": frac_str(best_q),
        "exact_q_inv_second_residual": frac_str(second_q),
        "exact_ld_best_residual": frac_str(best_ld),
        "exact_ld_second_residual": frac_str(second_ld),
        "best_score_bits": bits(best_f64),
        "second_best_score_bits": bits(second_f64),
        "ratio_bits": bits(ratio_f64),
        "exact_tie": allow_tie,
    }
    if wrong_branch is not None:
        wrong_q = quadratic_residual(a_vec, wrong_branch, q_inv)
        wrong_ld = ltdl_residual(a_vec, wrong_branch, l_rec, d_rec)
        assert best_q < wrong_q and best_ld < wrong_ld, (name, best_ld, wrong_ld)
        record["suboptimal_branch"] = wrong_branch
        record["exact_ld_suboptimal_gap"] = frac_str(wrong_ld - best_ld)
    return record


def main():
    cases = [
        build_case(
            name="non_power_of_two_3d_sub_unit",
            a_vec=[35.0 / 128.0, 137.0 / 512.0, 29.0 / 64.0],
            l_mat=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [float(2**32) - 0.5, -0.375, 1.0],
            ],
            d_vec=[1.0, 50.0 * 2.0**-120, 25.0 * 2.0**-120],
            expected_fixed=[2_348_810_240, 0, 1],
            runner_up_fixed=[-1_946_157_056, 0, 0],
            wrong_branch=[-1_946_157_056, 0, 0],
        ),
        build_case(
            name="non_power_of_two_4d_large_gap",
            a_vec=[float(2**53), 35.0 / 128.0, 137.0 / 512.0, 29.0 / 64.0],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -0.5, -0.375, 1.0],
            ],
            d_vec=[2.0, 2.0**-20, 50.0 * 2.0**-160, 25.0 * 2.0**-160],
            expected_fixed=[9_007_199_254_740_992, 0, 0, 1],
            runner_up_fixed=[9_007_199_254_740_991, 0, 0, 1],
            wrong_branch=[9_007_199_254_740_992, 0, 0, 0],
        ),
        build_case(
            name="non_power_of_two_4d_exact_tie",
            a_vec=[float(2**53), 35.0 / 128.0 + 0.25, 137.0 / 512.0, 29.0 / 64.0],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -0.5, -0.375, 1.0],
            ],
            d_vec=[2.0, 2.0**-140, 50.0 * 2.0**-160, 25.0 * 2.0**-160],
            expected_fixed=[9_007_199_254_740_992, 1, 0, 0],
            runner_up_fixed=[9_007_199_254_740_992, 0, 0, 1],
            wrong_branch=None,
            allow_tie=True,
        ),
        build_case(
            name="non_power_of_two_4d_thousand_bit_gap",
            a_vec=[float(2**53), 35.0 / 128.0, 137.0 / 512.0, 29.0 / 64.0],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -0.5, -0.375, 1.0],
            ],
            d_vec=[2.0, 2.0**500, 50.0 * 2.0**-500, 25.0 * 2.0**-500],
            expected_fixed=[9_007_199_254_740_992, 0, 0, 1],
            runner_up_fixed=[9_007_199_254_740_992, 0, 0, 0],
            wrong_branch=[9_007_199_254_740_992, 0, 0, 0],
        ),
        build_case(
            name="non_power_of_two_4d_sub_subnormal_gap",
            a_vec=[float(2**53), 35.0 / 128.0 + 2.0**-30, 137.0 / 512.0, 29.0 / 64.0],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -0.5, -0.375, 1.0],
            ],
            d_vec=[2.0, 2.0**1020, 50.0 * 2.0**-900, 25.0 * 2.0**-900],
            expected_fixed=[9_007_199_254_740_992, 0, 0, 1],
            runner_up_fixed=[9_007_199_254_740_992, 1, 0, 0],
            wrong_branch=[9_007_199_254_740_992, 1, 0, 0],
        ),
        build_case(
            name="non_power_of_two_correlated_distinct_scores",
            a_vec=[float(2**53), 0.25, 0.4375],
            l_mat=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -0.5, 1.0],
            ],
            d_vec=[16.0, 12.0, 9.0],
            expected_fixed=[9_007_199_254_740_992, 0, 1],
            runner_up_fixed=[9_007_199_254_740_992, 0, 0],
            wrong_branch=[9_007_199_254_740_992, 0, 0],
        ),
        build_case(
            name="non_power_of_two_exact_midpoint_even",
            a_vec=[float(2**53), 2.0**-26, 0.25, 0.25],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            d_vec=[16.0, 2.0, 0.1875, 0.09375],
            expected_fixed=[9_007_199_254_740_992, 0, 0, 0],
            runner_up_fixed=[9_007_199_254_740_991, 0, 0, 0],
            wrong_branch=None,
            allow_tie=False,
        ),
        build_case(
            name="non_power_of_two_above_midpoint_up",
            a_vec=[float(2**53), 2.0**-60, 2.0**-26, 0.25, 0.25],
            l_mat=[
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            d_vec=[16.0, 1.0, 2.0, 0.1875, 0.09375],
            expected_fixed=[9_007_199_254_740_992, 0, 0, 0, 0],
            runner_up_fixed=[9_007_199_254_740_991, 0, 0, 0, 0],
            wrong_branch=None,
            allow_tie=False,
        ),
    ]

    output = {
        "schema": "sidereon-core/lambda_exact_rational.v1",
        "provenance": {
            "reference": "fractions.Fraction exact rational; float() nearest binary64 ties to even",
            "python": sys.version.split()[0],
            "cases": (
                "Non-power-of-two pivots across widely separated residual tiers: "
                "3D sub-unit float vector, 4D large residual gap, exact rational tie "
                "across distinct repeating denominators, thousand-bit tier separation, "
                "sub-subnormal lower-tier residual, correlated distinct scores, and "
                "binary64 midpoint conversion from repeating sums."
            ),
        },
        "cases": cases,
    }
    FIXTURE.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
