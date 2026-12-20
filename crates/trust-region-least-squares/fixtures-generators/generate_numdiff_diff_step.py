#!/usr/bin/env python3
"""Generate SciPy dense two-point finite-difference fixtures with diff_step.

Evaluates polynomial residuals using only IEEE 754 binary64 arithmetic
(+, -, *, /) with SciPy's `_compute_absolute_step` and `approx_derivative`,
so the generated hex-bit values depend only on SciPy's `_numdiff` formulas and
not on BLAS, LAPACK, or libm.
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize._numdiff import (
    _adjust_scheme_to_bounds,
    _compute_absolute_step,
    approx_derivative,
)


F8 = np.dtype("f8")


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def bits_array(values) -> list[str]:
    return [f64_bits(v) for v in np.asarray(values, dtype=F8).ravel(order="C")]


def random_coeff(rng: random.Random, spread: float) -> float:
    return rng.uniform(-spread, spread)


def model_value(case, x):
    out = []
    n = case["n"]
    pairs = [(j, k) for j in range(n) for k in range(j + 1, n)]
    for i in range(case["m"]):
        acc = case["bias"][i]
        for j in range(n):
            acc += case["linear"][i][j] * x[j]
        for j in range(n):
            acc += case["quadratic"][i][j] * x[j] * x[j]
        for p, (j, k) in enumerate(pairs):
            acc += case["cross"][i][p] * (x[j] - 0.25 * x[k]) * (x[k] + 0.5)
        out.append(acc)
    return out


def make_cases():
    rng = random.Random(0x54_66)
    specs = [
        ("scalar_at_zero", [0.0], "scalar", 1e-6),
        ("scalar_neg_zero_and_unit", [-0.0, 1.0], "scalar", 1e-6),
        ("scalar_small_magnitude", [1e-9, -1e-9, 0.25], "scalar", 1e-6),
        ("scalar_zero_fallback", [0.0, 1e-9, -2.5, 100.0], "scalar", 0.0),
        ("scalar_underflow_fallback", [1e-9, -0.5, 1.0, 100.0], "scalar", 1e-20),
        ("scalar_negative_step", [0.0, 1e-6, -3.5, 1e4], "scalar", -1e-5),
        ("per_param_mixed_scales", [1e-9, -1e-9, 0.25, -0.25], "per_param", [1e-7, 1e-4, 1e-3, 1e-5]),
        ("per_param_with_fallbacks", [0.0, -0.0, 1.0, -1.0, 100.0], "per_param", [1e-5, 1e-6, 0.0, 1e-20, -1e-5]),
        ("per_param_wide_dynamic_range", [1e-12, -1e-6, 1.0, -1e4, 1e8], "per_param", [1e-8, 1e-5, 1e-7, 1e-6, 1e-9]),
        ("per_param_1d_small", [1e-10], "per_param", [1e-6]),
    ]

    cases = []
    for case_id, (name, x0, kind, rel_step) in enumerate(specs):
        n = len(x0)
        m = 1 + ((case_id * 2 + 1) % 5)
        pairs = n * (n - 1) // 2
        case = {
            "id": case_id,
            "name": name,
            "n": n,
            "m": m,
            "x0": list(x0),
            "bias": [random_coeff(rng, 3.0) for _ in range(m)],
            "linear": [[random_coeff(rng, 0.75) for _ in range(n)] for _ in range(m)],
            "quadratic": [[random_coeff(rng, 0.01) for _ in range(n)] for _ in range(m)],
            "cross": [[random_coeff(rng, 0.005) for _ in range(pairs)] for _ in range(m)],
        }

        x0_arr = np.asarray(case["x0"], dtype=F8)
        f0 = np.asarray(model_value(case, case["x0"]), dtype=F8)
        rel_arg = float(rel_step) if kind == "scalar" else np.asarray(rel_step, dtype=F8)
        calls = []

        def fun(x):
            calls.append([float(v) for v in x])
            return np.asarray(model_value(case, [float(v) for v in x]), dtype=F8)

        jac = approx_derivative(
            fun,
            x0_arr,
            method="2-point",
            rel_step=rel_arg,
            f0=f0,
            bounds=(-np.inf, np.inf),
        )
        jac2d = np.atleast_2d(jac)
        h = _compute_absolute_step(rel_arg, x0_arr, f0, "2-point")
        h_adjusted, use_one_sided = _adjust_scheme_to_bounds(
            x0_arr,
            h,
            1,
            "1-sided",
            np.full_like(x0_arr, -np.inf),
            np.full_like(x0_arr, np.inf),
        )

        entry = {
            "id": case_id,
            "name": name,
            "n": n,
            "m": m,
            "diff_step_kind": kind,
            "x0_bits": bits_array(case["x0"]),
            "bias_bits": bits_array(case["bias"]),
            "linear_bits": [bits_array(row) for row in case["linear"]],
            "quadratic_bits": [bits_array(row) for row in case["quadratic"]],
            "cross_bits": [bits_array(row) for row in case["cross"]],
            "f0_bits": bits_array(f0),
            "h_bits": bits_array(h_adjusted),
            "use_one_sided": [bool(v) for v in use_one_sided.tolist()],
            "evaluation_points_bits": [bits_array(point) for point in calls],
            "jacobian_bits": [bits_array(row) for row in jac2d],
        }
        if kind == "scalar":
            entry["diff_step_bits"] = f64_bits(rel_step)
        else:
            entry["diff_step_bits"] = bits_array(rel_step)
        cases.append(entry)

    return cases


def main() -> None:
    payload = {
        "schema": "trust-region-least-squares-numdiff-diff-step-v1",
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "cases": make_cases(),
    }
    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "numdiff_diff_step.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
