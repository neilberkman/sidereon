#!/usr/bin/env python3
"""Least-squares reference values from NumPy and SciPy.

Run through crates/trust-region-least-squares/fixtures-generators/run_netlib_reference.sh.
"""

import json
import sys
from importlib import import_module
from math import exp
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.optimize._numdiff import _compute_absolute_step

from statistics_arithmetic import bits

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "trust-region-least-squares" / "fixtures-generators")
)
from netlib_reference import reference_provenance, require_netlib


def vector(values):
    return [bits(x) for x in np.asarray(values).ravel()]


def trace():
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    y = np.array([3.0123, 2.2083, 1.6889, 1.3713, 1.0903, 0.9302, 0.8104, 0.6303])
    x0 = np.array([5.0, -2.0, 2.0])
    calls, states = [], []
    df = import_module("scipy.optimize._differentiable_functions")
    derivative = df.approx_derivative

    def residual(x):
        a, b, c = x
        f = np.array([a * exp(b * tk) + c - yk for tk, yk in zip(t, y)])
        calls.append({"x": vector(x), "residual": vector(f), "cost": bits(0.5 * f.dot(f))})
        return f

    def record_jacobian(fun, x, *args, **kwargs):
        begin = len(calls)
        result = derivative(fun, x, *args, **kwargs)
        jac = result[0]
        f = kwargs["f0"]
        h = _compute_absolute_step(None, x, f, "2-point")
        g = jac.T.dot(f)
        states.append({
            "x": vector(x),
            "residual": vector(f),
            "cost": bits(0.5 * f.dot(f)),
            "jacobian": vector(jac),
            "gradient": vector(g),
            "optimality": bits(np.linalg.norm(g, ord=np.inf)),
            "h": vector(h),
            "probes": calls[begin:],
        })
        return result

    df.approx_derivative = record_jacobian
    try:
        result = least_squares(residual, x0, method="trf", gtol=1e-10)
    finally:
        df.approx_derivative = derivative

    return {
        "t": vector(t),
        "y": vector(y),
        "x0": vector(x0),
        "states": states,
        "calls": calls,
        "result": {
            "x": vector(result.x),
            "residual": vector(result.fun),
            "jacobian": vector(result.jac),
            "cost": bits(result.cost),
            "optimality": bits(result.optimality),
            "njev": result.njev,
            "status": result.status,
        },
    }


def covariance_case(jac, residual, variance):
    def model(design, *params):
        return design @ params

    def derivative(design, *params):
        return design

    options = {
        "p0": np.zeros(jac.shape[1]),
        "jac": derivative,
        "method": "trf",
        "gtol": 1.0 + np.linalg.norm(jac.T @ residual, ord=np.inf),
    }
    _, inverse = curve_fit(model, jac, -residual, absolute_sigma=True, **options)
    _, fitted = curve_fit(model, jac, -residual, absolute_sigma=False, **options)
    return {
        "rows": jac.shape[0],
        "columns": jac.shape[1],
        "jacobian": vector(jac),
        "residual": vector(residual),
        "cost": bits(0.5 * residual.dot(residual)),
        "hessian_trace": bits(np.trace(jac.T @ jac)),
        "variance_scale": bits(variance),
        "inverse_normal": vector(inverse),
        "normal_covariance": vector(inverse * variance),
        "report_covariance": vector(fitted),
    }


def overflow_cases():
    # Powers of two keep the high-precision cost and covariance exact.
    with mp.workprec(2200):
        f = mp.matrix([mp.mpf(2)**512])
        jac = mp.matrix([[mp.mpf(2)**600, 0], [0, mp.mpf(2)**600], [0, 0]])
        scale = mp.mpf(2)**1000
        covariance = scale * (jac.T * jac)**-1
        small = mp.matrix([[1, 0], [0, mp.mpf(2)**-60], [0, 0]])
        report_jac = mp.matrix([[2], [0]])
        report_cost = (2 - mp.mpf(2)**-52) * mp.mpf(2)**1023
        return {
            "residual": vector(list(f)),
            "cost": bits(mp.fdot(f, f) / 2),
            "jacobian": vector([list(row) for row in jac.tolist()]),
            "variance_scale": bits(scale),
            "covariance": vector(covariance.tolist()),
            "small_singular_value": {
                "jacobian": vector(small.tolist()),
                "covariance": vector(((small.T * small)**-1).tolist()),
            },
            "large_report_cost": {
                "jacobian": vector(report_jac.tolist()),
                "cost": bits(report_cost),
                "covariance": vector((2 * report_cost * (report_jac.T * report_jac)**-1).tolist()),
            },
        }


def solve_cases():
    cases = {}
    for name, fun, x0 in [
        ("underdetermined", lambda x: np.array([x[0] + x[1] - 1.0, x[2] + x[1] + 0.5]),
         [0.0, 0.0, 0.0]),
        ("nonfinite_trial", lambda x: np.array([x[0] * x[0] - 0.5625 if x[0] < 0.8 else np.inf]),
         [0.25]),
        ("rank_deficient",
         lambda x: np.array([x[0] + x[1] - 1.0, 2.0 * (x[0] + x[1]) - 3.0, x[0] + x[1] + 0.5]),
         [0.0, 0.0]),
    ]:
        result = least_squares(fun, x0, method="trf", gtol=1e-10, max_nfev=300)
        cases[name] = {
            "x": vector(result.x), "residual": vector(result.fun),
            "jacobian": vector(result.jac), "cost": bits(result.cost),
            "optimality": bits(result.optimality), "njev": result.njev, "status": result.status,
        }
    return cases


def main():
    require_netlib()

    residual = np.array([0.1, -0.2, 0.15, 0.05, -0.1])
    linear = np.column_stack((np.ones(5), np.arange(5.0)))
    collinear = np.column_stack((np.ones(5), 1.0 + np.arange(5.0) * 0.01))
    rng = np.random.default_rng(20261202)
    dense = rng.standard_normal((13, 9))
    diagonal = np.diag([1.0] + [2.0**-27] * 8)
    document = {
        "trace": trace(),
        "covariance": [
            covariance_case(linear, residual, 0.085 / 3.0),
            covariance_case(collinear, residual, 2.5),
            covariance_case(dense, rng.standard_normal(13), -0.0),
        ],
        "overflow": overflow_cases(),
        "solve_cases": solve_cases(),
        "trace_reduction": {
            "jacobian": vector(diagonal),
            "hessian_trace": bits(np.trace(diagonal.T @ diagonal)),
        },
        "reference": {
            **reference_provenance(),
            "mpmath": mp.__version__,
        },
    }
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "lsq_trace.json"
    path.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
