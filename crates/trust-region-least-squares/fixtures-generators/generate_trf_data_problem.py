#!/usr/bin/env python3
"""SciPy trust-region reflective least-squares reference cases.

Run through run_netlib_reference.sh.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
from pathlib import Path

import mpmath as mp
import numpy as np

from netlib_reference import reference_provenance, require_netlib


F8 = np.dtype("f8")
SEED = 20260629
LOSSES = ["linear", "soft_l1", "huber", "cauchy", "arctan"]
portable_exp = np.frompyfunc(math.exp, 1, 1)


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def bits_flat(values) -> list[str]:
    return [f64_bits(v) for v in np.asarray(values, dtype=F8).ravel(order="C")]


def linear_residual(a, b, m, n, x):
    terms = np.column_stack((np.zeros(m), a.reshape(m, n) * x))
    return np.add.accumulate(terms, axis=1)[:, -1] - b


def poly_residual(t, y, x):
    return np.polynomial.polynomial.polyval(t, x) - y


def exp_residual(t, y, x):
    return x[0] * portable_exp(x[1] * t).astype(F8) + x[2] - y


def add_outliers(rng, values, loss):
    """Heavy-tailed contamination so robust losses actually bite. Linear loss is
    left clean (it ignores f_scale and would just chase the outliers)."""
    if loss == "linear":
        return values
    m = values.shape[0]
    contaminated = values + rng.normal(0.0, 1e-4, m).astype(F8)
    contaminated = contaminated + rng.standard_t(2.0, m).astype(F8) * np.float64(4.0)
    return contaminated.astype(F8)


def build_linear(rng, loss):
    n, m = 3, 9
    a = rng.normal(0.0, 0.8, m * n).astype(F8)
    truth = rng.normal(0.0, 3.0, n).astype(F8)
    base = linear_residual(a, np.zeros(m, dtype=F8), m, n, truth)  # = A @ truth
    b = add_outliers(rng, base + rng.normal(0.0, 1e-5, m).astype(F8), loss).astype(F8)
    x0 = (truth + rng.normal(0.0, 0.6, n)).astype(F8)
    case = {"kind": "linear", "m": int(m), "n": int(n), "a": bits_flat(a), "b": bits_flat(b)}
    fun = lambda x: linear_residual(a, b, m, n, x)
    return case, x0, fun


def build_polynomial(rng, loss):
    degree, m = 3, 12
    t = np.linspace(-1.5, 1.5, m).astype(F8)
    truth = rng.normal(0.0, 1.5, degree + 1).astype(F8)
    base = poly_residual(t, np.zeros(m, dtype=F8), truth)
    y = add_outliers(rng, base + rng.normal(0.0, 1e-5, m).astype(F8), loss).astype(F8)
    x0 = (truth + rng.normal(0.0, 0.4, degree + 1)).astype(F8)
    case = {"kind": "polynomial", "degree": int(degree), "t": bits_flat(t), "y": bits_flat(y)}
    fun = lambda x: poly_residual(t, y, x)
    return case, x0, fun


def build_exponential(rng, loss):
    m = 12
    t = np.linspace(0.0, 2.0, m).astype(F8)
    truth = np.array([2.5, -0.6, 0.5], dtype=F8)
    base = exp_residual(t, np.zeros(m, dtype=F8), truth)  # = model(truth, t)
    y = add_outliers(rng, base + rng.normal(0.0, 1e-5, m).astype(F8), loss).astype(F8)
    x0 = (truth + np.array([0.3, 0.1, -0.2], dtype=F8)).astype(F8)
    with mp.workprec(200):
        derivative = [mp.mpf(x0[0]) * mp.mpf(tk) * mp.exp(mp.mpf(x0[1]) * mp.mpf(tk)) for tk in t]
    with mp.workprec(53):
        derivative = [float(+value) for value in derivative]
    case = {
        "kind": "exponential", "t": bits_flat(t), "y": bits_flat(y),
        "exp": bits_flat(portable_exp(x0[1] * t).astype(F8)),
        "amplitude_derivative": bits_flat(derivative),
    }
    fun = lambda x: exp_residual(t, y, x)
    return case, x0, fun


BUILDERS = {
    "linear": build_linear,
    "polynomial": build_polynomial,
    "exponential": build_exponential,
}


def main() -> None:
    require_netlib()
    lsq_mod = importlib.import_module("scipy.optimize._lsq.least_squares")
    rng = np.random.default_rng(SEED)
    cases = []

    runs = [(kind, loss, "1.0") for kind in BUILDERS for loss in LOSSES]
    runs += [(kind, loss, "jac") for kind in BUILDERS for loss in ("linear", "soft_l1")]
    for kind, loss, x_scale in runs:
        f_scale = 1.0
        case, x0, fun = BUILDERS[kind](rng, loss)

        result = lsq_mod.least_squares(
            fun, x0, gtol=1e-10, loss=loss, f_scale=f_scale,
            x_scale=1.0 if x_scale == "1.0" else x_scale,
        )

        case.update(
            {
                "name": f"{kind}_{loss}" + ("_jac_scale" if x_scale == "jac" else ""),
                "loss": loss,
                "x_scale": x_scale,
                "f_scale": f64_bits(f_scale),
                "x0": bits_flat(x0),
                "result": {
                    "x": bits_flat(result.x),
                    "cost": f64_bits(result.cost),
                    "fun": bits_flat(result.fun),
                    "jac": bits_flat(result.jac),
                    "grad": bits_flat(result.grad),
                    "optimality": f64_bits(result.optimality),
                    "nfev": int(result.nfev),
                    "njev": int(result.njev),
                    "status": int(result.status),
                },
            }
        )
        cases.append(case)

    payload = {
        "schema": "trust-region-least-squares-trf-data-problem-v1",
        "reference": {
            **reference_provenance(),
            "method": "least_squares(fun, x0, gtol=1e-10, loss=..., f_scale=..., x_scale=...)",
            "jac": "2-point",
            "kinds": ["linear", "polynomial", "exponential"],
            "losses": LOSSES,
            "x_scale": ["1.0", "jac"],
            "mpmath": mp.__version__,
            "tr_solver": "exact",
        },
        "seed": SEED,
        "cases": cases,
    }

    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "trf_data_problem.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
