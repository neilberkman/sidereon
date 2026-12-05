#!/usr/bin/env python3
"""Robust losses at the ends of the binary64 range.

`cases`: high-precision values where SciPy's squared ratio, squared scale,
or derivative denominator leaves the binary64 range. They follow SciPy's loss
definitions with z = (f / f_scale)**2: rho0 = f_scale**2 rho(z),
rho1 = rho'(z), rho2 = rho''(z) / f_scale**2, cost = rho0 / 2, and the
reweighting of `scale_for_robust_loss_function` for a one-row Jacobian equal
to one.

`scipy_losses`: SciPy's own loss values where z underflows, which are
SciPy's finite rounding.

`scipy_solves`: SciPy solves whose rejected trial steps have a cost that
SciPy evaluates as infinity.

Run through run_netlib_reference.sh.
"""

import json
import struct
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._lsq.least_squares import construct_loss_function

from netlib_reference import reference_provenance, require_netlib

EPS = mp.mpf(2) ** -52
LOSSES = ["linear", "soft_l1", "huber", "cauchy", "arctan"]
ROBUST = LOSSES[1:]
CASES = [
    (2.0**600, 1.0),
    (-3.0 * 2.0**599, 1.0),
    (1.0, 2.0**-600),
    (2.0**300, 1.0),
    (2.0**512, 1.0),
    (1.5 * 2.0**520, 2.0**520),
    (-(2.0**519), 2.0**520),
]
# z = (f / f_scale)**2 underflows to zero, or to a subnormal with f_scale**2
# finite.
UNDERFLOW = [
    (2.0**-40, 2.0**500),
    (-3.0 * 2.0**-520, 2.0**20),
    (0.35, 2.0**511),
]
# A rejected trial residual for each (loss, f_scale). SciPy's trial cost is
# infinite. The range-safe cost is infinite for Huber and finite for Cauchy.
SOLVES = [
    ("linear", 1.0, 2.0**600),
    ("linear", 1.0, 2.0**512),
    ("huber", 2.0**300, 2.0**1000),
    ("cauchy", 2.0**300, 2.0**1000),
]


def rho(loss, z):
    if loss == "linear":
        return z, mp.mpf(1), mp.mpf(0)
    if loss == "soft_l1":
        t = 1 + z
        return 2 * (mp.sqrt(t) - 1), t ** mp.mpf(-0.5), -t ** mp.mpf(-1.5) / 2
    if loss == "huber":
        if z <= 1:
            return z, mp.mpf(1), mp.mpf(0)
        return 2 * mp.sqrt(z) - 1, z ** mp.mpf(-0.5), -z ** mp.mpf(-1.5) / 2
    if loss == "cauchy":
        return mp.log1p(z), 1 / (1 + z), -1 / (1 + z) ** 2
    t = 1 + z * z
    return mp.atan(z), 1 / t, -2 * z / t**2


def bits(value):
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def nearest(value):
    """Nearest binary64, or None above the largest finite value."""
    with mp.workprec(53):
        rounded = +value
    if abs(rounded) > mp.mpf(1.7976931348623157e308):
        return None
    return bits(float(rounded))


def case(loss, f, s):
    f, s = mp.mpf(f), mp.mpf(s)
    z = (f / s) ** 2
    r0, r1, r2 = rho(loss, z)
    rho0, rho2 = s**2 * r0, r2 / s**2
    curvature = r1 + 2 * rho2 * f**2
    if curvature > 0 and abs(curvature - EPS) < EPS / 1000:
        raise RuntimeError("reweighting too close to the EPS floor")
    # The reweighted residual is f * rho1 / weight, so the gradient of the
    # one-row problem is f * rho1.
    return {
        "cost": nearest(rho0 / 2),
        "rho": [nearest(rho0), nearest(r1), nearest(rho2)],
        "weight": nearest(mp.sqrt(max(curvature, EPS))),
        "gradient": nearest(f * r1),
    }


def scipy_loss(loss, f, s):
    function = construct_loss_function(1, loss, s)
    values = np.array([f])
    # The loss function fills one array in place on every call.
    rho_values = function(values, cost_only=False).copy()
    cost = function(values, cost_only=True)
    if not (np.all(np.isfinite(rho_values)) and np.isfinite(cost)):
        raise RuntimeError("SciPy loss value is not finite")
    return {
        "loss": loss, "f": bits(f), "f_scale": bits(s), "cost": bits(cost),
        "rho": [bits(v) for v in rho_values[:, 0]],
    }


def scipy_solve(loss, s, far):
    """One residual x**2 - 9/16 below x = 0.8 and `far` above it."""
    def fun(x):
        return np.array([x[0] * x[0] - 0.5625 if x[0] < 0.8 else far])

    def jac(x):
        return np.array([[2.0 * x[0]]])

    result = least_squares(
        fun, np.array([0.25]), jac=jac, method="trf", loss=loss, f_scale=s,
        x_scale=1.0, gtol=1e-10,
    )
    return {
        "loss": loss, "f_scale": bits(s), "far": bits(far), "x0": [bits(0.25)],
        "result": {
            **{name: [bits(v) for v in np.ravel(getattr(result, name))]
               for name in ("x", "fun", "jac", "grad")},
            "cost": bits(result.cost), "optimality": bits(result.optimality),
            "nfev": int(result.nfev), "njev": int(result.njev), "status": int(result.status),
        },
    }


def main():
    require_netlib()
    cases = []
    with mp.workprec(8000):
        for f, s in CASES:
            for loss in LOSSES:
                cases.append({
                    "loss": loss,
                    "f": bits(f),
                    "f_scale": bits(s),
                    **case(loss, f, s),
                })
    with np.errstate(over="ignore"):
        solves = [scipy_solve(*arguments) for arguments in SOLVES]
    document = {
        "reference": {
            **reference_provenance(),
            "mpmath": mp.__version__,
            "method": "least_squares(fun, x0, jac=jac, loss=..., f_scale=..., "
                      "x_scale=1.0, gtol=1e-10)",
        },
        "cases": cases,
        "scipy_losses": [scipy_loss(loss, f, s) for f, s in UNDERFLOW for loss in ROBUST],
        "scipy_solves": solves,
    }
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "loss_extremes.json"
    path.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
