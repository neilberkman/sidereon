"""Small dense quadratic programs checked with SciPy SLSQP."""

import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from netlib_reference import reference_provenance


def cases():
    rng = np.random.default_rng(4703)
    for i in range(30):
        n = 2 + i % 6
        m = rng.normal(size=(n, n))
        h = m.T @ m + np.eye(n)
        h = (h + h.T) * .5
        c = 5 * rng.normal(size=n)
        e = rng.normal(size=(i % 3, n))
        g = rng.normal(size=(n + 2, n))
        feasible = .25 * rng.normal(size=n)
        lb = feasible - rng.uniform(.1, 1.2, size=n)
        ub = feasible + rng.uniform(.1, 1.2, size=n)
        yield (i, h, c, e, e @ feasible, g, g @ feasible - rng.uniform(.01, 2., size=n + 2),
               lb, ub, feasible)
    for i in range(30, 46):
        m = rng.normal(size=(4, 4))
        h = m.T @ m + np.eye(4)
        h = (h + h.T) * .5
        x = np.array([0., 1., 0., 2.])
        c = np.array([1., 0., 2., 0.]) - h @ x
        yield (i, h, c, np.empty((0, 4)), np.empty(0), np.empty((0, 4)), np.empty(0),
               np.zeros(4), np.full(4, 5.), np.ones(4))


if __name__ == "__main__":
    results = []
    for i, h, c, e, er, g, gr, lb, ub, initial in cases():
        f = lambda x: .5 * x @ h @ x + c @ x
        constraints = [LinearConstraint(g, gr, np.inf)] if gr.size else []
        if er.size:
            constraints.append(LinearConstraint(e, er, er))
        result = minimize(f, initial, method="SLSQP", jac=lambda x: h @ x + c,
                          bounds=Bounds(lb, ub), constraints=constraints,
                          options={"ftol": 1e-13, "maxiter": 200})
        if not result.success and result.status != 8:
            raise RuntimeError(f"problem {i}: {result.message}")
        case = dict(i=i, n=c.size, status=int(result.status))
        for key, value in dict(h=h, c=c, e=e, er=er, g=g, gr=gr, lb=lb, ub=ub,
                               x=result.x, objective=np.asarray(result.fun)).items():
            case[key] = value.ravel().tolist()
        results.append(case)
    print(json.dumps(dict(reference=reference_provenance(), method="SLSQP", ftol=1e-13,
                          maxiter=200, cases=results), separators=(",", ":")))
