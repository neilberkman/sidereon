"""Dense BVLS reference cases from SciPy."""

import json

import numpy as np
from scipy.optimize import lsq_linear

from netlib_reference import reference_provenance


def cases():
    rng = np.random.default_rng(4701)
    for m, n in [(7, 3), (5, 5), (4, 5), (3, 8), (8, 1), (20, 7), (52, 32)]:
        a = rng.normal(size=(m, n))
        b = rng.normal(size=m)
        yield f"unbounded_{m}_{n}", a, b, -np.inf, np.inf, None
        yield f"bounded_{m}_{n}", a, b, -.2, .3, None
    a = np.array([[1., 1., 0.], [2., 2., 0.], [3., 3., 0.]])
    yield "rank_deficient", a, [1., 2., 4.], [-np.inf, 0., 0.], [.2, np.inf, 1.], None
    yield "zero_design", np.zeros((4, 2)), [1., -2., 3., 4.], 0., 1., None
    yield "active_ties", np.eye(4), [-2., -2., 3., 3.], 0., 1., None
    yield "boundary_unconstrained", np.eye(2), [0., 1.], 0., 1., None
    yield "empty_rows", np.empty((0, 2)), [], 0., 1., None
    a = np.array([[1e110, 1.], [2e110, -2.], [3e110, 1.]])
    yield "scaled", a, [2., -1., 3.], 0., 1., None
    yield "scaled_rhs_underflow", np.diag([1e300, 1e300]), [1e300, 1e-16], -np.inf, np.inf, None
    for i in range(12):
        a = rng.normal(size=(8, 5))
        yield f"mixed_{i}", a, rng.normal(size=8), [-np.inf, 0., -.2, 0., -.3], [
            0., np.inf, .4, .1, np.inf
        ], 1 if i % 3 == 0 else None
    for m, n in [(33, 33), (33, 34), (33, 52), (80, 50)]:
        a = rng.normal(size=(m, n))
        yield f"reflector_workspace_{m}_{n}", a, rng.normal(size=m), -np.inf, np.inf, None
    a = rng.normal(size=(52, 52))
    # The initial solve uses 52 columns. At most 51 remain after clipping.
    lb, ub = np.full(52, -np.inf), np.full(52, np.inf)
    lb[0], ub[0] = 2., 3.
    b = a @ np.r_[0., np.ones(51)]
    yield "reflector_workspace_free_set", a, b, lb, ub, None


def bits(values):
    return [f"{v:016x}" for v in np.asarray(values, dtype=np.float64).ravel().view(np.uint64)]


if __name__ == "__main__":
    results = []
    for name, a, b, lb, ub, max_iter in cases():
        m, n = a.shape
        lb = np.broadcast_to(lb, n)
        ub = np.broadcast_to(ub, n)
        r = lsq_linear(a, b, bounds=(lb, ub), method="bvls", max_iter=max_iter)
        results.append(dict(
            name=name, m=m, n=n, a=bits(a), b=bits(b), lb=bits(lb), ub=bits(ub),
            max_iter=max_iter, x=bits(r.x), fun=bits(r.fun), cost=bits(r.cost),
            optimality=bits(r.optimality), active_mask=r.active_mask.astype(int).tolist(),
            nit=r.nit, status=r.status,
        ))
    print(json.dumps(dict(reference=reference_provenance(), cases=results), separators=(",", ":")))
