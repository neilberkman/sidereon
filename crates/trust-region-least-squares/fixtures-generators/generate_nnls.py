"""Lawson–Hanson non-negative least-squares reference cases from SciPy."""

import json

import numpy as np
from scipy.optimize import nnls

from netlib_reference import reference_provenance


def cases():
    rng = np.random.default_rng(4702)
    a = [[1., 0.], [1., 0.], [0., 1.]]
    yield "documented_positive", a, [2., 1., 1.], None
    yield "documented_zero", a, [-1., -1., -1.], None
    yield "exact_limit", a, [2., 1., 1.], 2
    yield "above_limit", a, [2., 1., 1.], 3
    yield "default_zero", a, [2., 1., 1.], 0
    yield "rank_deficient", [[1., 1., 0.], [2., 2., 0.], [3., 3., 0.]], [1., 2., 4.], None
    yield "equal_duals", np.eye(4), [2., 2., 2., -1.], None
    yield "empty_columns", np.empty((3, 0)), [0.5, 2., -3.], None
    yield "badly_scaled", [[1.e110, 1.], [2.e110, -2.], [3.e110, 1.]], [2., -1., 3.], None
    yield "mixed_scale_finite_dual", np.diag([1.e155, 1.e-10]), [1.e153, 1.e-10], None
    yield "mixed_scale_overflowing_dual", np.diag([1.e200, 1.]), [1.e200, 1.], None
    for m, n in [(4, 7), (7, 7), (9, 5), (15, 1), (32, 26)]:
        for i in range(5):
            yield f"random_{m}_{n}_{i}", rng.normal(size=(m, n)), rng.normal(size=m), None


def bits(values):
    return [f"{v:016x}" for v in np.asarray(values, dtype=np.float64).ravel().view(np.uint64)]


if __name__ == "__main__":
    results = []
    for name, a, b, limit in cases():
        a = np.asarray(a, dtype=np.float64)
        m, n = a.shape
        case = dict(name=name, m=m, n=n, a=bits(a), b=bits(b), limit=limit)
        try:
            x, norm = nnls(a, b, maxiter=limit)
        except RuntimeError:
            case["iteration_limit"] = True
        else:
            case.update(x=bits(x), norm=bits(norm))
        results.append(case)
    print(json.dumps(dict(reference=reference_provenance(), cases=results), separators=(",", ":")))
