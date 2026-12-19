"""Python sides of the scipy-trf row.

usage: python_side.py <side> <action> <workdir> [case]

Sides:
  scipy           SciPy least_squares from the PyPI wheels, with the residuals a
                  NumPy user writes (vectorized; the bench residual is
                  bench_scipy.py's own).
  sidereon-python Sidereon's Python least_squares (PyPI wheel), linear/* only:
                  its built-in models cannot express the other residuals.
  scipy-netlib    The reference Sidereon reproduces bit for bit: SciPy 1.18.0 and
                  NumPy 2.5.5 on FlexiBLAS netlib with the portable libm
                  preloaded, as fixtures-generators/run_netlib_reference.sh runs
                  them, with residuals evaluated in the scalar order of the
                  fixture generators. Outputs only; it is not timed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))

import numpy as np  # noqa: E402

import problems  # noqa: E402

GENERATORS = problems.ROOT / "crates/trust-region-least-squares/fixtures-generators"


def scipy_options(case: dict) -> dict:
    options = {"method": "trf", "jac": "2-point", "ftol": case["ftol"], "xtol": case["xtol"],
               "gtol": case["gtol"], "loss": case["loss"], "f_scale": case["f_scale"]}
    if case["max_nfev"] is not None:
        options["max_nfev"] = case["max_nfev"]
    if case["model"] == "range":
        options["tr_solver"] = "exact"
    return options


def vector_residual(case: dict):
    if case["model"] == "sine":
        sys.path.insert(0, str(GENERATORS))
        from bench_scipy import residual_values

        matrix = np.array(case["matrix"]).reshape(case["m"], case["n"])
        target = np.array(case["target"])
        idx = np.arange(case["m"]) % case["n"]
        return lambda x: residual_values(matrix, target, x, idx)
    if case["model"] == "linear":
        a = np.array(case["matrix"]).reshape(case["m"], case["n"])
        b = np.array(case["target"])
        return lambda x: a @ x - b
    sat = np.array(case["sat"])
    pc = np.array(case["pc"])
    sqrt_w = np.array(case["sqrt_w"])

    def range_residual(x):
        d = sat - x[:3]
        return sqrt_w * (pc - (np.sqrt((d * d).sum(axis=1)) + x[3]))

    return range_residual


def scalar_residual(case: dict):
    """The residuals in the generators' scalar order: sequential dot products
    from zero, then the case's terms left to right."""
    m, n = case["m"], case["n"]
    if case["model"] in ("sine", "linear"):
        rows = [case["matrix"][i * n:(i + 1) * n] for i in range(m)]
        target = case["target"]
        sine = case["model"] == "sine"

        def residual(x):
            xs = [float(v) for v in x]
            out = np.empty(m)
            for i in range(m):
                acc = 0.0
                for j in range(n):
                    acc = acc + rows[i][j] * xs[j]
                value = acc - target[i]
                if sine:
                    value = value + math.sin(0.25 * xs[i % n])
                out[i] = value
            return out

        return residual
    sat, pc, sqrt_w = case["sat"], case["pc"], case["sqrt_w"]

    def range_residual(x):
        xs = [float(v) for v in x]
        out = np.empty(m)
        for k in range(m):
            dx = sat[k][0] - xs[0]
            dy = sat[k][1] - xs[1]
            dz = sat[k][2] - xs[2]
            rho = math.sqrt(dx * dx + dy * dy + dz * dz)
            out[k] = sqrt_w[k] * (pc[k] - (rho + xs[3]))
        return out

    return range_residual


def solver(side: str, case: dict):
    """A zero-argument callable making the case's call(s) once."""
    x0 = np.array(case["x0"])
    batch = case["batch"]
    if side in ("scipy", "scipy-netlib"):
        from scipy.optimize import least_squares

        fun = vector_residual(case) if side == "scipy" else scalar_residual(case)
        options = scipy_options(case)
        if batch == 1:
            return lambda: least_squares(fun, x0, **options)

        def many():
            for _ in range(batch):
                result = least_squares(fun, x0, **options)
            return result

        return many
    if side == "sidereon-python":
        import sidereon

        if case["model"] != "linear":
            raise ValueError(f"{case['name']}: no built-in model for {case['model']}")
        a = np.array(case["matrix"]).reshape(case["m"], case["n"])
        b = np.array(case["target"])
        return lambda: sidereon.least_squares(
            "linear", x0, a=a, b=b, loss=case["loss"], f_scale=case["f_scale"],
            ftol=case["ftol"], xtol=case["xtol"], gtol=case["gtol"])
    raise ValueError(side)


def side_cases(side: str) -> list[dict]:
    if side == "sidereon-python":
        return [c for c in problems.cases() if c["model"] == "linear"]
    return problems.cases()


def result_record(result) -> dict:
    floats = {}
    for field in ("x", "fun", "grad"):
        floats[field] = [problems.to_bits(v) for v in np.asarray(getattr(result, field)).ravel()]
    for field in ("cost", "optimality"):
        floats[field] = problems.to_bits(getattr(result, field))
    ints = {field: int(getattr(result, field)) for field in ("nfev", "njev", "status")}
    return {**floats, **ints}


def environment(side: str) -> dict:
    import importlib.metadata as md
    import platform

    info = {"python": platform.python_version(), "executable": sys.executable,
            "packages": {d.metadata["Name"].lower(): d.version for d in md.distributions()}}
    if side == "scipy-netlib":
        import driver

        def provenance():
            sys.path.insert(0, str(GENERATORS))
            from netlib_reference import reference_provenance

            return reference_provenance()

        # A failure leaves the row's status reference_unverified (row.py).
        info.update(driver.checked(provenance))
    else:
        import numpy

        info["numpy_blas"] = numpy.__config__.CONFIG["Build Dependencies"]["blas"]
        if side == "scipy":
            import scipy

            info["scipy_blas"] = scipy.__config__.CONFIG["Build Dependencies"]["blas"]
    return info


def main() -> None:
    side, action, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if action == "outputs":
        out = workdir / "outputs" / side
        out.mkdir(parents=True, exist_ok=True)
        records = {}
        for case in side_cases(side):
            single = dict(case, batch=1)
            records[case["name"]] = result_record(solver(side, single)())
        (out / "results.json").write_text(json.dumps(
            {"environment": environment(side), "cases": records}, indent=1))
        return
    case = problems.find(sys.argv[4])
    call = solver(side, case)
    if action == "warm":
        from timing import measure, print_timing

        print_timing(case["name"], measure(call))
    elif action == "cold":
        call()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
