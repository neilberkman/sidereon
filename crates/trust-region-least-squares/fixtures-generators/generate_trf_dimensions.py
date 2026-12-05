#!/usr/bin/env python3
"""Thin SVD and dense trust-region reference cases.

Run through run_netlib_reference.sh.
"""

import json
from ctypes import CDLL, byref, c_int, c_void_p
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import svd
from scipy.optimize import least_squares
from scipy.optimize._lsq.common import compute_jac_scale

from generate_trf_data_problem import bits_flat, f64_bits, linear_residual
from netlib_reference import reference_provenance, require_netlib


def svd_case(name, a):
    m, n = a.shape
    u, s, vt = svd(a, full_matrices=False, lapack_driver="gesdd")
    return {
        "name": name, "m": m, "n": n, "a": bits_flat(a),
        "svd": {"u": bits_flat(u), "s": bits_flat(s), "vt": bits_flat(vt)},
    }


def fingerprint(values):
    """FNV-1a over the row-major binary64 words."""
    h = 0xCBF29CE484222325
    for word in np.ascontiguousarray(values, dtype=np.float64).ravel().view(np.uint64).tolist():
        h = ((h ^ word) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"0x{h:016x}"


def formula_matrix(m, n):
    i, j = np.indices((m, n), dtype=np.int64)
    return ((i * 7919 + j * 104729 + i * j * 31337 + i * i * 13) % 2039 - 1019) / 1024.0


def blocked_case(name, m, n):
    u, s, vt = svd(formula_matrix(m, n), full_matrices=False, lapack_driver="gesdd")
    return {
        "name": name, "m": m, "n": n, "s": bits_flat(s),
        "u_fingerprint": fingerprint(u), "vt_fingerprint": fingerprint(vt),
    }


def overflow_scale_case():
    column = np.array([float(k) for k in range(1, 13)]) * 2.0**600
    a = np.column_stack((column, np.arange(12.0) / 8.0))
    with mp.workprec(4000):
        norm = mp.sqrt(mp.fsum(mp.mpf(v) ** 2 for v in column))
    with mp.workprec(53):
        norm = float(+norm)
    return {
        "m": a.shape[0], "n": a.shape[1], "a": bits_flat(a),
        "norm": f64_bits(norm),
        "row_major_scale_inv": bits_flat(compute_jac_scale(np.ascontiguousarray(a))[1]),
        "column_major_scale_inv": bits_flat(compute_jac_scale(np.asfortranarray(a))[1]),
    }


def case(name, a, b, x0, x_scale=1.0, max_nfev=300, two_point=False):
    m, n = a.shape
    fun = lambda x: linear_residual(a, b, m, n, x)
    jac = "2-point" if two_point else (lambda x: a.copy())
    result = least_squares(
        fun, x0, jac=jac, method="trf", tr_solver="exact",
        x_scale=x_scale, gtol=1e-10, max_nfev=max_nfev,
    )
    out = {
        **svd_case(name, a), "b": bits_flat(b),
        "x0": bits_flat(x0), "x_scale": x_scale, "max_nfev": max_nfev,
        "jacobian": "2-point" if two_point else "analytic",
        "result": {
            **{name: bits_flat(getattr(result, name)) for name in ("x", "fun", "jac", "grad")},
            **{name: f64_bits(getattr(result, name)) for name in ("cost", "optimality")},
            **{name: int(getattr(result, name)) for name in ("nfev", "njev", "status")},
        },
    }
    if x_scale == "jac":
        layout = np.asfortranarray if two_point else np.ascontiguousarray
        scale, scale_inv = compute_jac_scale(layout(a))
        out["scale"] = bits_flat(scale)
        out["scale_inv"] = bits_flat(scale_inv)
    return out


def main():
    require_netlib()
    rng = np.random.default_rng(3121)
    cases = []
    for name, m, n in [
        ("qr_limit", 27, 25),
        ("first_divide", 28, 26),
        ("blocked_tall", 120, 64),
        ("blocked_direct", 68, 64),
        ("lower_bidiagonal", 4, 5),
        ("lq_reduction", 4, 9),
        ("blocked_lower_bidiagonal", 40, 64),
        ("lq_divide", 30, 60),
    ]:
        a = rng.integers(-31, 32, size=(m, n)).astype(np.float64) / 32.0
        b = rng.integers(-31, 32, size=m).astype(np.float64) / 16.0
        x0 = rng.integers(-3, 4, size=n).astype(np.float64) / 16.0
        cases.append(case(name, a, b, x0))
    a = np.array([1.0] + [2.0**-27] * 31).reshape(32, 1)
    cases.append(case("contiguous_jac_scale", a, np.linspace(1.0, 2.0, 32), np.zeros(1), "jac", 2))
    a = np.column_stack((a, np.arange(32.0) / 32.0))
    cases.append(case("strided_jac_scale", a, np.linspace(1.0, 2.0, 32), np.array([0.25, -0.25]), "jac"))
    cases.append(case("two_point_jac_scale", a, np.linspace(1.0, 2.0, 32), np.array([0.25, -0.25]),
                      "jac", two_point=True))
    integers = rng.integers(-31, 32, size=(28, 26)).astype(np.float64)
    cases.extend([
        svd_case("signed_zero_scalar", np.array([[-0.0]])),
        svd_case("signed_zero_bidiagonal", -np.zeros((25, 25))),
        svd_case("split_bidiagonal", np.eye(26)),
        svd_case("zero_divide", np.zeros((27, 26))),
        svd_case("signed_zero_divide", -np.zeros((26, 26))),
        svd_case("tiny_divide", integers * 2.0**-700),
        svd_case("huge_divide", integers * 2.0**700),
    ])
    path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "trf_dimensions.json"
    out = {"reference": reference_provenance(), "cases": cases}
    write_cases(path, out)

    blocked = [
        blocked_case("blocked_qr", 250, 136),
        blocked_case("blocked_direct_upper", 150, 136),
        blocked_case("blocked_lq", 136, 250),
        blocked_case("blocked_direct_lower", 136, 150),
    ]
    document = {
        "reference": {**reference_provenance(), "mpmath": mp.__version__},
        "matrix": "((7919 i + 104729 j + 31337 i j + 13 i^2) mod 2039 - 1019) / 1024",
        "cases": blocked,
        "overflow_scale": overflow_scale_case(),
    }
    path.with_name("trf_blocked.json").write_text(json.dumps(document, indent=2) + "\n")

    rng = np.random.default_rng(121)
    compact = [
        compact_case(rng.uniform(0.5, 2.0, n), rng.uniform(-0.25, 0.25, n), extra)
        for n, extra in [(26, 0), (64, 1)]
    ]
    compact.append(compact_case(np.ones(26), np.zeros(26), 0))
    write_cases(path.with_name("bidiagonal_compact.json"),
                {"reference": reference_provenance(), "cases": compact})


def write_cases(path, document):
    reference = json.dumps(document["reference"], indent=2).replace("\n", "\n  ")
    cases = ",\n".join("    " + json.dumps(case, separators=(",", ":")) for case in document["cases"])
    path.write_text('{"reference": ' + reference + ',\n  "cases": [\n' + cases + '\n  ]\n}\n')


def compact_case(diagonal, off_diagonal, extra):
    n = len(diagonal)
    m = n + extra
    levels = (n // 26).bit_length()
    d, e = diagonal.copy(), off_diagonal.copy()
    arrays = {
        "u": np.zeros(m * 25),
        "vt": np.zeros(m * 26),
        "ranks": np.zeros(n, dtype=np.int32),
        "left_distances": np.zeros(m * levels),
        "right_distances": np.zeros(2 * m * levels),
        "updates": np.zeros(m * levels),
        "poles": np.zeros(2 * m * levels),
        "givens_counts": np.zeros(n, dtype=np.int32),
        "givens_columns": np.zeros(2 * n * levels, dtype=np.int32),
        "permutations": np.zeros(n * levels, dtype=np.int32),
        "givens_values": np.zeros(2 * m * levels),
        "null_cosines": np.zeros(n),
        "null_sines": np.zeros(n),
    }
    u, vt, k, difl, difr, z, poles, givptr, givcol, perm, givnum, c, s = arrays.values()
    work, iwork = np.zeros(10 * m + 26**2), np.zeros(10 * n, dtype=np.int32)
    info = c_int()
    ptr = lambda a: c_void_p(a.ctypes.data)
    CDLL("libflexiblas.so.3").dlasda_(
        *[byref(c_int(value)) for value in (1, 25, n, extra)], ptr(d), ptr(e), ptr(u),
        byref(c_int(m)), ptr(vt), ptr(k), ptr(difl), ptr(difr), ptr(z), ptr(poles),
        ptr(givptr), ptr(givcol), byref(c_int(n)), ptr(perm), ptr(givnum), ptr(c), ptr(s),
        ptr(work), ptr(iwork), byref(info),
    )
    if info.value:
        raise RuntimeError(f"DLASDA returned INFO={info.value}")
    return {
        "extra_column": extra, "d": bits_flat(diagonal), "e": bits_flat(off_diagonal),
        "s": bits_flat(d),
        **{name: values.tolist() if values.dtype == np.int32 else bits_flat(values)
           for name, values in arrays.items()},
    }


if __name__ == "__main__":
    main()
