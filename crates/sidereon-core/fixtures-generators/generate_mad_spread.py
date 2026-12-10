#!/usr/bin/env python3
"""SciPy median_abs_deviation(x, scale='normal') values for mad_spread.

SciPy 1.18.0 returns median(|x - median(x)|) / 0.6744897501960817, with
NumPy's median: the central element of an odd-length sample, and the mean of
the two central elements of an even-length one. Only binary64 subtraction,
absolute value, addition and division take part; no BLAS, LAPACK or libm
routine is called, so the values do not depend on the platform.

Run from the repository root:
    FLEXIBLAS=netlib python3 crates/sidereon-core/fixtures-generators/generate_mad_spread.py
"""

import hashlib
import json
import os
import platform
import struct
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import median_abs_deviation

OUTPUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mad_spread_scipy.json"
QUARTILE = 0.6744897501960817
LEAST = float.fromhex("0x0.0000000000001p-1022")


def bits(value):
    return struct.pack(">d", float(value)).hex()


def samples():
    cases = [
        ("odd", [1.0, 2.0, 3.0]),
        ("even", [1.0, 2.0, 3.0, 4.0]),
        ("single", [3.5]),
        ("pair", [-1.25, 7.5]),
        ("ties_odd", [1.0, 1.0, 2.0, 2.0, 3.0]),
        ("ties_even", [0.1, 0.1, 0.1, 0.4, 0.4, 0.4]),
        ("ties_at_median", [5.0, 5.0, 5.0, 1.0, 9.0, 5.0, 5.0]),
        ("constant", [2.5] * 7),
        ("signed_zeros_odd", [-0.0, 0.0, -0.0]),
        ("signed_zeros_even", [0.0, -0.0, -0.0, 0.0]),
        ("negative_zeros", [-0.0, -0.0]),
        ("zero_center", [-1.0, -0.0, 0.0, 1.0, 2.0]),
        ("quartile_multiples", [-2.0 * QUARTILE, -QUARTILE, 0.0, QUARTILE, 2.0 * QUARTILE]),
        ("subnormal", [LEAST, 2.0 * LEAST, 4.0 * LEAST, 7.0 * LEAST]),
        ("large", [1.0e300, -1.0e300, 3.0e300]),
        ("unsorted", [0.3, -7.1, 2.2, 9.9, -0.4, 1.7, 5.5, -3.3]),
    ]
    rng = np.random.default_rng(20261209)
    for n in list(range(2, 14)) + [31, 32, 100, 101]:
        for scale in (1.0e-6, 1.0, 3.7e4):
            values = rng.standard_normal(n) * scale + rng.uniform(-1.0, 1.0) * scale
            cases.append((f"normal_n{n}_scale{scale:g}", [float(v) for v in values]))
    for n in (6, 9, 20, 21):
        values = rng.integers(-30, 31, n) / 10.0
        cases.append((f"discrete_n{n}", [float(v) for v in values]))
    return cases


def main():
    if (scipy.__version__, np.__version__) != ("1.18.0", "2.5.5"):
        raise RuntimeError(f"expected SciPy 1.18.0 and NumPy 2.5.5, got "
                           f"{scipy.__version__} and {np.__version__}")
    if os.environ.get("FLEXIBLAS") != "netlib":
        raise RuntimeError("expected FLEXIBLAS=netlib")
    cases = []
    for name, values in samples():
        mad = median_abs_deviation(np.array(values, dtype=np.float64), scale="normal")
        cases.append({
            "name": name,
            "values_bits": [bits(v) for v in values],
            "mad_bits": bits(mad),
        })
    document = {
        "provenance": {
            "reference": "scipy.stats.median_abs_deviation(x, scale='normal')",
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "architecture": platform.machine(),
            "flexiblas": "netlib",
            "generator": Path(__file__).name,
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "command": "FLEXIBLAS=netlib python3 "
                       "crates/sidereon-core/fixtures-generators/generate_mad_spread.py",
        },
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
