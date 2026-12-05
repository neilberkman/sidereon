#!/usr/bin/env python3
"""Residual-distribution reference statistics."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import stats

from statistics_arithmetic import bits, portable_math_provenance
from cephes_reference import XSF_REVISION
from statistics_reference import chi_square_tail, load_swilk, verify_netlib

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "normality.json"

SAMPLES = {
    "residuals_a": [
        0.12, -0.34, 0.05, 0.88, -1.21, 0.42, -0.07, 0.63, -0.55, 0.19, 0.27,
        -0.91, 1.04, -0.16, 0.33,
    ],
    "residuals_b": [1.0, -2.0, 0.5, 3.2, -1.1, 0.0, 2.3, -0.7, 4.5, -3.1, 0.9, -1.8],
    "three": [0.1, -0.4, 0.9],
    "three_at_lower_bound": [1., 1., 2.],
    "five": [7., 0.2, -2.4, 3.1, 11.],
    "six": [7., 0.2, -2.4, 3.1, 11., 6.],
    "symmetric": [-4., -2., -1., 1., 2., 4.],
    "long": [((i * i % 101) - 52) / 7 for i in range(257)],
    # Jarque-Bera statistics of 1400, 1432 and 1434. Cephes returns a normal,
    # a subnormal and a zero tail; the zero comes from its exp(-MAXLOG) cutoff.
    "tail_normal": [0.0] * 34 + [1.0, float.fromhex("0x1.92fd244e20427p-3")],
    "tail_subnormal": [0.0] * 34 + [1.0, float.fromhex("0x1.748c8b473216cp-3")],
    "tail_zero": [0.0] * 34 + [1.0, float.fromhex("0x1.7298dc18abb54p-3")],
}


def shapiro_bits(x, swilk):
    sorted_centered = np.sort(x) - x[x.size // 2]
    w, p, fault = swilk(sorted_centered, np.empty(x.size // 2))
    if fault:
        raise ValueError(f"Shapiro-Wilk fault {fault}")
    return [bits(w), bits(p)]


def evaluate(name, values, swilk, chi2_sf):
    x = np.asarray(values, dtype=np.float64)
    jb = stats.jarque_bera(x)
    # SciPy's p-value is chdtrc(2, statistic); evaluate it with contraction off.
    p_value = chi2_sf(jb.statistic, 2.0)
    return {
        "name": name,
        "values": [bits(v) for v in x],
        "mean": bits(np.mean(x)),
        "variance": bits(np.var(x)),
        "skew": [bits(stats.skew(x, bias=bias)) for bias in (True, False)],
        "kurtosis": [
            [bits(stats.kurtosis(x, fisher=fisher, bias=bias)) for fisher in (True, False)]
            for bias in (True, False)
        ],
        "jarque_bera": [bits(jb.statistic), bits(p_value)],
        "shapiro_wilk": shapiro_bits(x, swilk),
    }


def rescaled_cases(swilk):
    mp.mp.dps = 100
    values = np.array([1., 2., 3., 4., 6., 12.])
    x = [mp.mpf(float(v)) for v in values]
    mean = mp.fsum(x) / len(x)
    m2, m3, m4 = [mp.fsum((v - mean)**k for v in x) / len(x) for k in (2, 3, 4)]
    skew = m3 / m2**mp.mpf("1.5")
    kurtosis = m4 / m2**2 - 3
    jb = len(x) * (skew**2 + kurtosis**2 / 4) / 6
    shapiro_wilk = shapiro_bits(values, swilk)
    return [
        {
            "values": [bits(v) for v in np.ldexp(values, exponent)],
            "skew": bits(skew),
            "kurtosis": bits(kurtosis),
            "jarque_bera": [bits(jb), bits(mp.exp(-jb / 2))],
            "shapiro_wilk": shapiro_wilk,
        }
        for exponent in (-800, 900)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xsf-include", type=Path, required=True,
                        help=f"include directory from xsf {XSF_REVISION}")
    args = parser.parse_args()
    linear_algebra = verify_netlib()
    swilk, shapiro_provenance = load_swilk()
    with tempfile.TemporaryDirectory() as build:
        chi2_sf, tail_provenance = chi_square_tail(args.xsf_include, build)
        cases = [evaluate(name, values, swilk, chi2_sf) for name, values in SAMPLES.items()]
    rescaled = rescaled_cases(swilk)
    doc = {
        "provenance": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mp.__version__,
            "linear_algebra": linear_algebra,
            "shapiro_wilk": shapiro_provenance,
            "chi_square_tail": tail_provenance,
            **portable_math_provenance(),
        },
        "cases": cases,
        "rescaled_cases": rescaled,
    }
    OUT.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
