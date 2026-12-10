#!/usr/bin/env python3
"""SciPy 1.18 norm.sf, norm.isf and erfcinv values for the normal tails.

Run from the repository root with SciPy 1.18.0 and NumPy 2.5.5:
    XSF_SRC=<xsf source directory> FLEXIBLAS=netlib \\
        crates/sidereon-core/fixtures-generators/generate_cephes_oracles.sh normal-tails

The Cephes ndtr, ndtri and erfcinv are compiled from the pinned xsf headers
with the flags of cephes_reference.py (floating-point contraction off) and
called under the portable libm preload that generate_cephes_oracles.sh sets.

scipy.stats.norm evaluates sf(x) as ndtr(-x), and isf(p) as
-ndtri(p) * scale + loc with scale 1 and loc 0 (rv_continuous.isf).
scipy.special.erfcinv(y) is xsf::cephes::erfcinv, -ndtri(0.5 * y) *
M_SQRT1_2. The negation, unit scale and zero location are exact, except that
adding loc turns -ndtri(0.5) = -0.0 into +0.0, so they are applied here as
SciPy's Python layer applies them. The signs, including those of zeros, are
checked against the installed SciPy's norm.sf, norm.isf and erfcinv, whose
last bits depend on its own compiler flags and libm.

The arguments extend the existing grids: the ndtr_cases and erfc_inv_grid of
integrity_quality_scipy_skyfield.json and the erfc_near_one cases of
chi2_extended_mpmath.json.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy.special import erfcinv
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "tests" / "fixtures"
OUTPUT = FIXTURES / "normal_tail_scipy.json"
sys.path.insert(0, str(HERE))
from cephes_reference import FLAGS, SCIPY_VERSION, XSF_REVISION, cephes_build
from statistics_arithmetic import bits, portable_math_provenance

SOURCE = """
#include "xsf/cephes/erfinv.h"
#include "xsf/cephes/ndtr.h"
#include "xsf/cephes/ndtri.h"

extern "C" double normal_cdf(double x) {
    return xsf::cephes::ndtr(x);
}

extern "C" double normal_ppf(double p) {
    return xsf::cephes::ndtri(p);
}

extern "C" double erfc_inverse(double y) {
    return xsf::cephes::erfcinv(y);
}
"""

LEAST = float.fromhex("0x0.0000000000001p-1022")
# ndtri switches from its central rational at exp(-2) (and 1 - exp(-2)) and
# between its two tail rationals at sqrt(-2 log p) = 8, p = exp(-32).
SWITCHES = (0.1353352832366127, 1.0 - 0.1353352832366127, 1.2664165549094176e-14)


def reference_build(include, build):
    library = Path(build) / "normal_tails.so"
    subprocess.run(
        ["g++", *FLAGS, "-I", str(include), "-x", "c++", "-", "-o", str(library)],
        input=SOURCE,
        text=True,
        check=True,
    )
    reference = ctypes.CDLL(str(library))
    for function in (reference.normal_cdf, reference.normal_ppf, reference.erfc_inverse):
        function.argtypes = [ctypes.c_double]
        function.restype = ctypes.c_double
    return reference


def decode(value):
    return struct.unpack(">d", bytes.fromhex(value))[0]


def same_sign(a, b):
    return math.copysign(1.0, a) == math.copysign(1.0, b)


def normal_tail_cases(reference):
    existing = json.loads((FIXTURES / "integrity_quality_scipy_skyfield.json").read_text())
    near_one = json.loads((FIXTURES / "chi2_extended_mpmath.json").read_text())["erfc_near_one"]

    decades = {10.0 ** -e for e in range(1, 301)}
    probabilities = set(decades)
    probabilities.update(1.0 - 10.0 ** -e for e in range(1, 16))
    probabilities.update((0.5, 0.25, 0.75, 0.9, 0.01, 1.0e-4, 5.0e-8, 1.0e-9, 1.0e-12))
    probabilities.update((LEAST, 2.0 * LEAST, 3.0 * LEAST, 1.0e-310, float.fromhex("0x1p-1022"),
                          math.nextafter(1.0, 0.0)))
    for switch in SWITCHES:
        probabilities.update((math.nextafter(switch, 0.0), switch, math.nextafter(switch, 1.0)))
    isf_cases = []
    for p in sorted(probabilities):
        isf = -reference.normal_ppf(p) * 1.0 + 0.0
        if not same_sign(isf, float(norm.isf(p))):
            raise RuntimeError(f"norm.isf({p!r}) sign differs from the Cephes build")
        isf_cases.append({"p_bits": bits(p), "isf_bits": bits(isf)})

    quantiles = [-reference.normal_ppf(p) for p in sorted(decades)]
    # Keyed by bit pattern so that both signed zeros are kept.
    arguments = {case["x_bits"]: decode(case["x_bits"]) for case in existing["ndtr_cases"]}
    arguments.update((bits(x), x) for x in (-math.inf, math.inf))
    arguments.update((bits(x), x) for x in (0.5 * k for k in range(-80, 81)))
    arguments.update((bits(x), x) for x in quantiles)
    arguments.update((bits(-x), -x) for x in quantiles)
    sf_cases = []
    for x in sorted(arguments.values(), key=lambda value: (value, math.copysign(1.0, value))):
        sf = reference.normal_cdf(-x)
        if not same_sign(sf, float(norm.sf(x))):
            raise RuntimeError(f"norm.sf({x!r}) sign differs from the Cephes build")
        sf_cases.append({"x_bits": bits(x), "sf_bits": bits(sf)})

    erfc_inputs = {float(case["y"]) for case in existing["erfc_inv_grid"]}
    erfc_inputs.update(float(case["y"]) for case in near_one)
    erfc_inputs.update((2.0 * LEAST, 3.0 * LEAST, 1.0e-310, math.nextafter(1.0, 0.0),
                        math.nextafter(1.0, 2.0)))
    erfc_inputs.update(2.0 * switch for switch in SWITCHES)
    erfc_inputs.update(1.0 - p for p in (0.5, 0.68, 0.75, 0.95, 0.99, 0.999))
    erfcinv_cases = []
    for y in sorted(erfc_inputs):
        value = reference.erfc_inverse(y)
        if not same_sign(value, float(erfcinv(y))):
            raise RuntimeError(f"erfcinv({y!r}) sign differs from the Cephes build")
        erfcinv_cases.append({"y_bits": bits(y), "erfcinv_bits": bits(value)})
    return {"normal_sf_cases": sf_cases, "normal_isf_cases": isf_cases,
            "erfcinv_cases": erfcinv_cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xsf-include", type=Path, required=True,
                        help=f"include directory from xsf {XSF_REVISION}")
    args = parser.parse_args()
    if (scipy.__version__, np.__version__, os.environ.get("FLEXIBLAS")) != (
        SCIPY_VERSION, "2.5.5", "netlib"
    ):
        parser.error("expected SciPy 1.18.0, NumPy 2.5.5 and FLEXIBLAS=netlib")
    with tempfile.TemporaryDirectory() as build:
        cases = normal_tail_cases(reference_build(args.xsf_include, build))
    document = {
        "provenance": {
            "reference": "scipy.stats.norm.sf, scipy.stats.norm.isf and scipy.special.erfcinv",
            "scipy_build": f"Cephes from SciPy {SCIPY_VERSION}",
            "architecture": platform.machine(),
            **cephes_build(),
            **portable_math_provenance(),
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "flexiblas": "netlib",
            "generator": Path(__file__).name,
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "command": "FLEXIBLAS=netlib "
                       "crates/sidereon-core/fixtures-generators/generate_cephes_oracles.sh "
                       "normal-tails",
        },
        **cases,
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
