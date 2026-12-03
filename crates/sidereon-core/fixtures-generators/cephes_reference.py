"""SciPy Cephes reference with floating-point contraction disabled."""

import ctypes
import hashlib
import subprocess
from pathlib import Path

SCIPY_VERSION = "1.18.0"
XSF_REVISION = "f7b85f505a94fd398024478d2e747b01dd2d7a6d"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-fast-math",
         "-fno-builtin", "-fPIC", "-shared"]
SOURCE = """
#include "xsf/cephes/chdtr.h"
#include "xsf/cephes/ndtr.h"

extern "C" double chi2_ppf(double p, double dof) {
    return 2 * xsf::cephes::igami(dof / 2, p);
}

extern "C" double chi2_isf(double p, double dof) {
    return xsf::cephes::chdtri(dof, p);
}

extern "C" double normal_cdf(double x) {
    return xsf::cephes::ndtr(x);
}
"""


def cephes_reference(include, build):
    library = Path(build) / "cephes.so"
    subprocess.run(
        ["g++", *FLAGS, "-I", include, "-x", "c++", "-", "-o", library],
        input=SOURCE,
        text=True,
        check=True,
    )
    reference = ctypes.CDLL(str(library))
    for function, arity in ((reference.chi2_ppf, 2), (reference.chi2_isf, 2),
                            (reference.normal_cdf, 1)):
        function.argtypes = [ctypes.c_double] * arity
        function.restype = ctypes.c_double
    return reference


def cephes_build():
    return {
        "scipy_version": SCIPY_VERSION,
        "xsf_revision": XSF_REVISION,
        "compiler": "gcc " + subprocess.check_output(
            ["g++", "-dumpfullversion"], text=True
        ).strip(),
        "compiler_flags": FLAGS,
        "cephes_reference_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
