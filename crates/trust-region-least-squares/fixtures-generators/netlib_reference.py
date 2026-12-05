"""NumPy and SciPy numerical reference provenance."""

import hashlib
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import lapack

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "sidereon-core" / "fixtures-generators")
)
from statistics_arithmetic import portable_math_provenance

PACKAGES = {"numpy": "2.5.5", "scipy": "1.18.0"}
LAPACK_VERSION = (3, 12, 1)
BUILD = {
    "libflexiblas.so.3.5": (
        "6163b25dc4962d0aa77096f1cd6f2de747fdd1d2",
        "41682f8394f1fd0d0c4c78d8fcdd88812d5a9fbfe0c4a7bdac9d0b46a1e4b5de",
    ),
    "libflexiblas_netlib.so": (
        "4b0d99d4b8d60dfb207097b7f340403bce37d23c",
        "f6b2c7f1a590954765e2a8370b92caeacd14567a5c57c864d26ce4f10e029c0f",
    ),
    "libflexiblas_fallback_lapack.so": (
        "d666d7e15744f4663705e7fe0b6bf86b01f605c2",
        "8f602c69324db52a84313e6fdfe485e98d7e429a7609acff850b75ca07aa3716",
    ),
}


@lru_cache(maxsize=1)
def require_netlib():
    if os.environ.get("FLEXIBLAS", "").lower() != "netlib":
        raise RuntimeError("FLEXIBLAS=netlib is required")
    for library in (np, scipy):
        config = library.__config__.CONFIG
        if config["Build Dependencies"]["blas"]["name"].lower() != "flexiblas":
            raise RuntimeError(f"{library.__name__} requires FlexiBLAS")
        if library.__version__ != PACKAGES[library.__name__]:
            raise RuntimeError(f"{library.__name__} must be {PACKAGES[library.__name__]}")

    if lapack.ilaver() != LAPACK_VERSION:
        raise RuntimeError(f"loaded LAPACK version is {lapack.ilaver()}")
    # Exercise BLAS and LAPACK before inspecting the loaded libraries.
    np.ones((2, 2)) @ np.ones((2, 2))
    lapack.dgesdd(np.eye(2))
    loaded = {
        Path(fields[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and "libflexiblas" in fields[-1]
    }
    if {path.name for path in loaded} != BUILD.keys() or len(loaded) != len(BUILD):
        raise RuntimeError("unexpected FlexiBLAS libraries are loaded")
    for path in loaded:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != BUILD[path.name][1]:
            raise RuntimeError(f"unexpected build of {path.name}")

    lapack_path = next(p for p in loaded if p.name == "libflexiblas_fallback_lapack.so")
    secular = subprocess.check_output(
        ["objdump", "-d", "--disassemble=dlasd4_", lapack_path], text=True
    )
    if not re.search(r"\bf(?:n?madd|n?msub)\b", secular):
        raise RuntimeError("expected contraction in the loaded LAPACK build")


def reference_provenance():
    require_netlib()
    return {
        **PACKAGES,
        "blas": "netlib",
        "lapack": ".".join(map(str, LAPACK_VERSION)),
        "flexiblas": "3.5.0",
        "compiler": "GNU Fortran 16.1.1 20260703",
        "fp_contract": "-ffp-contract=fast (compiler default)",
        "binaries": {
            name: {"build_id": build_id, "sha256": digest}
            for name, (build_id, digest) in BUILD.items()
        },
        **portable_math_provenance(),
    }
