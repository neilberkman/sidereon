"""Artifact identities for the statistics references."""

import ctypes
import hashlib
import importlib.util
import os
import subprocess
from pathlib import Path

from numpy._core import _multiarray_umath
from numpy.linalg import _umath_linalg

from cephes_reference import FLAGS, cephes_build


NETLIB_SHA256 = {
    "dispatcher": "41682f8394f1fd0d0c4c78d8fcdd88812d5a9fbfe0c4a7bdac9d0b46a1e4b5de",
    "backend": "31e89798eeba569dbca9bdb285c8fec6339132e96a00cea585559c0c910cd64c",
    "lapack": "bc63287a692ed0ee5587e961b89616382d447ca46c204c62b5ccc7deb97bb46c",
    "blas": "9e54cacbbbe77b0e91c5f4bde71ae1edbc2b069ffab5978c3de024184a9a1107",
    "cblas": "72ae8a436cf082f251af3a2453b647ce9df0908fe6fe49f504840a289adacc4e",
}
SWILK_SHA256 = "bf0a6ffd113a332cced9cb7c30f97d4dba862b9ab041b8ec51028caa778b6f45"


# SciPy's chi2.sf evaluates Cephes chdtrc(df, x) = igamc(df / 2, x / 2).
CHI_SQUARE_TAIL_SOURCE = """
#include "xsf/cephes/chdtr.h"

extern "C" double chi2_sf(double x, double dof) {
    return xsf::cephes::chdtrc(dof, x);
}
"""


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def loaded_library(path):
    return ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)


def symbol_owner(symbol):
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = (ctypes.c_void_p, ctypes.POINTER(DlInfo))
    info = DlInfo()
    if not dladdr(symbol, ctypes.byref(info)):
        raise RuntimeError(f"cannot identify the artifact providing {symbol.__name__}")
    return Path(os.fsdecode(info.filename)).resolve(strict=True)


def verify_sha256(path, expected, name):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"{name} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def verify_netlib():
    if os.environ.get("FLEXIBLAS", "").lower() != "netlib":
        raise RuntimeError("FLEXIBLAS=netlib is required")

    blas = loaded_library(_multiarray_umath.__file__)
    lapack = loaded_library(_umath_linalg.__file__)
    dispatchers = {
        symbol_owner(symbol) for symbol in (blas.cblas_dgemm, lapack.dgesv_, lapack.dsyevd_)
    }
    if len(dispatchers) != 1:
        raise RuntimeError("expected a single BLAS and LAPACK dispatcher")
    dispatcher_path = dispatchers.pop()
    verified = {
        "dispatcher": verify_sha256(dispatcher_path, NETLIB_SHA256["dispatcher"], "FlexiBLAS")
    }
    dispatcher = loaded_library(dispatcher_path)
    backend_path = Path(os.environ["NETLIB_REFERENCE"]).resolve(strict=True)
    verified["backend"] = verify_sha256(backend_path, NETLIB_SHA256["backend"], "Netlib backend")
    load = dispatcher.flexiblas_load_backend_library
    load.argtypes = (ctypes.c_char_p,)
    switch = dispatcher.flexiblas_switch
    switch.argtypes = (ctypes.c_int,)
    backend_id = load(os.fsencode(backend_path))
    if backend_id < 0 or switch(backend_id) != 0:
        raise RuntimeError("cannot activate the pinned Netlib backend")
    name = ctypes.create_string_buffer(4096)
    current = dispatcher.flexiblas_current_backend
    current.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
    if current(name, len(name)) <= 0 or name.value != os.fsencode(backend_path):
        raise RuntimeError("the pinned Netlib artifact must be the active FlexiBLAS backend")

    backend = loaded_library(backend_path)
    lapack_path = symbol_owner(backend.dgesv_)
    if any(symbol_owner(symbol) != lapack_path for symbol in (backend.dsyevd_, backend.ilaver_)):
        raise RuntimeError("expected DGESV, DSYEVD and ILAVER from the same LAPACK artifact")
    verified["lapack"] = verify_sha256(lapack_path, NETLIB_SHA256["lapack"], "LAPACK")
    for artifact, symbol in (
        ("blas", backend.dgemm_),
        ("cblas", backend.cblas_dgemm),
    ):
        verified[artifact] = verify_sha256(symbol_owner(symbol), NETLIB_SHA256[artifact], artifact)
    version = [ctypes.c_int() for _ in range(3)]
    backend.ilaver_(*(ctypes.byref(part) for part in version))
    reported = ".".join(str(part.value) for part in version)
    if reported != "3.12.0":
        raise RuntimeError(f"unexpected LAPACK runtime version {reported}")

    return {
        "name": "netlib",
        "lapack": "3.12.1",
        "lapack_runtime_version": reported,
        "source_sha256": "2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422",
        "contraction": False,
        "artifact_sha256": verified,
    }


def load_swilk():
    path = Path(os.environ["SWILK_REFERENCE"]).resolve(strict=True)
    digest = verify_sha256(path, SWILK_SHA256, "SciPy SWILK")
    spec = importlib.util.spec_from_file_location("_ansari_swilk_statistics", path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise RuntimeError("expected the SWILK native artifact")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    loaded_library(path)
    return reference.swilk, {
        "routine": "swilk",
        "algorithm": "AS R94",
        "source_version": "1.18.0",
        "source_sha256": "09cebe2adbe24ad0871401ce2343d440cdd8d34304a97ba74e5692f1451dbbf6",
        "contraction": False,
        "artifact_sha256": digest,
    }


def chi_square_tail(include, build):
    """Build SciPy's chi-square survival function with the Cephes reference flags."""
    library = Path(build) / "chi_square_tail.so"
    subprocess.run(
        ["g++", *FLAGS, "-I", include, "-x", "c++", "-", "-o", library],
        input=CHI_SQUARE_TAIL_SOURCE,
        text=True,
        check=True,
    )
    reference = ctypes.CDLL(str(library))
    reference.chi2_sf.argtypes = [ctypes.c_double, ctypes.c_double]
    reference.chi2_sf.restype = ctypes.c_double
    return reference.chi2_sf, {
        **cephes_build(),
        "routine": "chdtrc",
        "statistics_reference_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
