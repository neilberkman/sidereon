#!/usr/bin/env python3
"""SBAS protection levels from NumPy and SciPy on netlib BLAS and LAPACK.

Each case gives a receiver geodetic latitude and longitude, ECEF
line-of-sight rows ``e``, the clock column of each row and the one-sigma range
error ``sigma`` of each row, all as binary64. With ``W = diag(1 / sigma**2)``,
``V = diag(sigma**2)`` and ``R`` the geodetic ECEF-to-ENU rotation (rows east,
north, up, from ``math.sin`` and ``math.cos`` under the portable libm
preload), the reference evaluates

    G = [-e_x, -e_y, -e_z, one-hot clock columns]
    B = G.T @ W                                  DGEMM
    N = B @ G                                    DGEMM
    S = numpy.linalg.solve(N, B)                 DGESV
    E = R @ S[:3]                                DGEMM
    C = E @ V @ E.T                              DGEMM, DGEMM
    H = [[C[0, 0], C[0, 1]], [C[0, 1], C[1, 1]]]
    l = scipy.linalg.eigh(H, driver="evd")[0]    DSYEVD

and reports ``d_east = sqrt(C[0, 0])``, ``d_north = sqrt(C[1, 1])``,
``sigma_u = sqrt(C[2, 2])``, ``d_en = C[0, 1]`` (row east, column north),
``d_major = sqrt(l[1])``, and ``HPL = K_H d_major`` and ``VPL = K_V sigma_u``
for both DO-229 K sets.

Independent evaluation
----------------------
mpmath at 400 bits (more than 120 decimal digits) evaluates the same outputs
exactly for the binary64 inputs: the rows, the sigmas and the binary64
entries of ``R`` are exact, the weights are ``1 / sigma**2`` without
rounding, and ``S V S^T = N^-1`` for the exact ``N = G^T W G``, so the ENU
covariance is ``R N^-1[:3, :3] R^T``. The 2-norm and Skeel condition numbers
of the exact ``N`` are recorded beside each case.

Error bound
-----------
With ``u = 2^-53``, ``gamma(k) = k u / (1 - k u)`` and componentwise absolute
values, every bound below is rigorous for the reference arithmetic above:

* ``B``: ``|B^ - G^T W| <= gamma(3) |G^T| W`` (square, quotient, product).
* ``N``: ``|N^ - G^T W G| <= gamma(m) |B^| |G| + gamma(3) |G^T| W |G| =: dN``.
* DGESV: each column satisfies ``(N^ + dL) s^ = b^`` with
  ``|dL| <= gamma(3p) P^T |L^| |U^|`` for the computed factors, so
  ``S^ - S = N^-1 (dB - (dN_total) S^)`` exactly and
  ``|S^ - S| <= |N^-1| (gamma(3) |G^T| W + (dN + gamma(3p) P^T |L^| |U^|) |S^|) =: dS``.
* ``E``: ``|E^ - E| <= |R| dS + gamma(3) |R| |S^| =: dE``.
* ``C``: ``|C^_ab - C_ab| <= gamma(m + 2) sum_k |E^_ak| sigma_k^2 |E^_bk|
  + sum_k sigma_k^2 (dE_ak |E^_bk| + |E^_ak| dE_bk + dE_ak dE_bk) =: dC_ab``.
* Largest eigenvalue: by Weyl, the exact largest eigenvalues of ``H^`` and
  ``H`` differ by at most ``f = sqrt(dC_ee^2 + 2 dC_en^2 + dC_nn^2)``. DSYEVD
  of a 2x2 block takes the DSTEQR split, giving a diagonal entry within
  ``2 u lambda_max``, or DLAEV2, whose ``0.5 (a + c + rt)`` adds nonnegative
  terms within eight roundings; the DSYEVD and DSTEQR rescalings add at most
  four more. ``16 u lambda_max(H^)`` therefore bounds the eigensolve, and
  ``dl = f + 16 u (lambda_max + f)``.
* Square roots: ``|sqrt(x^) - sqrt(x)| <= dx / (sqrt(x) (1 + sqrt(1 - dx / x)))``
  plus ``u`` of the rounded root. Each K product adds ``u`` of its value.

The generator refuses a case whose reference output lies outside its bound.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg
from numpy._core import _multiarray_umath
from numpy.linalg import _umath_linalg
from scipy.linalg import _flapack

from statistics_arithmetic import bits, portable_math_provenance

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tests" / "fixtures" / "sbas_protection_netlib.json"
FP_FLAGS = "-ffp-contract=off -fno-fast-math"
REFERENCE_LAPACK = "3.12.1"
PRECISION_BITS = 400
U = mp.mpf(2) ** -53
EIGEN_ROUNDINGS = 16

# The DO-229 K sets of SbasKMultipliers: (name, K_H, K_V).
K_SETS = (("precision_approach", 6.0, 5.33), ("en_route_npa", 6.18, 5.33))


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def verified_numerics():
    """Library versions, and the FlexiBLAS backend and LAPACK behind each
    NumPy and SciPy routine the reference calls."""
    requirements = dict(
        line.split("==")
        for line in (HERE / "requirements.txt").read_text().splitlines()
        if "==" in line
    )
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "mpmath": mp.__version__}
    for name, version in versions.items():
        if version != requirements[name]:
            raise RuntimeError(f"{name} {requirements[name]} is required, found {version}")
    if os.environ.get("FLEXIBLAS") != "netlib":
        raise RuntimeError("FLEXIBLAS=netlib is required")

    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    configuration = {}
    for name, module, symbol in (
        ("numpy_blas", _multiarray_umath, "cblas_dgemm"),
        ("numpy_lapack", _umath_linalg, "dgesv_"),
        ("scipy_lapack", _flapack, "dsyevd_"),
    ):
        routine = getattr(ctypes.CDLL(module.__file__), symbol)
        info = DlInfo()
        if not dladdr(ctypes.cast(routine, ctypes.c_void_p), ctypes.byref(info)):
            raise RuntimeError(f"cannot identify the library behind {name}")
        library_path = Path(os.fsdecode(info.filename))
        if not library_path.name.startswith("libflexiblas.so"):
            raise RuntimeError(f"{name} uses {library_path.name}, expected FlexiBLAS")
        library = ctypes.CDLL(str(library_path))
        current_backend = library.flexiblas_current_backend
        current_backend.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
        current_backend.restype = ctypes.c_int
        backend = ctypes.create_string_buffer(256)
        current_backend(backend, len(backend))
        if backend.value != b"NETLIB":
            raise RuntimeError(f"{name} loaded {backend.value!r}, expected NETLIB")
        version = [ctypes.c_int() for _ in range(3)]
        get_version = library.flexiblas_get_version
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        get_version.restype = None
        get_version(*(ctypes.byref(part) for part in version))
        lapack = [ctypes.c_int() for _ in range(3)]
        ilaver = library.ilaver_
        ilaver.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        ilaver.restype = None
        ilaver(*(ctypes.byref(part) for part in lapack))
        lapack = ".".join(str(part.value) for part in lapack)
        if lapack != REFERENCE_LAPACK:
            raise RuntimeError(f"{name} loaded LAPACK {lapack}, expected {REFERENCE_LAPACK}")
        configuration[name] = {
            "library": library_path.name,
            "flexiblas": ".".join(str(part.value) for part in version),
            "backend": backend.value.decode("ascii"),
            "lapack": lapack,
            "symbol": symbol,
        }
    return versions | {"python": platform.python_version(), "blas_lapack": configuration}


def verify_contraction():
    """The loaded FlexiBLAS libraries come from the build in
    SBAS_NETLIB_LIBDIR and hold no fused multiply-add instruction."""
    root = Path(os.environ["SBAS_NETLIB_LIBDIR"]).resolve()
    if os.environ.get("SBAS_NETLIB_FP_FLAGS") != FP_FLAGS:
        raise RuntimeError(f"the netlib build must use {FP_FLAGS}")
    np.ones((2, 2)) @ np.ones((2, 2))
    np.linalg.solve(np.eye(2), np.eye(2))
    scipy.linalg.eigh(np.eye(2), driver="evd")
    loaded = {
        Path(fields[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and "libflexiblas" in fields[-1]
    }
    expected = {"libflexiblas.so.3.5", "libflexiblas_netlib.so", "libflexiblas_fallback_lapack.so"}
    if {p.name for p in loaded} != expected or any(not p.is_relative_to(root) for p in loaded):
        raise RuntimeError(f"unexpected FlexiBLAS libraries: {sorted(map(str, loaded))}")
    for path in sorted(loaded):
        assembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", path], text=True)
        if re.search(r"^\s*[0-9a-f]+:\s+(?:v?fn?m(?:add|sub)\w*|fml[as])\s", assembly, re.M):
            raise RuntimeError(f"fused multiply-add instruction in {path.name}")
    return FP_FLAGS


def rotation(lat_rad: float, lon_rad: float) -> np.ndarray:
    sp, cp = math.sin(lat_rad), math.cos(lat_rad)
    sl, cl = math.sin(lon_rad), math.cos(lon_rad)
    return np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


def los_from_az_el(az_deg: float, el_deg: float, r: np.ndarray) -> list[float]:
    az, el = math.radians(az_deg), math.radians(el_deg)
    cos_el = math.cos(el)
    enu = np.array([cos_el * math.sin(az), cos_el * math.cos(az), math.sin(el)])
    return [float(v) for v in r.T @ enu]


def design(los, clocks, n_clocks) -> np.ndarray:
    g = np.zeros((len(los), 3 + n_clocks))
    for row, e, clock in zip(g, los, clocks):
        row[:3] = [-e[0], -e[1], -e[2]]
        row[3 + clock] = 1.0
    return g


def matrix_bits(m) -> list[list[str]]:
    return [[bits(v) for v in row] for row in np.atleast_2d(m)]


def reference(r, g, sigma):
    """The reference arithmetic of the module docstring."""
    w = np.diag(1.0 / sigma**2)
    b = g.T @ w
    n = b @ g
    s = np.linalg.solve(n, b)
    lu, piv = scipy.linalg.lu_factor(n)
    if not np.array_equal(scipy.linalg.lu_solve((lu, piv), b), s, equal_nan=True):
        raise RuntimeError("DGETRF and DGETRS must reproduce the DGESV gain")
    e = r @ s[:3]
    c = e @ np.diag(sigma**2) @ e.T
    h = np.array([[c[0, 0], c[0, 1]], [c[0, 1], c[1, 1]]])
    eigenvalues, _ = scipy.linalg.eigh(h, driver="evd")
    stages = {
        "normal": n,
        "gain": s,
        "gain_enu": e,
        "covariance_enu": c,
        "horizontal_eigenvalues": eigenvalues,
    }
    with np.errstate(invalid="ignore"):
        d_east, d_north, sigma_u = (float(np.sqrt(c[i, i])) for i in range(3))
        d_major = float(np.sqrt(eigenvalues[1]))
    outputs = {
        "d_east_m": d_east,
        "d_north_m": d_north,
        "sigma_u_m": sigma_u,
        "d_en_m2": float(c[0, 1]),
        "d_major_m": d_major,
    }
    for name, k_h, k_v in K_SETS:
        outputs[f"hpl_m.{name}"] = k_h * d_major
        outputs[f"vpl_m.{name}"] = k_v * sigma_u
    return stages, outputs, (lu, piv, b)


def gamma(k: int):
    return k * U / (1 - k * U)


def mp_matrix(m):
    return mp.matrix([[mp.mpf(float(v)) for v in row] for row in np.atleast_2d(m)])


def mp_abs(m):
    return mp.matrix([[abs(m[i, j]) for j in range(m.cols)] for i in range(m.rows)])


def root_bound(x, dx):
    """Bound on |fl(sqrt(x^)) - sqrt(x)| for |x^ - x| <= dx."""
    if not 0 <= dx < x:
        raise RuntimeError("the covariance bound does not separate the variance from zero")
    root = mp.sqrt(x)
    exact = dx / (root * (1 + mp.sqrt(1 - dx / x)))
    return exact + U * (root + exact)


def independent(r, g, sigma, stages, factor):
    """Exact outputs, condition numbers and error bounds of the reference
    outputs, at PRECISION_BITS."""
    m, p = g.shape
    with mp.workprec(PRECISION_BITS):
        gm = mp_matrix(g)
        rm = mp_matrix(r)
        variance = [mp.mpf(float(v)) ** 2 for v in sigma]
        weight = mp.diag([1 / v for v in variance])
        normal = gm.T * weight * gm
        inverse = normal**-1
        covariance = rm * inverse[0:3, 0:3] * rm.T
        cee, cen, cnn, cuu = covariance[0, 0], covariance[0, 1], covariance[1, 1], covariance[2, 2]
        lam = (cee + cnn) / 2 + mp.sqrt(((cee - cnn) / 2) ** 2 + cen**2)
        spectrum = mp.eigsy(normal, eigvals_only=True)
        eigen = sorted(spectrum[i] for i in range(p))
        skeel_rows = mp_abs(inverse) * mp_abs(normal)
        skeel = max(sum(skeel_rows[i, j] for j in range(p)) for i in range(p))

        # Rounding bounds of the module docstring.
        lu, piv, b_hat = factor
        g_abs, s_hat = mp_abs(gm), mp_matrix(stages["gain"])
        d_b = gamma(3) * mp_abs(gm.T) * weight
        d_n = gamma(m) * mp_abs(mp_matrix(b_hat)) * g_abs + d_b * g_abs
        lower = mp.matrix(p, p)
        upper = mp.matrix(p, p)
        for i in range(p):
            for j in range(p):
                if i > j:
                    lower[i, j] = abs(mp.mpf(float(lu[i, j])))
                else:
                    upper[i, j] = abs(mp.mpf(float(lu[i, j])))
            lower[i, i] = 1
        order = list(range(p))
        for i, k in enumerate(piv):
            order[i], order[k] = order[k], order[i]
        lu_abs = lower * upper
        lu_unpermuted = mp.matrix(p, p)
        for i in range(p):
            for j in range(p):
                lu_unpermuted[order[i], j] = lu_abs[i, j]
        d_s = mp_abs(inverse) * (d_b + (d_n + gamma(3 * p) * lu_unpermuted) * mp_abs(s_hat))
        r_abs = mp_abs(rm)
        d_e = r_abs * d_s[0:3, :] + gamma(3) * r_abs * mp_abs(s_hat[0:3, :])
        e_hat = mp_abs(mp_matrix(stages["gain_enu"]))
        d_c = mp.matrix(3, 3)
        for a in range(3):
            for b in range(3):
                d_c[a, b] = sum(
                    gamma(m + 2) * e_hat[a, k] * variance[k] * e_hat[b, k]
                    + variance[k]
                    * (d_e[a, k] * e_hat[b, k] + e_hat[a, k] * d_e[b, k] + d_e[a, k] * d_e[b, k])
                    for k in range(m)
                )
        f = mp.sqrt(d_c[0, 0] ** 2 + 2 * d_c[0, 1] ** 2 + d_c[1, 1] ** 2)
        d_lam = f + EIGEN_ROUNDINGS * U * (lam + f)

        exact = {
            "d_east_m": mp.sqrt(cee),
            "d_north_m": mp.sqrt(cnn),
            "sigma_u_m": mp.sqrt(cuu),
            "d_en_m2": cen,
            "d_major_m": mp.sqrt(lam),
        }
        bound = {
            "d_east_m": root_bound(cee, d_c[0, 0]),
            "d_north_m": root_bound(cnn, d_c[1, 1]),
            "sigma_u_m": root_bound(cuu, d_c[2, 2]),
            "d_en_m2": d_c[0, 1],
            "d_major_m": root_bound(lam, d_lam),
        }
        for name, k_h, k_v in K_SETS:
            for key, k, base in ((f"hpl_m.{name}", k_h, "d_major_m"), (f"vpl_m.{name}", k_v, "sigma_u_m")):
                exact[key] = mp.mpf(k) * exact[base]
                bound[key] = mp.mpf(k) * bound[base] + U * mp.mpf(k) * (exact[base] + bound[base])
        conditioning = {
            "normal_2norm": mp.nstr(eigen[-1] / eigen[0], 6),
            "normal_skeel": mp.nstr(skeel, 6),
        }
        return exact, bound, conditioning


def round_up(x) -> float:
    """The binary64 value at or above a nonnegative mpf."""
    value = float(x)
    return value if mp.mpf(value) >= x else math.nextafter(value, math.inf)


def build_case(name, note, lat_rad, lon_rad, los, clocks, n_clocks, sigmas, elevations, extra=None):
    r = rotation(lat_rad, lon_rad)
    g = design(los, clocks, n_clocks)
    sigma = np.array(sigmas, dtype=float)
    stages, outputs, factor = reference(r, g, sigma)
    exact, bound, conditioning = independent(r, g, sigma, stages, factor)
    checks = {}
    for key, value in outputs.items():
        if not math.isfinite(value):
            raise RuntimeError(f"{name}: the reference {key} is not finite")
        with mp.workprec(PRECISION_BITS):
            error = abs(mp.mpf(value) - exact[key])
            if error > bound[key]:
                raise RuntimeError(f"{name}: {key} error {error} exceeds its bound {bound[key]}")
            checks[key] = {
                "exact": mp.nstr(exact[key], 40, strip_zeros=False),
                "bound": bits(round_up(bound[key])),
            }
    case = {
        "name": name,
        "note": note,
        "inputs": {
            "lat_rad": bits(lat_rad),
            "lon_rad": bits(lon_rad),
            "n_clocks": n_clocks,
            "clock_index": list(clocks),
            "los_ecef": matrix_bits(los),
            "elevation_rad": [bits(v) for v in elevations],
            "sigma_m": [bits(v) for v in sigmas],
        },
        "stages": {key: matrix_bits(value) for key, value in stages.items()},
        "outputs": {key: bits(value) for key, value in outputs.items()},
        "independent": checks,
        "conditioning": conditioning,
    }
    if extra:
        case["inputs"].update(extra)
    return case


def az_el_case(name, note, lat_deg, lon_deg, sats, n_clocks):
    """sats: (azimuth_deg, elevation_deg, clock_index, sigma_m)."""
    lat_rad, lon_rad = math.radians(lat_deg), math.radians(lon_deg)
    r = rotation(lat_rad, lon_rad)
    los = [los_from_az_el(az, el, r) for az, el, _clock, _sigma in sats]
    return build_case(
        name, note, lat_rad, lon_rad, los,
        [clock for _az, _el, clock, _sigma in sats], n_clocks,
        [sigma for _az, _el, _clock, sigma in sats],
        [math.radians(el) for _az, el, _clock, _sigma in sats],
        {
            "lat_deg": repr(lat_deg),
            "lon_deg": repr(lon_deg),
            "az_el_deg": [[repr(az), repr(el)] for az, el, _clock, _sigma in sats],
        },
    )


ORDINARY = [
    ("four_rows_opposed",
     "two opposed pairs at 60 and 30 degrees, the low pair with twice the sigma",
     0.0, 0.0,
     [(90.0, 60.0, 0, 1.0), (270.0, 60.0, 0, 1.0), (0.0, 30.0, 0, 2.0), (180.0, 30.0, 0, 2.0)], 1),
    ("five_rows_weighted",
     "five rows with sigmas 2, 1, 1.5, 1.2 and 1.8 m",
     0.0, 0.0,
     [(15.0, 15.0, 0, 2.0), (80.0, 70.0, 0, 1.0), (155.0, 25.0, 0, 1.5),
      (230.0, 55.0, 0, 1.2), (310.0, 35.0, 0, 1.8)], 1),
    ("seven_rows_asymmetric_weights",
     "seven rows whose sigmas range over a factor of ten without symmetry in azimuth",
     37.4, -122.1,
     [(12.0, 78.0, 0, 0.37), (64.0, 41.0, 0, 3.9), (118.0, 23.0, 0, 1.05),
      (171.0, 57.0, 0, 0.62), (226.0, 16.0, 0, 2.75), (283.0, 34.0, 0, 1.93),
      (334.0, 62.0, 0, 0.81)], 1),
    ("six_rows_polar",
     "receiver half a degree from the pole with asymmetric sigmas",
     89.5, 45.0,
     [(0.0, 30.0, 0, 1.1), (72.0, 45.0, 0, 0.75), (144.0, 20.0, 0, 2.3),
      (216.0, 60.0, 0, 0.5), (288.0, 35.0, 0, 1.6), (330.0, 10.0, 0, 3.4)], 1),
    ("eight_rows_two_clocks",
     "four rows on each of two clock columns with asymmetric sigmas",
     48.85, 2.35,
     [(10.0, 78.0, 0, 0.9), (75.0, 35.0, 0, 1.4), (140.0, 22.0, 0, 2.2),
      (200.0, 48.0, 0, 0.7), (250.0, 30.0, 1, 1.6), (305.0, 60.0, 1, 0.55),
      (340.0, 18.0, 1, 3.1), (95.0, 52.0, 1, 1.15)], 2),
    ("ten_rows_three_clocks",
     "four, three and three rows on three clock columns with asymmetric sigmas",
     -33.9, 151.2,
     [(20.0, 72.0, 0, 0.8), (90.0, 38.0, 0, 1.3), (150.0, 28.0, 0, 2.4),
      (190.0, 55.0, 0, 0.95), (240.0, 31.0, 1, 1.7), (290.0, 62.0, 1, 0.6),
      (330.0, 24.0, 1, 2.9), (0.0, 84.0, 2, 0.45), (120.0, 47.0, 2, 1.25),
      (265.0, 15.0, 2, 3.6)], 3),
]

# Correlated sweep: rows along +-x and +-z with 1e-8 m sigmas and along +-y
# with sigmas b1 and b2, at 45 degrees latitude and longitude.
SWEEP_AXES = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
              (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]


def sweep_case(index: int):
    b1 = 10.0 + (index % 10)
    b2 = 17.0 + (index // 10) * 2.0
    lat = lon = math.radians(45.0)
    return build_case(
        f"correlated_{index:02}",
        f"correlated sweep pair {index}: b1 = {b1!r}, b2 = {b2!r}",
        lat, lon, [list(axis) for axis in SWEEP_AXES], [0] * 6, 1,
        [1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8, b1, b2], [0.5] * 6,
        {"lat_deg": "45.0", "lon_deg": "45.0", "pair": [repr(b1), repr(b2)]},
    )


def main() -> None:
    numerics = verified_numerics()
    fp_flags = verify_contraction()
    ordinary = [az_el_case(*spec) for spec in ORDINARY]
    sweep = [sweep_case(index) for index in range(50)]
    doc = {
        "schema": "sidereon-core/sbas_protection_netlib.v1",
        "provenance": numerics | portable_math_provenance() | {
            "generator": "fixtures-generators/generate_sbas_protection.sh",
            "netlib_fp_flags": fp_flags,
            "weights": "1.0 / sigma**2",
            "normal": "(G.T @ diag(w)) @ G, DGEMM",
            "gain": "numpy.linalg.solve(N, G.T @ diag(w)), DGESV",
            "enu_projection": "R @ S[:3], DGEMM",
            "covariance": "(E @ diag(sigma**2)) @ E.T, DGEMM",
            "horizontal_eigenproblem": "scipy.linalg.eigh([[C_ee, C_en], [C_en, C_nn]], "
                                       "driver='evd', lower=True), DSYEVD",
            "k_sets": {name: {"k_h": bits(k_h), "k_v": bits(k_v)} for name, k_h, k_v in K_SETS},
            "independent": f"mpmath {mp.__version__} at {PRECISION_BITS} bits",
            "bits": "IEEE 754 binary64, big-endian hexadecimal",
        },
        "ordinary": ordinary,
        "correlated": sweep,
    }
    OUT.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(f"wrote {OUT} ({len(ordinary)} ordinary, {len(sweep)} correlated)")


if __name__ == "__main__":
    main()
