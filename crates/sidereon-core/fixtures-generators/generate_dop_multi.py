#!/usr/bin/env python3
"""Multi-system dilution of precision and covariance ellipse references."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import mpmath as mp
import numpy as np

from cephes_reference import XSF_REVISION, cephes_build, cephes_reference
from statistics_arithmetic import bits, portable_math_provenance
from statistics_reference import verify_netlib

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dop_multi_golden.json"


def hx(value: float) -> str:
    return float(value).hex()


def enu_to_ecef_rotation(lat_rad: float, lon_rad: float):
    """ECEF->ENU rotation R; ENU->ECEF is R^T (used to map LOS into ECEF)."""
    sp, cp = math.sin(lat_rad), math.cos(lat_rad)
    sl, cl = math.sin(lon_rad), math.cos(lon_rad)
    return np.array(
        [
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ]
    )


def los_ecef_from_az_el(az_deg: float, el_deg: float, r_ecef_to_enu: np.ndarray):
    az, el = math.radians(az_deg), math.radians(el_deg)
    cos_el = math.cos(el)
    enu = np.array([cos_el * math.sin(az), cos_el * math.cos(az), math.sin(el)])
    return r_ecef_to_enu.T @ enu


def build_case(name: str, note: str, lat_deg: float, lon_deg: float, sats, n_clocks: int):
    """sats: list of (az_deg, el_deg, weight, clock_index)."""
    lat_rad = math.radians(lat_deg)
    lon_rad = math.radians(lon_deg)
    r = enu_to_ecef_rotation(lat_rad, lon_rad)

    los = [los_ecef_from_az_el(az, el, r) for (az, el, _w, _c) in sats]
    weights = [w for (_az, _el, w, _c) in sats]
    clock_index = [c for (_az, _el, _w, c) in sats]

    p = 3 + n_clocks
    a = np.zeros((p, p))
    for k, e in enumerate(los):
        row = np.zeros(p)
        row[0], row[1], row[2] = -e[0], -e[1], -e[2]
        row[3 + clock_index[k]] = 1.0
        a += weights[k] * np.outer(row, row)

    q = np.linalg.inv(a)

    qpos = q[0:3, 0:3]
    enu = r @ qpos @ r.T
    qe, qn, qu = enu[0, 0], enu[1, 1], enu[2, 2]

    gdop = math.sqrt(np.trace(q))
    pdop = math.sqrt(qe + qn + qu)
    hdop = math.sqrt(qe + qn)
    vdop = math.sqrt(qu)
    tdop = math.sqrt(q[3, 3])
    per_system_tdop = [math.sqrt(q[3 + i, 3 + i]) for i in range(n_clocks)]

    return {
        "name": name,
        "note": note,
        "inputs": {
            "lat_deg_repr": repr(lat_deg),
            "lon_deg_repr": repr(lon_deg),
            "lat_rad": hx(lat_rad),
            "lon_rad": hx(lon_rad),
            "n_clocks": n_clocks,
            "clock_index": clock_index,
            "weights": [hx(w) for w in weights],
            "los_ecef": [[hx(e[0]), hx(e[1]), hx(e[2])] for e in los],
        },
        "expect": {
            "gdop": hx(gdop),
            "pdop": hx(pdop),
            "hdop": hx(hdop),
            "vdop": hx(vdop),
            "tdop": hx(tdop),
            "per_system_tdop": [hx(v) for v in per_system_tdop],
        },
    }


MAX = sys.float_info.max


def reference_axis(eigenvalue: float, scale: float):
    """The reference axis, or None where the reference is not finite."""
    squared = eigenvalue * scale
    return bits(math.sqrt(squared)) if squared >= 0.0 and math.isfinite(squared) else None


def exact_axes(a: float, b: float, c: float, scale: float):
    """Semi-axes of the exact eigenvalues, for checks where the reference fails."""
    mp.mp.prec = 5000
    a, b, c, scale = (mp.mpf(v) for v in (a, b, c, scale))
    major = (a + c) / 2 + mp.sqrt(((a - c) / 2) ** 2 + b**2)
    minor = (a * c - b**2) / major if major else mp.mpf(0)
    return [bits(float(mp.sqrt(value * scale))) for value in (major, minor)]


def ellipse_case(reference, a, b, c, confidence, *, check_degree_order=False):
    eigenvalues, eigenvectors = np.linalg.eigh([[a, b], [b, c]])
    minor, major = (float(v) for v in eigenvalues)
    east, north = eigenvectors[:, 1]
    if east < 0:
        east, north = -east, -north
    orientation = math.atan2(north, east)
    if check_degree_order and bits(orientation * 180.0 / math.pi) == bits(
        orientation * (180.0 / math.pi)
    ):
        raise RuntimeError("ellipse orientation must distinguish the degree conversion orders")
    # SciPy's chi2.ppf(p, 2) is 2 * gammaincinv(1, p), Cephes igami.
    scale = reference.chi2_ppf(confidence, 2.0)
    case = {
        "covariance": [bits(a), bits(b), bits(c)],
        "confidence": bits(confidence),
        "chi_square_scale": bits(scale),
        "semi_major": reference_axis(major, scale),
        "semi_minor": reference_axis(minor, scale),
        "unit_semi_major": reference_axis(major, 1.0),
        "unit_semi_minor": reference_axis(minor, 1.0),
        "orientation_rad": bits(orientation),
    }
    exact = {}
    for prefix, factor in (("", scale), ("unit_", 1.0)):
        for field, value in zip(("semi_major", "semi_minor"), exact_axes(a, b, c, factor)):
            if case[prefix + field] is None:
                exact[prefix + field] = value
    if exact:
        case["exact"] = exact
    return case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xsf-include", type=Path, required=True,
                        help=f"include directory from xsf {XSF_REVISION}")
    args = parser.parse_args()
    linear_algebra = verify_netlib()
    with tempfile.TemporaryDirectory() as build:
        write_fixture(linear_algebra, cephes_reference(args.xsf_include, build))


def write_fixture(linear_algebra, reference) -> None:
    cases = []

    # GPS (clock 0) + Galileo (clock 1): 7 satellites, 3 + 2 = 5 parameters.
    cases.append(
        build_case(
            "gps_galileo_seven",
            "GPS+Galileo, two clock columns, mixed weights",
            lat_deg=45.0,
            lon_deg=10.0,
            sats=[
                (10.0, 78.0, 1.0, 0),
                (75.0, 35.0, 0.9, 0),
                (140.0, 22.0, 1.1, 0),
                (200.0, 48.0, 0.7, 0),
                (250.0, 30.0, 1.3, 1),
                (305.0, 60.0, 0.8, 1),
                (340.0, 18.0, 1.0, 1),
            ],
            n_clocks=2,
        )
    )

    # GPS (clock 0) + BeiDou (clock 1): 8 satellites, well spread.
    cases.append(
        build_case(
            "gps_beidou_eight",
            "GPS+BeiDou, two clock columns, mixed weights",
            lat_deg=-22.5,
            lon_deg=133.0,
            sats=[
                (5.0, 70.0, 1.0, 0),
                (55.0, 40.0, 1.2, 0),
                (110.0, 25.0, 0.8, 0),
                (165.0, 55.0, 1.0, 0),
                (210.0, 33.0, 0.9, 1),
                (260.0, 65.0, 1.1, 1),
                (300.0, 20.0, 0.7, 1),
                (350.0, 45.0, 1.0, 1),
            ],
            n_clocks=2,
        )
    )

    # GPS + Galileo + BeiDou: three clock columns, 9 satellites.
    cases.append(
        build_case(
            "gps_galileo_beidou_nine",
            "GPS+Galileo+BeiDou, three clock columns, unit weights",
            lat_deg=51.5,
            lon_deg=-0.13,
            sats=[
                (20.0, 72.0, 1.0, 0),
                (90.0, 38.0, 1.0, 0),
                (150.0, 28.0, 1.0, 0),
                (190.0, 55.0, 1.0, 1),
                (240.0, 31.0, 1.0, 1),
                (290.0, 62.0, 1.0, 1),
                (330.0, 24.0, 1.0, 2),
                (0.0, 84.0, 1.0, 2),
                (120.0, 47.0, 1.0, 2),
            ],
            n_clocks=3,
        )
    )

    ellipses = [
        ellipse_case(reference, *case)
        for case in [
            (9., 2., 4., 0.95),
            (9., 2., 4., 0.),
            (4., -2., 9., 0.80),
            (4., 2., 9., 0.50),
            (9., 0., 4., 0.95),
            (4., -0., 9., 0.95),
            (4., 0., 4., 0.95),
            (4., 2., 1., 0.95),
            (4., 1., 2., 0.95),
            (9e200, 2e200, 4e200, 0.95),
            (9e-200, 2e-200, 4e-200, 0.95),
            # Scaling into DSYEVD's range takes the smaller entry to zero.
            (MAX, 0., 1e-200, 0.95),
            (2.0**1023, 2.0**179, 2.0**-663, 0.95),
            # The eigenvalue or its product with the scale overflows.
            (MAX, MAX, MAX, 0.95),
            (MAX, 0., MAX, 0.95),
            (MAX, 0., 1., 0.95),
            # Singular blocks whose rounded smaller eigenvalue is positive or
            # negative, and a nonsingular block with a negative one.
            (1., 3., 9., 0.95),
            (1., 7., 49., 0.95),
            (float.fromhex("0x1.146a7ea1825bcp+0"), float.fromhex("0x1.87bf31260289ep+1"),
             float.fromhex("0x1.159955f134dc1p+3"), 0.95),
            # Subnormal entries, and axes whose squares underflow to zero.
            (7 * 2.0**-1074, 2 * 2.0**-1074, 3 * 2.0**-1074, 0.95),
            (4e-300, 0., 1e-300, 1e-300),
        ]
    ]
    ellipses.append(
        ellipse_case(reference, 1., 3 * 2.0**-52, 2., 0.95, check_degree_order=True)
    )

    doc = {
        "schema": "sidereon-gnss/dop_multi.v2",
        "provenance": {
            "numpy": np.__version__,
            "mpmath": mp.__version__,
            "linear_algebra": linear_algebra,
            "chi_square_quantile": cephes_build(),
            "inverse": "DGESV",
            "symmetric_eigenproblem": "DSYEVD",
            **portable_math_provenance(),
        },
        "cases": cases,
        "ellipses": ellipses,
    }
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {OUT} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
