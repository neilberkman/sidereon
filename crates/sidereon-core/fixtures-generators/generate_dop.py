#!/usr/bin/env python3
"""Single-clock dilution of precision references from NumPy with netlib LAPACK.

The normal matrix is accumulated satellite by satellite as
``a += w * np.outer(h, h)`` for design rows ``h = [-e_x, -e_y, -e_z, 1]`` and
inverted by ``np.linalg.inv`` (Reference LAPACK 3.12.1 ``DGESV``). The position
block is rotated as ``r @ q[:3, :3] @ r.T`` with the geodetic ENU rotation,
GDOP takes ``np.trace``, and the other scalars are square roots of the ENU and
clock variances.

Run with ``FLEXIBLAS=netlib``, ``NETLIB_REFERENCE`` set to the pinned netlib
backend (see ``statistics_reference.py``), and the portable-math shim in
``LD_PRELOAD`` with ``PORTABLE_MATH_COUNTS_FILE`` set.
"""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import numpy as np

from generate_dop_multi import enu_to_ecef_rotation, hx, los_ecef_from_az_el
from statistics_arithmetic import portable_math_provenance
from statistics_reference import verify_netlib

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dop_golden.json"


def geometry(lat_deg: float, lon_deg: float, sats):
    """sats: list of (az_deg, el_deg, weight)."""
    lat_rad = math.radians(lat_deg)
    lon_rad = math.radians(lon_deg)
    r = enu_to_ecef_rotation(lat_rad, lon_rad)
    los = [los_ecef_from_az_el(az, el, r) for (az, el, _w) in sats]
    weights = [w for (_az, _el, w) in sats]
    return lat_rad, lon_rad, r, los, weights


def normal_matrix(los, weights):
    a = np.zeros((4, 4))
    for e, w in zip(los, weights):
        row = np.array([-e[0], -e[1], -e[2], 1.0])
        a += w * np.outer(row, row)
    return a


def inputs(lat_deg, lon_deg, lat_rad, lon_rad, los, weights):
    return {
        "lat_deg_repr": repr(lat_deg),
        "lon_deg_repr": repr(lon_deg),
        "lat_rad": hx(lat_rad),
        "lon_rad": hx(lon_rad),
        "weights": [hx(w) for w in weights],
        "los_ecef": [[hx(e[0]), hx(e[1]), hx(e[2])] for e in los],
    }


def matrix_hex(m):
    return [[hx(v) for v in row] for row in m]


def build_case(name: str, note: str, lat_deg: float, lon_deg: float, sats):
    lat_rad, lon_rad, r, los, weights = geometry(lat_deg, lon_deg, sats)
    a = normal_matrix(los, weights)
    q = np.linalg.inv(a)
    enu = r @ q[0:3, 0:3] @ r.T
    qe, qn, qu, qt = enu[0, 0], enu[1, 1], enu[2, 2], q[3, 3]
    return {
        "name": name,
        "note": note,
        "inputs": inputs(lat_deg, lon_deg, lat_rad, lon_rad, los, weights),
        "expect": {
            "normal_matrix": matrix_hex(a),
            "cofactor_matrix": matrix_hex(q),
            "enu_pos_block": matrix_hex(enu),
            "gdop": hx(math.sqrt(np.trace(q))),
            "pdop": hx(math.sqrt(qe + qn + qu)),
            "hdop": hx(math.sqrt(qe + qn)),
            "vdop": hx(math.sqrt(qu)),
            "tdop": hx(math.sqrt(qt)),
        },
    }


def build_singular_case(name: str, note: str, lat_deg: float, lon_deg: float, sats):
    lat_rad, lon_rad, _r, los, weights = geometry(lat_deg, lon_deg, sats)
    a = normal_matrix(los, weights)
    try:
        np.linalg.inv(a)
        numpy_inverse = "finite"
    except np.linalg.LinAlgError as error:
        numpy_inverse = f"LinAlgError: {error}"
    return {
        "name": name,
        "note": note,
        "inputs": inputs(lat_deg, lon_deg, lat_rad, lon_rad, los, weights),
        "expect": {"normal_matrix": matrix_hex(a), "numpy_inverse": numpy_inverse},
    }


def main() -> None:
    linear_algebra = verify_netlib()
    cases = [
        build_case(
            "four_sats_symmetric",
            "minimal four-satellite spread: zenith and three at 30 degrees, unit weights",
            37.4, -122.1,
            [(0.0, 90.0, 1.0), (0.0, 30.0, 1.0), (120.0, 30.0, 1.0), (240.0, 30.0, 1.0)],
        ),
        build_case(
            "six_sats_good",
            "well-distributed six-satellite geometry, unit weights",
            48.85, 2.35,
            [(15.0, 72.0, 1.0), (80.0, 35.0, 1.0), (140.0, 20.0, 1.0),
             (200.0, 48.0, 1.0), (260.0, 27.0, 1.0), (320.0, 58.0, 1.0)],
        ),
        build_case(
            "weighted_elevation",
            "southern site, power-of-two elevation weights",
            -33.9, 151.2,
            [(10.0, 80.0, 4.0), (95.0, 40.0, 2.0), (170.0, 25.0, 1.0),
             (250.0, 12.0, 0.5), (300.0, 55.0, 3.0)],
        ),
        build_case(
            "weighted_non_dyadic",
            "weights that are not powers of two, so w * (h_i * h_j) and (h_i * w) * h_j differ by rounding",
            45.0, -75.0,
            [(5.0, 25.0, 1.0), (80.0, 35.0, 0.9), (155.0, 55.0, 1.2),
             (235.0, 40.0, 0.8), (310.0, 65.0, 1.1), (20.0, 15.0, 0.7)],
        ),
        build_case(
            "poor_geometry_clustered",
            "equator, satellites clustered in one quadrant: large DOP",
            0.0, 30.0,
            [(30.0, 20.0, 1.0), (40.0, 50.0, 1.0), (55.0, 30.0, 1.0),
             (65.0, 45.0, 1.0), (70.0, 25.0, 1.0)],
        ),
        build_case(
            "polar_site",
            "high-latitude receiver exercises the ENU rotation extremes",
            89.5, 45.0,
            [(0.0, 30.0, 1.0), (72.0, 45.0, 1.0), (144.0, 20.0, 1.0),
             (216.0, 60.0, 1.0), (288.0, 35.0, 1.0)],
        ),
        build_case(
            "equatorial_prime_meridian",
            "lat=lon=0 so the ENU rotation has zero sin(phi) and sin(lam) terms",
            0.0, 0.0,
            [(0.0, 60.0, 1.0), (90.0, 30.0, 1.0), (180.0, 45.0, 1.0), (270.0, 20.0, 1.0)],
        ),
        build_case(
            "twelve_sats_mixed_weights",
            "twelve satellites with mixed weights, longer accumulation",
            -22.5, 133.0,
            [(az, el, w) for az, el, w in zip(
                [3.0, 33.0, 61.0, 94.0, 122.0, 151.0, 183.0, 212.0, 244.0, 275.0, 301.0, 333.0],
                [71.0, 18.0, 42.0, 27.0, 63.0, 11.0, 36.0, 52.0, 23.0, 47.0, 31.0, 66.0],
                [1.0, 0.3, 0.8, 0.6, 1.0, 0.2, 0.7, 0.9, 0.5, 0.8, 0.6, 1.0],
            )],
        ),
    ]
    singular_cases = [
        build_singular_case(
            "only_three_sats",
            "three satellites: the 4x4 normal matrix is rank-deficient",
            10.0, 20.0,
            [(0.0, 45.0, 1.0), (120.0, 45.0, 1.0), (240.0, 30.0, 1.0)],
        ),
        build_singular_case(
            "duplicate_directions",
            "four identical line-of-sight rows: rank 1",
            10.0, 20.0,
            [(60.0, 40.0, 1.0)] * 4,
        ),
    ]
    doc = {
        "schema": "sidereon-gnss/dop.v2",
        "provenance": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "linear_algebra": linear_algebra,
            "inverse": "DGESV",
            **portable_math_provenance(),
        },
        "cases": cases,
        "singular_cases": singular_cases,
    }
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {OUT} ({len(cases)} cases, {len(singular_cases)} singular)")


if __name__ == "__main__":
    main()
