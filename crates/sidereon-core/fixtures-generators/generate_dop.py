#!/usr/bin/env python3
"""Single-clock dilution of precision references from NumPy with netlib LAPACK.

The normal matrix is accumulated satellite by satellite as
``a += w * np.outer(h, h)`` for design rows ``h = [-e_x, -e_y, -e_z, 1]`` and
inverted by ``np.linalg.inv`` (Reference LAPACK 3.12.1 ``DGESV``). The position
block is rotated as ``r @ q[:3, :3] @ r.T`` with the geodetic ENU rotation,
GDOP takes ``np.trace``, and the other scalars are square roots of the ENU and
clock variances.

Some geometries have a normal matrix whose elimination pivots are tiny but
nonzero, so ``DGESV`` still returns a finite inverse. Where that inverse has a
negative variance, NumPy has no DOP; ``recovery_cases`` records those variances
and the exact DOP of the binary64 inputs from mpmath at 3000 bits. For weights
whose largest value is not a power of two, it also records the variances of
NumPy's inverse with the weights divided by the largest weight, which is a
different rounding of the same normal matrix.

Run with ``FLEXIBLAS=netlib``, ``NETLIB_REFERENCE`` set to the pinned netlib
backend (see ``statistics_reference.py``), and the portable-math shim in
``LD_PRELOAD`` with ``PORTABLE_MATH_COUNTS_FILE`` set.
"""

from __future__ import annotations

import json
import math
import platform
import struct
from pathlib import Path

import mpmath as mp
import numpy as np

from generate_dop_multi import enu_to_ecef_rotation, hx, los_ecef_from_az_el
from statistics_arithmetic import portable_math_provenance
from statistics_reference import verify_netlib

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dop_golden.json"


# The RTKLIB ``dops`` geometries are given at a receiver latitude and
# longitude in radians.
RTKLIB_RECEIVER_RAD = (0.7, -1.2)


def geometry(lat_deg: float, lon_deg: float, sats, radians: bool = False):
    """sats: list of (az_deg, el_deg, weight)."""
    lat_rad = lat_deg if radians else math.radians(lat_deg)
    lon_rad = lon_deg if radians else math.radians(lon_deg)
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


def inputs(lat_deg, lon_deg, lat_rad, lon_rad, los, weights, radians=False):
    unit = "rad" if radians else "deg"
    return {
        f"lat_{unit}_repr": repr(lat_deg),
        f"lon_{unit}_repr": repr(lon_deg),
        "lat_rad": hx(lat_rad),
        "lon_rad": hx(lon_rad),
        "weights": [hx(w) for w in weights],
        "los_ecef": [[hx(e[0]), hx(e[1]), hx(e[2])] for e in los],
    }


def matrix_hex(m):
    return [[hx(v) for v in row] for row in m]


def dop_variances(q, r):
    enu = r @ q[0:3, 0:3] @ r.T
    qe, qn, qu, qt = enu[0, 0], enu[1, 1], enu[2, 2], q[3, 3]
    return enu, [np.trace(q), qe + qn + qu, qe + qn, qu, qt]


def build_case(name: str, note: str, lat_deg: float, lon_deg: float, sats, radians=False):
    lat_rad, lon_rad, r, los, weights = geometry(lat_deg, lon_deg, sats, radians)
    a = normal_matrix(los, weights)
    q = np.linalg.inv(a)
    enu = r @ q[0:3, 0:3] @ r.T
    qe, qn, qu, qt = enu[0, 0], enu[1, 1], enu[2, 2], q[3, 3]
    return {
        "name": name,
        "note": note,
        "inputs": inputs(lat_deg, lon_deg, lat_rad, lon_rad, los, weights, radians),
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


def exact_dops(los, weights, r):
    """GDOP, PDOP, HDOP, VDOP and TDOP of the binary64 inputs, from mpmath at
    3000 bits: the design rows and the binary64 ENU rotation are exact, so
    the normal matrix is exact and only its inverse and the roots round."""
    with mp.workprec(3000):
        h = mp.matrix([[mp.mpf(-e[0]), mp.mpf(-e[1]), mp.mpf(-e[2]), 1] for e in los])
        w = mp.diag([mp.mpf(x) for x in weights])
        q = (h.T * w * h) ** -1
        rot = mp.matrix([[mp.mpf(float(x)) for x in row] for row in r])
        enu = rot * q[0:3, 0:3] * rot.T
        qe, qn, qu = enu[0, 0], enu[1, 1], enu[2, 2]
        variances = [sum(q[i, i] for i in range(4)), qe + qn + qu, qe + qn, qu, q[3, 3]]
        return [mp.nstr(mp.sqrt(v), 17) for v in variances]


def build_recovery_case(name: str, note: str, lat: float, lon: float, sats, radians=False):
    lat_rad, lon_rad, r, los, weights = geometry(lat, lon, sats, radians)
    a = normal_matrix(los, weights)
    _enu, variances = dop_variances(np.linalg.inv(a), r)
    return {
        "name": name,
        "note": note,
        "inputs": inputs(lat, lon, lat_rad, lon_rad, los, weights, radians),
        "expect": {
            "normal_matrix": matrix_hex(a),
            "numpy_dop_variances": [hx(v) for v in variances],
            "exact_dops_decimal": exact_dops(los, weights, r),
        },
    }


def from_bits(bits: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits, 16)))[0]


def build_recovery_case_from_bits(name: str, note: str, lat_bits, lon_bits, los_bits, w_bits):
    """A recovery case whose receiver, lines of sight and weights are given as
    binary64 bits, with the variances NumPy's inverse gives at the caller's
    weights and at the weights divided by the largest weight."""
    lat_rad, lon_rad = from_bits(lat_bits), from_bits(lon_bits)
    r = enu_to_ecef_rotation(lat_rad, lon_rad)
    los = [tuple(from_bits(b) for b in row) for row in los_bits]
    weights = [from_bits(b) for b in w_bits]
    a = normal_matrix(los, weights)
    _enu, variances = dop_variances(np.linalg.inv(a), r)
    largest = max(weights)
    scaled = normal_matrix(los, [w / largest for w in weights])
    _enu, scaled_variances = dop_variances(np.linalg.inv(scaled), r)
    return {
        "name": name,
        "note": note,
        "inputs": inputs(lat_rad, lon_rad, lat_rad, lon_rad, los, weights, radians=True),
        "expect": {
            "normal_matrix": matrix_hex(a),
            "numpy_dop_variances": [hx(v) for v in variances],
            "numpy_dop_variances_largest_weight_scaled": [hx(v) for v in scaled_variances],
            "exact_dops_decimal": exact_dops(los, weights, r),
        },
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
        build_case(
            "small_pivot_near_cone",
            "four satellites on the 30-degree cone and one 1e-5 degrees above it: full rank, "
            "with a normalized elimination pivot of about 25 eps",
            37.4, -122.1,
            [(0.0, 30.0, 1.0), (72.0, 30.0, 1.0), (144.0, 30.0, 1.0), (216.0, 30.0, 1.0),
             (288.0, 30.00001, 1.0)],
        ),
        build_case(
            "rtklib_rank_deficient_cone",
            "RTKLIB dops geometry rank_deficient_cone: one elevation, so the exact design is "
            "rank-deficient, but the rounded ECEF rows have rank 4 and DGESV meets no zero pivot",
            *RTKLIB_RECEIVER_RAD,
            [(0.0, 45.0, 1.0), (72.0, 45.0, 1.0), (144.0, 45.0, 1.0), (216.0, 45.0, 1.0),
             (288.0, 45.0, 1.0)],
            radians=True,
        ),
        build_case(
            "rtklib_receiver_coplanar",
            "RTKLIB dops geometry receiver_coplanar: every satellite on the horizon; the rounded "
            "ECEF rows have rank 4 and DGESV meets no zero pivot",
            *RTKLIB_RECEIVER_RAD,
            [(0.0, 0.0, 1.0), (90.0, 0.0, 1.0), (180.0, 0.0, 1.0), (270.0, 0.0, 1.0),
             (45.0, 0.0, 1.0)],
            radians=True,
        ),
    ]
    recovery_cases = [
        build_recovery_case(
            "rtklib_near_singular",
            "RTKLIB dops geometry near_singular: the rounded ECEF rows have rank 4, but the "
            "DGESV inverse has negative variances, so NumPy has no DOP",
            *RTKLIB_RECEIVER_RAD,
            [(0.0, 45.0, 1.0), (1e-06, 45.0, 1.0), (2e-06, 45.0, 1.0), (3e-06, 45.0, 1.0)],
            radians=True,
        ),
        build_recovery_case_from_bits(
            "weighted_cone_no_numpy_dop",
            "four satellites near one elevation with weights about 1.00, 1.39, 0.87 and 0.47: "
            "the rounded ECEF rows have rank 4, the DGESV inverse at these weights has negative "
            "variances, and the inverse at the weights divided by the largest has none",
            "0x3fd6b2fcf8ae02d8",
            "0xbfdde8fd75841227",
            [
                ["0x3fea6601f66d1948", "0xbfe01c907127bf32", "0xbfd06fb0f2e01619"],
                ["0x3fef100bb1d6cebf", "0xbfc3cc3d5d660ff0", "0xbfc788793b85b736"],
                ["0x3fe0263f8c8b1e91", "0xbfeb8003ef136e01", "0x3fb51486f168f872"],
                ["0x3fe73c53bb17f6df", "0xbfe50172ee1dc4d8", "0xbfca306699434386"],
            ],
            ["0x3fefdb5171b7469a", "0x3ff6455333222480", "0x3febd43afe016da2", "0x3fde56a2539d331f"],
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
            "mpmath": mp.__version__,
            **portable_math_provenance(),
        },
        "cases": cases,
        "singular_cases": singular_cases,
        "recovery_cases": recovery_cases,
    }
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(
        f"wrote {OUT} ({len(cases)} cases, {len(singular_cases)} singular, "
        f"{len(recovery_cases)} recovery)"
    )


if __name__ == "__main__":
    main()
