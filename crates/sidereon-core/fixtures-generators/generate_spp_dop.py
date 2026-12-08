#!/usr/bin/env python3
"""Weighted DOP at the recorded SPP solution geometry, from NumPy with netlib.

The normal matrix accumulates ``a += w * np.outer(h, h)`` for design rows
``h = [-e_x, -e_y, -e_z, 1]`` and ``np.linalg.inv`` inverts it (Reference
LAPACK 3.12.1 ``DGESV``). The position block is rotated as
``r @ q[:3, :3] @ r.T`` with the geodetic ENU rotation and GDOP takes
``np.trace``. Run in the environment ``generate_dop.py`` describes.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from generate_dop_multi import enu_to_ecef_rotation
from rust_libm_port import bits, fb
from statistics_arithmetic import portable_math_provenance
from statistics_reference import verify_netlib

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def decode(value):
    return fb(int(value, 16))


def dop(fixture):
    geometry = fixture["dop_geometry"]
    los = [[decode(x) for x in line] for line in geometry["los_ecef"]]
    weights = [decode(fixture["used_sat_geometry"][sat]["weight"])
               for sat in fixture["used_sats"]]
    a = np.zeros((4, 4))
    for e, w in zip(los, weights, strict=True):
        row = np.array([-e[0], -e[1], -e[2], 1.0])
        a += w * np.outer(row, row)
    q = np.linalg.inv(a)
    r = enu_to_ecef_rotation(decode(geometry["latitude_rad"]), decode(geometry["longitude_rad"]))
    enu = r @ q[0:3, 0:3] @ r.T
    qe, qn, qu, qt = enu[0, 0], enu[1, 1], enu[2, 2], q[3, 3]
    return {
        name: f"0x{bits(math.sqrt(variance)):016x}"
        for name, variance in {
            "gdop": np.trace(q),
            "pdop": qe + qn + qu,
            "hdop": qe + qn,
            "vdop": qu,
            "tdop": qt,
        }.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    geometries = json.loads(args.geometry.read_text()) if args.geometry else {}
    linear_algebra = verify_netlib()
    paths = sorted(FIXTURES.glob("spp_trace_*.json"))
    docs = []
    for path in paths:
        doc = json.loads(path.read_text())
        fixture = doc["fixture"]
        if fixture["level"] in geometries:
            fixture["dop_geometry"] = geometries[fixture["level"]]
        fixture["dop"] = dop(fixture)
        docs.append(doc)
    reference = {
        "numpy": np.__version__,
        "linear_algebra": linear_algebra,
        "inverse": "DGESV",
        **portable_math_provenance(),
    }
    for path, doc in zip(paths, docs):
        doc["fixture"]["dop_reference"] = reference
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
