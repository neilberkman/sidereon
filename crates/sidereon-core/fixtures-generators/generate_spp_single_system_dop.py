#!/usr/bin/env python3
"""Unit-weight DOP on the final rows of a one-system SPP solution, from NumPy.

The geometry file holds the line-of-sight rows of the GPS-only L0 solution and
its geodetic latitude and longitude, as written by the ignored test
``spp::tests::one_system_dop_geometry_input`` with ``SPP_DOP_GEOMETRY`` set to
the file. The normal matrix accumulates ``a += w * np.outer(h, h)`` with
``w = 1`` for design rows ``h = [-e_x, -e_y, -e_z, 1]``, and ``np.linalg.inv``
inverts it (Reference LAPACK 3.12.1 ``DGESV``). The ECEF position block of the
inverse is rotated as ``r @ q[:3, :3] @ r.T`` with the geodetic ENU rotation,
GDOP takes ``np.trace``, and the other scalars are square roots of the ENU and
clock variances. ``generate_spp_single_system_dop.sh`` writes the geometry
file and runs this script with ``FLEXIBLAS=netlib``, ``NETLIB_REFERENCE`` set
to the backend from ``build_netlib_reference.sh`` (a pinned artifact set in
``statistics_reference.py``) and the portable-math preload.

The rows come from the solve, whose trust-region stage follows the SciPy 1.18.0
fits in ``spp_trf_solution.json``. Those fits ran on FlexiBLAS 3.5.0 and netlib
3.12.1 built with ``-ffp-contract=off -fno-fast-math``. The provenance records
that build under ``solve`` and the generator command under ``command``.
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

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "spp_single_system_dop.json"
SOLVE_REFERENCE = OUT.with_name("spp_trf_solution.json")
NO_CONTRACTION = "-ffp-contract=off -fno-fast-math"
COMMAND = (
    "PYTHON=<NumPy 2.5.5, SciPy 1.18.0, mpmath 1.4.1, Skyfield 1.54> "
    "fixtures-generators/generate_spp_single_system_dop.sh"
)


def solve_reference():
    """The netlib build of the SciPy fits that the solve's trust-region stage follows."""
    provenance = json.loads(SOLVE_REFERENCE.read_text())["provenance"]
    flags = provenance.get("netlib_fp_flags")
    if flags != NO_CONTRACTION:
        raise RuntimeError(f"{SOLVE_REFERENCE.name} records netlib built with {flags!r}")
    lapack = provenance["blas_lapack"]["scipy_lapack"]
    return {
        "trust_region_reference": SOLVE_REFERENCE.name,
        "scipy": provenance["scipy"],
        "flexiblas": lapack["version"],
        "lapack": lapack["lapack"],
        "netlib_fp_flags": flags,
    }


def word(value):
    return f"0x{bits(value):016x}"


def decode(text):
    return fb(int(text, 16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text())
    linear_algebra = verify_netlib()

    los = [[decode(x) for x in row] for row in geometry["los_ecef"]]
    a = np.zeros((4, 4))
    for e in los:
        row = np.array([-e[0], -e[1], -e[2], 1.0])
        a += 1.0 * np.outer(row, row)
    q = np.linalg.inv(a)
    r = enu_to_ecef_rotation(decode(geometry["latitude_rad"]), decode(geometry["longitude_rad"]))
    enu = r @ q[0:3, 0:3] @ r.T
    qe, qn, qu, qt = enu[0, 0], enu[1, 1], enu[2, 2], q[3, 3]
    variances = {
        "gdop": np.trace(q),
        "pdop": qe + qn + qu,
        "hdop": qe + qn,
        "vdop": qu,
        "tdop": qt,
    }
    doc = {
        "schema": "sidereon-gnss/spp-single-system-dop.v1",
        "note": "GPS-only L0 solution: unit-weight single-clock DOP on its final rows",
        "geometry": geometry,
        "expect": {
            "normal_matrix": [[word(v) for v in row] for row in a],
            "cofactor_matrix": [[word(v) for v in row] for row in q],
            "enu_position_block": [[word(v) for v in row] for row in enu],
            **{name: word(math.sqrt(v)) for name, v in variances.items()},
        },
        "provenance": {
            "numpy": np.__version__,
            "linear_algebra": linear_algebra,
            "inverse": "DGESV",
            "solve": solve_reference(),
            "command": COMMAND,
            **portable_math_provenance(),
        },
    }
    OUT.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
