"""Assemble the differential rover fixture from the RTKLIB driver's output.

For each case, RTKLIB's returned state and its double-precision inverse normal
matrix `Q` are the inputs. Each covariance block is doubled. The ECEF block is
`2 Q`, and the local block is `2 R Q R^T`. `R` holds the east, north and up rows
at the Skyfield 1.54 geodetic position of the returned state. Elementary
functions come from the portable libm preload, and the products from NumPy
`matmul` on netlib Reference BLAS built without contraction. The baseline is
the returned position less the base position, and its length is NumPy
`linalg.norm`.

Each case also records the single-point solver's default solve of the same
corrected rover, formed by default_solve.py from SciPy's trust-region solve and
RTKLIB's rows and steps (rover_rows.c).

usage: assemble.py <driver output> <navigation file> <fixture>
"""

import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from default_solve import RoverRows, default_solve  # noqa: E402
from generate_spp_trf_solution import (  # noqa: E402
    DEFAULT_SOLVER_FTOL,
    DEFAULT_SOLVER_GTOL,
    DEFAULT_SOLVER_MAX_NFEV,
    DEFAULT_SOLVER_XTOL,
    verified_numerics,
    verify_contraction,
)
from spp_reference_model import geodetic  # noqa: E402
from statistics_arithmetic import portable_math_provenance  # noqa: E402

NX = 9


def value(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def bits(number: float) -> str:
    return struct.pack(">d", float(number)).hex()


def matrix_bits(matrix) -> list[list[str]]:
    return [[bits(entry) for entry in row] for row in np.asarray(matrix).tolist()]


def unfused_products() -> dict:
    """Check that NumPy's products round each multiplication before adding.

    The second product rounds to 1 on its own but is 1 - 2**-54 before rounding,
    so a fused multiply-add gives -2**-54 and separate operations give zero.
    """
    x = np.array([-1.0, 1.0 + 2.0**-27, 0.0])
    y = np.array([1.0, 1.0 - 2.0**-27, 0.0])
    matrix = np.stack([x, x, x])
    results = {
        "dot": bits(np.dot(x, y)),
        "matmul": bits((matrix @ np.stack([y, y, y], axis=1))[0, 0]),
    }
    if results["dot"] != bits(0.0) or results["matmul"] != bits(0.0):
        raise RuntimeError(f"fused products: {results}")
    return results


def enu_rotation(latitude: float, longitude: float) -> np.ndarray:
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    return np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )


def assemble(case: dict) -> dict:
    solution = case["solution"]
    state = [value(entry) for entry in solution["state"]]
    q = [value(entry) for entry in solution["inverse_normal_column_major"]]
    covariance = np.array(
        [[q[row + column * NX] for column in range(3)] for row in range(3)], dtype=np.float64
    )
    position = np.array(state[:3], dtype=np.float64)
    base = np.array([value(entry) for entry in case["base_position"]], dtype=np.float64)
    latitude, longitude, height = geodetic(tuple(position.tolist()))
    rotation = enu_rotation(latitude, longitude)
    local = rotation @ covariance @ rotation.T
    baseline = position - base
    return {
        "geodetic_rad_m": [bits(latitude), bits(longitude), bits(height)],
        "enu_rotation": matrix_bits(rotation),
        "ecef_m2": matrix_bits(2.0 * covariance),
        "enu_m2": matrix_bits(2.0 * local),
        "baseline_vector_m": [bits(entry) for entry in baseline.tolist()],
        "baseline_m": bits(np.linalg.norm(baseline)),
    }


def main() -> None:
    raw, navigation, output = map(Path, sys.argv[1:])
    netlib_flags = verify_contraction(
        os.environ["SOURCE_NETLIB_LIBDIR"], os.environ["SOURCE_NETLIB_FP_FLAGS"]
    )
    numerics = verified_numerics()
    products = unfused_products()
    import skyfield

    document = json.loads(raw.read_text())
    rover = RoverRows(os.environ["DGNSS_ROVER_ROWS"], str(navigation))
    for case in document["cases"]:
        case["assembly"] = assemble(case)
        case["default_solve"] = default_solve(rover, case)
    sources = [
        HERE / "driver.c", HERE / "rover_rows.c", HERE / "generate.sh",
        Path(__file__).resolve(), HERE / "default_solve.py",
    ]
    document["provenance"] = {
        "generator": "fixtures-generators/rtklib_dgnss_oracle/generate.sh",
        "rtklib": "rtklibexplorer/RTKLIB demo5 " + os.environ["RTKLIB_REVISION"],
        "rtklib_flags": os.environ["RTKLIB_FLAGS"],
        "cc": os.environ["RTKLIB_CC"],
        "portable_libm": "0.2.16",
        "skyfield": skyfield.__version__,
        "numerics": numerics,
        "netlib_fp_flags": netlib_flags,
        "unfused_products": products,
        "default_solve": {
            "trust_region": "SciPy least_squares method=trf tr_solver=exact jac=2-point",
            "ftol": DEFAULT_SOLVER_FTOL,
            "xtol": DEFAULT_SOLVER_XTOL,
            "gtol": DEFAULT_SOLVER_GTOL,
            "max_nfev": DEFAULT_SOLVER_MAX_NFEV,
            "rows": "RTKLIB demo5 rescode and estpos steps (rover_rows.c), Skyfield geodetic",
            "covariance": "mpmath inverse of the exact weighted normal matrix, 256 bits",
        },
        "generator_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "inputs": {
            "nav/" + navigation.name: hashlib.sha256(navigation.read_bytes()).hexdigest()
        },
        "arithmetic": portable_math_provenance(),
    }
    output.write_text(json.dumps(document, indent=1) + "\n")


if __name__ == "__main__":
    main()
