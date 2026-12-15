"""Static reference-station carrier coordinate assembly.

Each case gives a surveyed reference coordinate and two independently
specified carrier baselines, one standing for the integer-fixed solve and one
for the float solve. Each baseline has a full positive-definite ECEF covariance
with cross terms and nonzero code and phase double-difference residual rows
over several epochs. The two baselines share their epochs and satellites, with
unequal row counts across epochs, and differ in every value. Rows within an
epoch are not in satellite order.

Expected values for each baseline:
- rover position: `numpy.add` of the reference coordinate and the baseline;
- geodetic latitude and longitude (rad) and height (m): Skyfield 1.54
  `wgs84.geographic_position_of` at the rover position, through
  `spp_reference_model.geodetic`;
- baseline length: `numpy.linalg.norm` of the baseline;
- ENU covariance: RTKLIB demo5 `covenu` at that latitude and longitude;
- per-epoch code, phase and combined residual RMS:
  `numpy.sqrt(numpy.mean(numpy.square(r)))` over the epoch's code rows, its
  phase rows, and its code rows followed by its phase rows, each in row order.

The baseline and ECEF covariance are reported as given. Which baseline the
station reports for each integer status, and the lexical order of an epoch's
used satellites, have no reference counterpart: the tests lock them.
"""

import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import skyfield

from spp_reference_model import geodetic
from statistics_arithmetic import bits, portable_math_provenance


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "tests" / "fixtures" / "rtk" / "static_reference_station_assembly.json"
FP_FLAGS = "-ffp-contract=off -fno-fast-math"
REFERENCE_LAPACK = "3.12.1"

# Satellites, in row order, for each epoch that has rows. Epoch indices skip
# values so that an epoch without rows has no diagnostic.
CASES = [
    {
        "name": "wettzell_short",
        "reference_m": [4075580.3111, 931854.0543, 4801568.2808],
        "fixed_baseline_m": [-1.11983, -0.68466, 0.90894],
        "float_baseline_m": [-1.09315, -0.71027, 0.94371],
        "fixed_covariance_m2": [
            [4.1e-6, 1.3e-6, -0.9e-6],
            [1.3e-6, 2.7e-6, 0.6e-6],
            [-0.9e-6, 0.6e-6, 6.2e-6],
        ],
        "float_covariance_m2": [
            [3.6e-4, -1.1e-4, 1.7e-4],
            [-1.1e-4, 2.2e-4, -0.8e-4],
            [1.7e-4, -0.8e-4, 5.9e-4],
        ],
        "epochs": [
            (0, ["G13", "G05", "G29", "G02", "G20", "G07", "G15", "G18", "G26"]),
            (1, ["G05", "G13", "G02", "G20"]),
            (3, ["G26", "G05", "G13", "G02", "G20", "G07"]),
            (4, ["G13"]),
            (6, ["G07", "G02", "G05", "G13", "G20"]),
        ],
        "seed": 20261215,
    },
    {
        "name": "santiago_medium",
        "reference_m": [1769693.2316, -5044574.1477, -3468321.0912],
        "fixed_baseline_m": [-8312.44171, 2795.03684, -5120.77346],
        "float_baseline_m": [-8312.37052, 2794.99031, -5120.67015],
        "fixed_covariance_m2": [
            [2.31e-5, -0.87e-5, 1.12e-5],
            [-0.87e-5, 3.94e-5, -1.46e-5],
            [1.12e-5, -1.46e-5, 4.58e-5],
        ],
        "float_covariance_m2": [
            [7.7e-4, 2.9e-4, -3.1e-4],
            [2.9e-4, 9.3e-4, 1.8e-4],
            [-3.1e-4, 1.8e-4, 1.24e-3],
        ],
        "epochs": [
            (0, ["G10", "G24", "G12", "G15", "G25", "G32", "G29", "G31"]),
            (1, ["G24", "G12", "G10"]),
            (2, ["G31", "G10", "G12", "G15", "G24", "G25", "G26", "G29", "G32", "G05"]),
            (5, ["G12", "G24"]),
        ],
        "seed": 20261216,
    },
    {
        "name": "ny_alesund_long",
        "reference_m": [1202433.8721, 252632.3125, 6237772.5491],
        "fixed_baseline_m": [27.34162, -153.77818, 4.99371],
        "float_baseline_m": [27.29874, -153.71493, 5.08102],
        "fixed_covariance_m2": [
            [1.07e-5, 0.24e-5, 0.61e-5],
            [0.24e-5, 0.83e-5, -0.19e-5],
            [0.61e-5, -0.19e-5, 2.95e-5],
        ],
        "float_covariance_m2": [
            [2.6e-4, 0.4e-4, 1.3e-4],
            [0.4e-4, 1.9e-4, -0.7e-4],
            [1.3e-4, -0.7e-4, 7.1e-4],
        ],
        "epochs": [
            (2, ["E11", "G08", "E36", "G27", "G16", "G10", "E04"]),
            (3, ["G08", "E11", "G27", "G16", "G10", "E04", "E36", "G21", "E09", "G32", "E24"]),
            (4, ["G27", "G16"]),
            (7, ["G16", "E11", "G08", "E04", "G27"]),
        ],
        "seed": 20261217,
    },
]


def flexiblas_provenance():
    """FlexiBLAS NETLIB from the build that keeps multiplication and addition separate."""
    if (np.__version__, skyfield.__version__) != ("2.5.5", "1.54"):
        raise RuntimeError(f"NumPy 2.5.5 and Skyfield 1.54 are required, found "
                           f"{np.__version__} and {skyfield.__version__}")
    root = Path(os.environ["STATION_NETLIB_LIBDIR"]).resolve()
    if os.environ.get("FLEXIBLAS") != "netlib" or os.environ["STATION_NETLIB_FP_FLAGS"] != FP_FLAGS:
        raise RuntimeError("the NETLIB backend built with separate multiplication and addition is required")
    np.linalg.norm(np.ones(3))
    np.ones((2, 2)) @ np.ones((2, 2))
    np.linalg.cholesky(np.eye(2))
    loaded = {
        Path(fields[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6 and "libflexiblas" in fields[-1]
    }
    expected = {"libflexiblas.so.3.5", "libflexiblas_netlib.so", "libflexiblas_fallback_lapack.so"}
    if {p.name for p in loaded} != expected or any(not p.is_relative_to(root) for p in loaded):
        raise RuntimeError(f"unexpected FlexiBLAS libraries: {sorted(loaded)}")
    for path in sorted(loaded):
        assembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", path], text=True)
        if re.search(r"^\s*[0-9a-f]+:\s+(?:v?fn?m(?:add|sub)\w*|fml[as])\s", assembly, re.M):
            raise RuntimeError(f"fused multiply-add instruction in {path.name}")
    library = ctypes.CDLL(str(root / "libflexiblas.so.3.5"))
    current_backend = library.flexiblas_current_backend
    current_backend.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    current_backend.restype = ctypes.c_int
    backend = ctypes.create_string_buffer(128)
    if current_backend(backend, len(backend)) <= 0 or backend.value != b"NETLIB":
        raise RuntimeError(f"NumPy loaded {backend.value!r}, expected NETLIB")
    version = [ctypes.c_int() for _ in range(3)]
    library.flexiblas_get_version.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
    library.flexiblas_get_version(*(ctypes.byref(part) for part in version))
    lapack = [ctypes.c_int() for _ in range(3)]
    library.ilaver_.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
    library.ilaver_(*(ctypes.byref(part) for part in lapack))
    lapack = ".".join(str(part.value) for part in lapack)
    if lapack != REFERENCE_LAPACK:
        raise RuntimeError(f"LAPACK {lapack} loaded, expected {REFERENCE_LAPACK}")
    return {
        "flexiblas": ".".join(str(part.value) for part in version),
        "backend": backend.value.decode("ascii"),
        "lapack": lapack,
        "fp_flags": FP_FLAGS,
    }


def rtklib_covenu():
    library = ctypes.CDLL(os.environ["STATION_RTKLIB"])
    pointer = ctypes.POINTER(ctypes.c_double)
    library.covenu.argtypes = [pointer, pointer, pointer]
    library.covenu.restype = None

    def covenu(position_rad_m, covariance_m2):
        # RTKLIB matrices are column-major.
        enu = (ctypes.c_double * 9)()
        library.covenu((ctypes.c_double * 3)(*position_rad_m),
                       (ctypes.c_double * 9)(*np.asarray(covariance_m2).flatten(order="F")), enu)
        return np.array(enu[:]).reshape(3, 3, order="F")

    return covenu


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def branch(reference_m, baseline_m, covariance_m2, rows, code_m, phase_m, covenu):
    reference = np.array(reference_m, dtype=np.float64)
    baseline = np.array(baseline_m, dtype=np.float64)
    covariance = np.array(covariance_m2, dtype=np.float64)
    if not np.array_equal(covariance, covariance.T) or np.count_nonzero(covariance) != 9:
        raise ValueError("covariance must be symmetric with nonzero cross terms")
    np.linalg.cholesky(covariance)
    if np.count_nonzero(code_m) != len(rows) or np.count_nonzero(phase_m) != len(rows):
        raise ValueError("residuals must be nonzero")
    position = np.add(reference, baseline)
    lat_rad, lon_rad, height_m = geodetic(tuple(float(value) for value in position))
    epochs = []
    for epoch_index in sorted({epoch for epoch, _ in rows}):
        members = [i for i, (epoch, _) in enumerate(rows) if epoch == epoch_index]
        code = code_m[members]
        phase = phase_m[members]
        epochs.append({
            "epoch_index": epoch_index,
            "used_satellites": sorted({rows[i][1] for i in members}),
            "code_rms_m": bits(rms(code)),
            "phase_rms_m": bits(rms(phase)),
            "rms_m": bits(rms(np.concatenate((code, phase)))),
        })
    return {
        "baseline_m": [bits(value) for value in baseline],
        "covariance_ecef_m2": [[bits(value) for value in row] for row in covariance],
        "code_m": [bits(value) for value in code_m],
        "phase_m": [bits(value) for value in phase_m],
        "expected": {
            "position_m": [bits(value) for value in position],
            "geodetic_rad_m": [bits(lat_rad), bits(lon_rad), bits(height_m)],
            "baseline_length_m": bits(float(np.linalg.norm(baseline))),
            "covariance_enu_m2": [
                [bits(value) for value in row]
                for row in covenu((lat_rad, lon_rad, height_m), covariance)
            ],
            "epochs": epochs,
        },
    }


def flatten_expected(expected):
    values = [*expected["position_m"], *expected["geodetic_rad_m"], expected["baseline_length_m"]]
    values.extend(value for row in expected["covariance_enu_m2"] for value in row)
    for epoch in expected["epochs"]:
        values.extend((epoch["code_rms_m"], epoch["phase_rms_m"], epoch["rms_m"]))
    return values


def case(spec, covenu):
    rows = [(epoch, sat) for epoch, sats in spec["epochs"] for sat in sats]
    rng = np.random.default_rng(spec["seed"])
    branches = {}
    for name in ("fixed", "float"):
        code_m = rng.normal(0.0, 0.6, len(rows))
        phase_m = rng.normal(0.0, 0.003, len(rows))
        branches[name] = branch(
            spec["reference_m"], spec[f"{name}_baseline_m"], spec[f"{name}_covariance_m2"],
            rows, code_m, phase_m, covenu,
        )
    fixed = flatten_expected(branches["fixed"]["expected"])
    float_ = flatten_expected(branches["float"]["expected"])
    if len(fixed) != len(float_) or any(a == b for a, b in zip(fixed, float_)):
        raise ValueError(f"{spec['name']}: the two baselines share an expected value")
    return {
        "name": spec["name"],
        "reference_m": [bits(value) for value in spec["reference_m"]],
        "rows": [{"epoch_index": epoch, "satellite_id": sat} for epoch, sat in rows],
        "fixed": branches["fixed"],
        "float": branches["float"],
    }


def main():
    numerics = flexiblas_provenance()
    covenu = rtklib_covenu()
    cases = [case(spec, covenu) for spec in CASES]
    provenance = {
        "generator": "fixtures-generators/generate_static_reference_station.sh",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "skyfield": skyfield.__version__,
        "blas_lapack": numerics,
        "rtklib": {
            "revision": os.environ["STATION_RTKLIB_REVISION"],
            "cflags": os.environ["STATION_RTKLIB_CFLAGS"],
            "functions": ["covenu", "xyz2enu", "matmul"],
        },
        "operations": {
            "position": "numpy.add(reference, baseline)",
            "geodetic": f"Skyfield {skyfield.__version__} wgs84.geographic_position_of "
                        "(latitude.radians, longitude.radians, elevation.km * 1000)",
            "baseline_length": "numpy.linalg.norm(baseline)",
            "covariance_enu": "RTKLIB covenu at the Skyfield latitude and longitude",
            "rms": "numpy.sqrt(numpy.mean(numpy.square(r))); combined r is code rows then phase rows",
            "residuals": "numpy.random.default_rng(seed): code normal(0, 0.6), phase normal(0, 0.003)",
        },
    } | portable_math_provenance()
    data = {"provenance": provenance, "cases": cases}
    text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    temporary = OUTPUT.with_name("." + OUTPUT.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(OUTPUT)
    print(f"wrote {OUTPUT.relative_to(HERE.parent)}", file=sys.stderr)


if __name__ == "__main__":
    main()
