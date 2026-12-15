"""Earth-fixed topocentric azimuth, elevation and range from Skyfield 1.55.

Inputs: three `wgs84.latlon` stations, and for each a target 20000 km away at
one azimuth and at elevations 1e-6 degrees below, at and above each of eight
masks. A target is the station's `itrs_xyz` plus the transpose of the
station's `_R_latlon` applied to a north-east-up offset, evaluated in
coordinate order in binary64; only the target is kept.

Expected values: Skyfield's own routine for a topocentric position. The
displacement `Distance(km=target).au - station.itrs_xyz.au` is rotated by
`skyfield.functions.mxv` with the station's `_R_latlon` and converted by
`skyfield.functions.to_spherical`; `Angle.degrees` and `Distance.km` give the
units. For the row at a mask, the mask is that row's Skyfield elevation.

`fixtures-generators/generate_skyfield_topocentric.sh` runs this with
`FLEXIBLAS=netlib`, NumPy 2.5.5 built with `-ffp-contract=off` and without CPU
baseline or dispatch kernels, and the portable `libm` 0.2.16 shim preloaded;
`skyfield_reference.configure` routes Skyfield's elementary functions to the
C library, which the shim provides. It rewrites the Skyfield rows and
provenance of `integrity_quality_scipy_skyfield.json`.
"""

import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path
import sys

import numpy as np
from numpy._core import _multiarray_umath
import skyfield
from skyfield import functions
from skyfield.constants import AU_KM
from skyfield.toposlib import wgs84
from skyfield.units import Angle, Distance

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "integrity_quality_scipy_skyfield.json"
sys.path.insert(0, str(ROOT.parents[1] / "fixtures-generators"))
from skyfield_reference import blas_provenance, configure
from statistics_arithmetic import portable_math_provenance

SKYFIELD_VERSION = "1.55"
FLEXIBLAS_VERSION = "3.5.0"
REFERENCE = (
    "skyfield.functions.mxv(GeographicPosition._R_latlon, "
    "Distance(km=target).au - GeographicPosition.itrs_xyz.au), then "
    "skyfield.functions.to_spherical, Angle.degrees and Distance.km"
)
SITES = [(51.5, -0.1, 0.011), (40.7, -74.0, 0.010), (-33.86, 151.21, 0.058)]
MASKS = (11.0, 15.0, 22.0, 30.0, 44.0, 60.0, 69.0, 88.0)
OFFSETS = (-1e-6, 0.0, 1e-6)
RANGE_KM = 20000.0


def reference_math():
    """Reject any reference other than the pinned one; return its settings."""
    if skyfield.__version__ != SKYFIELD_VERSION:
        raise RuntimeError(
            f"requires Skyfield {SKYFIELD_VERSION}, got {skyfield.__version__}"
        )
    configure()
    compilers = np.__config__.CONFIG["Compilers"]
    if (any("-ffp-contract=off" not in compilers[name]["args"].split() for name in ("c", "c++"))
            or _multiarray_umath.__cpu_baseline__ or _multiarray_umath.__cpu_dispatch__):
        raise RuntimeError("NumPy requires scalar kernels with FP contraction disabled")
    blas = blas_provenance()
    version = [ctypes.c_int() for _ in range(3)]
    ctypes.CDLL(_multiarray_umath.__file__).flexiblas_get_version(
        *(ctypes.byref(part) for part in version)
    )
    flexiblas = ".".join(str(part.value) for part in version)
    if flexiblas != FLEXIBLAS_VERSION:
        raise RuntimeError(f"requires FlexiBLAS {FLEXIBLAS_VERSION}, got {flexiblas}")
    shim = portable_math_provenance()
    return {
        "numpy_version": np.__version__,
        "numpy_c_args": compilers["c"]["args"],
        "numpy_cpp_args": compilers["c++"]["args"],
        "numpy_cpu_baseline": list(_multiarray_umath.__cpu_baseline__),
        "numpy_cpu_dispatch": list(_multiarray_umath.__cpu_dispatch__),
        "blas": blas,
        "flexiblas_version": flexiblas,
        "netlib": "Reference BLAS/LAPACK 3.12.1",
        "libc": shim["libc"],
        "portable_math_shim": shim["portable_math_shim"],
    }


def bits(value):
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def dot(a, b):
    result = 0.0
    for x, y in zip(a, b):
        result += float(x) * float(y)
    return result


def skyfield_inputs():
    """Stations, targets and nominal masks."""
    inputs = []
    for site_index, (lat, lon, height) in enumerate(SITES):
        observer = wgs84.latlon(lat, lon, elevation_m=height * 1000.0)
        origin = [float(x) for x in observer.itrs_xyz.au]
        rotation = observer._R_latlon
        azimuth = math.radians(37.0 + site_index * 71.0)
        for mask in MASKS:
            for offset in OFFSETS:
                elevation = math.radians(mask + offset)
                horizontal = RANGE_KM * math.cos(elevation)
                local = (
                    horizontal * math.cos(azimuth),
                    horizontal * math.sin(azimuth),
                    RANGE_KM * math.sin(elevation),
                )
                inputs.append({
                    "station": (lat, lon, height),
                    "observer": observer,
                    "target_km": [
                        p * AU_KM + dot(row, local) for p, row in zip(origin, rotation.T)
                    ],
                    "mask_deg": mask,
                    "offset_deg": offset,
                })
    return inputs


def skyfield_expected(observer, target_km):
    displacement = Distance(km=np.array(target_km)).au - observer.itrs_xyz.au
    position = functions.mxv(observer._R_latlon, displacement)
    radius, altitude, bearing = functions.to_spherical(position)
    return (
        float(Angle(radians=bearing).degrees),
        float(Angle(radians=altitude).degrees),
        float(Distance(au=radius).km),
    )


_settings = {}


def skyfield_cases():
    math_settings = reference_math()
    before = math_settings["portable_math_shim"]["intercepted_functions"]
    cases = []
    for case in skyfield_inputs():
        azimuth, elevation, range_km = skyfield_expected(case["observer"], case["target_km"])
        mask = elevation if case["offset_deg"] == 0.0 else case["mask_deg"]
        cases.append({
            "station_deg_km": [bits(x) for x in case["station"]],
            "target_itrs_km": [bits(x) for x in case["target_km"]],
            "mask_deg": bits(mask),
            "azimuth_deg": bits(azimuth),
            "elevation_deg": bits(elevation),
            "range_km": bits(range_km),
            "visible": elevation >= mask,
        })
    after = portable_math_provenance()["portable_math_shim"]["intercepted_functions"]
    math_settings["portable_math_shim"]["intercepted_functions"] = {
        name: count - before.get(name, 0)
        for name, count in after.items() if count != before.get(name, 0)
    }
    _settings.clear()
    _settings.update(math_settings)
    return cases


def provenance():
    if not _settings:
        raise RuntimeError("skyfield_cases() must run before provenance()")
    return {
        "skyfield_version": skyfield.__version__,
        "skyfield_reference": REFERENCE,
        "skyfield_generator": Path(__file__).name,
        "skyfield_generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "skyfield_math": dict(_settings),
    }


def write_fixture(path=FIXTURE):
    cases = skyfield_cases()
    document = json.loads(path.read_text())
    skyfield_keys = provenance()
    updated = {}
    for key, value in document["provenance"].items():
        if key == "skyfield_version":
            updated.update(skyfield_keys)
        elif not key.startswith("skyfield_"):
            updated[key] = value
    document["provenance"] = updated
    document["skyfield_cases"] = cases
    path.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    write_fixture(Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE)
