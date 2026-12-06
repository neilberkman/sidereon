import hashlib
import json
import os
import subprocess
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import valladopy
from scipy.linalg import blas
from valladopy import constants
from valladopy.astro.iod import angles, lambert, utils

from statistics_arithmetic import bits, portable_math_provenance


REVISION = "8605af60f2dd1ef40f10bae99d4a1255d8018d65"
NETLIB_ARTIFACTS = {
    "libflexiblas.so.3.5": "41682f8394f1fd0d0c4c78d8fcdd88812d5a9fbfe0c4a7bdac9d0b46a1e4b5de",
    "libflexiblas_netlib.so": "f6b2c7f1a590954765e2a8370b92caeacd14567a5c57c864d26ce4f10e029c0f",
    "libflexiblas_fallback_lapack.so": "8f602c69324db52a84313e6fdfe485e98d7e429a7609acff850b75ca07aa3716",
}


def reference_revision():
    package = Path(valladopy.__file__).resolve().parent
    if any(not Path(module.__file__).resolve().is_relative_to(package)
           for module in (constants, angles, lambert, utils)):
        raise RuntimeError("Vallado modules must come from one checkout")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(package), *args], text=True).strip()

    revision = git("rev-parse", "HEAD")
    checkout = Path(git("rev-parse", "--show-toplevel"))
    if (revision != REVISION
            or package != checkout / "software/python/src/valladopy"
            or git("status", "--porcelain", "--untracked-files=all", "--", ".")):
        raise RuntimeError("the pinned Vallado package must be unmodified")
    return revision


def netlib_provenance():
    if os.environ.get("FLEXIBLAS") != "netlib":
        raise RuntimeError("the Netlib backend is required")

    # The second product rounds to 1 on its own, but is 1 - 2**-54 before rounding.
    x = np.array([-1.0, 1.0 + 2.0**-27, 0.0])
    y = np.array([1.0, 1.0 - 2.0**-27, 0.0])
    matrix = np.stack([x, x, x])
    contraction = {
        "numpy_ddot_bits": bits(np.dot(x, y)),
        "numpy_dgemm_bits": bits((matrix @ np.stack([y, y, y], axis=1))[0, 0]),
        "scipy_ddot_bits": bits(blas.ddot(x, y)),
    }
    if any(word != bits(-2.0**-54) for word in contraction.values()):
        raise RuntimeError("Netlib dot and matrix products must use fused multiply-add")
    np.linalg.eigvals(matrix)

    loaded = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/"):
            path = Path(fields[5])
            if any(name in path.name for name in ("libflexiblas", "libopenblas", "liblapack", "libblas")):
                loaded.add(path)
    artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in loaded}
    if len(loaded) != len(artifacts) or artifacts != NETLIB_ARTIFACTS:
        raise RuntimeError(f"unexpected BLAS/LAPACK artifacts: {artifacts}")
    return {"artifacts_sha256": dict(sorted(artifacts.items())), "contraction": contraction}


revision = reference_revision()
netlib = netlib_provenance()


def evaluate(result):
    values = [float(value) for item in result for value in np.asarray(item).flat]
    if not np.isfinite(values).all():
        raise ValueError("non-finite reference output")
    return [bits(value) for value in values]


gibbs = [
    [[0.0, 0.0, 6378.1363], [0.0, -4464.696, -5102.509], [0.0, 5740.323, 3189.068]],
    [[7000.0, 0.0, 0.0], [6800.0, 1500.0, 220.0], [6350.0, 3100.0, 400.0]],
]
small_gibbs = [[0.0005, 0.0, 0.0], [0.0, 0.0005, 0.0], [-0.0005, 0.0, 0.0]]
hgibbs = [
    [
        [[3419.85564, 6019.82602, 2784.60022], [2935.91195, 6326.18324, 2660.59584],
         [2434.95202, 6597.38674, 2521.52311]],
        [0.0, (60.0 + 16.48) / 86400.0, (120.0 + 33.04) / 86400.0],
    ],
    [gibbs[1], [2451545.0, 2451545.002, 2451545.0039]],
]
gauss = [
    {
        "decl": [d * np.pi / 180 for d in [18.667717, 35.664741, 36.996583]],
        "rtasc": [d * np.pi / 180 for d in [0.939913, 45.025748, 67.886655]],
        "jd": [2456159.5] * 3,
        "jdf": [0.4864351851851852, 0.49199074074074073, 0.4947685185185185],
        "site": [[4054.881, 2748.195, 4074.237], [3956.224, 2888.232, 4074.364],
                 [3905.073, 2956.935, 4074.430]],
        "positive_roots": 1,
    },
    {
        "decl": [0.11876836, 0.10009808, 0.09893116],
        "rtasc": [-2.86809119, -2.914106, -2.91695962],
        "jd": [2456159.5] * 3,
        "jdf": [0.4960521645, 0.5, 0.5002431901],
        "site": [[-5695.72217, 2685.33583, -1013.21492], [-5760.74558, 2542.85074, -1013.21492],
                 [-5764.63495, 2534.02119, -1013.21492]],
        "positive_roots": 3,
    },
    {
        "decl": [0.91245114, 0.88146086, 0.86569924],
        "rtasc": [0.65526766, 0.61540316, 0.59664017],
        "jd": [2456159.5] * 3,
        "jdf": [0.4948657157, 0.5, 0.5025885599],
        "site": [[-3676.76807, 1907.72565, 4849.82922], [-3736.54487, 1787.81234, 4849.82922],
                 [-3765.20397, 1726.63824, 4849.82922]],
        "positive_roots": 3,
    },
    {
        "decl": [0.59259641, 0.58171953, 0.57692729],
        "rtasc": [2.40090432, 2.42005876, 2.42830824],
        "jd": [2456159.5] * 3,
        "jdf": [0.4973392679, 0.5, 0.5011577664],
        "site": [[-3313.47874, 4362.51462, 3266.2224], [-3386.14139, 4306.35829, 3266.2224],
                 [-3417.46322, 4281.54415, 3266.2224]],
        "positive_roots": 3,
    },
]
r1 = [2.5 * constants.RE, 0.0, 0.0]
r2 = [1.9151111 * constants.RE, 1.6069690 * constants.RE, 0.0]
v1 = [0.0, 4.999792554221911, 0.0]
battin = [
    (r1, r2, v1, direction, energy, 1, 92854.234)
    for direction in ("SHORT", "LONG")
    for energy in ("HIGH", "LOW")
] + [
    ([7000.0, -100.0, 75.0], [600.0, 7580.0, 950.0], [0.0, 7.5, 0.0],
     "SHORT", "LOW", 0, 2700.0),
    ([7000.0, 0.0, -0.0], [-7000.0, 0.0, 0.0], [0.0, 7.5, 0.0],
     "SHORT", "LOW", 0, 3000.0),
]

with warnings.catch_warnings(), np.errstate(all="raise"):
    warnings.filterwarnings("ignore", message="Angles between vectors exceed tolerance.")
    warnings.filterwarnings("ignore", message="Vectors are not coplanar.*")
    warnings.filterwarnings("error", message="Orbit determination is not possible.")
    fixtures = {
        "gibbs": [{"positions": r, "output": evaluate(utils.gibbs(*r))} for r in gibbs],
        "hgibbs": [
            {"positions": r, "jd": t, "output": evaluate(utils.hgibbs(*r, *t))} for r, t in hgibbs
        ],
        "gauss": [],
        "battin": [],
    }
    fixtures["gibbs"].append({
        "positions": small_gibbs,
        "orbit_tolerance": 0.0,
        "output": evaluate(utils.gibbs(*small_gibbs, orbit_tol=0.0)),
    })
    for case in gauss:
        epochs = [value for pair in zip(case["jd"], case["jdf"]) for value in pair]
        with patch.object(angles, "_halley_iteration", wraps=angles._halley_iteration) as refine:
            result = angles.gauss(*case["decl"], *case["rtasc"], *epochs, *case["site"])
        roots = np.roots(refine.call_args.args[0])
        positive = np.sort(roots[np.isreal(roots) & (roots.real > 0)].real)
        if positive.size != case["positive_roots"] or positive[-1] * constants.RE > 50000:
            raise ValueError("Gauss case does not have the expected positive roots in range")
        fixtures["gauss"].append({**case, "output": evaluate(result)})
    for first, last, velocity, direction, energy, revolutions, seconds in battin:
        result = lambert.battin(
            first, last, velocity, lambert.DirectionOfMotion[direction],
            lambert.DirectionOfEnergy[energy], revolutions, seconds,
        )
        fixtures["battin"].append({
            "r1": first, "r2": last, "v1": velocity, "direction": direction,
            "energy": energy, "revolutions": revolutions, "seconds": seconds,
            "output": evaluate(result),
        })

print(json.dumps({
    "source": "Vallado Fundamentals of Astrodynamics and Applications",
    "revision": revision,
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "flexiblas": os.environ["FLEXIBLAS"],
    "netlib": netlib,
    **portable_math_provenance(),
    **fixtures,
}, indent=2))
