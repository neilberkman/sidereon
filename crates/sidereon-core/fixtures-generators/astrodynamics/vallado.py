import hashlib
import json
import os
import platform
import subprocess
import warnings
from pathlib import Path
from unittest.mock import patch

import mpmath
import numpy as np
import scipy
import valladopy
from scipy.linalg import blas
from valladopy import constants
from valladopy.astro.iod import angles, lambert, utils
from valladopy.astro.twobody import frame_conversions, hills, kepler, newton
from valladopy.astro.twobody import utils as twobody_utils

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
           for module in (constants, angles, lambert, utils, frame_conversions, hills, kepler,
                          newton, twobody_utils)):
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

def words(values):
    """Bits of each value, with None where Vallado leaves an angle undefined (NaN)."""
    return [None if np.isnan(value) else bits(value) for value in map(float, values)]


DEG = np.pi / 180.0
MU = constants.MU
MU_WGS72 = 398600.8
MU_SUN = constants.MUSUN
ORBIT_TYPES = {
    twobody_utils.OrbitType.EPH_INCLINED: "elliptical_inclined",
    twobody_utils.OrbitType.EPH_EQUATORIAL: "elliptical_equatorial",
    twobody_utils.OrbitType.CIR_INCLINED: "circular_inclined",
    twobody_utils.OrbitType.CIR_EQUATORIAL: "circular_equatorial",
}

# (name, p, ecc, incl, raan, argp, nu, arglat, truelon, lonper), angles in radians.
# Each set feeds coe2rv as given; its state feeds rv2coe, rv2eq and kepler.
element_sets = [
    ("example 2-6", 11067.79, 0.83285, 87.87 * DEG, 227.89 * DEG, 53.38 * DEG, 92.335 * DEG,
     0.0, 0.0, 0.0),
    ("leo", 6997.0 * (1 - 0.001**2), 0.001, 51.6 * DEG, 80.0 * DEG, 30.0 * DEG, 300.0 * DEG,
     0.0, 0.0, 0.0),
    ("molniya", 26600.0 * (1 - 0.74**2), 0.74, 63.4 * DEG, 30.0 * DEG, 270.0 * DEG,
     15.0 * DEG, 0.0, 0.0, 0.0),
    ("polar descending", 7200.0, 0.05, 90.0 * DEG, 200.0 * DEG, 160.0 * DEG, 190.0 * DEG,
     0.0, 0.0, 0.0),
    ("retrograde", 12000.0 * (1 - 0.1**2), 0.1, 150.0 * DEG, 45.0 * DEG, 10.0 * DEG,
     250.0 * DEG, 0.0, 0.0, 0.0),
    ("near retrograde equatorial", 10000.0, 0.2, 175.0 * DEG, 300.0 * DEG, 100.0 * DEG,
     5.0 * DEG, 0.0, 0.0, 0.0),
    ("eccentricity 5e-9", 7000.0, 5e-9, 30.0 * DEG, 60.0 * DEG, 90.0 * DEG, 45.0 * DEG,
     0.0, 0.0, 0.0),
    ("inclination 5e-9", 8000.0, 0.3, 5e-9, 120.0 * DEG, 30.0 * DEG, 200.0 * DEG,
     0.0, 0.0, 0.0),
    ("circular inclined", 7000.0, 0.0, 51.6 * DEG, 80.0 * DEG, 0.0, 0.0,
     135.0 * DEG, 0.0, 0.0),
    ("circular retrograde", 7500.0, 0.0, 120.0 * DEG, 300.0 * DEG, 0.0, 0.0,
     250.0 * DEG, 0.0, 0.0),
    ("eccentricity 5e-11", 7000.0, 5e-11, 30.0 * DEG, 60.0 * DEG, 0.0, 0.0,
     10.0 * DEG, 0.0, 0.0),
    ("elliptical equatorial", 11067.79 * (1 - 0.4**2), 0.4, 0.0, 0.0, 0.0, 40.0 * DEG,
     0.0, 0.0, 110.0 * DEG),
    ("elliptical equatorial retrograde", 11000.0 * (1 - 0.2**2), 0.2, np.pi, 0.0, 0.0,
     80.0 * DEG, 0.0, 0.0, 40.0 * DEG),
    ("circular equatorial", 7000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 35.0 * DEG, 0.0),
    ("circular equatorial retrograde", 8000.0, 0.0, np.pi, 0.0, 0.0, 0.0,
     0.0, 200.0 * DEG, 0.0),
    ("hyperbolic", 10000.0, 1.5, 35.0 * DEG, 10.0 * DEG, 20.0 * DEG, 0.4, 0.0, 0.0, 0.0),
    ("hyperbolic retrograde", 20000.0, 3.0, 160.0 * DEG, 250.0 * DEG, 300.0 * DEG,
     -60.0 * DEG, 0.0, 0.0, 0.0),
    ("hyperbolic equatorial", 15000.0, 2.0, 0.0, 0.0, 0.0, 30.0 * DEG, 0.0, 0.0, 70.0 * DEG),
    ("parabolic", 12000.0, 1.0, 45.0 * DEG, 30.0 * DEG, 40.0 * DEG, 0.3, 0.0, 0.0, 0.0),
    ("parabolic equatorial", 9000.0, 1.0, 0.0, 0.0, 0.0, -100.0 * DEG, 0.0, 0.0, 250.0 * DEG),
]
extra_states = [
    ("example 2-5", [6524.834, 6862.875, 6448.296], [4.901327, 5.533756, -1.976341], MU),
    ("example 2-5 mu 398600.4418", [6524.834, 6862.875, 6448.296],
     [4.901327, 5.533756, -1.976341], 398600.4418),
    ("southern descending", [-6045.0, -3490.0, -2500.0], [-3.457, 6.618, 2.533], MU),
    ("ascending equatorial plane", [7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], MU),
    ("retrograde equatorial plane", [-5000.0, 6000.0, 0.0], [5.0, 4.0, 0.0], MU),
    ("parabolic periapsis", [7000.0, 0.0, 0.0], [0.0, float(np.sqrt(2 * MU / 7000.0)), 0.0], MU),
    ("heliocentric", [1.4e8, 5.0e7, 2.0e6], [-10.0, 28.0, 0.5], MU_SUN),
]


def element_inputs(row):
    return [float(value) for value in row[1:]]


def element_state(row, mu=MU):
    p, ecc, incl, raan, argp, nu, arglat, truelon, lonper = element_inputs(row)
    return frame_conversions.coe2rv(p, ecc, incl, raan, argp, nu, arglat, truelon, lonper, mu)


def orbit_type(ecc, incl):
    return ORBIT_TYPES[twobody_utils.determine_orbit_type(ecc, incl, tol=constants.SMALL)]


def state_row(name, r, v, mu):
    r, v = [float(x) for x in r], [float(x) for x in v]
    return {"name": name, "mu": bits(mu), "r": [bits(x) for x in r], "v": [bits(x) for x in v]}


def newtonm_converged(ecc, m, e0):
    """Repeat Vallado's last Newton step from the returned iterate; the loop stopped
    on its tolerance exactly when that step is within SMALL."""
    if (ecc - 1) > constants.SMALL:
        e1 = e0 + (m - ecc * np.sinh(e0) + e0) / (ecc * np.cosh(e0) - 1)
    elif abs(ecc - 1) < constants.SMALL or ecc <= constants.SMALL:
        return True
    else:
        e1 = e0 + (m - e0 + ecc * np.sin(e0)) / (1 - ecc * np.cos(e0))
    return bool(abs(e1 - e0) <= constants.SMALL)


def hyperbolic_exact(ecc, m):
    """Where newtonm returns an unconverged iterate, the hyperbolic anomaly and
    true anomaly solving e sinh H - H = M, to 60 digits, check the recovery solve."""
    if ecc - 1 <= constants.SMALL:
        raise ValueError("only hyperbolic newtonm cases are expected not to converge")
    mpmath.mp.dps = 60
    e, mean = mpmath.mpf(ecc), mpmath.mpf(m)
    h = mpmath.findroot(lambda x: e * mpmath.sinh(x) - x - mean, mpmath.asinh(mean / e))
    nu = 2 * mpmath.atan(mpmath.sqrt((e + 1) / (e - 1)) * mpmath.tanh(h / 2))
    return [mpmath.nstr(h, 30), mpmath.nstr(nu, 30)]


def barker_exact(m):
    """Where newtonm's parabolic quotient 2 / tan(2w) is 2 / 0 (atan(1.5 M) returns
    binary64 pi/2), Barker's anomaly D solving D + D^3/3 = M and the true anomaly 2 atan D,
    to 60 digits, check the crate's inversion. D = cbrt(3 M) y, where y solves the
    relative residual (D + D^3/3) / M - 1 = y^3 + cbrt(3 M) y / M - 1 = 0 from y = 1,
    and D is checked against the closed form 2 sinh(asinh(1.5 M) / 3)."""
    mpmath.mp.dps = 60
    mean = mpmath.mpf(m)
    scale = mpmath.cbrt(3 * mean)
    d = scale * mpmath.findroot(lambda y: y**3 + scale * y / mean - 1, mpmath.mpf(1))
    closed = 2 * mpmath.sinh(mpmath.asinh(mpmath.mpf(1.5) * mean) / 3)
    if abs(d / closed - 1) > mpmath.mpf(10) ** -50:
        raise ValueError("Barker root disagrees with its closed form")
    return [mpmath.nstr(d, 30), mpmath.nstr(2 * mpmath.atan(d), 30)]


def newtone_mean_exact(ecc, e0):
    """Where newtone's mean anomaly is infinite, the mean anomaly to 60 digits:
    e sinh(E) - E, which can lie just below the binary64 overflow threshold
    2^1024 - 2^970 where the binary64 e sinh(E) overflows, or Barker's
    D + D^3/3, which pow(D, 3) overflows from |D| near 5.6438e102 but which
    stays below that threshold up to |D| near 8.1398e102. A mean anomaly within
    1e-30 of the threshold, relative to it, raises: the parsed 30-digit value,
    or the crate's double-word Barker result, could fall on the other side of
    it."""
    mpmath.mp.dps = 60
    e, x = mpmath.mpf(ecc), mpmath.mpf(e0)
    if abs(ecc - 1) < constants.SMALL:
        mean = x + x**3 / 3
    else:
        mean = e * mpmath.sinh(x) - x
    threshold = mpmath.mpf(2) ** 1024 - mpmath.mpf(2) ** 970
    if abs(abs(mean) / threshold - 1) <= mpmath.mpf(10) ** -30:
        raise ValueError("mean anomaly at the binary64 overflow threshold")
    return mpmath.nstr(mean, 30)


def newtone_overflows(ecc, e0):
    """Whether newtone's hyperbolic quotients take a non-finite intermediate:
    ecc cosh(E) or sqrt(ecc^2 - 1) sinh(E) overflows, so its sine and cosine are
    signed zeros, infinite or NaN and its atan2 gives pi, pi/2 or NaN."""
    ecc = np.float64(ecc)
    return bool(ecc > 1.0001 and not (np.isfinite(ecc * np.cosh(e0))
                                      and np.isfinite(np.sqrt(ecc**2 - 1) * np.sinh(e0))))


def hyperbolic_true_exact(ecc, h):
    """Where newtone's quotients overflow, the true anomaly of the hyperbolic
    anomaly H, 2 atan(sqrt((e + 1) / (e - 1)) tanh(H / 2)) reduced to [0, 2 pi),
    to 60 digits, checks the crate's half-angle form."""
    mpmath.mp.dps = 60
    e, x = mpmath.mpf(ecc), mpmath.mpf(h)
    nu = 2 * mpmath.atan(mpmath.sqrt((e + 1) / (e - 1)) * mpmath.tanh(x / 2))
    return mpmath.nstr(nu % (2 * mpmath.pi), 30)


def newtonm_true_overflow(ecc, m, e0):
    """newtonm forms its hyperbolic true anomaly from the iterate one Newton step past
    the e0 it returns, with newtone's quotients (the sine negated); where those
    overflow, the exact true anomaly of that iterate, or None."""
    if ecc - 1 <= constants.SMALL:
        return None
    ecc = np.float64(ecc)
    e1 = e0 + (m - ecc * np.sinh(e0) + e0) / (ecc * np.cosh(e0) - 1)
    return hyperbolic_true_exact(ecc, e1) if newtone_overflows(ecc, e1) else None


def newtonnu_denominator(ecc, nu):
    """1 + e cos(nu) to 60 significant digits: positive inside the asymptote. The sum
    cancels the leading digits of e cos(nu), so the working precision is raised by the
    number of them, and stays raised for the caller."""
    mpmath.mp.dps = 60
    denominator = 1 + mpmath.mpf(ecc) * mpmath.cos(mpmath.mpf(nu))
    mpmath.mp.dps = 60 + max(0, int(-mpmath.log10(abs(denominator))))
    return 1 + mpmath.mpf(ecc) * mpmath.cos(mpmath.mpf(nu))


def newtonnu_exact(ecc, nu):
    """Where newtonnu's hyperbolic quotient sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu)) or
    its mean anomaly is not finite (e^2 overflows above 1.34e154, or 1 + e cos(nu)
    evaluates to zero a few ulps inside the asymptote), the hyperbolic anomaly
    H = 2 atanh(sqrt((e - 1) / (e + 1)) tan(nu / 2)) and the mean anomaly e sinh H - H,
    to 60 digits, check the crate's inversion: asinh of the quotient with e divided
    out in the first case, and with a double-word 1 + e cos(nu) in the second. H is
    cross-checked against asinh of the quotient, and nu must lie inside the
    asymptote, 1 + e cos(nu) > 0. Both are evaluated at the working precision
    newtonnu_denominator sets, 60 digits plus those 1 + e cos(nu) cancels."""
    e, v = mpmath.mpf(ecc), mpmath.mpf(nu)
    denominator = newtonnu_denominator(ecc, nu)
    if denominator <= 0:
        raise ValueError("newtonnu row at or beyond the asymptote")
    h = 2 * mpmath.atanh(mpmath.sqrt((e - 1) / (e + 1)) * mpmath.tan(v / 2))
    quotient = mpmath.asinh(mpmath.sqrt(e**2 - 1) * mpmath.sin(v) / denominator)
    if abs(h - quotient) > mpmath.mpf(10) ** -40 * max(1, abs(h)):
        raise ValueError("half-angle anomaly disagrees with newtonnu's quotient")
    return [mpmath.nstr(h, 30), mpmath.nstr(e * mpmath.sinh(h) - h, 30)]


def hillsr_references():
    # The six unit states give the columns of the transition matrix. The
    # remaining states exercise coupled terms, signed zeros and underflow.
    states = np.vstack((np.eye(6), [
        [1.25, -0.375, 2.5, 0.0021, -0.0017, 0.00035],
        [-0.042, 0.81, -0.037, -0.00016, 0.0031, -0.00081],
        [-0.0, 0.0, 5e-324, 0.0, -0.0, -0.0],
    ]))
    arcs = []
    for alt in (400.0, 20200.0, 35786.0):
        # hillsr takes altitude. Record its mean motion as the independent
        # input for callers that already have n in rad/s.
        n = np.sqrt(hills.MU / (hills.RE + alt)**3)
        period = 2 * np.pi / n
        for dt in (-2.375 * period, -360.125, 0.0, 1e-6, 1234.5, 4.1 * period):
            arcs.append({
                "alt_km": alt, "n": bits(n), "dt": bits(dt),
                "output": [evaluate(hills.hillsr(x[:3], x[3:], alt, dt)) for x in states],
            })
    return {"states": [words(x) for x in states], "arcs": arcs}


def twobody_references():
    states = [(row[0], *element_state(row), MU) for row in element_sets] + extra_states
    states = [(name, [float(x) for x in r], [float(x) for x in v], mu)
              for name, r, v, mu in states]

    references = {"rv2coe": [], "coe2rv": [], "newtonm": [], "newtone": [], "newtonnu": [],
                  "propagate": [], "kepler": [], "rv2eq": [], "rv2eq_rejected": [],
                  "eq2rv": [], "fit_seed": []}

    for name, r, v, mu in states:
        output = frame_conversions.rv2coe(r, v, mu)
        references["rv2coe"].append({
            **state_row(name, r, v, mu), "orbit_type": ORBIT_TYPES[output[-1]],
            "output": words(output[:-1]),
        })

    for row in element_sets:
        p, ecc, incl, raan, argp, nu, arglat, truelon, lonper = element_inputs(row)
        for mu in (MU, 398600.4418):
            r, v = frame_conversions.coe2rv(p, ecc, incl, raan, argp, nu, arglat, truelon,
                                            lonper, mu)
            references["coe2rv"].append({
                "name": row[0], "mu": bits(mu), "elements": [bits(x) for x in element_inputs(row)],
                "orbit_type": orbit_type(ecc, incl), "output": [bits(x) for x in [*r, *v]],
            })

    elliptic_means = [0.0, 0.1, 1.0, 2.0, 3.0, np.pi, 3.5, 4.1, 235.4 * DEG, 5.0, 6.2,
                      2 * np.pi - 1e-9]
    newtonm_cases = [
        (ecc, m) for ecc in [0.0, 5e-11, 1e-9, 0.01, 0.1, 0.4, 0.7, 0.9, 0.99, 0.999,
                             1 - 1e-6, 1 - 5e-11]
        for m in elliptic_means
    ] + [
        (ecc, m) for ecc in [1 + 5e-11, 1.0001, 1.1, 1.5, 1.6, 2.0, 3.0, 3.6, 5.0]
        for m in [-100.0, -10.0, -4.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 4.0, 10.0, 100.0]
    ] + [(1.0, m) for m in [-1e6, -10.0, -0.1, 0.0, 0.1, 10.0, 1e6]] + [
        # Beyond |M| near 3.87e15 atan(1.5 M) is binary64 +/-pi/2: Vallado's quotient
        # is 2 / 0 for positive M and a constant -253711.24 for negative M.
        (1.0, m) for m in [3.8e15, 3.870239183694206e15, 4e15, 1e16, 1e20, 1e100, 1e300,
                           1.7976931348623157e308, -4e15, -1e16, -1e300]
    ] + [
        # Above an eccentricity of 1.34e154 ecc^2 overflows and newtonm's true
        # anomaly quotients are infinite or NaN.
        (1e200, m) for m in [-1e201, -1.0, 0.0, 1.0, 1e200, 1e201]
    ]
    for ecc, m in newtonm_cases:
        # Python's float power raises OverflowError for ecc**2 above 1.34e154, where
        # a NumPy eccentricity overflows to inf; the two agree below it.
        e0, nu = newton.newtonm(np.float64(ecc), m)
        row = {"ecc": bits(ecc), "m": bits(m), "converged": newtonm_converged(ecc, m, e0),
               "output": words([e0, nu])}
        if not row["converged"]:
            row["mpmath"] = hyperbolic_exact(ecc, m)
        elif not np.isfinite(e0):
            row["mpmath"] = barker_exact(m)
        elif (exact := newtonm_true_overflow(ecc, m, e0)) is not None:
            row["mpmath_nu"] = exact
        references["newtonm"].append(row)

    newtone_cases = [
        (ecc, e0) for ecc in [0.0, 5e-11, 0.01, 0.4, 0.9, 0.99]
        for e0 in [0.0, 0.5, 2.0, np.pi, 4.0, 6.0, -1.0]
    ] + [
        (ecc, e0) for ecc in [1.5, 3.0] for e0 in [-3.0, -0.5, 0.0, 0.5, 3.0]
    ] + [(1.0, e0) for e0 in [-5.0, -0.5, 0.0, 0.5, 5.0]] + [
        # ecc cosh(E) overflows from |E| = 710.48 - ln(ecc), and cosh(E) itself from
        # 710.48; ecc^2 overflows above 1.34e154. The first value at eccentricities 2,
        # 1.5 and 1e10 stays finite.
        (2.0, e0) for e0 in [709.7, 709.8, 709.9, 710.0, 710.5, 711.0, -709.9, -711.0, 1e5]
    ] + [(1.5, e0) for e0 in [700.0, 710.1, -710.1]] + [
        (1e10, e0) for e0 in [686.0, 687.5, 688.0, 690.0, -690.0]
    ] + [(1e200, e0) for e0 in [-3.0, -0.5, 0.0, 0.5, 3.0, 700.0]] + [
        # pow(D, 3) overflows from |D| near cbrt(f64::MAX) = 5.643803094122362e102,
        # and D + D^3/3 exceeds the binary64 range from |D| near cbrt(3 f64::MAX):
        # 8.139772587397598e102 is the last binary64 below it and
        # 8.139772587397599e102 the next. 2^342 = 8.958978968711217e102.
        (1.0, e0) for e0 in [5.643803094122361e102, 5.643803094122362e102,
                             5.643803094122363e102, -5.643803094122363e102, 5.7e102,
                             7e102, -7e102, 8.1e102, 8.139772587397598e102,
                             -8.139772587397598e102, 8.139772587397599e102,
                             -8.139772587397599e102, 8.958978968711217e102, 1e103]
    ] + [
        # The binary64 ecc sinh(E) overflows, but e sinh(E) - E lies 4.8e-17, 1.6e-17 and
        # 4.0e-20 below 2^1024 - 2^970, relative to it, and rounds to f64::MAX. At the
        # last eccentricity it lies 1.3e-19 above.
        (1.776881877445065, e0) for e0 in [709.901, -709.901]
    ] + [(1.7777705405310242, e0) for e0 in [709.9005, -709.9005]] + [
        (1.7420208635337014e307, e0) for e0 in [3.02953, -3.02953]
    ] + [(1.2256936930362905e308, e0) for e0 in [1.176134, -1.176134]]
    for ecc, e0 in newtone_cases:
        # Python's float power raises OverflowError for ecc**2 above 1.34e154 and
        # for e0**3 above 5.6e102, where NumPy values overflow to inf; the two agree
        # below those.
        output = newton.newtone(np.float64(ecc), np.float64(e0))
        row = {"ecc": bits(ecc), "e0": bits(e0), "output": words(output)}
        if np.isinf(output[0]):
            row["mpmath_mean"] = newtone_mean_exact(ecc, e0)
        if newtone_overflows(ecc, e0):
            row["mpmath"] = hyperbolic_true_exact(ecc, e0)
        references["newtone"].append(row)

    newtonnu_cases = [
        (ecc, nu) for ecc in [0.0, 5e-11, 0.01, 0.4, 0.9, 0.99, 1 - 1e-6]
        for nu in [0.0, 0.5, 2.0, np.pi, 4.0, 6.0, -1.0, -3.0]
    ] + [
        (ecc, nu) for ecc in [1 + 1e-6, 1.5, 3.0]
        for nu in [-3.0, -2.0, -0.5, 0.0, 0.5, 2.0, 2.2, 3.0]
    ] + [(1.0, nu) for nu in [-2.9, -1.0, 0.0, 1.0, 2.0, 2.9, 3.0]]
    # The largest true anomaly inside newtonnu's limit pi - acos(1 / e), and its
    # negation. 1 + e cos(nu) is zero there at e = 1.0001 and 1.00000000011, and
    # newtonnu's quotient infinite; it stays finite from e = 1.5 to 1e10. Above an
    # eccentricity of 1.34e154 e^2 overflows and the quotient is infinite or NaN at
    # every nu; at 1e300 the mean anomaly overflows from nu near pi/2 - 5.6e-9.
    near_asymptote = [(1.0001, 3.1274511071837074), (1.00000000011, 3.1415778211922047)]
    for ecc in [1.0001, 1.00000000011, 1 + 1e-6, 1.5, 2.0, 3.0, 10.0, 1e10, 1e200, 1e300]:
        nu = float(np.nextafter(np.pi - np.arccos(1 / np.float64(ecc)), 0.0))
        near_asymptote += [(ecc, nu), (ecc, -nu)]
    # Above 1.34e154 the limit is binary64 pi/2. From the largest accepted true anomaly
    # to 50 ulps below it, H falls from 36.49 to 32.80, across the half-angle form's
    # cutoff near 33.2.
    for ecc in [1.5e154, 1e200]:
        nu = float(np.nextafter(np.pi - np.arccos(1 / np.float64(ecc)), 0.0))
        for step in range(51):
            if step in (0, 1, 10, 20, 30, 40, 50):
                near_asymptote += [(ecc, nu), (ecc, -nu)]
            nu = float(np.nextafter(nu, 0.0))
    newtonnu_cases += list(dict.fromkeys(near_asymptote)) + [
        (1e200, nu) for nu in [-1.5, -0.5, 0.0, 0.5, 1.0, 1.5]
    ] + [(1e300, nu) for nu in [0.5, 1.5, 1.5707963267]]
    # True anomalies inside Vallado's limit where 1 + e cos(nu) evaluates to zero and
    # |H| is beyond 33.2, from 34.19 to 40.08, at eccentricities from 1 + 3.5e-7 to
    # 1.011. The last two lie beyond the asymptote, where 1 + e cos(nu) is -3.7e-21
    # and -8.8e-20 and H is undefined. The first eccentricity is 1.001, and the
    # second and the last two are 1 + 1.1e-10 (1 + 3.6 k)^1.6 at k = 171, 59 and 178,
    # each true anomaly one to six ulps below the limit.
    band = [
        (1.001, 3.0968899159295744),
        (1.000003201830356, 3.1390621114293524),
        (1.0000003451302257, 3.14076183456441),
        (1.000001268300686, 3.1399999832877263),
        (1.0000077836581913, 3.137647122521895),
        (1.000026751658717, 3.1342781389299565),
        (1.000097508536216, 3.1276283696043494),
        (1.0001897865994307, 3.1221115556486323),
        (1.0005062370310003, 3.1097799655568616),
        (1.002214503323722, 3.0751031906044473),
        (1.0080550677037448, 3.0150907430987166),
        (1.0108197093203528, 2.9951478070838062),
        (1.0000005862782047, 3.1405098074158464),
        (1.000003413754028, 3.138979707238832),
    ]
    newtonnu_cases += [(ecc, sign * nu) for ecc, nu in band for sign in (1.0, -1.0)]
    # True anomalies inside Vallado's limit where 1 + e cos(nu) evaluates to zero and is
    # below 2^-80 e (1 - cos z), z = pi - |nu|, by factors of 2^1.5 to 2^6.2, at
    # eccentricities from 1.0013 to 1.0086: |H| from 57.9 to 61.1. Each is the largest
    # binary64 true anomaly below the asymptote acos(-1 / e).
    deep = [
        (1.0073580380258875, 3.0206529807079336),
        (1.0062900771291843, 3.029724139289125),
        (1.0085987687990763, 3.0109205305856297),
        (1.0035955510271302, 3.056919037202105),
        (1.00128202965527, 3.090983138964268),
        (1.0068442100123338, 3.0249273147881643),
    ]
    newtonnu_cases += [(ecc, sign * nu) for ecc, nu in deep for sign in (1.0, -1.0)]
    # Above 1.34e154, where e^2 overflows: H is 34.078 and e sinh(H) - H lies 5.0e-15
    # below 2^1024 - 2^970, relative to it, at an eccentricity where the binary64
    # e sinh(H) of an H within an ulp above the exact one overflows.
    newtonnu_cases += [(5.698429823870102e293, sign * 1.5707963267948934)
                       for sign in (1.0, -1.0)]
    for ecc, nu in newtonnu_cases:
        # Python's float power raises OverflowError for ecc**2 above 1.34e154, where
        # a NumPy eccentricity overflows to inf; the two agree below it.
        e0, m = newton.newtonnu(np.float64(ecc), nu)
        row = {"ecc": bits(ecc), "nu": bits(nu), "output": [bits(x) for x in (e0, m)]}
        if (ecc > 1 + constants.SMALL and abs(nu) < np.pi - np.arccos(1 / np.float64(ecc))
                and not (np.isfinite(e0) and np.isfinite(m))):
            if (denominator := newtonnu_denominator(ecc, nu)) > 0:
                row["mpmath"] = newtonnu_exact(ecc, nu)
            else:
                row["mpmath_denominator"] = mpmath.nstr(denominator, 30)
        references["newtonnu"].append(row)

    # Elliptic and circular sets advance through Vallado's pkepler element update
    # (its coe2rv call is captured) with zero J2, ndot and nddot rates. No Vallado
    # routine advances open-orbit elements (pkepler returns zero vectors for a < 0
    # and reduces M modulo 2*pi), so those rows are a regression lock: newtonnu's
    # mean anomaly, the step M = M0 + n dt, and newtonm's true anomaly, where
    # n = sqrt(mu / (-a)^3) for a hyperbola and Barker's n = 2 sqrt(mu / p^3) for a
    # parabola. Differentiating M = D + D^3/3 with D = tan(nu/2) and
    # r^2 dnu/dt = sqrt(mu p), r = p (1 + D^2) / 2, gives dM/dt = 2 sqrt(mu / p^3);
    # Vallado's kepler seeds its parabolic universal variable at the same rate
    # (3 sqrt(mu / p^3) dt = 1.5 n dt). Parabolic sets also step +/-1e19 s, past
    # the mean anomaly where newtonm's Barker quotient is 2 / 0.
    for row in element_sets:
        p, ecc, incl, raan, argp, nu, arglat, truelon, lonper = element_inputs(row)
        kind = orbit_type(ecc, incl)
        a = p / (1 - ecc**2) if abs(ecc - 1) >= constants.SMALL else np.inf
        steps = (0.0, 600.0, -1800.0, 259200.0, 1.0e7)
        if abs(ecc - 1) < constants.SMALL:
            steps += (1.0e19, -1.0e19)
        for mu in (MU, 398600.4418):
            for dt in steps:
                unconverged = {}
                if ecc < 1 - constants.SMALL:
                    m0 = newton.newtonnu(ecc, nu)[1] if ecc >= constants.SMALL else 0.0
                    mdot = np.sqrt(mu / (a**3))
                    with patch.object(kepler, "coe2rv", wraps=frame_conversions.coe2rv) as call:
                        kepler._calc_rv_from_coe(incl, truelon, 0.0, 0.0, mdot, 0.0, 0.0, ecc,
                                                 p, m0, dt, raan, argp, arglat, lonper, nu)
                    advanced = call.call_args.args
                    output = {
                        "circular_inclined": advanced[6],
                        "circular_equatorial": advanced[7],
                    }.get(kind, advanced[5])
                    routine = "pkepler"
                else:
                    m0 = newton.newtonnu(ecc, nu)[1]
                    if ecc > 1 + constants.SMALL:
                        m1 = m0 + np.sqrt(mu / (-a) ** 3) * dt
                    else:
                        m1 = m0 + 2 * np.sqrt(mu / p**3) * dt
                    e0, output = newton.newtonm(ecc, m1)
                    routine = "regression lock"
                    if not newtonm_converged(ecc, m1, e0):
                        unconverged = {"m": bits(m1), "mpmath": hyperbolic_exact(ecc, m1)}
                    elif not np.isfinite(e0):
                        unconverged = {"m": bits(m1), "mpmath": barker_exact(m1)}
                references["propagate"].append({
                    "name": row[0], "mu": bits(mu), "a": bits(a), "dt": bits(dt),
                    "elements": [bits(x) for x in element_inputs(row)], "orbit_type": kind,
                    "routine": routine, "output": words([output])[0], **unconverged,
                })

    for row in element_sets:
        r0, v0 = element_state(row)
        for dt in (600.0, -1800.0, 5400.0):
            r1, v1 = kepler.kepler(r0, v0, dt)
            if not np.any(r1):
                raise ValueError(f"Vallado kepler did not converge for {row[0]}")
            references["kepler"].append({
                **state_row(row[0], r0, v0, MU), "dt": bits(dt),
                "output": [bits(x) for x in [*r1, *v1]],
            })

    rv2eq_sets = []
    for name, r, v, mu in states:
        row = state_row(name, r, v, mu)
        coe = frame_conversions.rv2coe(r, v, mu)
        kind, ecc = coe[-1], coe[2]
        if kind is twobody_utils.OrbitType.CIR_INCLINED:
            # rv2eq unpacks the scalar argument of latitude into (nu, m).
            try:
                frame_conversions.rv2eq(r, v, mu)
            except TypeError as error:
                references["rv2eq_rejected"].append({**row, "error": f"TypeError: {error}"})
                continue
            raise ValueError("Vallado rv2eq accepted a circular inclined orbit")
        output = frame_conversions.rv2eq(r, v, mu)
        if ecc >= 1 - constants.SMALL:
            # n = sqrt(mu / a^3) is NaN for a < 0, and a is infinite on a parabola.
            reason = "infinite semimajor axis" if np.isinf(output[0]) else "NaN mean motion"
            if reason == "NaN mean motion" and not np.isnan(output[1]):
                raise ValueError("Vallado rv2eq gave a hyperbolic mean motion")
            references["rv2eq_rejected"].append({**row, "error": reason,
                                                 "output": words(output[:-1])})
            continue
        references["rv2eq"].append({
            **row, "fr": output[-1], "p": bits(coe[0]), "output": words(output[:-1]),
        })
        if mu == MU:
            a, _, af, ag, chi, psi, meanlon, _, fr = output
            rv2eq_sets.append((f"rv2eq {name}", a, af, ag, chi, psi, meanlon, fr))

    equinoctial_sets = [
        ("inclined", 7000.0, 0.001, -0.0005, 0.2, 0.3, 1.0, 1),
        ("molniya", 26600.0, 0.5, -0.5, 0.4, -0.3, 5.0, 1),
        ("negative mean longitude", 9000.0, -0.2, 0.05, -0.1, 0.25, -2.0, 1),
        ("large mean longitude", 8000.0, 0.01, 0.02, 0.03, -0.04, 40.0, 1),
        ("retrograde factor inclined", 12000.0, 0.05, 0.08, 0.1, 0.05, 3.5, -1),
        ("retrograde factor polar", 15000.0, -0.3, -0.1, 0.9, -0.5, 0.25, -1),
        ("equatorial", 9000.0, 0.2, 0.1, 0.0, 0.0, 2.0, 1),
        ("equatorial retrograde", 11000.0, -0.1, 0.15, 0.0, 0.0, 4.0, -1),
        ("circular inclined", 7000.0, 0.0, 0.0, 0.3, -0.2, 0.7, 1),
        ("circular retrograde factor", 7500.0, 0.0, 0.0, 0.2, 0.1, 5.5, -1),
        ("circular equatorial", 8000.0, 0.0, 0.0, 0.0, 0.0, 2.5, 1),
        ("circular equatorial retrograde", 8000.0, 0.0, 0.0, 0.0, 0.0, 4.5, -1),
    ]
    for name, a, af, ag, chi, psi, meanlon, fr in equinoctial_sets + rv2eq_sets:
        with patch.object(frame_conversions, "coe2rv", wraps=frame_conversions.coe2rv) as call:
            r, v = frame_conversions.eq2rv(a, af, ag, chi, psi, meanlon, fr, MU)
        references["eq2rv"].append({
            "name": name, "mu": bits(MU), "elements": [bits(x) for x in (a, af, ag, chi, psi,
                                                                          meanlon)],
            "fr": fr, "coe2rv": words(call.call_args.args[:9]),
            "output": [bits(x) for x in [*r, *v]],
        })

    for row in element_sets[:6]:
        r, v = element_state(row, MU_WGS72)
        output = frame_conversions.rv2eq(r, v, MU_WGS72)
        references["fit_seed"].append({
            **state_row(row[0], r, v, MU_WGS72), "output": words(output[:7]),
        })
    return references


# NaN is Vallado's undefined-angle marker (fmod of a NaN anomaly raises "invalid"),
# and the portable pow raises divide-by-zero for pow(0, 3) = 0, so floating-point
# flags are not errors here: every non-finite value is recorded as such.
with warnings.catch_warnings(), np.errstate(all="ignore"):
    warnings.filterwarnings("error")
    twobody = twobody_references()

with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
    hillsr = hillsr_references()

print(json.dumps({
    "source": "Vallado Fundamentals of Astrodynamics and Applications",
    "revision": revision,
    "python_version": platform.python_version(),
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "mpmath_version": mpmath.__version__,
    "flexiblas": os.environ["FLEXIBLAS"],
    "netlib": netlib,
    "portable_math_build_flags": os.environ["PORTABLE_MATH_BUILD_FLAGS"],
    **portable_math_provenance(),
    **fixtures,
    **twobody,
    "hillsr": hillsr,
}, indent=2))
