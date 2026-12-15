"""The default single-point solve of the corrected rover, from reference parts.

The solve starts at the base position with a zero clock. At each state it takes
RTKLIB demo5 `rescode`'s rows (rover_rows.c) with a 10 degree mask. A selection
that differs from the last one is solved by SciPy 1.18.0 `least_squares` (TRF,
exact trust-region subproblem, two-point Jacobian and the single-point solver's
tolerances, as `generate_spp_trf_solution.fit_default_residual` runs it) over
those satellites, each residual scaled by the square root of the inverse of its
variance there. SciPy runs on FlexiBLAS 3.5.0 and netlib 3.12.1 built without
contraction. A selection that holds takes one RTKLIB `estpos` step, and the
solve ends after the first step whose norm is below 1e-4 m. The geodetic
position of every row is Skyfield 1.54's.

At the returned state the rows give the residuals, variances and lines of sight.
The weights are the binary64 inverses of the variances. The covariance check is
against mpmath's inverse of the exact weighted normal matrix of those rows, with
the bound derived in `covariance_bound`. The baseline is the returned position
less the base position, by NumPy, and its length is NumPy `linalg.norm`.

The same rows also give the residuals at each RTKLIB `estpos` iterate and at
its returned state, with the group delay in the satellite clock.
"""

import ctypes
import math
import struct

import mpmath as mp
import numpy as np

from generate_spp_trf_solution import fit_default_residual
from spp_reference_model import C_M_S, geodetic

NX = 9
STEP_STOP_M = 1.0e-4
ELEVATION_MASK_RAD = 10.0 * math.pi / 180.0
NO_MASK_RAD = -math.pi / 2.0
MAX_PASSES = 10
UNIT_ROUNDOFF = mp.mpf(2) ** -53
STATES = 4


def value(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def bits(number: float) -> str:
    return struct.pack(">d", float(number)).hex()


class RoverRows:
    """rover_rows.c: RTKLIB `satposs`, `rescode`, `lsq` and `norm` for one case."""

    def __init__(self, library: str, navigation: str):
        lib = ctypes.CDLL(library)
        doubles = ctypes.POINTER(ctypes.c_double)
        ints = ctypes.POINTER(ctypes.c_int)
        lib.rover_read_navigation.argtypes = [ctypes.c_char_p]
        lib.rover_place.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ints, doubles, doubles,
        ]
        lib.rover_clocks.argtypes = [doubles]
        lib.rover_clocks.restype = None
        lib.rover_rows.argtypes = [
            doubles, doubles, ctypes.c_double, ints, doubles, doubles, doubles, doubles,
        ]
        lib.rover_step.argtypes = [doubles, doubles, doubles, doubles]
        if lib.rover_states() != NX:
            raise RuntimeError("rover_rows.c carries a different state")
        if not lib.rover_read_navigation(navigation.encode()):
            raise RuntimeError("invalid broadcast navigation")
        self.lib = lib
        self.sats = []

    def place(self, case: dict) -> None:
        by_sat = {row["sat"]: row for row in case["rover_observations"]}
        corrections = {row["sat"]: value(row["correction"]) for row in case["corrections"]}
        self.sats = [row["sat"] for row in case["corrected_code"]]
        ionosphere_free = bool(case["ionosphere_free"])
        code = []
        for sat in self.sats:
            row = by_sat[sat]
            code += [value(row["code"]), 0.0 if ionosphere_free else value(row["l1_l2"][1])]
        n = len(self.sats)
        if not self.lib.rover_place(
            float(case["receive"][0]), value(case["receive"][1]), int(ionosphere_free), n,
            (ctypes.c_int * n)(*(int(sat[1:]) for sat in self.sats)),
            (ctypes.c_double * (2 * n))(*code),
            (ctypes.c_double * n)(*(corrections[sat] for sat in self.sats)),
        ):
            raise RuntimeError(f"{case['label']}: a rover satellite cannot be placed")

    def clocks(self) -> dict:
        out = (ctypes.c_double * len(self.sats))()
        self.lib.rover_clocks(out)
        return dict(zip(self.sats, out))

    def rows(self, x, mask_rad: float) -> dict:
        n = len(self.sats)
        used = (ctypes.c_int * n)()
        residual, variance, elevation = ((ctypes.c_double * n)() for _ in range(3))
        los = (ctypes.c_double * (3 * n))()
        self.lib.rover_rows(
            (ctypes.c_double * NX)(*x), (ctypes.c_double * 3)(*geodetic(tuple(x[:3]))),
            mask_rad, used, residual, variance, elevation, los,
        )
        return {
            sat: {
                "residual": residual[i], "variance": variance[i], "elevation": elevation[i],
                "los": (los[3 * i], los[3 * i + 1], los[3 * i + 2]),
            }
            for i, sat in enumerate(self.sats) if used[i]
        }

    def step(self, x):
        state = (ctypes.c_double * NX)(*x)
        dx = (ctypes.c_double * NX)()
        step_norm = ctypes.c_double()
        if not self.lib.rover_step(
            state, (ctypes.c_double * 3)(*geodetic(tuple(x[:3]))), dx, ctypes.byref(step_norm)
        ):
            raise RuntimeError("estpos takes no step")
        return list(state), list(dx), step_norm.value


def solve(rover: RoverRows, initial: list) -> tuple[list, dict, list]:
    """The returned state (NX values), the rows there and each pass."""
    x = [*initial, 0.0] + [0.0] * (NX - STATES)
    last_used = None
    passes = []
    for _ in range(MAX_PASSES):
        rows = rover.rows(x, ELEVATION_MASK_RAD)
        used = tuple(rows)
        if len(used) < STATES:
            raise RuntimeError("too few satellites")
        if used == last_used:
            x, dx, step_norm = rover.step(x)
            passes.append({
                "step": [bits(entry) for entry in dx[:STATES]], "step_norm": bits(step_norm),
            })
            if step_norm < STEP_STOP_M:
                returned = rover.rows(x, ELEVATION_MASK_RAD)
                if tuple(returned) != used:
                    raise RuntimeError("the selection changes with the last step")
                return x, returned, passes
            last_used = used
            continue
        scales = [math.sqrt(1.0 / rows[sat]["variance"]) for sat in used]

        def residual(parameters):
            state = [float(entry) for entry in parameters] + [0.0] * (NX - STATES)
            at = rover.rows(state, NO_MASK_RAD)
            return [
                at[sat]["residual"] * scale if sat in at else math.nan
                for sat, scale in zip(used, scales)
            ]

        fit = fit_default_residual(residual, x[:STATES])
        if not fit.success:
            raise RuntimeError("the trust-region solve fails")
        x = [float(entry) for entry in fit.x] + [0.0] * (NX - STATES)
        passes.append({
            "used": list(used), "trf_state": [bits(entry) for entry in x[:STATES]],
            "status": int(fit.status), "nfev": int(fit.nfev), "njev": int(fit.njev),
        })
        last_used = used
    raise RuntimeError("the selection does not settle")


def gamma(k: int):
    return k * UNIT_ROUNDOFF / (1 - k * UNIT_ROUNDOFF)


def covariance_bound(normal, m: int):
    """A bound on the 2-norm error of the solver's Cholesky inverse of `normal`.

    The solver forms N = sum_k h_k w_k h_k^T over the m rows h_k = [-e_k, 1] in
    binary64, factors N = L L^T by Cholesky, inverts L by forward substitution
    column by column and forms X = L^-T L^-1 by inner products. With unit
    roundoff u = 2^-53, gamma_k = k u / (1 - k u), n = 4 states, kappa the
    2-norm condition number of the exact N and ||.|| the 2-norm (Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed.):

    - formation: |dN1| <= gamma_(m+1) G with G = sum_k w_k |h_k| |h_k|^T, and
      ||G|| = || |W^1/2 H| ||^2 <= n ||N||;
    - Cholesky (Theorem 10.3): L L^T = N + dN1 + dN2 with
      |dN2| <= gamma_(n+1) |L| |L^T|, and || |L| |L^T| || <= n ||L L^T||;
      so M = L L^T = N + E with ||E|| <= eps ||N||,
      eps = n gamma_(m+1) + n gamma_(n+1) (1 + n gamma_(m+1)) / (1 - n gamma_(n+1));
    - with delta = eps kappa < 1: ||M^-1 - N^-1|| <= ||N^-1|| delta / (1 - delta),
      ||M^-1|| <= ||N^-1|| / (1 - delta) and
      kappa(M) <= kappa_M = kappa (1 + eps) / (1 - delta);
    - triangular inverse (Theorem 8.5, each column a substitution):
      L Y = I - R with |R| <= gamma_n |L| |Y|, so
      ||R|| <= rho (1 + ||R||), rho = n gamma_n kappa_M^1/2, ||R|| <= r = rho / (1 - rho);
    - Y^T Y = (I - R)^T M^-1 (I - R), within (2 r + r^2) ||M^-1|| of M^-1;
    - the product: |X - Y^T Y| <= gamma_n |Y|^T |Y|, at most
      n gamma_n ||M^-1|| (1 + r)^2.

    Each element of X is then within
    ||N^-1|| (delta / (1 - delta) + (2 r + r^2 + n gamma_n (1 + r)^2) / (1 - delta))
    of N^-1's.
    """
    n = STATES
    eigenvalues, _ = mp.eigsy(normal)
    smallest, largest = min(eigenvalues), max(eigenvalues)
    if smallest <= 0:
        raise RuntimeError("the normal matrix is not positive definite")
    kappa = largest / smallest
    inverse_norm = 1 / smallest
    eps = n * gamma(m + 1) + n * gamma(n + 1) * (1 + n * gamma(m + 1)) / (1 - n * gamma(n + 1))
    delta = eps * kappa
    kappa_m = kappa * (1 + eps) / (1 - delta)
    rho = n * gamma(n) * mp.sqrt(kappa_m)
    if delta >= mp.mpf(1) / 2 or rho >= mp.mpf(1) / 2:
        raise RuntimeError("the bound does not apply")
    r = rho / (1 - rho)
    bound = inverse_norm * (
        delta / (1 - delta) + (2 * r + r * r + n * gamma(n) * (1 + r) ** 2) / (1 - delta)
    )
    return bound, kappa, inverse_norm


def round_up(number) -> float:
    """The binary64 value nearest `number`, moved up if it lies below it."""
    nearest = float(number)
    return nearest if mp.mpf(nearest) >= number else math.nextafter(nearest, math.inf)


def covariance(rows: dict) -> dict:
    """mpmath's ECEF block of the inverse of the exact weighted normal matrix."""
    with mp.workprec(256):
        design = [[-row["los"][0], -row["los"][1], -row["los"][2], 1.0] for row in rows.values()]
        weights = [1.0 / row["variance"] for row in rows.values()]
        normal = mp.matrix(STATES, STATES)
        for h, w in zip(design, weights):
            for i in range(STATES):
                for j in range(STATES):
                    normal[i, j] += mp.mpf(h[i]) * mp.mpf(w) * mp.mpf(h[j])
        inverse = mp.inverse(normal)
        bound, kappa, inverse_norm = covariance_bound(normal, len(design))
        nearest = [[float(inverse[i, j]) for j in range(3)] for i in range(3)]
        representation = max(
            abs(inverse[i, j] - mp.mpf(nearest[i][j])) for i in range(3) for j in range(3)
        )
        return {
            "weights": [bits(weight) for weight in weights],
            "ecef_m2": [[bits(entry) for entry in row] for row in nearest],
            "bound_m2": bits(round_up(bound + representation)),
            "normal_condition": bits(float(kappa)),
            "inverse_norm_m2": bits(float(inverse_norm)),
        }


def estpos_residuals(rover: RoverRows, case: dict) -> list:
    """The residuals of the rows at each `estpos` iterate and at its returned state."""
    residuals = []
    for point in [*case["iterations"], case["solution"]]:
        x = [value(entry) for entry in point["state"]]
        rows = rover.rows(x, ELEVATION_MASK_RAD)
        residuals.append({sat: bits(row["residual"]) for sat, row in rows.items()})
    return residuals


def default_solve(rover: RoverRows, case: dict) -> dict:
    rover.place(case)
    at_estpos = estpos_residuals(rover, case)
    initial = [value(entry) for entry in case["rover_initial"]]
    x, rows, passes = solve(rover, initial)
    clocks = rover.clocks()
    base = np.array([value(entry) for entry in case["base_position"]], dtype=np.float64)
    baseline = np.array(x[:3], dtype=np.float64) - base
    return {
        "state": [bits(entry) for entry in x[:STATES]],
        "clock_s": bits(x[3] / C_M_S),
        "passes": passes,
        "used": list(rows),
        "rows": [
            {
                "sat": sat, "residual": bits(row["residual"]), "variance": bits(row["variance"]),
                "elevation": bits(row["elevation"]), "los": [bits(entry) for entry in row["los"]],
                "satellite_clock": bits(clocks[sat]),
            }
            for sat, row in rows.items()
        ],
        "covariance": covariance(rows),
        "baseline_vector_m": [bits(entry) for entry in baseline.tolist()],
        "baseline_m": bits(np.linalg.norm(baseline)),
        "estpos_residuals": at_estpos,
    }
