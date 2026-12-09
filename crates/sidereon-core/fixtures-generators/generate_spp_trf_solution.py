"""Dense trust-region reflective SPP and leave-one-out fault exclusion."""

import calendar
import ctypes
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from numpy._core import _multiarray_umath
from numpy.linalg import _umath_linalg
from scipy.linalg import _fblas, _flapack
from scipy.optimize import least_squares


from cephes_reference import cephes_build, cephes_reference

from spp_reference_model import (
    C_M_S,
    ELEVATION_MASK_RAD,
    RTKLIB_SYSTEM_ORDER,
    SELECTION_STEP_TOL_M,
    SPP_SYSTEM_ORDER,
    BroadcastEphemeris,
    Sp3Ephemeris,
    broadcast_sat_model,
    compact_galileo_regression_delay,
    geodetic_enu_az_el,
    read_bits,
    RtklibLeastSquares,
    sat_model,
    satellite_order,
    to_bits,
)
from statistics_arithmetic import portable_math_provenance


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
# 2000-01-01 12:00:00 in seconds since 1970-01-01, without leap seconds.
UNIX_J2000_S = 946_728_000
SP3_PATH = FIXTURES / "sp3" / "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"

DEFAULT_SOLVER_GTOL = 1.0e-14
DEFAULT_SOLVER_FTOL = 1.0e-15
DEFAULT_SOLVER_XTOL = 1.0e-14
DEFAULT_SOLVER_MAX_NFEV = 400
REFERENCE_LAPACK = "3.12.1"
# SciPy's Cephes `chdtri`, built with contraction disabled in `main`.
chi2_isf = None


def verified_numerics():
    requirements = dict(
        line.split("==") for line in Path(__file__).with_name("requirements.txt").read_text().splitlines()
        if "==" in line
    )
    versions = {"numpy": np.__version__, "scipy": scipy.__version__, "mpmath": mp.__version__}
    for name, version in versions.items():
        if version != requirements[name]:
            raise RuntimeError(f"{name} {requirements[name]} is required, found {version}")

    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
            ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p),
        ]

    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    configuration = {}
    for name, module, symbol in (
        ("numpy_blas", _multiarray_umath, "dgemm_"),
        ("numpy_lapack", _umath_linalg, "dgesdd_"),
        ("scipy_blas", _fblas, "dgemm_"),
        ("scipy_lapack", _flapack, "dgesdd_"),
    ):
        extension = ctypes.CDLL(module.__file__)
        routine = getattr(extension, symbol)
        info = DlInfo()
        if not dladdr(ctypes.cast(routine, ctypes.c_void_p), ctypes.byref(info)):
            raise RuntimeError(f"cannot identify the loaded library for {name}")
        library_path = Path(os.fsdecode(info.filename))
        if not library_path.name.startswith("libflexiblas.so"):
            raise RuntimeError(f"{name} uses {library_path.name}, expected FlexiBLAS")
        library = ctypes.CDLL(str(library_path))
        current_backend = library.flexiblas_current_backend
        current_backend.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
        current_backend.restype = ctypes.c_int
        backend = ctypes.create_string_buffer(256)
        current_backend(backend, len(backend))
        if backend.value != b"NETLIB":
            raise RuntimeError(f"{name} loaded {backend.value!r}, expected NETLIB")
        version = [ctypes.c_int() for _ in range(3)]
        get_version = library.flexiblas_get_version
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        get_version.restype = None
        get_version(*(ctypes.byref(part) for part in version))
        lapack = [ctypes.c_int() for _ in range(3)]
        ilaver = library.ilaver_
        ilaver.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        ilaver.restype = None
        ilaver(*(ctypes.byref(part) for part in lapack))
        lapack = ".".join(str(part.value) for part in lapack)
        if lapack != REFERENCE_LAPACK:
            raise RuntimeError(f"{name} loaded LAPACK {lapack}, expected {REFERENCE_LAPACK}")
        configuration[name] = {
            "library": library_path.name, "version": ".".join(str(part.value) for part in version),
            "backend": backend.value.decode("ascii"), "lapack": lapack, "symbol": symbol,
        }
    return versions | {"blas_lapack": configuration}


def fit_default_residual(residual, x):
    return least_squares(
        residual, x, method="trf", tr_solver="exact",
        ftol=DEFAULT_SOLVER_FTOL, xtol=DEFAULT_SOLVER_XTOL,
        gtol=DEFAULT_SOLVER_GTOL, max_nfev=DEFAULT_SOLVER_MAX_NFEV,
    )


def ordered_sum(values):
    total = 0.0
    for value in values:
        total += value
    return total


def level_corrections(level: str) -> tuple[bool, bool]:
    if level == "L0_minimal":
        return False, False
    if level == "L1_iono":
        return True, False
    if level in ("L2_tropo", "L3_relativistic"):
        return True, True
    raise ValueError(f"unknown SPP level {level}")


def parse_fixture_inputs(level: str, fixture: dict) -> dict:
    inputs = fixture["inputs"]
    iono_on, tropo_on = level_corrections(level)
    klob_alpha = tuple(read_bits(v) for v in inputs["klobuchar_alpha"])
    klob_beta = tuple(read_bits(v) for v in inputs["klobuchar_beta"])
    met_raw = inputs["met"]
    met = (
        read_bits(met_raw["pressure_hpa"]),
        read_bits(met_raw["temperature_k"]),
        read_bits(met_raw["relative_humidity"]),
    )
    observations = [
        (row["sat_id"], read_bits(row["p_meas_m"]))
        for row in inputs["observations"]
    ]
    return {
        "t_rx_j2000_s": read_bits(inputs["t_rx_j2000_s"]),
        "t_rx_sod_s": read_bits(inputs["t_rx_sod_s"]),
        "doy": read_bits(inputs["doy"]),
        "iono_on": iono_on,
        "tropo_on": tropo_on,
        "klob_alpha": klob_alpha,
        "klob_beta": klob_beta,
        "met": met,
        "observations": observations,
        "obs_map": dict(observations),
    }


def verify_trace_states(eph: Sp3Ephemeris, level: str, fixture: dict, cfg: dict) -> None:
    used = fixture["used_sats"]
    geom = fixture["used_sat_geometry"]
    sqrt_w = [read_bits(geom[sat]["sqrt_weight"]) for sat in used]
    for state_idx, state in enumerate(fixture["trace_states"]):
        x = [read_bits(v) for v in state["x"]]
        rx = (x[0], x[1], x[2])
        b_m = x[3]
        for sat_idx, sat in enumerate(used):
            p_meas = cfg["obs_map"][sat]
            m = sat_model(
                eph,
                sat,
                rx,
                b_m,
                p_meas,
                cfg["t_rx_j2000_s"],
                cfg["t_rx_sod_s"],
                cfg["doy"],
                cfg["iono_on"],
                cfg["tropo_on"],
                cfg["klob_alpha"],
                cfg["klob_beta"],
                cfg["met"],
            )
            assert m is not None, f"{level} state {state_idx} {sat}: missing ephemeris"
            want_ps = state["per_sat"][sat_idx]
            got_res = sqrt_w[sat_idx] * (p_meas - m["p_hat_m"])
            if to_bits(m["p_hat_m"]) != want_ps["p_hat_m"]:
                raise RuntimeError(
                    f"{level} state {state_idx} {sat}: p_hat mismatch "
                    f"{to_bits(m['p_hat_m'])} != {want_ps['p_hat_m']}"
                )
            if to_bits(got_res) != want_ps["residual_m"]:
                raise RuntimeError(
                    f"{level} state {state_idx} {sat}: residual mismatch "
                    f"{to_bits(got_res)} != {want_ps['residual_m']}"
                )


def trace_solution(eph: Sp3Ephemeris, level: str, fixture: dict, cfg: dict) -> dict:
    used = fixture["used_sats"]
    geom = fixture["used_sat_geometry"]
    sqrt_w = [read_bits(geom[sat]["sqrt_weight"]) for sat in used]

    def residual(x):
        rx = (float(x[0]), float(x[1]), float(x[2]))
        b_m = float(x[3])
        out = []
        for sat, sw in zip(used, sqrt_w):
            p_meas = cfg["obs_map"][sat]
            m = sat_model(
                eph,
                sat,
                rx,
                b_m,
                p_meas,
                cfg["t_rx_j2000_s"],
                cfg["t_rx_sod_s"],
                cfg["doy"],
                cfg["iono_on"],
                cfg["tropo_on"],
                cfg["klob_alpha"],
                cfg["klob_beta"],
                cfg["met"],
            )
            if m is None:
                out.append(float("nan"))
            else:
                out.append(sw * (p_meas - m["p_hat_m"]))
        return out

    options = fixture["options"]
    x0 = [read_bits(value) for value in fixture["frozen"]["initial_guess_x0"]]
    fit = least_squares(
        residual,
        x0,
        ftol=read_bits(options["ftol"]),
        xtol=read_bits(options["xtol"]),
        gtol=read_bits(options["gtol"]),
        max_nfev=options["max_nfev_resolved"],
        method="trf",
        tr_solver="exact",
    )
    if not fit.success:
        raise RuntimeError(f"{level}: trust-region solve failed")
    return {
        "x": [to_bits(value) for value in fit.x],
        "status": int(fit.status),
        "nfev": int(fit.nfev),
        "njev": int(fit.njev),
    }


def select_at(eph: Sp3Ephemeris, cfg: dict, rx: tuple[float, float, float], b_m: float):
    rows = {}
    for sat, p_meas in sorted(cfg["observations"], key=lambda item: item[0]):
        m = sat_model(
            eph,
            sat,
            rx,
            b_m,
            p_meas,
            cfg["t_rx_j2000_s"],
            cfg["t_rx_sod_s"],
            cfg["doy"],
            cfg["iono_on"],
            cfg["tropo_on"],
            cfg["klob_alpha"],
            cfg["klob_beta"],
            cfg["met"],
        )
        if m is None or m["el_rad"] < ELEVATION_MASK_RAD:
            continue
        rows[sat] = m | {"residual_m": p_meas - m["p_hat_m"]}
    return rows


def default_solve(eph: Sp3Ephemeris, lsq, level: str, fixture: dict, cfg: dict) -> dict:
    x = [read_bits(value) for value in fixture["frozen"]["initial_guess_x0"]]
    last_used = None
    iterations = 0
    trf_nfev = 0
    trf_njev = 0
    trf_status = 0

    for _ in range(10):
        rows = select_at(eph, cfg, (x[0], x[1], x[2]), x[3])
        used = tuple(rows)
        if last_used == used:
            dx = lsq.selection_step(rows, "G")
            x = [a + b for a, b in zip(x, dx)]
            iterations += 1
            step_norm = math.sqrt(ordered_sum(d * d for d in dx))
            if step_norm < SELECTION_STEP_TOL_M:
                break
            last_used = used
            continue

        sqrt_w = [math.sqrt(model["weight"]) for model in rows.values()]

        def residual(p):
            rx = (float(p[0]), float(p[1]), float(p[2]))
            b_m = float(p[3])
            out = []
            for sat, sw in zip(used, sqrt_w):
                p_meas = cfg["obs_map"][sat]
                m = sat_model(
                    eph,
                    sat,
                    rx,
                    b_m,
                    p_meas,
                    cfg["t_rx_j2000_s"],
                    cfg["t_rx_sod_s"],
                    cfg["doy"],
                    cfg["iono_on"],
                    cfg["tropo_on"],
                    cfg["klob_alpha"],
                    cfg["klob_beta"],
                    cfg["met"],
                )
                out.append(float("nan") if m is None else sw * (p_meas - m["p_hat_m"]))
            return out

        fit = fit_default_residual(residual, x)
        if not fit.success:
            raise RuntimeError(f"{level}: default trust-region solve failed")
        x = [float(v) for v in fit.x]
        trf_nfev += int(fit.nfev)
        trf_njev += int(fit.njev)
        trf_status = int(fit.status)
        iterations += max(0, int(fit.njev) - 1)
        last_used = used
    else:
        raise RuntimeError(f"{level}: selection did not settle")

    return {
        "x": [to_bits(value) for value in x],
        "rx_clock_s": to_bits(x[3] / C_M_S),
        "trf_status": trf_status,
        "trf_nfev": trf_nfev,
        "trf_njev": trf_njev,
        "iterations": iterations,
    }


OBSERVATION_PREFIX = "ESBC00DNK_R_20201770000_01D_30S_MO"
NAVIGATION_PREFIX = "ESBC00DNK_R_20201770000_01D"
GPS_GLONASS_SATS = (
    "G05 G07 G09 G13 G15 G18 G27 G28 G30 R01 R02 R08 R09 R10 R11 R17 R18"
).split()


def observation_epochs(path, systems):
    header, body = path.read_text().split("END OF HEADER", 1)
    guess = next(
        [float(value) for value in line[:60].split()] + [0.0]
        for line in header.splitlines()
        if "APPROX POSITION XYZ" in line
    )
    channels = {}
    for line in header.splitlines():
        if "GLONASS SLOT / FRQ #" in line:
            tokens = line[4:60].split()
            channels.update((sat, int(channel)) for sat, channel in zip(tokens[::2], tokens[1::2]))
    for block in body.split(">")[1:]:
        stamp, *lines = block.splitlines()
        epoch = tuple(float(field) for field in stamp.split()[:6])
        observations = {
            line[:3]: float(line[3:17])
            for line in lines
            if line and line[0] in systems and line[3:17].strip()
        }
        yield epoch, observations, guess, channels


class FitFailure(ValueError):
    def __init__(self, reason, searchable=False, **details):
        super().__init__(reason)
        self.record = {"status": reason} | details
        self.searchable = searchable


def broadcast_solve(eph, config, observations, states, guess, stages=None):
    rx = tuple(guess[:3])
    clocks = {}
    reference_clock = guess[3]
    previous = None
    iterations = 0

    def row(sat, receiver, clock):
        return broadcast_sat_model(
            eph, sat, states[sat], receiver, clock, observations[sat], config,
        )

    def select(receiver, clock_by_system, fallback):
        rows = {}
        for sat in sorted(observations.keys() & states.keys(), key=satellite_order):
            model = row(sat, receiver, clock_by_system.get(sat[0], fallback))
            if model["el_rad"] >= ELEVATION_MASK_RAD:
                rows[sat] = model
        return rows

    for _ in range(10):
        rows = select(rx, clocks, reference_clock)
        used = tuple(rows)
        systems = sorted({sat[0] for sat in used}, key=SPP_SYSTEM_ORDER.index)
        required = 3 + max(1, len(systems))
        if len(used) < required:
            raise FitFailure("too_few_satellites", used=len(used), required=required)
        x = [*rx, *(clocks.get(system, reference_clock) for system in systems)]
        if used == previous:
            try:
                step = eph.selection_step(rows, systems)
            except ValueError as error:
                raise FitFailure("singular", searchable=True) from error
            x = [value + delta for value, delta in zip(x, step)]
            gps_step = step[3] if "G" in systems else 0.0
            bias_step = [
                *step[:3],
                *(delta if system == "G" else delta - gps_step
                  for system, delta in zip(systems, step[3:])),
            ]
            step_norm = math.sqrt(ordered_sum(delta * delta for delta in bias_step))
            settled = step_norm < SELECTION_STEP_TOL_M
            if stages is not None:
                stages.append({
                    "step_m": [to_bits(value) for value in step],
                    "norm_m": to_bits(step_norm), "settled": settled,
                })
            iterations += 1
        else:
            scales = {sat: math.sqrt(1.0 / model["variance_m2"]) for sat, model in rows.items()}
            columns = {system: index for index, system in enumerate(systems, 3)}

            def residual(params):
                receiver = tuple(float(value) for value in params[:3])
                return [
                    row(sat, receiver, float(params[columns[sat[0]]]))["residual_m"] * scales[sat]
                    for sat in used
                ]

            fit = fit_default_residual(residual, x)
            if not fit.success:
                raise FitFailure("unsettled", searchable=True)
            x = list(map(float, fit.x))
            if stages is not None:
                stages.append({
                    "trf_x_m": [to_bits(value) for value in x],
                    "used": list(used), "iterations": fit.njev - 1,
                })
            iterations += fit.njev - 1
            settled = False
        rx = tuple(x[:3])
        clocks = dict(zip(systems, x[3:]))
        reference_clock = x[3]
        if settled:
            post = select(rx, clocks, reference_clock)
            if tuple(post) != used:
                post = {
                    sat: row(sat, rx, clocks[sat[0]]) | {"variance_m2": rows[sat]["variance_m2"]}
                    for sat in used
                }
            return encode_broadcast_solution(rx, clocks, post, iterations), post
        previous = used
    raise FitFailure("unsettled", searchable=True)


def encode_broadcast_solution(rx, clocks, rows, iterations):
    return {
        "position_m": [to_bits(value) for value in rx],
        "clocks_s": {system: to_bits(value / C_M_S) for system, value in clocks.items()},
        "iterations": iterations,
        "used": list(rows),
        "residuals_m": [to_bits(model["residual_m"]) for model in rows.values()],
        "variances_m2": [to_bits(model["variance_m2"]) for model in rows.values()],
    }


def detection(solution):
    residuals = np.array([read_bits(value) for value in solution["residuals_m"]])
    variances = np.array([read_bits(value) for value in solution["variances_m2"]])
    normalized = residuals / np.sqrt(variances)
    statistic = np.add.accumulate(normalized * normalized)[-1]
    dof = len(residuals) - 3 - len(solution["clocks_s"])
    threshold = chi2_isf(0.001, float(dof)) if dof > 0 else None
    worst = solution["used"][int(np.argmax(np.abs(normalized)))] if np.any(normalized) else None
    return {
        "statistic": to_bits(statistic),
        "threshold": None if threshold is None else to_bits(threshold),
        "dof": dof,
        "fault": threshold is not None and bool(statistic > threshold),
        "normalized": [to_bits(value) for value in normalized],
        "worst": worst,
    }


def rtklib_order(sat):
    return RTKLIB_SYSTEM_ORDER.index(sat[0]), int(sat[1:])


def exclusion_rms(solution):
    by_sat = dict(zip(solution["used"], solution["residuals_m"]))
    residuals = [read_bits(by_sat[sat]) for sat in sorted(by_sat, key=rtklib_order)]
    return math.sqrt(ordered_sum(residual * residual for residual in residuals) / len(residuals))


def fde_sequence(observations, solve, max_exclusions=1):
    remaining = tuple(observations)
    excluded = []
    searches = []

    def search(eligible):
        best_rms = 100.0
        best = None
        attempts = {}
        for sat in sorted(eligible, key=rtklib_order):
            try:
                candidate = solve(tuple(name for name in remaining if name != sat))
            except FitFailure as error:
                attempts[sat] = error.record
                continue
            used = len(candidate["used"])
            if used < 5 or used <= 3 + len(candidate["clocks_s"]):
                attempts[sat] = {"status": "insufficient_redundancy", "used": used}
                continue
            rms = exclusion_rms(candidate)
            attempts[sat] = {"status": "solved", "rms_m": to_bits(rms)}
            if rms <= best_rms:
                best_rms = rms
                best = sat, candidate
        searches.append(attempts)
        return best

    try:
        solution = solve(remaining)
        initial = {"status": "solved", "fault": detection(solution)["fault"]}
    except FitFailure as error:
        initial = error.record
        best = search(remaining) if error.searchable and len(remaining) >= 6 and max_exclusions else None
        if best is None:
            return {"initial": initial, "searches": searches, "status": "solve_failed"}
        sat, solution = best
        remaining = tuple(name for name in remaining if name != sat)
        excluded.append(sat)

    while True:
        raim = detection(solution)
        result = {
            "initial": initial, "searches": searches, "excluded": excluded,
            "raim": raim, "solution": solution,
        }
        if not raim["fault"]:
            return result | {"status": "accepted"}
        if len(excluded) >= max_exclusions:
            return result | {"status": "budget_exhausted"}
        best = search(solution["used"])
        if best is None:
            return result | {"status": "no_admissible_exclusion"}
        sat, solution = best
        remaining = tuple(name for name in remaining if name != sat)
        excluded.append(sat)


def validate_broadcast_solution(solution, rows, max_rms_m, max_pdop):
    systems = list(solution["clocks_s"])
    design = np.array([
        [*(-value for value in row["los"]), *(float(sat[0] == system) for system in systems)]
        for sat, row in rows.items()
    ])
    scales = np.sqrt([1.0 / row["variance_m2"] for row in rows.values()])
    if np.linalg.matrix_rank(design * scales[:, None]) < design.shape[1]:
        raise FitFailure("singular", searchable=True)
    if max_pdop is not None:
        covariance = np.linalg.inv(design.T @ design)
        if math.sqrt(np.trace(covariance[:3, :3])) > max_pdop:
            raise FitFailure("pdop", searchable=True)
    radius = math.hypot(*(read_bits(value) for value in solution["position_m"]))
    if not 6_344_752.0 <= radius <= 8_378_137.0:
        raise FitFailure("implausible_position", searchable=True)
    residuals = [read_bits(value) for value in solution["residuals_m"]]
    rms = math.sqrt(ordered_sum(residual * residual for residual in residuals) / len(residuals))
    if not math.isfinite(rms):
        raise FitFailure("invalid_residuals")
    if rms > max_rms_m:
        raise FitFailure("residual_rms", searchable=True, rms_m=to_bits(rms))


def broadcast_fde(eph, config, epoch, observations, guess, max_rms_m=10_000.0, max_pdop=None):
    valid = {sat: code for sat, code in observations.items() if math.isfinite(code) and code > 0}
    states = {
        sat: state for sat, code in valid.items()
        if (state := eph.state_at(sat, epoch, code)) is not None
    }

    def solve(satellites):
        subset = {sat: valid[sat] for sat in satellites}
        solution, rows = broadcast_solve(eph, config, subset, states, guess)
        validate_broadcast_solution(solution, rows, max_rms_m, max_pdop)
        return solution

    return fde_sequence(valid, solve)


def compact_galileo_delay_enclosure(angles, sod, doy, coefficients):
    """Propagate binary64 roundoff through the compact delay formula."""
    iv = mp.iv
    iv.dps = 80
    unit_roundoff = iv.mpf(2) ** -53

    def rounded(value, units=1):
        # One unit roundoff for elementary arithmetic and sqrt, and a two-ULP
        # envelope (four units roundoff) for the portable transcendental calls.
        error = units * unit_roundoff * abs(value).b + iv.mpf(2) ** -1074
        return value + iv.mpf([-error.b, error.b])

    lat_deg, lon_deg, el_deg = map(iv.mpf, angles)
    pi = rounded(iv.pi)
    rad = rounded(pi / 180)
    lat, lon = rounded(lat_deg * rad), rounded(lon_deg * rad)
    pole_lat = rounded(rounded(iv.mpf("80.37")) * rad)
    pole_lon = rounded(rounded(iv.mpf("-72.62")) * rad)
    cos_lat = rounded(iv.cos(lat), 4)
    dip_sin = rounded(
        rounded(rounded(iv.sin(lat), 4) * rounded(iv.sin(pole_lat), 4))
        + rounded(rounded(cos_lat * rounded(iv.cos(pole_lat), 4))
                  * rounded(iv.cos(rounded(lon - pole_lon)), 4))
    )
    dip = rounded(iv.atan2(dip_sin, iv.sqrt(1 - dip_sin ** 2)), 4)
    magnetic_dip = rounded(iv.atan2(rounded(2 * rounded(iv.tan(dip), 4)), 1), 4)
    ratio = rounded(rounded(iv.tan(magnetic_dip), 4) / rounded(iv.sqrt(cos_lat)))
    modip = rounded(rounded(iv.atan2(ratio, 1), 4) * rounded(180 / pi))

    ai0, ai1, ai2 = map(iv.mpf, coefficients)
    polynomial = rounded(rounded(ai0 + rounded(ai1 * modip)) + rounded(rounded(ai2 * modip) * modip))
    az = iv.mpf([max(0, min(400, end)) for end in (polynomial.a, polynomial.b)])

    local = rounded(rounded(iv.mpf(sod) / 3600) + rounded(lon_deg / 15))
    periods = mp.floor(mp.mpf(local.a) / 24)
    assert mp.floor(mp.mpf(local.b) / 24) == periods
    local = rounded(local - 24 * int(periods))
    assert el_deg.a >= 0.1
    assert cos_lat.a >= 1e-12
    phase = rounded(rounded(local - 14) * rounded(2 * pi / 24))
    solar = rounded(iv.mpf("0.5") + rounded(iv.mpf("0.5") * rounded(iv.cos(phase), 4)))
    assert solar.a >= 0
    diurnal = rounded(rounded(iv.mpf("0.35")) + rounded(rounded(iv.mpf("0.65")) * solar))
    phase = rounded(rounded(iv.mpf(doy) - 172) * rounded(2 * pi / iv.mpf("365.25")))
    seasonal = rounded(1 + rounded(rounded(iv.mpf("0.08")) * rounded(iv.cos(phase), 4)))
    ratio = rounded(modip / 22)
    equatorial = rounded(1 + rounded(rounded(iv.mpf("0.35")) * rounded(iv.exp(-rounded(ratio ** 2)), 4)))
    vertical = rounded(iv.mpf("2.5") + rounded(rounded(iv.mpf("0.135")) * az))
    for factor in (diurnal, seasonal, equatorial):
        vertical = rounded(vertical * factor)
    assert vertical.a >= 0

    projected = rounded(rounded(iv.mpf(6371) / 6821) * rounded(iv.cos(rounded(el_deg * rad)), 4))
    radicand = rounded(1 - rounded(projected ** 2))
    assert radicand.a >= 1e-12
    mapping = rounded(1 / rounded(iv.sqrt(radicand)))
    delay_per_tecu = rounded(rounded(iv.mpf("40.3e16")) / rounded(iv.mpf(1575420000) ** 2))
    return rounded(rounded(vertical * mapping) * delay_per_tecu)


def compact_galileo_audit(eph, config, epoch, observations, solution):
    """High-precision centered-dipole and single-layer delay at the solution."""
    receiver = [read_bits(value) for value in solution["position_m"]]
    samples = []
    for sat in solution["used"]:
        if not sat.startswith("E"):
            continue
        position, _, _ = eph.state_at(sat, epoch, observations[sat])
        geodetic, _, el = geodetic_enu_az_el(receiver, position)
        lat, lon, _ = geodetic
        angles = [angle * 180.0 / math.pi for angle in (lat, lon, el)]
        binary64_delay = compact_galileo_regression_delay(
            geodetic, el, config["sod"], config["doy"], config["galileo"],
        )
        with mp.workdps(80):
            lat, lon, el = map(mp.radians, angles)
            pole_lat = mp.radians(mp.mpf("80.37"))
            pole_lon = mp.radians(mp.mpf("-72.62"))
            dip_sin = (
                mp.sin(lat) * mp.sin(pole_lat)
                + mp.cos(lat) * mp.cos(pole_lat) * mp.cos(lon - pole_lon)
            )
            assert abs(dip_sin) < mp.mpf("0.97") and mp.cos(lat) > mp.mpf("0.4")
            assert el >= mp.pi / 18
            modip = mp.degrees(mp.atan(2 * dip_sin / mp.sqrt(mp.cos(lat) * (1 - dip_sin**2))))
            az = min(400, max(0, mp.polyval(tuple(reversed(config["galileo"])), modip)))
            local = (mp.mpf(config["sod"]) / 3600 + mp.degrees(lon) / 15) % 24
            diurnal = 1 - mp.mpf("0.65") * mp.sin(mp.pi * (local - 14) / 24)**2
            seasonal = 1 + mp.mpf("0.08") * mp.cos(
                2 * mp.pi * (config["doy"] - 172) / mp.mpf("365.25")
            )
            equatorial = 1 + mp.mpf("0.35") * mp.exp(-(modip / 22)**2)
            vertical = (mp.mpf("2.5") + mp.mpf("0.135") * az) * diurnal * seasonal * equatorial
            slant = vertical / mp.sqrt(1 - (6371 * mp.cos(el) / 6821)**2)
            delay_m = slant * mp.mpf("40.3e16") / 1575420000**2
            enclosure = compact_galileo_delay_enclosure(
                angles, config["sod"], config["doy"], config["galileo"],
            )
            low, high = mp.mpf(enclosure.a), mp.mpf(enclosure.b)
            assert low <= binary64_delay <= high
            rounded_reference = mp.mpf(float(delay_m))
            bound = math.nextafter(float(max(rounded_reference - low, high - rounded_reference)), math.inf)
        samples.append({
            "sat": sat, "angles_deg": [to_bits(value) for value in angles],
            "regression_delay_m": to_bits(binary64_delay),
            "mpmath_delay_m": to_bits(delay_m), "absolute_bound_m": to_bits(bound),
        })
    return samples


def fault_triggered_tie():
    # Only G06 and G07 observe the fourth parameter. Their codes disagree by
    # 256 m, so dropping either produces a redundant fit with zero residuals.
    design = np.array([
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0],
        [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1],
    ], dtype=float)
    values = np.array([0, 0, 0, 0, 0, -128, 128], dtype=float)
    satellites = [f"G{index:02}" for index in range(1, 8)]
    fits = {}

    def solve(used):
        kept = [satellites.index(sat) for sat in used]
        rows, measured = design[kept], values[kept]
        if np.linalg.matrix_rank(rows) < 4:
            raise FitFailure("singular", searchable=True)
        result = fit_default_residual(lambda x: measured - rows @ x, np.zeros(4))
        assert result.success
        fit = {
            "used": list(used), "clocks_s": {"G": to_bits(result.x[3] / C_M_S)},
            "residuals_m": [to_bits(value) for value in result.fun],
            "variances_m2": [to_bits(1.0)] * len(used),
        }
        omitted = next((sat for sat in satellites if sat not in used), "full")
        fits[omitted] = fit
        return fit

    result = fde_sequence(satellites, solve)
    assert result["initial"]["fault"] and result["excluded"] == ["G07"]
    assert result["searches"][0]["G06"] == result["searches"][0]["G07"]
    return result | {"fits": fits}


def broadcast_cases():
    mixed = FIXTURES / "nav" / f"{NAVIGATION_PREFIX}_MN.rnx"
    glonass = FIXTURES / "nav" / f"{NAVIGATION_PREFIX}_RN.rnx"
    nav_header = mixed.read_text().split("END OF HEADER", 1)[0]
    ionosphere = {
        fields[0]: tuple(float(value) for value in fields[1:5])
        for line in nav_header.splitlines()
        if "IONOSPHERIC CORR" in line
        for fields in [line[:60].split()]
    }

    def config(epoch, channels, tropo):
        sod = epoch[3] * 3600.0 + epoch[4] * 60.0 + epoch[5]
        doy = datetime(*(int(value) for value in epoch[:3])).timetuple().tm_yday + sod / 86400.0
        # RTKLIB `epoch2time`: whole clock seconds and `sec - floor(sec)`.
        whole_second = math.floor(epoch[5])
        receive_epoch = (
            float(calendar.timegm((*(int(value) for value in epoch[:5]), whole_second))
                  - UNIX_J2000_S),
            epoch[5] - whole_second,
        )
        return {
            "iono_on": True, "tropo_on": tropo, "channels": channels,
            "sod": sod, "doy": doy, "receive_epoch": receive_epoch,
            "klobuchar": (ionosphere["GPSA"], ionosphere["GPSB"]),
            "galileo": ionosphere["GAL"][:3],
        }

    eph = BroadcastEphemeris(mixed, glonass)
    spp = []
    for epoch, observations, guess, channels in observation_epochs(
        FIXTURES / "obs" / f"{OBSERVATION_PREFIX}_trim.rnx", "GR",
    ):
        observations = {sat: code for sat, code in observations.items() if sat in GPS_GLONASS_SATS}
        states = {
            sat: state for sat, code in observations.items()
            if (state := eph.state_at(sat, epoch, code)) is not None
        }
        solution, _ = broadcast_solve(eph, config(epoch, channels, False), observations, states, guess)
        spp.append(solution)

    epoch, observations, guess, channels = next(observation_epochs(
        FIXTURES / "obs" / f"{OBSERVATION_PREFIX}_120epoch.rnx", "GEC",
    ))
    quality = json.loads((FIXTURES / "rtk" / "rtklib_multiconstellation_fde_100m.json").read_text())
    faulted = observations.copy()
    for fault in quality["cases"][0]["faults"]:
        faulted[fault["sat"]] += fault["bias_m"]
    cfg = config(epoch, channels, True)
    fde = {"single_fault": broadcast_fde(eph, cfg, epoch, faulted, guess)}
    fde["single_fault"]["compact_galileo"] = compact_galileo_audit(
        eph, cfg, epoch, faulted, fde["single_fault"]["solution"],
    )
    fde["failed_full_fit"] = broadcast_fde(eph, cfg, epoch, faulted, guess, max_rms_m=10.0)
    fde["failed_full_fit"]["max_rms_m"] = 10.0
    fde["screened_candidate"] = broadcast_fde(eph, cfg, epoch, faulted, guess, max_pdop=1.03)
    fde["screened_candidate"]["max_pdop"] = 1.03
    for name, invalid in (
        ("empty", {}),
        ("all_invalid", dict(zip(("G05", "G07", "G09", "G13", "G15", "G18"),
                                 (math.nan, math.inf, -math.inf, 0.0, -1.0, -0.0)))),
    ):
        fde[name] = broadcast_fde(eph, cfg, epoch, invalid, guess)
    # Nearly dependent position and clock columns with one redundant row.
    difficult = {sat: observations[sat] for sat in ("G07", "G15", "G27", "G30", "E05", "E15")}
    states = {sat: eph.state_at(sat, epoch, code) for sat, code in difficult.items()}
    stages = []
    broadcast_solve(eph, cfg, difficult, states, guess, stages)
    assert [stage["settled"] for stage in stages if "settled" in stage] == [False, False, True]
    edge_cases = json.loads((FIXTURES / "rtk" / "rtklib_spp_edge_cases.json").read_text())
    for case in edge_cases["cases"]:
        mode = case["mode"]
        if mode in ("two_non_finite", "nan_missing_ephemeris", "infinite_unhealthy",
                    "nan_excessive_variance"):
            continue
        included = {
            row["sat"] for row in case["candidates"]
            if mode != "clean_tie" or row["sat"].startswith("G")
        }
        subset = {sat: code for sat, code in observations.items() if sat in included}
        for invalid in case["invalid_observations"]:
            subset[invalid["sat"]] = {
                "nan_pseudorange": math.nan, "infinite_pseudorange": math.inf,
                "negative_pseudorange": -10.0,
            }.get(mode, 0.0)
        fde[mode] = broadcast_fde(eph, cfg, epoch, subset, edge_cases["guess"] + [0.0])
    return {"gps_glonass": spp, "fde": fde, "difficult_settling": stages,
            "fault_triggered_tie": fault_triggered_tie()}


def main():
    global chi2_isf
    numerics = verified_numerics()
    initial_math = portable_math_provenance()["portable_math_shim"]["intercepted_functions"]
    with tempfile.TemporaryDirectory() as build:
        chi2_isf = cephes_reference(os.environ["XSF_INCLUDE"], build).chi2_isf
        eph = Sp3Ephemeris(SP3_PATH)
        lsq = RtklibLeastSquares()
        cases = {
            "provenance": numerics | {
                "model_recipe": "fixtures-generators/spp_reference_model.py",
                "chi_square": cephes_build(),
            },
            "default_solve": {},
        }
        for path in sorted(FIXTURES.glob("spp_trace_L*.json")):
            level = path.stem.removeprefix("spp_trace_")
            fixture = json.loads(path.read_text())["fixture"]
            cfg = parse_fixture_inputs(level, fixture)
            verify_trace_states(eph, level, fixture, cfg)
            cases[level] = trace_solution(eph, level, fixture, cfg)
            cases["default_solve"][level] = default_solve(eph, lsq, level, fixture, cfg)
        cases["broadcast"] = broadcast_cases()
        cases["provenance"]["broadcast"] = {
            "rtklib_revision": os.environ["RTKLIB_REVISION"],
            "cflags": os.environ["SPP_BROADCAST_CFLAGS"],
            "compact_galileo": "Binary64 regression lock and high-precision delay enclosure",
        }

        math_provenance = portable_math_provenance()
        counts = math_provenance["portable_math_shim"]["intercepted_functions"]
        math_provenance["portable_math_shim"]["intercepted_functions"] = {
            function: count - initial_math.get(function, 0)
            for function, count in counts.items()
            if count > initial_math.get(function, 0)
        }
        cases["provenance"].update(math_provenance)
        out = json.dumps(cases, indent=2) + "\n"
        (FIXTURES / "spp_trf_solution.json").write_text(out)
        print(out, end="")


if __name__ == "__main__":
    main()
