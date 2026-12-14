"""Dense trust-region reflective SPP and leave-one-out fault exclusion."""

import argparse
import calendar
import ctypes
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import skyfield
from numpy._core import _multiarray_umath
from numpy.linalg import _umath_linalg
from scipy.linalg import _fblas, _flapack, lstsq, svd
from scipy.linalg.blas import dgemv
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative


from cephes_reference import cephes_build, cephes_reference
from generate_spp_dop import dop as trace_dop

from spp_reference_model import (
    C_M_S,
    ELEVATION_MASK_RAD,
    RTKLIB_SYSTEM_ORDER,
    SELECTION_STEP_TOL_M,
    SPP_SYSTEM_ORDER,
    BroadcastEphemeris,
    Sp3Ephemeris,
    broadcast_sat_model,
    geodist,
    geodetic,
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


def verify_contraction(libdir, flags):
    """Check that FlexiBLAS and netlib from `libdir` separate multiplication and addition."""
    root = Path(libdir).resolve()
    if flags != "-ffp-contract=off -fno-fast-math":
        raise RuntimeError("netlib requires separate multiplication and addition")
    np.ones((2, 2)) @ np.ones((2, 2))
    svd(np.eye(2))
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
    return flags


def fit_default_residual(residual, x, jac="2-point"):
    return least_squares(
        residual, x, jac=jac, method="trf", tr_solver="exact",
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


def trace_rows(eph: Sp3Ephemeris, fixture: dict, cfg: dict, x) -> tuple[list[dict], np.ndarray]:
    """Reference models and weighted residuals of the used satellites at state `x`."""
    geom = fixture["used_sat_geometry"]
    rx = (float(x[0]), float(x[1]), float(x[2]))
    rows = []
    residuals = []
    for sat in fixture["used_sats"]:
        p_meas = cfg["obs_map"][sat]
        m = sat_model(
            eph, sat, rx, float(x[3]), p_meas, cfg["t_rx_j2000_s"], cfg["t_rx_sod_s"],
            cfg["doy"], cfg["iono_on"], cfg["tropo_on"], cfg["klob_alpha"],
            cfg["klob_beta"], cfg["met"],
        )
        if m is None:
            raise RuntimeError(f"{fixture['level']} {sat}: missing ephemeris")
        rows.append(m)
        residuals.append(read_bits(geom[sat]["sqrt_weight"]) * (p_meas - m["p_hat_m"]))
    return rows, np.array(residuals)


TRACE_MODEL_FIELDS = (
    "tau_s", "t_tx_j2000_s", "sat_ecef_m", "dt_sat_s", "theta_rad", "sat_rot_ecef_m",
    "rho_m", "az_rad", "el_rad", "iono_m", "tropo_m", "p_hat_m",
)


def encode(value):
    if isinstance(value, (tuple, list)):
        return [to_bits(item) for item in value]
    return to_bits(value)


def regenerate_trace_states(eph: Sp3Ephemeris, fixture: dict, cfg: dict) -> None:
    """Per-satellite models, residuals and SciPy 2-point Jacobians at each trace state."""
    for state in fixture["trace_states"]:
        x0 = np.array([read_bits(value) for value in state["x"]])
        rows, f0 = trace_rows(eph, fixture, cfg, x0)
        for per_sat, sat, m, residual in zip(state["per_sat"], fixture["used_sats"], rows, f0):
            if per_sat["prn"] != sat:
                raise RuntimeError(f"{fixture['level']}: per-satellite order")
            per_sat.update({field: encode(m[field]) for field in TRACE_MODEL_FIELDS})
            per_sat["residual_m"] = to_bits(residual)
        state["residual"] = [to_bits(value) for value in f0]

        def fun(x):
            return trace_rows(eph, fixture, cfg, x)[1]

        fd = state["fd_2point"]
        rel_step = read_bits(fd["rel_step"])
        if rel_step != np.finfo(np.float64).eps ** 0.5:
            raise RuntimeError("the recorded 2-point step is not SciPy's default")
        jacobian = approx_derivative(fun, x0, method="2-point", f0=f0)
        # SciPy's `_compute_absolute_step` and `_dense_difference` for 2-point.
        sign = np.where(x0 >= 0, 1.0, -1.0)
        steps = rel_step * sign * np.maximum(1.0, np.abs(x0))
        perturbations = []
        for index, step in enumerate(steps):
            x1 = x0 + np.diag(steps)[index]
            dx = x1[index] - x0[index]
            f1 = fun(x1)
            column = (f1 - f0) / dx
            if column.tobytes() != jacobian[:, index].tobytes():
                raise RuntimeError("2-point column differs from approx_derivative")
            perturbations.append({
                "param_index": index, "sign_x0": to_bits(sign[index]), "h": to_bits(step),
                "dx": to_bits(dx), "x_perturbed": [to_bits(value) for value in x1],
                "f_perturbed": [to_bits(value) for value in f1],
                "jac_column": [to_bits(value) for value in column],
            })
        fd["perturbations"] = perturbations
        fd["jac"] = [[to_bits(value) for value in row] for row in jacobian]
        fd["scipy_approx_derivative_bit_identical"] = True


def record_trace_solution(eph: Sp3Ephemeris, fixture: dict, cfg: dict, solution: dict) -> None:
    """The default solve, its DOP geometry and weighted DOP in the trace fixture."""
    x = [read_bits(value) for value in solution["x"]]
    final = fixture["final_solution"]
    final["x"] = list(solution["x"])
    final["rx_clock_s"] = solution["rx_clock_s"]
    truth = [read_bits(value) for value in fixture["inputs"]["rx_truth_ecef_m"]]
    b_truth = read_bits(fixture["inputs"]["b_truth_m"])
    final["abs_err_x_m"] = [to_bits(abs(a - b)) for a, b in zip(x[:3], truth)]
    final["abs_err_clock_m"] = to_bits(abs(x[3] - b_truth))
    rows = select_at(eph, cfg, (x[0], x[1], x[2]), x[3])
    if list(rows) != fixture["used_sats"]:
        raise RuntimeError(f"{fixture['level']}: selection at the solution differs")
    latitude, longitude, _ = geodetic((x[0], x[1], x[2]))
    fixture["dop_geometry"] = {
        "los_ecef": [[to_bits(value) for value in row["los"]] for row in rows.values()],
        "latitude_rad": to_bits(latitude),
        "longitude_rad": to_bits(longitude),
    }
    fixture["dop"] = trace_dop(fixture)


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
        # RTKLIB `epoch2time`: whole clock seconds and `sec - floor(sec)`.
        whole_second = math.floor(epoch[5])
        receive_epoch = (
            float(calendar.timegm((*(int(value) for value in epoch[:5]), whole_second))
                  - UNIX_J2000_S),
            epoch[5] - whole_second,
        )
        # RTKLIB `ionocorr` with IONOOPT_BRDC applies the GPS coefficients to
        # every system, Galileo included.
        return {
            "iono_on": True, "tropo_on": tropo, "channels": channels,
            "receive_epoch": receive_epoch,
            "klobuchar": (ionosphere["GPSA"], ionosphere["GPSB"]),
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
    fde = {"multiconstellation_g05_fault": broadcast_fde(eph, cfg, epoch, faulted, guess)}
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


def static_library():
    lib = ctypes.CDLL(os.environ["SPP_MEASUREMENT"])
    ptr = ctypes.POINTER(ctypes.c_double)
    lib.spp_read_sp3.argtypes = [ctypes.c_char_p]
    lib.spp_precise_state.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, ptr]
    lib.covenu.argtypes = [ptr, ptr, ptr]
    lib.covenu.restype = None
    return lib


def static_solve(lib):
    """Three GPS epochs, one position and three independent clock ranges."""
    product = "sp3/trimmed_go_static.sp3"
    if lib.spp_read_sp3(os.fsencode(FIXTURES / product)) != 13:
        raise ValueError(product)

    def state(prn, t, code):
        out = (ctypes.c_double * 5)()
        if not lib.spp_precise_state(prn, t, code, out):
            raise ValueError((prn, t, code))
        return tuple(out[:3]), out[3], out[4]

    # The central observations are the Go fixture. The adjacent product epochs
    # have distinct clock offsets and deterministic sub-metre code errors.
    noon = 646272000
    codes = dict(zip((8, 10, 16, 18, 20, 21, 26, 27), (
        23825519.844459895, 22717690.10174763, 20478653.376262885, 21768335.23365917,
        21248327.738292538, 20808709.800933376, 21126481.58786735, 21341367.541037586,
    )))
    receiver = (4484128.0, 550581.0, 4487560.0)
    observations = []
    epochs = []
    for k, t in enumerate((noon - 900, noon, noon + 900)):
        config = dict(receive_epoch=(t, 0.0), channels={}, klobuchar=((0.0,) * 4,) * 2,
                      iono_on=False, tropo_on=False)
        measurements = []
        for prn, code in codes.items():
            if t != noon:
                for _ in range(4):
                    position, clock, _ = state(prn, t, code)
                    code = geodist(position, receiver)[0] + 29000 + 1000 * k - C_M_S * clock
                code += ((prn + 5 * k) % 9 - 4) * 0.125
            observations.append((k, f"G{prn:02}", state(prn, t, code), code, config))
            measurements.append([prn, to_bits(code)])
        epochs.append(dict(t_rx_j2000_s=t, measurements=measurements))

    x0 = np.array([4500000., 500000., 4500000., 0., 0., 0.])
    case = dict(product=product, epochs=epochs, **static_fit(lib, observations, x0))
    case["large_weights"] = static_fit(lib, observations, x0, 1e300)
    return case


def static_symmetric(lib, weak=False):
    """Two identical GPS epochs with residuals orthogonal to the design."""
    receiver = (6378137., 0., 0.)
    offsets = [(12, 16, 0), (12, -16, 0), (12, 0, 16), (12, 0, -16), (20, 0, 0)]
    observations = []
    satellites = []
    config = dict(receive_epoch=(1000, 0.), channels={}, klobuchar=((0.,) * 4,) * 2,
                  iono_on=False, tropo_on=False)
    errors = [0] * 5 if weak else [1, 1, -1, -1, 0]
    for prn, (offset, error) in enumerate(zip(offsets, errors), 1):
        position = tuple(np.array(receiver) + np.array(offset) * 1e6)
        if weak and prn == 5:
            # Almost the same elevation as the first four satellites.
            position = (receiver[0] + 24000000.25, 0., 32000000.)
        code = geodist(position, receiver)[0] + error
        satellites.append(dict(position=encode(list(position)), code=to_bits(code)))
        observations.append((0, f"G{prn:02}", (position, 0., 0.), code, config))
    def repeated(count, multiplier=1.0):
        rows = [(i, *obs[1:]) for i in range(count) for obs in observations]
        return static_fit(lib, rows, np.array([*receiver, *np.zeros(count)]), multiplier)

    if weak:
        return dict(satellites=satellites, **repeated(2))
    long_fit = repeated(23)
    return dict(satellites=satellites, **repeated(2),
                small_weights=repeated(2, 1e-304),
                long_fit={k: long_fit[k] for k in ("position_m", "clock_s")})


def static_step(a, b):
    if a.shape[1] <= 25:
        return lstsq(a, b)[0]
    u, s, vt = svd(a, full_matrices=False)
    proj = dgemv(1.0, u, b, trans=1)
    keep = s > np.finfo(float).eps * s[0]
    return dgemv(1.0, vt, np.divide(proj, s, where=keep, out=np.zeros_like(s)), trans=1)


def static_fit(lib, observations, x0, multiplier=1.0):
    def models(x):
        return [broadcast_sat_model(None, sat, st, tuple(x[:3]), x[3 + k], code, cfg)
                for k, sat, st, code, cfg in observations]

    def selection(x):
        rows = models(x)
        if min(r["el_rad"] for r in rows) < ELEVATION_MASK_RAD:
            raise ValueError("the static selection changed")
        return rows, (1.0 / np.array([r["variance_m2"] for r in rows])) * multiplier

    def residual(x):
        return np.array([r["residual_m"] for r in models(x)])

    def jacobian(x, weights):
        steps = np.sqrt(np.finfo(float).eps) * np.maximum(1, np.abs(x))
        steps[:3] = np.maximum(steps[:3], 0.1)
        return approx_derivative(lambda p: np.sqrt(weights) * residual(p), x,
                                 method="2-point", abs_step=np.where(x < 0, -steps, steps))

    _, initial = selection(x0)
    # A common factor preserves the minimizer if the initial cost overflows.
    # The selection and covariance still use the absolute weights.
    with np.errstate(over="ignore"):
        weighted = np.sqrt(initial) * residual(x0)
        cost_finite = np.isfinite(weighted @ weighted)
    if not cost_finite:
        initial = np.ldexp(initial, -2 * int(np.frexp(np.sqrt(initial.max()))[1]))
    fit = fit_default_residual(lambda p: np.sqrt(initial) * residual(p), x0,
                               lambda p: jacobian(p, initial))
    if not fit.success:
        raise ValueError(fit.message)
    # Once the selection holds, solve its weighted [-e, I] design independently.
    x = fit.x.copy()
    clocks = np.eye(len(x0) - 3)[[obs[0] for obs in observations]]
    for step in range(1, 10):
        rows, weights = selection(x)
        design = np.column_stack((-np.array([r["los"] for r in rows]), clocks))
        dx = static_step(np.sqrt(weights[:, None]) * design, np.sqrt(weights) * residual(x))
        x += dx
        if np.linalg.norm(dx) < SELECTION_STEP_TOL_M:
            break
    else:
        raise ValueError("static selection did not settle")
    rows, weights = selection(x)
    # scipy.optimize.curve_fit with absolute_sigma=True at the settled state.
    _, s, vt = svd(jacobian(x, weights), full_matrices=False)
    cov = np.dot(vt.T / s**2, vt)
    geometry = np.column_stack((-np.array([r["los"] for r in rows]), clocks))
    _, s, vt = svd(geometry, full_matrices=False)
    gdop = np.sqrt(np.trace(np.dot(vt.T / s**2, vt)))
    enu = (ctypes.c_double * 9)()
    lib.covenu((ctypes.c_double * 3)(*geodetic(x[:3])),
               (ctypes.c_double * 9)(*cov[:3, :3].flatten(order="F")), enu)
    return dict(
        multiplier=to_bits(multiplier), x0=encode(x0.tolist()), gdop=to_bits(gdop),
        trf_x=encode(fit.x.tolist()), trf_njev=int(fit.njev), selection_steps=step,
        position_m=encode(x[:3].tolist()), clock_s=encode((x[3:] / C_M_S).tolist()),
        residual_m=[to_bits(r["residual_m"]) for r in rows],
        weights=[to_bits(w) for w in weights],
        state_m2=[encode(row) for row in cov.tolist()],
        position_enu_m2=[encode(row) for row in np.array(enu).reshape(3, 3, order="F").tolist()],
    )


def main():
    global chi2_isf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution-only", action="store_true", help="leave the trace files intact")
    args = parser.parse_args()
    numerics = verified_numerics()
    fp_flags = verify_contraction(os.environ["SPP_NETLIB_LIBDIR"], os.environ["SPP_NETLIB_FP_FLAGS"])
    initial_math = portable_math_provenance()["portable_math_shim"]["intercepted_functions"]
    with tempfile.TemporaryDirectory() as build:
        chi2_isf = cephes_reference(os.environ["XSF_INCLUDE"], build).chi2_isf
        eph = Sp3Ephemeris(SP3_PATH)
        lsq = RtklibLeastSquares()
        cases = {
            "provenance": numerics | {
                "netlib_fp_flags": fp_flags,
                "model_recipe": "fixtures-generators/spp_reference_model.py",
                "chi_square": cephes_build(),
            },
            "default_solve": {},
        }
        traces = {}
        for path in sorted(FIXTURES.glob("spp_trace_L*.json")):
            level = path.stem.removeprefix("spp_trace_")
            document = json.loads(path.read_text())
            fixture = document["fixture"]
            cfg = parse_fixture_inputs(level, fixture)
            regenerate_trace_states(eph, fixture, cfg)
            cases[level] = trace_solution(eph, level, fixture, cfg)
            cases["default_solve"][level] = default_solve(eph, lsq, level, fixture, cfg)
            record_trace_solution(eph, fixture, cfg, cases["default_solve"][level])
            traces[path] = document
        eph.close()
        cases["broadcast"] = broadcast_cases()
        lib = static_library()
        cases["static"] = static_solve(lib)
        cases["static_symmetric"] = static_symmetric(lib)
        cases["static_weak"] = static_symmetric(lib, weak=True)
        cases["provenance"]["static"] = {
            "states": "RTKLIB demo5 readsp3, timeadd, pephpos, peph2pos",
            "solve": "SciPy least_squares TRF exact, 2-point with 0.1 m position floor",
            "ftol": DEFAULT_SOLVER_FTOL, "xtol": DEFAULT_SOLVER_XTOL,
            "gtol": DEFAULT_SOLVER_GTOL, "max_nfev": DEFAULT_SOLVER_MAX_NFEV,
            "selection": "weighted RTKLIB lines of sight, scipy.linalg.lstsq through 25 "
                         "parameters, scipy.linalg.svd and BLAS dgemv above 25",
            "large_weights": "TRF only, normalize sqrt weights by a common power of two",
            "covariance": "scipy.linalg.svd, absolute sigma, RTKLIB covenu",
            "gdop": "scipy.linalg.svd of the unit-weight lines of sight and clock columns",
        }
        cases["provenance"]["broadcast"] = {
            "rtklib_revision": os.environ["RTKLIB_REVISION"],
            "cflags": os.environ["SPP_BROADCAST_CFLAGS"],
        }
        measurement = {
            "rtklib_revision": os.environ["RTKLIB_MEASUREMENT_REVISION"],
            "cflags": os.environ["SPP_MEASUREMENT_CFLAGS"],
            "functions": ["pephpos", "geodist", "satazel", "ionocorr", "tropcorr", "tropmapf", "varerr"],
            "geodetic": f"Skyfield {skyfield.__version__} wgs84.geographic_position_of",
        }
        cases["provenance"]["measurement"] = measurement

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
        if args.solution_only:
            return
        for path, document in traces.items():
            document["env_ref"] = {
                "fixture": document["env_ref"]["fixture"],
                "note": "fixtures-generators/generate_spp_trf_solution.sh writes the fields "
                        "model_fields lists. The look angles are RTKLIB demo5 75a2e562 "
                        "satazel on the geodist line of sight at the Skyfield 1.54 "
                        "geodetic position, and the media terms and variances are "
                        "ionocorr, tropcorr, tropmapf and varerr, built and run as "
                        "model_fields.measurement records. The closed-form Sagnac range "
                        "and its line of sight, and the Saastamoinen zenith delays from "
                        "supplied meteorology, which no reference evaluates, are a "
                        "regression lock of the crate's formulas. The other trace fields "
                        "are audit data kept from the original SciPy solve.",
                "sp3_interp_reference": "position: RTKLIB preceph.c interppol/pephpos "
                                        "(sliding-window degree-10 Lagrange in metres + OMGE "
                                        "per-node rotation); clock: RTKLIB preceph.c linear "
                                        "interpolation between adjacent product epochs.",
            }
            document["model_fields"] = {
                "generator": "fixtures-generators/generate_spp_trf_solution.sh",
                "fields": "trace_states per_sat, residual and fd_2point; final_solution x, "
                          "rx_clock_s and absolute errors; dop_geometry; dop",
                "measurement": measurement,
            }
            path.write_text(
                json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
        print(out, end="")


if __name__ == "__main__":
    main()
