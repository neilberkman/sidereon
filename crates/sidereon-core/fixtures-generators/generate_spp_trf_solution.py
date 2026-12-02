"""Position and clock from the dense unbounded trust-region SPP problem.

Evaluates the reference SPP residual model in Python (spp_reference_model.py)
and runs SciPy's exact trust-region reflective solver under FlexiBLAS NETLIB.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares

from spp_reference_model import (
    C_M_S,
    ELEVATION_MASK_RAD,
    SELECTION_STEP_TOL_M,
    Sp3Ephemeris,
    read_bits,
    rtklib_step,
    sat_model,
    to_bits,
)
from statistics_arithmetic import portable_math_provenance


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
SP3_PATH = FIXTURES / "sp3" / "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"

DEFAULT_SOLVER_GTOL = 1.0e-14
DEFAULT_SOLVER_FTOL = 1.0e-15
DEFAULT_SOLVER_XTOL = 1.0e-14
DEFAULT_SOLVER_MAX_NFEV = 400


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
    used = []
    weights = []
    los_list = []
    residuals_m = []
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
        used.append(sat)
        weights.append(m["weight"])
        los_list.append(m["los"])
        residuals_m.append(p_meas - m["p_hat_m"])
    return used, weights, los_list, residuals_m


def default_solve(eph: Sp3Ephemeris, level: str, fixture: dict, cfg: dict) -> dict:
    x = [read_bits(value) for value in fixture["frozen"]["initial_guess_x0"]]
    last_used = None
    iterations = 0
    trf_nfev = 0
    trf_njev = 0
    trf_status = 0

    for _ in range(10):
        used, weights, los_list, residuals_m = select_at(eph, cfg, (x[0], x[1], x[2]), x[3])
        if last_used == used:
            dx = rtklib_step(los_list, weights, residuals_m)
            x = [a + b for a, b in zip(x, dx)]
            iterations += 1
            step_norm = math.sqrt(sum(d * d for d in dx))
            if step_norm < SELECTION_STEP_TOL_M:
                break
            last_used = used
            continue

        sqrt_w = [math.sqrt(w) for w in weights]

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

        fit = least_squares(
            residual,
            x,
            ftol=DEFAULT_SOLVER_FTOL,
            xtol=DEFAULT_SOLVER_XTOL,
            gtol=DEFAULT_SOLVER_GTOL,
            max_nfev=DEFAULT_SOLVER_MAX_NFEV,
            method="trf",
            tr_solver="exact",
        )
        if not fit.success:
            raise RuntimeError(f"{level}: default trust-region solve failed")
        x = [float(v) for v in fit.x]
        trf_nfev += int(fit.nfev)
        trf_njev += int(fit.njev)
        trf_status = int(fit.status)
        iterations += max(0, int(fit.njev) - 1)
        last_used = used

    return {
        "x": [to_bits(value) for value in x],
        "rx_clock_s": to_bits(x[3] / C_M_S),
        "trf_status": trf_status,
        "trf_nfev": trf_nfev,
        "trf_njev": trf_njev,
        "iterations": iterations,
    }


def main():
    if os.environ.get("FLEXIBLAS", "").lower() != "netlib":
        raise RuntimeError("FLEXIBLAS=netlib is required")
    eph = Sp3Ephemeris(SP3_PATH)
    cases = {
        "provenance": {
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "blas_lapack": "FlexiBLAS NETLIB",
            "model_recipe": "fixtures-generators/spp_reference_model.py",
        },
        "default_solve": {},
    }
    for path in sorted(FIXTURES.glob("spp_trace_L*.json")):
        level = path.stem.removeprefix("spp_trace_")
        fixture = json.loads(path.read_text())["fixture"]
        cfg = parse_fixture_inputs(level, fixture)
        verify_trace_states(eph, level, fixture, cfg)
        cases[level] = trace_solution(eph, level, fixture, cfg)
        cases["default_solve"][level] = default_solve(eph, level, fixture, cfg)
    cases["provenance"].update(portable_math_provenance())
    out = json.dumps(cases, indent=2) + "\n"
    (FIXTURES / "spp_trf_solution.json").write_text(out)
    print(out, end="")


if __name__ == "__main__":
    main()
