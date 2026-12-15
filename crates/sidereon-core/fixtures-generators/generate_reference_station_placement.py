"""Two-epoch reference-station code DGNSS with raw-code satellite placement.

RTKLIB demo5 `satposs` places every base and rover GPS C1C observation from its own
code (rtklib_spp_oracle/reference_station_states.c), and `rescode` forms each base
correction at the surveyed base position (rtklib_spp_oracle/reference_station_residual.c).
The rover rows keep their raw-code placement and take the corrected code, the raw code
less the correction, as their measurement. SciPy `least_squares` then solves the
stacked rows with the static fit of generate_spp_trf_solution.py, each row weighted by
half its RTKLIB `rescode` weight, as a code-DGNSS row carries twice the variance of a
raw code.

The observations are designed here: a base whose codes carry a common 1 microsecond
(299.792458 m) receiver clock, and a rover whose codes carry their own clock and a
distinct sub-metre error for each satellite and epoch. Each code is written with three
decimals, as RINEX writes it, and every placement uses the value read back from that text.

The exact clock and transmission epochs, the receive epoch less the binary64 flight time
and then less the binary64 clock with no intermediate rounding, are formed with mpmath
and rounded once to RTKLIB's whole seconds and binary64 fraction.
"""

import calendar
import ctypes
import hashlib
import json
import os
from pathlib import Path

import mpmath as mp
import numpy as np

from generate_spp_trf_solution import (
    DEFAULT_SOLVER_FTOL,
    DEFAULT_SOLVER_GTOL,
    DEFAULT_SOLVER_MAX_NFEV,
    DEFAULT_SOLVER_XTOL,
    FIXTURES,
    UNIX_J2000_S,
    static_fit,
    static_library,
    verified_numerics,
)
from spp_reference_model import C_M_S, geodist, look_angles, read_bits, to_bits
from statistics_arithmetic import portable_math_provenance

assert mp.__version__ == "1.4.1"
mp.mp.dps = 100

NAV = "nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
OUTPUT = FIXTURES / "rtk" / "rtklib_reference_station_placement.json"
BASE_M = (3582105.25, 532589.75, 5232754.75)
ROVER_M = (BASE_M[0] + 1234.5, BASE_M[1] - 876.25, BASE_M[2] + 987.75)
ROVER_APPROX_M = (3583300.0, 531700.0, 5233700.0)
# One microsecond of base receiver clock: every correction is about +299.792458 m.
BASE_CLOCK_M = 299.792458
ROVER_CLOCK_M = -1873.625
EPOCHS = ((2020, 6, 25, 12, 0, 0), (2020, 6, 25, 12, 0, 30))
MIN_ELEVATION_RAD = np.deg2rad(25.0)
WEIGHT_MULTIPLIER = 0.5
# The satellite the base does not observe in the second epoch of the missing-correction case.
MISSING_INDEX = 2


def states_library():
    library = ctypes.CDLL(os.environ["REFERENCE_STATION_STATES"])
    ptr = ctypes.POINTER(ctypes.c_double)
    library.rsp_read_navigation.argtypes = [ctypes.c_char_p]
    library.rsp_satposs.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                    ctypes.c_double, ptr]
    library.rsp_base_residual.argtypes = [ctypes.c_int, ptr, ptr, ptr, ctypes.c_double]
    library.rsp_base_residual.restype = ctypes.c_double
    return library


def doubles(*values):
    return (ctypes.c_double * len(values))(*values)


def exact_split(epoch):
    whole = int(mp.floor(epoch))
    return [whole, to_bits(float(epoch - whole))]


def satposs(library, prn, receive_whole, code_m):
    out = (ctypes.c_double * 16)()
    status = library.rsp_satposs(prn, float(receive_whole), 0.0, code_m, out)
    if status != 1:
        raise ValueError(("satposs", prn, receive_whole, code_m, status))
    clock_epoch = mp.mpf(receive_whole) - mp.mpf(code_m / C_M_S)
    transmit = clock_epoch - mp.mpf(out[2])
    return {
        "clock_epoch": [int(out[0]), to_bits(out[1])],
        "placement_clock_s": to_bits(out[2]),
        "transmit_epoch": [int(out[3]), to_bits(out[4])],
        "exact_clock_epoch": exact_split(clock_epoch),
        "exact_transmit_epoch": exact_split(transmit),
        "state": [to_bits(value) for value in out[5:11]],
        "clock_s": [to_bits(value) for value in out[11:13]],
        "variance_m2": to_bits(out[13]),
        "health": int(out[14]),
    }, (tuple(out[5:8]), out[11], out[13]), tuple(out[5:11]), tuple(out[11:13])


def rinex_code(value):
    text = f"{value:.3f}"
    return text, float(text)


def designed_code(library, prn, receive_whole, receiver, clock_m):
    """The code at `receiver` with receiver clock `clock_m`, placed from itself."""
    code = 22_000_000.0
    for _ in range(4):
        _, (position, clock, _), _, _ = satposs(library, prn, receive_whole, code)
        code = geodist(position, receiver)[0] + clock_m - C_M_S * clock
    return code


def visible(library, receive_wholes):
    sats = []
    for prn in range(1, 33):
        out = (ctypes.c_double * 16)()
        ok = True
        for whole in receive_wholes:
            if library.rsp_satposs(prn, float(whole), 0.0, 22_000_000.0, out) != 1 or out[14]:
                ok = False
                break
            for receiver in (BASE_M, ROVER_M):
                _, _, el = look_angles(receiver, tuple(out[5:8]))
                if el < MIN_ELEVATION_RAD:
                    ok = False
        if ok:
            sats.append(prn)
    return sats


def main():
    numerics = verified_numerics()
    initial_math = portable_math_provenance()["portable_math_shim"]["intercepted_functions"]
    library = states_library()
    if library.rsp_read_navigation(os.fsencode(FIXTURES / NAV)) <= 0:
        raise ValueError(NAV)
    lib = static_library()
    lib.norm.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.norm.restype = ctypes.c_double

    wholes = [calendar.timegm(civil) - UNIX_J2000_S for civil in EPOCHS]
    prns = visible(library, wholes)
    if len(prns) < 6:
        raise ValueError(prns)

    config = lambda whole: dict(  # noqa: E731
        receive_epoch=(float(whole), 0.0), channels={}, klobuchar=((0.0,) * 4,) * 2,
        iono_on=False, tropo_on=False,
    )
    epochs = []
    raw_rows = []
    corrected_rows = []
    missing_rows = []
    for k, (civil, whole) in enumerate(zip(EPOCHS, wholes)):
        base_rows = []
        rover_rows = []
        for index, prn in enumerate(prns):
            sat = f"G{prn:02}"
            base_text, base_code = rinex_code(
                designed_code(library, prn, whole, BASE_M, BASE_CLOCK_M))
            error_m = ((prn + 5 * k) % 9 - 4) * 0.125
            rover_text, rover_code = rinex_code(
                designed_code(library, prn, whole, ROVER_M, ROVER_CLOCK_M) + error_m)
            base_record, _, base_rs, base_dts = satposs(library, prn, whole, base_code)
            correction = library.rsp_base_residual(
                prn, doubles(*BASE_M), doubles(*base_rs), doubles(*base_dts), base_code)
            if correction == 0.0:
                raise ValueError(("rescode", sat))
            corrected = rover_code - correction
            rover_record, rover_state, _, _ = satposs(library, prn, whole, rover_code)
            late_record, late_state, _, _ = satposs(library, prn, whole, corrected)
            base_rows.append({
                "sat": sat, "code": base_text, "code_bits": to_bits(base_code),
                "satposs": base_record, "correction_m": to_bits(correction),
            })
            rover_rows.append({
                "sat": sat, "code": rover_text, "code_bits": to_bits(rover_code),
                "satposs": rover_record, "corrected_m": to_bits(corrected),
                "corrected_code_satposs": late_record,
            })
            raw_rows.append((k, sat, rover_state, corrected, config(whole)))
            corrected_rows.append((k, sat, late_state, corrected, config(whole)))
            if not (k == 1 and index == MISSING_INDEX):
                missing_rows.append(raw_rows[-1])
        epochs.append({
            "civil": list(civil), "receive": [whole, to_bits(0.0)],
            "base": base_rows, "rover": rover_rows,
        })

    x0 = np.array([*ROVER_APPROX_M, 0.0, 0.0])

    def fit(rows):
        # The station coordinate less the base coordinate, and RTKLIB `norm` of it.
        result = static_fit(lib, rows, x0, WEIGHT_MULTIPLIER)
        position = [read_bits(bits) for bits in result["position_m"]]
        vector = [p - b for p, b in zip(position, BASE_M)]
        result["baseline_vector_m"] = [to_bits(value) for value in vector]
        result["baseline_m"] = to_bits(lib.norm(doubles(*vector), 3))
        return result

    fits = {
        "stacked": fit(raw_rows),
        "corrected_code_placement": fit(corrected_rows),
        "missing_correction": fit(missing_rows),
    }
    fits["missing_correction"]["base_omits"] = [1, f"G{prns[MISSING_INDEX]:02}"]

    sha = lambda path: hashlib.sha256((FIXTURES / path).read_bytes()).hexdigest()  # noqa: E731
    here = Path(__file__).resolve().parent
    math_provenance = portable_math_provenance()
    counts = math_provenance["portable_math_shim"]["intercepted_functions"]
    math_provenance["portable_math_shim"]["intercepted_functions"] = {
        function: count - initial_math.get(function, 0)
        for function, count in counts.items()
        if count > initial_math.get(function, 0)
    }
    document = {
        "generator": "fixtures-generators/generate_reference_station_placement.sh",
        "provenance": numerics | {
            "rtklib": "rtklibexplorer/RTKLIB demo5 " + os.environ["RTKLIB_REVISION"],
            "cc": os.environ["REFERENCE_STATION_CC"],
            "cflags": os.environ["REFERENCE_STATION_CFLAGS"],
            "states": "RTKLIB demo5 readrnx, uniqnav, satposs (EPHOPT_BRDC); ephclk and "
                      "satpos at the reported epochs reproduce the satposs state",
            "corrections": "RTKLIB demo5 rescode at the base position, zero clock, "
                           "IONOOPT_OFF, TROPOPT_OFF, no elevation mask, empty navigation",
            "exact_epochs": f"mpmath {mp.__version__}, {mp.mp.dps} digits",
            "solve": "generate_spp_trf_solution.static_fit: SciPy least_squares TRF exact, "
                     "2-point with 0.1 m position floor, settled with scipy.linalg.lstsq",
            "ftol": DEFAULT_SOLVER_FTOL, "xtol": DEFAULT_SOLVER_XTOL,
            "gtol": DEFAULT_SOLVER_GTOL, "max_nfev": DEFAULT_SOLVER_MAX_NFEV,
            "weight_multiplier": WEIGHT_MULTIPLIER,
            "measurement": "RTKLIB demo5 geodist, satazel, ionocorr, tropcorr, varerr; "
                           "Skyfield 1.54 geodetic position; RTKLIB covenu; RTKLIB norm",
            "generator_sha256": {
                name: hashlib.sha256((here / name).read_bytes()).hexdigest()
                for name in (
                    "generate_reference_station_placement.py",
                    "generate_reference_station_placement.sh",
                    "rtklib_spp_oracle/reference_station_states.c",
                    "rtklib_spp_oracle/reference_station_residual.c",
                )
            },
        } | math_provenance,
        "nav": NAV,
        "input_sha256": {NAV: sha(NAV)},
        "base_position_m": [to_bits(value) for value in BASE_M],
        "rover_approx_position_m": [to_bits(value) for value in ROVER_APPROX_M],
        "epochs": epochs,
        "fits": fits,
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
