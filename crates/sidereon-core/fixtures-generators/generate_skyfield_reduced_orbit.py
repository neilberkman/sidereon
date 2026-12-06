"""Reduced-orbit positions and drift in the Skyfield terrestrial frame."""

import json
from pathlib import Path
import struct

import numpy as np
import scipy
from scipy.linalg import _fblas
import skyfield
from skyfield.framelib import itrs
from skyfield.functions import length_of, mxv
import skyfield_reference
from generate_reduced_orbit import fit_default_frame, mpmath_secular_state, read_values
from statistics_arithmetic import portable_math_provenance

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
SOURCE = FIXTURES / "reduced_orbit_golden.json"
INPUTS = FIXTURES / "reduced_orbit_gcrs.json"
OUTPUT = FIXTURES / "reduced_orbit_skyfield.json"


def utc(ts, epoch):
    date, time = epoch.split("T")
    y, m, d = map(int, date.split("-"))
    h, minute, s = time.split(":")
    return ts.utc(y, m, d, int(h), int(minute), float(s))


def row_bits(values):
    return [float(x).hex() for x in values]


def parameters(case):
    elements = case["fit"]["map"]["elements"]
    keys = ["a_m", "i_rad", "raan_rad", "raan_rate_rad_s"]
    if case["model"] == "eccentric_secular":
        keys.extend(["h", "k"])
    keys.extend(["arg_lat_rad", "mean_motion_rad_s"])
    return read_values([elements[key] for key in keys])


def rms(errors):
    return float(np.sqrt(np.mean(np.square(errors)))).hex()


def main():
    assert skyfield.__version__ == "1.54"
    assert scipy.__version__ == "1.18.0"
    blas, scipy_blas = skyfield_reference.blas_provenance(_fblas)
    skyfield_reference.configure()
    ts = skyfield_reference.timescale()
    source = json.loads(SOURCE.read_text())
    locked = json.loads(INPUTS.read_text())
    cases = source["cases"]

    def rotation(epoch):
        return itrs.rotation_at(utc(ts, epoch))

    fits = {
        name: fit_default_frame(case["samples"], name == "eccentric", rotation)
        for name, case in cases.items()
    }
    fits["segments"] = [
        fit_default_frame(
            [row for row in cases["eccentric"]["samples"] if segment["t0"] <= row["epoch"] <= segment["t1"]],
            True,
            rotation,
        )
        for segment in source["piecewise"]["segments"]
    ]

    results = {}
    for name, case in cases.items():
        rows = {}
        params = parameters(case)
        for row in case["positions"] + case["samples"]:
            epoch = row["epoch"]
            gcrs = np.array([struct.unpack(">d", bytes.fromhex(x))[0] for x in locked[name][epoch]])
            ecef = mxv(rotation(epoch), gcrs)
            position_mp, _ = mpmath_secular_state(params, float.fromhex(row["offset_s"]))
            rows[epoch] = {"ecef_m": row_bits(ecef), "gcrs_mpmath_m": position_mp}
        errors = np.array([
            length_of(np.array(read_values(rows[row["epoch"]]["ecef_m"])) - read_values(row["ecef_m"]))
            for row in case["samples"]
        ])
        results[name] = {
            "positions": rows,
            "drift": {
                "errors_m": row_bits(errors),
                "max_m": float(errors.max()).hex(),
                "rms_m": rms(errors),
            },
        }

    epoch = cases["circular"]["samples"][0]["epoch"]
    model = np.array(read_values(results["circular"]["positions"][epoch]["ecef_m"]))
    truth = np.tile(model, (16, 1))
    truth[:, 0] -= [2.0**28] + [2.0] * 15
    errors = length_of((model - truth).T)

    result = {
        "skyfield": skyfield.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "blas": blas,
        "scipy_blas": scipy_blas,
        "ut1": "IERS finals2000A.all",
        **portable_math_provenance(),
        "default_fits": fits,
        "cases": results,
        "drift_reduction": {
            "epoch": epoch,
            "truth_ecef_m": [row_bits(row) for row in truth],
            "errors_m": row_bits(errors),
            "rms_m": rms(errors),
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
