"""Interpolate IERS EOP (UT1-UTC, xp, yp) via Astropy's IERS._interpolate."""

import json
import sys

import astropy
from astropy.time import Time
import astropy.units as u
from astropy.utils.iers import IERS, IERS_B, conf as iers_conf
import numpy as np


def interpolate_bracket(epoch_iso: str, before: dict, after: dict) -> dict:
    iers_conf.iers_degraded_accuracy = "ignore"
    table = IERS(
        {
            "MJD": np.array([before["mjd"], after["mjd"]], dtype=float) * u.day,
            "UT1_UTC": np.array(
                [float.fromhex(before["dut1_s"]), float.fromhex(after["dut1_s"])],
                dtype=float,
            )
            * u.s,
            "PM_x": np.array(
                [
                    float.fromhex(before["polar_motion_arcsec"][0]),
                    float.fromhex(after["polar_motion_arcsec"][0]),
                ],
                dtype=float,
            )
            * u.arcsec,
            "PM_y": np.array(
                [
                    float.fromhex(before["polar_motion_arcsec"][1]),
                    float.fromhex(after["polar_motion_arcsec"][1]),
                ],
                dtype=float,
            )
            * u.arcsec,
        }
    )
    t = Time(epoch_iso, scale="utc")
    dut1, xp, yp = table._interpolate(t.jd1, t.jd2, ["UT1_UTC", "PM_x", "PM_y"])
    return {
        "dut1_s": float(dut1.to_value(u.s)).hex(),
        "xp_rad": float(xp.to_value(u.rad)).hex(),
        "yp_rad": float(yp.to_value(u.rad)).hex(),
    }


def iers_b_row(iers_b, mjd: int) -> dict:
    mjds = iers_b["MJD"].value
    idx = int(np.searchsorted(mjds, float(mjd)))
    if idx >= len(mjds) or int(round(float(mjds[idx]))) != mjd:
        raise KeyError(f"MJD {mjd} not in bundled IERS_B")
    return {
        "mjd": mjd,
        "dut1_s": float(iers_b["UT1_UTC"][idx].to_value(u.s)).hex(),
        "polar_motion_arcsec": [
            float(iers_b["PM_x"][idx].to_value(u.arcsec)).hex(),
            float(iers_b["PM_y"][idx].to_value(u.arcsec)).hex(),
        ],
    }


def main():
    payload = json.load(sys.stdin)
    iers_b = IERS_B.open()
    results = []
    for item in payload["requests"]:
        if "iers_b_mjds" in item:
            m0, m1 = item["iers_b_mjds"]
            before = iers_b_row(iers_b, m0)
            after = iers_b_row(iers_b, m1)
        else:
            before = item["eop"][0]
            after = item["eop"][1]
        out = interpolate_bracket(item["epoch"], before, after)
        results.append({
            "epoch": item["epoch"],
            "eop": [before, after],
            **out,
        })
    json.dump({"astropy": astropy.__version__, "results": results}, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
