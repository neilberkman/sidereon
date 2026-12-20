#!/usr/bin/env python3
"""Generate bit-exact Astropy reference values for EOP and leap-second fixtures.

Runs Astropy's IERS_A, IERS_B, LeapSeconds, and IERS._interpolate readers on
the committed files under tests/fixtures/eop/ and writes
tests/fixtures/eop/astropy_eop_oracle.json with exact IEEE-754 bit patterns.
"""

import hashlib
import json
import math
import struct
from pathlib import Path

import astropy
import astropy.units as u
import erfa
import numpy as np
from astropy.utils.data import get_pkg_data_filename
from astropy.utils.iers import IERS_A, IERS_B, LeapSeconds, conf as iers_conf


ROOT = Path(__file__).resolve().parents[1]
EOP_DIR = ROOT / "tests/fixtures/eop"
OUT_PATH = EOP_DIR / "astropy_eop_oracle.json"


def f64_bits(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "mask") and bool(value.mask):
        return None
    scalar = float(value.value if hasattr(value, "value") else value)
    if math.isnan(scalar):
        return None
    return struct.pack(">d", scalar).hex()


def flag_str(value) -> str | None:
    if value is None:
        return None
    if hasattr(value, "mask") and bool(value.mask):
        return None
    text = str(value).strip()
    return text if text else None


def dump_iers_a(path: Path) -> dict:
    table = IERS_A.read(path)
    rows = []
    for row in table:
        rows.append(
            {
                "year_2digit": int(row["year"]),
                "month": int(row["month"]),
                "day": int(row["day"]),
                "mjd_bits": f64_bits(row["MJD"]),
                "pm_flag_a": flag_str(row["PolPMFlag_A"]),
                "pm_x_a_arcsec_bits": f64_bits(row["PM_x_A"]),
                "pm_x_a_sigma_arcsec_bits": f64_bits(row["e_PM_x_A"]),
                "pm_y_a_arcsec_bits": f64_bits(row["PM_y_A"]),
                "pm_y_a_sigma_arcsec_bits": f64_bits(row["e_PM_y_A"]),
                "ut1_flag_a": flag_str(row["UT1Flag_A"]),
                "ut1_utc_a_s_bits": f64_bits(row["UT1_UTC_A"]),
                "ut1_utc_a_sigma_s_bits": f64_bits(row["e_UT1_UTC_A"]),
                "lod_a_ms_bits": f64_bits(row["LOD_A"]),
                "lod_a_sigma_ms_bits": f64_bits(row["e_LOD_A"]),
                "nut_flag_a": flag_str(row["NutFlag_A"]),
                "cel1_a_mas_bits": f64_bits(row["dX_2000A_A"]),
                "cel1_a_sigma_mas_bits": f64_bits(row["e_dX_2000A_A"]),
                "cel2_a_mas_bits": f64_bits(row["dY_2000A_A"]),
                "cel2_a_sigma_mas_bits": f64_bits(row["e_dY_2000A_A"]),
                "pm_x_b_arcsec_bits": f64_bits(row["PM_X_B"]),
                "pm_y_b_arcsec_bits": f64_bits(row["PM_Y_B"]),
                "ut1_utc_b_s_bits": f64_bits(row["UT1_UTC_B"]),
                "cel1_b_mas_bits": f64_bits(row["dX_2000A_B"]),
                "cel2_b_mas_bits": f64_bits(row["dY_2000A_B"]),
                "combined_ut1_utc_s_bits": f64_bits(row["UT1_UTC"]),
                "combined_ut1_flag": flag_str(row["UT1Flag"]),
                "combined_pm_x_arcsec_bits": f64_bits(row["PM_x"]),
                "combined_pm_y_arcsec_bits": f64_bits(row["PM_y"]),
                "combined_pm_flag": flag_str(row["PolPMFlag"]),
                "combined_cel1_mas_bits": f64_bits(row["dX_2000A"]),
                "combined_cel2_mas_bits": f64_bits(row["dY_2000A"]),
                "combined_nut_flag": flag_str(row["NutFlag"]),
            }
        )
    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "predictive_mjd": int(round(float(table.meta["predictive_mjd"]))),
        "rows": rows,
    }


def dump_iers_b_20(path: Path) -> dict:
    table = IERS_B.read(path)
    rows = []
    for row in table:
        rows.append(
            {
                "year": int(row["year"]),
                "month": int(row["month"]),
                "day": int(row["day"]),
                "hour": int(row["hour"]),
                "mjd_bits": f64_bits(row["MJD"]),
                "pm_x_arcsec_bits": f64_bits(row["PM_x"]),
                "pm_y_arcsec_bits": f64_bits(row["PM_y"]),
                "ut1_utc_s_bits": f64_bits(row["UT1_UTC"]),
                "dx_arcsec_bits": f64_bits(row["dX_2000A"]),
                "dy_arcsec_bits": f64_bits(row["dY_2000A"]),
                "pm_x_rate_arcsec_per_day_bits": f64_bits(row["PM_x_dot"]),
                "pm_y_rate_arcsec_per_day_bits": f64_bits(row["PM_y_dot"]),
                "lod_s_bits": f64_bits(row["LOD"]),
                "pm_x_sigma_arcsec_bits": f64_bits(row["e_PM_x"]),
                "pm_y_sigma_arcsec_bits": f64_bits(row["e_PM_y"]),
                "ut1_utc_sigma_s_bits": f64_bits(row["e_UT1_UTC"]),
                "dx_sigma_arcsec_bits": f64_bits(row["e_dX_2000A"]),
                "dy_sigma_arcsec_bits": f64_bits(row["e_dY_2000A"]),
                "pm_x_rate_sigma_arcsec_per_day_bits": f64_bits(row["e_PM_x_dot"]),
                "pm_y_rate_sigma_arcsec_per_day_bits": f64_bits(row["e_PM_y_dot"]),
                "lod_sigma_s_bits": f64_bits(row["e_LOD"]),
            }
        )
    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": rows,
    }


def dump_iers_b_14(path: Path) -> dict:
    readme = get_pkg_data_filename("data/ReadMe.eopc04_IAU2000", package="astropy.utils.iers")
    table = IERS_B.read(path, readme=readme, data_start=14)
    rows = []
    for row in table:
        rows.append(
            {
                "year": int(row["year"]),
                "month": int(row["month"]),
                "day": int(row["day"]),
                "mjd": int(row["MJD"].value),
                "pm_x_arcsec_bits": f64_bits(row["PM_x"]),
                "pm_y_arcsec_bits": f64_bits(row["PM_y"]),
                "ut1_utc_s_bits": f64_bits(row["UT1_UTC"]),
                "lod_s_bits": f64_bits(row["LOD"]),
                "cel1_arcsec_bits": f64_bits(row["dX_2000A"]),
                "cel2_arcsec_bits": f64_bits(row["dY_2000A"]),
                "pm_x_sigma_arcsec_bits": f64_bits(row["e_PM_x"]),
                "pm_y_sigma_arcsec_bits": f64_bits(row["e_PM_y"]),
                "ut1_utc_sigma_s_bits": f64_bits(row["e_UT1_UTC"]),
                "lod_sigma_s_bits": f64_bits(row["e_LOD"]),
                "cel1_sigma_arcsec_bits": f64_bits(row["e_dX_2000A"]),
                "cel2_sigma_arcsec_bits": f64_bits(row["e_dY_2000A"]),
            }
        )
    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": rows,
    }


def dump_leap_seconds(path: Path, kind: str) -> dict:
    if kind == "list":
        table = LeapSeconds.from_leap_seconds_list(path)
    elif kind == "dat":
        table = LeapSeconds.from_iers_leap_seconds(path)
    else:
        raise ValueError(kind)
    rows = []
    for row in table:
        item = {
            "mjd": int(row["mjd"]),
            "year": int(row["year"]),
            "month": int(row["month"]),
            "day": int(row["day"]),
            "tai_utc_s_bits": f64_bits(float(row["tai_utc"])),
        }
        if "ntp_seconds" in table.colnames:
            item["ntp_seconds"] = int(row["ntp_seconds"])
        rows.append(item)
    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "expires": str(table.expires),
        "rows": rows,
    }


def dump_interpolations(table, epochs: list[tuple[int, float, str]]) -> list[dict]:
    iers_conf.iers_degraded_accuracy = "ignore"
    out = []
    for mjd_int, utc_frac, label in epochs:
        jd1 = 2400000.5 + float(mjd_int)
        jd2 = float(utc_frac)
        dut1, xp, yp = table._interpolate(jd1, jd2, ["UT1_UTC", "PM_x", "PM_y"])
        out.append(
            {
                "label": label,
                "mjd_int": mjd_int,
                "utc_frac_bits": f64_bits(utc_frac),
                "jd1_bits": f64_bits(jd1),
                "jd2_bits": f64_bits(jd2),
                "dut1_s_bits": f64_bits(dut1.to_value(u.s)),
                "xp_rad_bits": f64_bits(xp.to_value(u.rad)),
                "yp_rad_bits": f64_bits(yp.to_value(u.rad)),
            }
        )
    return out


def main() -> None:
    finals_all = EOP_DIR / "finals2000A_all_excerpt.txt"
    finals_daily = EOP_DIR / "finals2000A_daily_excerpt.txt"
    finals_1980 = EOP_DIR / "finals_iau1980_excerpt.txt"
    c04_20 = EOP_DIR / "eopc04_20_excerpt.txt"
    c04_14_2000 = EOP_DIR / "eopc04_14_iau2000_excerpt.txt"
    c04_14_1980 = EOP_DIR / "eopc04_14_iau1980_excerpt.txt"

    table_a = IERS_A.read(finals_all)
    table_b20 = IERS_B.read(c04_20)
    readme14 = get_pkg_data_filename("data/ReadMe.eopc04_IAU2000", package="astropy.utils.iers")
    table_b14 = IERS_B.read(c04_14_2000, readme=readme14, data_start=14)

    leap_and_seam_epochs_a = [
        (57752, 0.5, "before_leap_noon"),
        (57753, 0.25, "leap_day_06h"),
        (57753, 0.5, "leap_day_noon"),
        (57753, 0.875, "leap_day_21h"),
        (57754, 0.0, "post_leap_midnight"),
        (57754, 0.375, "post_leap_09h"),
        (61345, 0.5, "bulletin_b_to_a_seam_noon"),
        (61390, 0.5, "final_a_noon"),
        (61391, 0.5, "final_to_predicted_seam_noon"),
        (61392, 0.25, "predicted_06h"),
        (61590, 0.5, "beyond_embedded_table_noon"),
    ]
    leap_epochs_c04_20 = [
        (37665, 0.0, "start_1962_midnight"),
        (37665, 0.5, "start_1962_noon"),
        (37666, 0.25, "start_1962_day2_06h"),
        (41316, 0.5, "rubber_to_leap_1971_12_31_noon"),
        (41317, 0.0, "leap_era_1972_01_01_midnight"),
        (41317, 0.5, "leap_era_1972_01_01_noon"),
        (57752, 0.5, "before_leap_noon"),
        (57753, 0.25, "leap_day_06h"),
        (57753, 0.5, "leap_day_noon"),
        (57754, 0.0, "post_leap_midnight"),
        (57754, 0.75, "post_leap_18h"),
        (61360, 0.5, "recent_2026_noon"),
    ]
    leap_epochs_c04_14 = [
        (57752, 0.5, "before_leap_noon"),
        (57753, 0.5, "leap_day_noon"),
        (57754, 0.0, "post_leap_midnight"),
        (61043, 0.5, "jan_2026_noon"),
    ]

    payload = {
        "provenance": {
            "astropy": astropy.__version__,
            "erfa": erfa.version.erfa_version,
            "numpy": np.__version__,
        },
        "finals2000A_all": dump_iers_a(finals_all),
        "finals2000A_daily": dump_iers_a(finals_daily),
        "finals_iau1980": dump_iers_a(finals_1980),
        "eopc04_20": dump_iers_b_20(c04_20),
        "eopc04_14_iau2000": dump_iers_b_14(c04_14_2000),
        "eopc04_14_iau1980": dump_iers_b_14(c04_14_1980),
        "iers_leap_seconds_list": dump_leap_seconds(EOP_DIR / "iers_leap-seconds.list", "list"),
        "nist_leap_seconds_expired": dump_leap_seconds(
            EOP_DIR / "nist_leap-seconds_expired.list", "list"
        ),
        "iers_leap_second_dat": dump_leap_seconds(EOP_DIR / "Leap_Second.dat", "dat"),
        "interpolations": {
            "finals2000A_all": dump_interpolations(table_a, leap_and_seam_epochs_a),
            "eopc04_20": dump_interpolations(table_b20, leap_epochs_c04_20),
            "eopc04_14_iau2000": dump_interpolations(table_b14, leap_epochs_c04_14),
        },
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
