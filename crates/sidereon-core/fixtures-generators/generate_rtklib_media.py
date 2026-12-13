#!/usr/bin/env python3
"""RTKLIB broadcast Klobuchar, Saastamoinen and Niell values for the media fixtures.

Usage: generate_rtklib_media.py <rtklib_media_oracle binary> <RTKLIB revision>

Every expected value is printed by the RTKLIB build; this script only chooses the
inputs, converts epochs to RTKLIB `gtime_t` exactly, and writes the fixture.
"""

import calendar
import json
import math
import os
from fractions import Fraction
from pathlib import Path
import struct
import subprocess
import sys

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
OUTPUT = FIXTURES / "rtklib_media.json"
# 2000-01-01 12:00:00 in seconds since 1970-01-01, without leap seconds.
UNIX_J2000_S = 946_728_000
J2000_JD = 2_451_545
F_L1_HZ = 1_575_420_000.0


def bits(value):
    return "0x" + struct.pack(">d", value).hex()


def f64(text):
    return struct.unpack(">d", bytes.fromhex(text.removeprefix("0x")))[0]


def gtime_from_seconds(seconds):
    """Exact seconds since J2000 as RTKLIB's whole second and nearest fraction."""
    whole = math.floor(seconds)
    return whole + UNIX_J2000_S, float(seconds - whole)


def gtime_from_split(jd_whole, fraction):
    days = Fraction(jd_whole) - J2000_JD + Fraction(fraction)
    return gtime_from_seconds(days * 86_400)


def gtime_from_nanos(nanos):
    return gtime_from_seconds(Fraction(nanos, 1_000_000_000))


def gtime_from_civil(year, month, day, hour, minute, second):
    """RTKLIB `epoch2time`: whole clock seconds plus `sec - floor(sec)`."""
    whole = math.floor(second)
    return (
        calendar.timegm((year, month, day, hour, minute, whole, 0, 0, 0)),
        second - whole,
    )


def hexfloat(value):
    return float.hex(float(value))


def epoch_fields(case):
    if "nanos" in case:
        return {"nanos": case["nanos"]}
    return {"jd_whole_bits": bits(case["jd_whole"]), "jd_fraction_bits": bits(case["jd_fraction"])}


def epoch_gtime(case):
    if "nanos" in case:
        return gtime_from_nanos(case["nanos"])
    return gtime_from_split(case["jd_whole"], case["jd_fraction"])


def klobuchar_cases():
    golden = json.loads((FIXTURES / "klobuchar_golden.json").read_text())
    native, instant = [], []
    for case in golden["cases"]:
        inputs = case["inputs"]
        alpha = [float.fromhex(x) for x in inputs["alpha"]]
        beta = [float.fromhex(x) for x in inputs["beta"]]
        native.append({
            "name": case["name"],
            "lat_deg": float.fromhex(inputs["lat_deg"]),
            "lon_deg": float.fromhex(inputs["lon_deg"]),
            "az_deg": float.fromhex(inputs["az_deg"]),
            "el_deg": float.fromhex(inputs["el_deg"]),
            "t_gps_s": float.fromhex(inputs["t_gps_s"]),
            "alpha": alpha,
            "beta": beta,
        })
    for case in golden["cases"] + golden["wrapper_cases"]:
        wrapper = {key: f64(value) for key, value in case["wrapper_inputs"].items()}
        instant.append({
            "name": case["name"],
            "lat_rad": wrapper["lat_rad"],
            "lon_rad": wrapper["lon_rad"],
            "height_m": 0.0,
            "az_rad": wrapper["az_rad"],
            "el_rad": wrapper["el_rad"],
            "jd_whole": wrapper["jd_whole"],
            "jd_fraction": wrapper["jd_fraction"],
            "alpha": [float.fromhex(x) for x in case["inputs"]["alpha"]],
            "beta": [float.fromhex(x) for x in case["inputs"]["beta"]],
        })
    # RTKLIB's cut-offs and a fractional second late in the GPS week.
    alpha = [float.fromhex(x) for x in golden["cases"][0]["inputs"]["alpha"]]
    beta = [float.fromhex(x) for x in golden["cases"][0]["inputs"]["beta"]]
    base = {
        "lat_rad": 0.7, "lon_rad": -1.9, "height_m": 0.0, "az_rad": 2.5, "el_rad": 0.4,
        "jd_whole": 2_459_025.5, "jd_fraction": 0.3, "alpha": alpha, "beta": beta,
    }
    for name, changes in [
        ("at_horizon", {"el_rad": 0.0}),
        ("just_above_horizon", {"el_rad": 2.0 ** -40}),
        ("at_height_cutoff", {"height_m": -1000.0}),
        ("below_height_cutoff", {"height_m": math.nextafter(-1000.0, -math.inf)}),
        ("high_receiver", {"height_m": 35_786_000.0}),
        ("zenith", {"el_rad": math.pi / 2.0}),
        ("south_pole_west", {"lat_rad": -math.pi / 2.0, "lon_rad": -math.pi}),
        ("north_pole_east", {"lat_rad": math.pi / 2.0, "lon_rad": math.pi}),
    ]:
        instant.append({"name": name, **base, **changes})
    # 2020-06-27 23:59:59.75 GPST, the last quarter second of GPS week 2112.
    late = (
        (calendar.timegm((2020, 6, 27, 23, 59, 59, 0, 0, 0)) - UNIX_J2000_S) * 1_000_000_000
        + 750_000_000
    )
    instant.append({
        "name": "week_end_fraction", **{k: v for k, v in base.items() if not k.startswith("jd_")},
        "nanos": late,
    })
    instant.append({
        "name": "week_start_fraction", **{k: v for k, v in base.items() if not k.startswith("jd_")},
        "nanos": late + 500_000_000,
    })
    # Sunday noon GPST. The default amplitude contributes to the L1 delay.
    # The two powers of two straddle the zero norm in ionmodel.
    for name, b3 in [
        ("zero_coefficients", 0.0),
        ("zero_norm", 2.0 ** -538),
        ("subnormal_squared_norm", 2.0 ** -537),
    ]:
        instant.append({
            "name": name, "lat_rad": math.radians(45.0), "lon_rad": 0.0, "height_m": 0.0,
            "az_rad": math.radians(135.0), "el_rad": math.radians(30.0),
            "jd_whole": 2_459_028.5, "jd_fraction": 0.5,
            "alpha": [0.0] * 4, "beta": [0.0, 0.0, 0.0, b3],
        })
    # Sunday 14:00 GPST. This L1 delay reaches the binary64 limit after
    # dispersive scaling at 3.053011253560688e-145 Hz.
    instant.append({
        "name": "zero_coefficients_scaling_limit",
        "lat_rad": math.radians(80.0), "lon_rad": 0.0, "height_m": 0.0,
        "az_rad": 0.0, "el_rad": math.radians(25.0),
        "nanos": late + 250_000_000 + 50_400 * 1_000_000_000,
        "alpha": [0.0] * 4, "beta": [0.0] * 4,
    })
    return native, instant


def nav_klobuchar(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line[60:].strip() == "END OF HEADER":
            break
        if line[60:].strip() == "IONOSPHERIC CORR" and line[:4] in ("GPSA", "GPSB"):
            rows[line[:4]] = [float(line[5 + 12 * i:17 + 12 * i].replace("D", "E")) for i in range(4)]
    return rows["GPSA"], rows["GPSB"]


def spp_geometry_cases():
    oracle = json.loads((FIXTURES / "rtk" / "rtklib_spp_selection_oracle.json").read_text())
    alpha, beta = nav_klobuchar(FIXTURES / oracle["nav"])
    cases = []
    for run in oracle["runs"]:
        if run["label"] not in ("esbc_iono", "wtzr_iono"):
            continue
        approx = [case for case in run["cases"] if case["guess"] == "approx"]
        for case in (approx[0], approx[59], approx[119]):
            for state in case["satellite_states"]:
                cases.append({
                    "name": f"{run['label']}_{'-'.join(map(str, case['epoch']))}_{state['sat']}",
                    "epoch": case["epoch"],
                    "receiver_ecef_m": case["position_m"],
                    "satellite_ecef_m": state["position_m"],
                })
    return oracle["nav"], alpha, beta, cases


def troposphere_cases():
    golden = json.loads((FIXTURES / "troposphere_golden.json").read_text())
    slant = []
    for case in golden["slant_cases"]:
        inputs = {key: float.fromhex(value) for key, value in case["inputs"].items()}
        slant.append({"name": case["name"], **inputs})
    return slant


def doy_epoch(doy):
    """The 2000 instant whose RTKLIB day of year is the slant case's day."""
    day = math.floor(doy)
    seconds = round((doy - day) * 86_400)
    whole = 2_451_544.5 + (day - 1)
    return whole, seconds / 86_400


def niell_cases(slant):
    cases = []
    for case in slant:
        whole, fraction = doy_epoch(case["doy"])
        cases.append({
            "name": case["name"], "lat_rad": case["lat_rad"], "lon_rad": case["lon_rad"],
            "height_m": case["height_m"], "el_rad": case["el_rad"],
            "jd_whole": whole, "jd_fraction": fraction,
        })
    lat = 45.0 * math.pi / 180.0
    el = 30.0 * math.pi / 180.0
    for name, changes in [
        ("mid_latitude", {}),
        ("minimum_mapping_elevation", {"el_rad": math.pi / 180.0 * 3.0}),
        ("year_start", {"jd_whole": 2_451_544.5, "jd_fraction": 0.0}),
        ("leap_day_noon", {"jd_whole": 2_451_603.5, "jd_fraction": 0.5}),
        ("year_end_southern", {"lat_rad": -lat, "jd_whole": 2_452_274.5, "jd_fraction": 0.999}),
        ("between_nodes_southern", {"lat_rad": -0.4, "jd_whole": 2_459_100.5, "jd_fraction": 0.123456789}),
        ("above_mapping_heights", {"height_m": 15_000.0}),
        ("above_niell_height_cutoff", {"height_m": math.nextafter(20_000.0, math.inf)}),
        ("at_niell_height_cutoff", {"height_m": 20_000.0}),
        ("at_niell_low_cutoff", {"height_m": -1000.0}),
        ("below_niell_low_cutoff", {"height_m": math.nextafter(-1000.0, -math.inf)}),
        ("tiny_elevation", {"el_rad": 2.0 ** -30}),
        ("zenith", {"el_rad": math.pi / 2.0}),
    ]:
        cases.append({
            "name": name, "lat_rad": lat, "lon_rad": 0.2, "height_m": 400.0, "el_rad": el,
            "jd_whole": 2_451_571.5, "jd_fraction": 0.0, **changes,
        })
    for name, nanos in [
        ("fractional_second", 646_315_199 * 1_000_000_000 + 930_142_643),
        ("before_j2000", -1),
    ]:
        cases.append({
            "name": name, "lat_rad": lat, "lon_rad": 0.2, "height_m": 400.0, "el_rad": el,
            "nanos": nanos,
        })
    return cases


def zenith_cases():
    cases = []
    heights = [-100.0, -50.0, -0.0, 0.0, 0.25, 100.0, 400.0, 1000.0, 2000.0, 4000.0, 8848.0, 10_000.0]
    for lat_deg in (0.0, 45.0, -30.0, 89.0):
        for height in heights:
            for humidity in (0.0, 0.3, 0.5, 0.7, 1.0):
                cases.append({
                    "lat_rad": lat_deg * math.pi / 180.0, "lon_rad": 0.3,
                    "height_m": height, "relative_humidity": humidity,
                })
    return cases


def run(oracle, rows):
    output = subprocess.check_output([oracle], input="\n".join(rows) + "\n", text=True)
    return [[f64(x) for x in json.loads(line)] for line in output.splitlines()]


def main():
    oracle, revision = sys.argv[1], sys.argv[2]
    native, instant = klobuchar_cases()
    nav, spp_alpha, spp_beta, geometry = spp_geometry_cases()
    slant = troposphere_cases()
    niell = niell_cases(slant)
    zenith = zenith_cases()

    def ion(values):
        return " ".join(hexfloat(x) for x in values)

    native_out = run(oracle, [
        "nat " + ion([c["t_gps_s"], c["lat_deg"], c["lon_deg"], c["az_deg"], c["el_deg"],
                      *c["alpha"], *c["beta"]])
        for c in native
    ])
    instant_rows = []
    for c in instant:
        time, sec = epoch_gtime(c)
        values = [sec, c["lat_rad"], c["lon_rad"], c["height_m"], c["az_rad"], c["el_rad"]]
        coefficients = c["alpha"] + c["beta"]
        if any(coefficients):
            instant_rows.append(f"ion {time} " + ion(values + coefficients))
        else:
            instant_rows.append(f"ion0 {time} " + ion(values))
    instant_out = run(oracle, instant_rows)
    geometry_rows = []
    for c in geometry:
        time, sec = gtime_from_civil(*c["epoch"])
        geometry_rows.append(f"geo {time} " + ion([
            sec, *c["receiver_ecef_m"], *c["satellite_ecef_m"], *spp_alpha, *spp_beta,
        ]))
    geometry_out = run(oracle, geometry_rows)
    zenith_out = run(oracle, [
        "trop " + ion([c["lat_rad"], c["lon_rad"], c["height_m"], 0.0, math.pi / 2.0,
                       c["relative_humidity"]])
        for c in zenith
    ])
    slant_out = run(oracle, [
        "trop " + ion([c["lat_rad"], c["lon_rad"], c["height_m"], 0.0, c["el_rad"],
                       c["relative_humidity"]])
        for c in slant
    ])
    niell_rows = []
    for c in niell:
        time, sec = epoch_gtime(c)
        niell_rows.append(f"map {time} " + ion([
            sec, c["lat_rad"], c["lon_rad"], c["height_m"], 0.0, c["el_rad"],
        ]))
    niell_out = run(oracle, niell_rows)

    fixture = {
        "schema": "sidereon-gnss/rtklib-media.v1",
        "provenance": {
            "rtklib": f"rtklibexplorer/RTKLIB demo5 {revision}",
            "functions": [
                "ionmodel", "time2gpst", "gpst2time", "ecef2pos", "geodist", "satazel",
                "tropmodel", "tropmapf", "time2doy",
            ],
            "compiler_flags": os.environ["RTKLIB_MEDIA_FLAGS"],
            "libm": "0.2.16",
            "iers_model": "undefined (tropmapf evaluates nmf)",
            "generator": "fixtures-generators/generate_rtklib_media.sh",
        },
        "constants": {"f_l1_hz_bits": bits(F_L1_HZ)},
        "klobuchar_native": [
            {
                "name": c["name"],
                **{f"{key}_bits": bits(c[key]) for key in ("lat_deg", "lon_deg", "az_deg", "el_deg", "t_gps_s")},
                "alpha_bits": list(map(bits, c["alpha"])),
                "beta_bits": list(map(bits, c["beta"])),
                "rtklib_delay_l1_m_bits": bits(out[0]),
            }
            for c, out in zip(native, native_out, strict=True)
        ],
        "klobuchar_instant": [
            {
                "name": c["name"],
                **{f"{key}_bits": bits(c[key]) for key in ("lat_rad", "lon_rad", "height_m", "az_rad", "el_rad")},
                **epoch_fields(c),
                "alpha_bits": list(map(bits, c["alpha"])),
                "beta_bits": list(map(bits, c["beta"])),
                "rtklib_gps_tow_s_bits": bits(out[1]),
                "rtklib_delay_l1_m_bits": bits(out[0]),
            }
            for c, out in zip(instant, instant_out, strict=True)
        ],
        "spp_geometry": {
            "nav": nav,
            "alpha_bits": list(map(bits, spp_alpha)),
            "beta_bits": list(map(bits, spp_beta)),
            "cases": [
                {
                    "name": c["name"],
                    "epoch": c["epoch"],
                    "receiver_ecef_m_bits": list(map(bits, c["receiver_ecef_m"])),
                    "satellite_ecef_m_bits": list(map(bits, c["satellite_ecef_m"])),
                    "rtklib_lat_lon_height_bits": list(map(bits, out[:3])),
                    "rtklib_az_el_bits": list(map(bits, out[3:5])),
                    "rtklib_delay_l1_m_bits": bits(out[5]),
                }
                for c, out in zip(geometry, geometry_out, strict=True)
            ],
        },
        "tropmodel_zenith": [
            {
                **{f"{key}_bits": bits(c[key]) for key in ("lat_rad", "lon_rad", "height_m", "relative_humidity")},
                "rtklib_delay_m_bits": bits(out[0]),
            }
            for c, out in zip(zenith, zenith_out, strict=True)
        ],
        "tropmodel_slant": [
            {
                "name": c["name"],
                **{f"{key}_bits": bits(c[key]) for key in ("lat_rad", "lon_rad", "height_m", "el_rad", "relative_humidity")},
                "rtklib_delay_m_bits": bits(out[0]),
            }
            for c, out in zip(slant, slant_out, strict=True)
        ],
        "niell": [
            {
                "name": c["name"],
                **{f"{key}_bits": bits(c[key]) for key in ("lat_rad", "lon_rad", "height_m", "el_rad")},
                **epoch_fields(c),
                "rtklib_dry_bits": bits(out[0]),
                "rtklib_wet_bits": bits(out[1]),
                "rtklib_day_of_year_bits": bits(out[2]),
            }
            for c, out in zip(niell, niell_out, strict=True)
        ],
    }
    OUTPUT.write_text(json.dumps(fixture, indent=1) + "\n")


if __name__ == "__main__":
    main()
