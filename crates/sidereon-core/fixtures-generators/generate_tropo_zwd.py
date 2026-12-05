#!/usr/bin/env python3
"""RTKLIB geodetic elevation and Saastamoinen slant delay."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import mpmath as mp

from mpmath_binary64 import Rounded, intercepted_calls


def f64(bits):
    return struct.unpack(">d", bytes.fromhex(bits.removeprefix("0x")))[0]


def bits(value):
    return "0x" + struct.pack(">d", value).hex()


def gate_cases():
    for name, height, up in [
        ("below_horizon", 0.0, -1.0),
        ("at_horizon", 0.0, 0.0),
        ("above_horizon", 0.0, 1.0),
        ("below_minimum_height", math.nextafter(-100.0, -math.inf), 2e7),
        ("at_minimum_height", -100.0, 2e7),
        ("above_minimum_height", math.nextafter(-100.0, math.inf), 2e7),
        ("below_maximum_height", math.nextafter(10000.0, -math.inf), 2e7),
        ("at_maximum_height", 10000.0, 2e7),
        ("above_maximum_height", math.nextafter(10000.0, math.inf), 2e7),
    ]:
        x = 6378137.0 + height
        yield {
            "name": name,
            "day_of_year": 120,
            "sat_xyz_bits": list(map(bits, (x + up, 2e7, 0.0))),
            "receiver_xyz_bits": list(map(bits, (x, 0.0, 0.0))),
            "receiver_lonlatalt_bits": list(map(bits, (0.0, 0.0, height))),
        }
    polar_radius = 6356752.314245179
    for name, receiver, satellite, latitude in [
        ("zenith_equator", (6378137.0, 0.0, 0.0), (2.6378137e7, 0.0, 0.0), 0.0),
        ("zenith_north_pole", (0.0, 0.0, polar_radius), (0.0, 0.0, polar_radius + 2e7), 90.0),
        ("zenith_south_pole", (0.0, 0.0, -polar_radius), (0.0, 0.0, -polar_radius - 2e7), -90.0),
        ("low_elevation_north_pole", (0.0, 0.0, polar_radius), (2e7, 0.0, polar_radius + 1e6), 90.0),
    ]:
        yield {
            "name": name,
            "day_of_year": 1,
            "sat_xyz_bits": list(map(bits, satellite)),
            "receiver_xyz_bits": list(map(bits, receiver)),
            "receiver_lonlatalt_bits": list(map(bits, (0.0, latitude, 0.0))),
        }


def exponential_delay_bounds(elevation, latitude, height, day):
    r = Rounded
    height = min(max(height, -500.0), 9000.0)
    latitude = r(latitude) * math.pi / 180
    sine = latitude.sin()
    season = (r(2) * math.pi * (day - 1) / 365.25).cos()
    height_factor = (r(-height) / 8000).exp() if height > 0 else r(1)
    sin_el = r(elevation).sin().floor_at(0.01)

    def mapping(coefficients):
        a, b, c = coefficients
        one = r(1)
        return (one + a / (one + b / (one + c))) / (sin_el + a / (sin_el + b / (sin_el + c)))

    dry = [
        (r(base) * (r(1) - r(0.0025) * sine * sine)
         + r(variation) * season * (r(1) - r(0.5) * sine * sine)) * height_factor
        for base, variation in [(0.00265, 0.0005), (0.00023, 0.0001), (0.00012, 0.00005)]
    ]
    wet = [
        r(base) * (r(1) - r(0.01) * abs(sine))
        + r(variation) * season * (r(1) - abs(sine))
        for base, variation in [(0.015, 0.005), (0.0083, 0.003), (0.001, 0.0005)]
    ]
    pressure = r(1013.25) * (r(1) - r(2.25577e-5) * height).pow(5.2559)
    zenith_dry = r(0.0022768) * pressure / (
        r(1) - r(0.00266) * (r(2) * latitude).cos() - r(2.8e-7) * height
    )
    zenith_wet = r(0.25) * (r(-height) / 2000).exp()
    delay = zenith_dry * mapping(dry) + zenith_wet * mapping(wet)
    return list(map(bits, delay.endpoints()))


def main():
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/tropo_zwd/tropo_zwd.json"
    gates = {case["name"]: case for case in gate_cases()}
    cases = [case for case in json.loads(fixture.read_text())["cases"] if case["name"] not in gates]
    cases.extend(gates.values())
    rows = []
    for case in cases:
        lon, lat, height = map(f64, case["receiver_lonlatalt_bits"])
        xyz = (*case["sat_xyz_bits"], *case["receiver_xyz_bits"])
        values = (*map(f64, xyz), lat * math.pi / 180.0, lon * math.pi / 180.0, height)
        rows.append(" ".join(x.hex() for x in values))

    result = subprocess.check_output([sys.argv[1]], input="\n".join(rows), text=True)
    output = {
        "schema": "gnss-tropo-zwd-v2",
        "rtklib": {
            "revision": sys.argv[2],
            "functions": ["geodist", "satazel", "tropmodel"],
            "relative_humidity": 0.7,
            "libm": "0.2.16",
            "fp_flags": ["-ffp-contract=off", "-fno-fast-math"],
        },
        "exponential_delay": {
            "interval_reference": f"mpmath {mp.__version__}",
            "rounding": "2^-53 relative per operation; 2^-52 absolute for sine and cosine; 2^-51 relative for exp and pow",
            "libm": "0.2.16",
        },
        "cases": [],
    }
    for case, row in zip(cases, result.splitlines(), strict=True):
        elevation, delay = json.loads(row)
        _, latitude, height = map(f64, case["receiver_lonlatalt_bits"])
        inputs = {key: case[key] for key in (
            "name", "day_of_year", "sat_xyz_bits", "receiver_xyz_bits", "receiver_lonlatalt_bits",
        )}
        output["cases"].append(inputs | {
            "rtklib_elevation_bits": "0x" + elevation,
            "rtklib_delay_bits": "0x" + delay,
            "exponential_delay_bounds": exponential_delay_bounds(
                f64(elevation), latitude, height, case["day_of_year"],
            ),
        })
    output["exponential_delay"]["intercepted_calls"] = intercepted_calls()
    fixture.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
