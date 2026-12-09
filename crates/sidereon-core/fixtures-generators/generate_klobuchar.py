#!/usr/bin/env python3
"""IS-GPS-200 interval bounds for the Klobuchar broadcast delay."""

import json
import math
from pathlib import Path
import struct

import mpmath as mp


from mpmath_binary64 import Rounded, intercepted_calls


def bits(value):
    return struct.pack(">d", value).hex()


def bounds(lat, lon, az, el, second, alpha, beta):
    r = Rounded
    pi = r(mp.iv.mpf([math.pi, mp.iv.pi.b]))
    phase_shift = r(0.0137) / (el + 0.11) - 0.022
    latitude = (lat + phase_shift * az.cos()).clamp(-0.416, 0.416)
    longitude = lon + phase_shift * az.sin() / (latitude * pi).cos()
    geomagnetic = latitude + r(0.064) * ((longitude - 1.617) * pi).cos()
    local = r(43200) * longitude + second
    if local.value.a >= 86400:
        local = local - 86400
    elif local.value.b < 0:
        local = local + 86400
    else:
        assert local.value.a >= 0 and local.value.b < 86400

    def polynomial(coefficients):
        c0, c1, c2, c3 = map(r, coefficients)
        return c0 + geomagnetic * (c1 + geomagnetic * (c2 + geomagnetic * c3))

    amplitude = polynomial(alpha).floor_at(0)
    period = polynomial(beta).floor_at(72000)
    phase = r(2) * pi * (local - 50400) / period
    amplitude_term = r(5e-9)
    if abs(phase.value).b < 1.57:
        square = phase * phase
        amplitude_term = amplitude_term + amplitude * (r(1) - square / 2 + square * square / 24)
    else:
        assert abs(phase.value).a >= 1.57
    d = r(0.53) - el
    slant = r(1) + r(16) * (d * d * d)
    delay = r(299792458) * (slant * amplitude_term)
    return [value.hex() for value in delay.endpoints()]


def wrapper_inputs_and_bounds(case, angles, whole, fraction, alpha, beta):
    case["wrapper_inputs"] = dict(zip(
        ("lat_rad", "lon_rad", "az_rad", "el_rad", "jd_whole", "jd_fraction"),
        map(bits, [*angles, whole, fraction]), strict=True,
    ))
    with mp.workprec(1200):
        jd = mp.mpf(whole) + mp.mpf(fraction) + mp.mpf("0.5")
        seconds = (jd - mp.floor(jd)) * 86400

    r = Rounded
    # One binary64 error for the day fraction and one for its conversion to seconds.
    second = r(seconds) * 1 * 1
    deg = r(180) / math.pi
    lat, lon, az, el = [r(x) * deg for x in angles]
    case["wrapper_mpmath_delay_bounds"] = bounds(
        lat / 180, lon / 180, az * math.pi / 180, el / 180, second, alpha, beta,
    )


def main():
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/klobuchar_golden.json"
    fixture = json.loads(path.read_text())
    fixture.pop("purpose", None)
    fixture.pop("env_ref", None)
    fixture.pop("generator", None)
    fixture["schema"] = "sidereon-gnss/klobuchar.v2"
    fixture["provenance"] = {
        "specification": "IS-GPS-200 20.3.3.5.2.5",
        "interval_reference": f"mpmath {mp.__version__}",
        "rounding": "2^-53 relative per operation; 2^-52 absolute for sine and cosine",
    }
    fixture["recipe"] = (
        "IS-GPS-200 Sec. 20.3.3.5.2.5 inputs and mpmath interval bounds for the "
        "Klobuchar broadcast delay. The binary64 delays are RTKLIB ionmodel values "
        "in rtklib_media.json."
    )
    for case in fixture["cases"]:
        case.pop("expect", None)
        inputs = case["inputs"]
        lat, lon, az, el, second = (
            float.fromhex(inputs[key]) for key in ("lat_deg", "lon_deg", "az_deg", "el_deg", "t_gps_s")
        )
        alpha, beta = ([float.fromhex(x) for x in inputs[key]] for key in ("alpha", "beta"))
        angles = [x * math.pi / 180.0 for x in (lat, lon, az, el)]
        whole, fraction = 2451544.5, second / 86400.0
        wrapper_inputs_and_bounds(case, angles, whole, fraction, alpha, beta)
        r = Rounded
        case["native_mpmath_delay_bounds"] = bounds(
            r(lat) / 180, r(lon) / 180, r(az) * math.pi / 180, r(el) / 180,
            second, alpha, beta,
        )
    alpha, beta = [2.0e-8, 0.0, 0.0, 0.0], [72000.0, 0.0, 0.0, 0.0]
    # At this longitude the phase crosses the daytime cutoff at GPS midnight.
    with mp.workdps(60):
        local_cutoff = 50400 + mp.mpf("1.57") * 72000 / (2 * mp.pi)
        longitude = float((local_cutoff + mp.mpf("2e-8") - 86400) * mp.pi / 43200)
    angles = [0.0, longitude, 0.0, math.pi / 6]
    fixture["wrapper_cases"] = []
    for name, whole, fraction in [
        ("before_gps_midnight", 2451544.5, 1.0 - 1e-12),
        ("after_gps_midnight", 2451545.5, 1e-12),
    ]:
        case = {
            "name": name,
            "inputs": {"alpha": list(map(float.hex, alpha)), "beta": list(map(float.hex, beta))},
        }
        wrapper_inputs_and_bounds(case, angles, whole, fraction, alpha, beta)
        fixture["wrapper_cases"].append(case)
    fixture["provenance"]["libm"] = "0.2.16"
    fixture["provenance"]["intercepted_calls"] = intercepted_calls()
    path.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
