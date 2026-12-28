#!/usr/bin/env python3
"""Delays of the BeiDou Klobuchar model, from the formulas of its interface document.

Source: BDS-SIS-ICD-B1I-3.0 (China Satellite Navigation Office, 2019-02), section
5.2.4.7. The formulas are evaluated with 50 digits; the inputs are the binary64
values written to the file and the results are rounded to binary64 once.

usage: generate_beidou_klobuchar.py > ../tests/fixtures/beidou_klobuchar_mpmath.json
needs: mpmath
"""

import json

from mpmath import asin, cos, floor, mp, mpf, pi, sin, sqrt

mp.dps = 50

EARTH_RADIUS_KM = mpf(6378)
IONOSPHERE_HEIGHT_KM = mpf(375)
LIGHT_M_S = mpf(299792458)

# Broadcast by BeiDou (2020-06-25), then made up: a negative amplitude at high
# latitudes, a period above 172800 s, one below 72000 s.
SETS = {
    "broadcast": ([1.118e-08, 2.98e-08, -4.172e-07, 6.557e-07], [1.413e05, -5.243e05, 1.638e06, -4.588e05]),
    "negative_amplitude": ([2.0e-08, 0.0, -4.0e-07, 0.0], [1.0e05, 0.0, 0.0, 0.0]),
    "long_period": ([2.0e-08, 1.0e-08, 0.0, 0.0], [4.0e05, 0.0, 0.0, 0.0]),
    "short_period": ([2.0e-08, 1.0e-08, 0.0, 0.0], [5.0e04, 1.0e04, 0.0, 0.0]),
}

# Latitude, longitude (degrees).
PLACES = [(39.9, 116.4), (1.35, 103.8), (-33.9, 18.4), (55.5, 8.5), (-80.0, -170.0), (0.0, 0.0)]
# Azimuth, elevation (degrees).
DIRECTIONS = [(0.0, 90.0), (45.0, 60.0), (135.0, 30.0), (225.0, 15.0), (315.0, 5.0)]
# Local solar time of the receiver, hours.
HOURS = [2.0, 9.5, 14.0, 18.25]
# Day of the week of the times.
DAY = 3

# A receiver on the equator at local noon, for a solve: its longitude in degrees and
# the directions of its satellites.
SKY_LONGITUDE = 105.0
SKY = [(0.0, 80.0), (30.0, 35.0), (100.0, 50.0), (170.0, 25.0), (240.0, 45.0), (310.0, 60.0)]


def delay_b1i_m(alpha, beta, lat, lon, az, el, bdt_sow):
    ratio = EARTH_RADIUS_KM / (EARTH_RADIUS_KM + IONOSPHERE_HEIGHT_KM) * cos(el)
    psi = pi / 2 - el - asin(ratio)
    phi_m = asin(sin(lat) * cos(psi) + cos(lat) * sin(psi) * cos(az))
    lambda_m = lon + asin(sin(psi) * sin(az) / cos(phi_m))
    t = bdt_sow + lambda_m * 43200 / pi
    t -= floor(t / 86400) * 86400
    x = abs(phi_m / pi)
    a2 = sum(mpf(a) * x**n for n, a in enumerate(alpha))
    a2 = max(a2, mpf(0))
    a4 = sum(mpf(b) * x**n for n, b in enumerate(beta))
    a4 = min(max(a4, mpf(72000)), mpf(172800))
    vertical_s = mpf(5) / 10**9
    if abs(t - 50400) < a4 / 4:
        vertical_s += a2 * cos(2 * pi * (t - 50400) / a4)
    return LIGHT_M_S * vertical_s / sqrt(1 - ratio**2)


def main():
    rows = []
    for name, (alpha, beta) in SETS.items():
        for lat_deg, lon_deg in PLACES:
            for az_deg, el_deg in DIRECTIONS:
                for hour in HOURS:
                    lat, lon, az, el = (float(mpf(v) * pi / 180) for v in (lat_deg, lon_deg, az_deg, el_deg))
                    second = (hour - lon_deg / 15.0) * 3600.0 % 86400.0
                    bdt_sow = DAY * 86400.0 + round(second)
                    delay = delay_b1i_m(alpha, beta, *map(mpf, (lat, lon, az, el, bdt_sow)))
                    rows.append([name, lat, lon, az, el, bdt_sow, float(delay)])
    alpha, beta = SETS["broadcast"]
    gps_second = 43200.0 - SKY_LONGITUDE * 240.0
    sky = [
        [az, el, float(delay_b1i_m(alpha, beta, mpf(0), *(mpf(v) * pi / 180 for v in (SKY_LONGITUDE, az, el)), mpf(gps_second) - 14))]
        for az, el in SKY
    ]
    print("{")
    print('  "source": "BDS-SIS-ICD-B1I-3.0, 5.2.4.7",')
    print('  "columns": ["set", "lat_rad", "lon_rad", "az_rad", "el_rad", "bdt_sow_s", "delay_b1i_m"],')
    print('  "sets": {')
    print(",\n".join(f'    "{n}": {json.dumps({"alpha": a, "beta": b})}' for n, (a, b) in SETS.items()))
    print("  },")
    print(f'  "sky": {{"set": "broadcast", "lon_deg": {SKY_LONGITUDE}, "gps_second_of_day": {gps_second}, "columns": ["az_deg", "el_deg", "delay_b1i_m"], "rows": {json.dumps(sky)}}},')
    print('  "rows": [')
    print(",\n".join("    " + json.dumps(row) for row in rows))
    print("  ]\n}")


if __name__ == "__main__":
    main()
