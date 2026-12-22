#!/usr/bin/env python3
"""Write tests/fixtures/rtcm/ssr_vtec_mpmath.json: SSR VTEC evaluations with mpmath.

The equations are those of the IGS State Space Representation Format, version
1.00 (2020-10-05), section 4.5.1. The pierce point comes from its spherical
trigonometry and is checked against the intersection of line and sphere. The
fully normalized associated Legendre functions come from the derivatives of
(t^2 - 1)^n, with the addition theorem and mpmath's `legenp` as checks.

Decimals of the specification are exact. The rotation rate and the speed of
light are the doubles of the library. Every expected number is the exact value
rounded once to a double, ties to even. A value closer to a tie than the
arithmetic can tell is accepted only in the cases that are ties by construction.

Usage: python3 generate_ssr_vtec_mpmath.py [output file]
"""

import json
import math
import pathlib
import random
import sys
from fractions import Fraction

import mpmath as mp

DIGITS = 120
EARTH_RADIUS_M = 6_370_000
SPEED_OF_LIGHT_M_S = 299_792_458
ROTATION_RATE_RAD_S = 7.292_115_146_7e-5  # a double
F_L1, F_L2, F_L5, F_B1I = 1_575_420_000.0, 1_227_600_000.0, 1_176_450_000.0, 1_561_098_000.0


def fraction(value: mp.mpf) -> Fraction:
    sign, mantissa, exponent, _ = mp.mpf(value)._mpf_
    number = Fraction(int(mantissa)) * Fraction(2) ** exponent
    return -number if sign else number


def round_once(value, tie: bool = False) -> float:
    """The double nearest to `value`. Python rounds a quotient of integers once."""
    exact = fraction(value)
    if abs(exact) < Fraction(1, 2**1200):
        return 0.0
    try:
        double = exact.numerator / exact.denominator
    except OverflowError:
        return math.copysign(math.inf, exact)
    neighbor = math.nextafter(double, math.inf if exact > Fraction(double) else -math.inf)
    middle = (Fraction(double) + Fraction(neighbor)) / 2
    if abs(exact - middle) < abs(middle) * Fraction(1, 10**60):
        assert tie, f"{double!r} is next to a tie"
        return middle.numerator / middle.denominator
    assert not tie, f"{double!r} is not next to a tie"
    return double


def legendre_table(t, u) -> dict:
    """Fully normalized P_nm for t = sin(latitude), u = cos(latitude), without (-1)^m."""
    table = {}
    for n in range(17):
        for m in range(n + 1):
            total = mp.mpf(0)
            for k in range((n - m) // 2 + 1):
                term = mp.factorial(2 * n - 2 * k) / (
                    mp.factorial(k) * mp.factorial(n - k) * mp.factorial(n - m - 2 * k)
                )
                total += (-1) ** k * term * t ** (n - m - 2 * k)
            norm = (1 if m == 0 else 2) * (2 * n + 1) * mp.factorial(n - m) / mp.factorial(n + m)
            table[n, m] = mp.sqrt(norm) * total * u**m / mp.mpf(2) ** n
    return table


def check_legendre() -> None:
    t = mp.mpf("0.37")
    table = legendre_table(t, mp.sqrt(1 - t * t))
    for n in range(17):
        assert abs(sum(table[n, m] ** 2 for m in range(n + 1)) - (2 * n + 1)) < mp.mpf("1e-95")
        for m in range(n + 1):
            norm = (1 if m == 0 else 2) * (2 * n + 1) * mp.factorial(n - m) / mp.factorial(n + m)
            other = mp.sqrt(norm) * (-1) ** m * mp.legenp(n, m, t)
            assert abs(table[n, m] - other) < mp.mpf("1e-95")


def turns_on_axis(receiver, satellite, shell):
    """The pierce longitude over pi for a satellite on the axis, if it is rational."""
    if satellite[0] != 0 or satellite[1] != 0:
        return None
    side = (abs(satellite[2]) > shell) - (abs(satellite[2]) < shell)
    x, y = side * Fraction(receiver[0]), side * Fraction(receiver[1])
    if y == 0:
        return Fraction(1 if x < 0 else 0)
    quarter = Fraction(1, 2) if x == 0 else Fraction(1 if x > 0 else 3, 4) if abs(x) == abs(y) else None
    return quarter if quarter is None or y > 0 else -quarter


def evaluate(layers, receiver, satellite, seconds, frequency, ties=()) -> dict:
    largest = max(map(abs, receiver + satellite))
    with mp.workdps(DIGITS + 3 * max(0, math.ceil(math.log10(largest)))):
        r, s = [mp.mpf(c) for c in receiver], [mp.mpf(c) for c in satellite]
        distance = mp.sqrt(sum((s[i] - r[i]) ** 2 for i in range(3)))
        turn = mp.mpf(ROTATION_RATE_RAD_S) * distance / SPEED_OF_LIGHT_M_S
        d = [
            s[0] * mp.cos(turn) + s[1] * mp.sin(turn) - r[0],
            -s[0] * mp.sin(turn) + s[1] * mp.cos(turn) - r[1],
            s[2] - r[2],
        ]
        radius, length = mp.sqrt(sum(c * c for c in r)), mp.sqrt(sum(c * c for c in d))
        rise = sum(r[i] * d[i] for i in range(3))
        assert rise >= 0, "below the horizon"
        elevation = mp.asin(rise / (radius * length))
        on_axis = r[0] == 0 and r[1] == 0
        latitude_r = mp.asin(r[2] / radius)
        longitude_r = mp.mpf(0) if on_axis else mp.atan2(r[1], r[0])
        # On the axis the meridian of longitude zero is the reference of azimuth.
        east = -mp.sin(longitude_r) * d[0] + mp.cos(longitude_r) * d[1]
        north = mp.cos(latitude_r) * d[2] - mp.sin(latitude_r) * (
            mp.cos(longitude_r) * d[0] + mp.sin(longitude_r) * d[1]
        )
        azimuth = mp.atan2(east, north)

        results, total = [], mp.mpf(0)
        for layer in layers:
            shell = EARTH_RADIUS_M + 10_000 * layer["height"]
            squares = sum(Fraction(c) ** 2 for c in receiver)
            assert squares < shell**2, "shell not above the receiver"
            clearance = shell**2 - squares
            clearance = mp.mpf(clearance.numerator) / clearance.denominator

            # The line r + k d meets the sphere.
            root = mp.sqrt(rise**2 + clearance * length**2)
            k = clearance / (root + rise)
            p = [r[i] + k * d[i] for i in range(3)]
            sine = root / (length * shell)
            from_axis = mp.sqrt(p[0] ** 2 + p[1] ** 2)
            rational = turns_on_axis(receiver, satellite, shell)
            at_pole = satellite[:2] == [0, 0] and (on_axis or abs(satellite[2]) == shell)
            if at_pole:
                p, from_axis = [mp.mpf(0), mp.mpf(0), mp.sign(p[2]) * shell], mp.mpf(0)
            latitude = mp.atan2(p[2], from_axis)
            longitude = mp.atan2(p[1], p[0]) if rational is None else rational.numerator * mp.pi / rational.denominator

            # The specification's angles, which lose digits near the poles, the
            # horizon and the shell.
            if from_axis > 1:
                psi = mp.pi / 2 - elevation - mp.asin(radius / shell * mp.cos(elevation))
                assert abs(mp.sin(elevation + psi) - sine) < mp.mpf("1e-50")
                sine_latitude = mp.sin(latitude_r) * mp.cos(psi) + mp.cos(latitude_r) * mp.sin(psi) * mp.cos(azimuth)
                assert abs(sine_latitude - mp.sin(latitude)) < mp.mpf("1e-50")
                ratio = mp.sin(psi) * mp.sin(azimuth) / mp.cos(latitude)
                angle = mp.asin(max(mp.mpf(-1), min(mp.mpf(1), ratio)))
                # tan(psi) cos(A) > tan(pi/2 - latitude) in the north, and
                # -tan(psi) cos(A) > tan(pi/2 + latitude) in the south.
                beyond_pole = mp.sin(psi) * mp.cos(azimuth) * mp.sin(latitude_r) > mp.cos(psi) * mp.cos(latitude_r)
                other = longitude_r + (mp.pi - angle if beyond_pole else angle)
                difference = mp.sin((other - longitude) / 2)
                assert abs(difference) < mp.mpf("1e-25"), "longitudes differ"

            if rational is None:
                sun = longitude + (mp.mpf(seconds) - 50_400) * mp.pi / 43_200
                sun -= 2 * mp.pi * mp.floor(sun / (2 * mp.pi))
            else:
                turns = (rational + (Fraction(seconds) - 50_400) / 43_200) % 2
                sun = turns.numerator * mp.pi / turns.denominator

            table = legendre_table(p[2] / shell, from_axis / shell)
            cosine, sine_terms = iter(layer["cosine"]), iter(layer["sine"])
            units = mp.mpf(0)
            for m in range(layer["order"] + 1):
                for n in range(m, layer["degree"] + 1):
                    term = next(cosine) * mp.cos(m * sun)
                    if m > 0:
                        term += next(sine_terms) * mp.sin(m * sun)
                    units += term * table[n, m]
            vertical = max(units / 200, mp.mpf(0))
            total += vertical / sine
            results.append({
                "pierce_latitude_rad": round_once(latitude),
                "pierce_longitude_rad": round_once(longitude, "longitude" in ties),
                "sun_fixed_longitude_rad": round_once(sun),
                "vtec_tecu": round_once(vertical),
                "mapping_factor": round_once(1 / sine),
                "stec_tecu": round_once(vertical / sine),
            })
        delay = round_once(403 * mp.mpf(10) ** 15 * total / mp.mpf(frequency) ** 2, "delay" in ties)
        return {
            "layers": results,
            "stec_tecu": round_once(total),
            "pseudorange_delay_m": delay,
            "phase_range_advance_m": -delay,
        }


def ecef_wgs84(lat_deg: float, lon_deg: float, h_m: float) -> list:
    a, f = 6_378_137.0, 1.0 / 298.257_223_563
    e2 = f * (2.0 - f)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    return [
        (n + h_m) * math.cos(lat) * math.cos(lon),
        (n + h_m) * math.cos(lat) * math.sin(lon),
        (n * (1.0 - e2) + h_m) * math.sin(lat),
    ]


def ecef_sphere(lat_deg: float, lon_deg: float, r_m: float) -> list:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return [
        r_m * math.cos(lat) * math.cos(lon),
        r_m * math.cos(lat) * math.sin(lon),
        r_m * math.sin(lat),
    ]


def satellite_at(receiver, elevation_deg: float, azimuth_deg: float, radius_m: float) -> list:
    """A position at that radius, seen about there on the spherical Earth."""
    r = math.sqrt(sum(c * c for c in receiver))
    lat, lon = math.asin(max(-1.0, min(1.0, receiver[2] / r))), math.atan2(receiver[1], receiver[0])
    e, a = math.radians(elevation_deg), math.radians(azimuth_deg)
    east = [-math.sin(lon), math.cos(lon), 0.0]
    north = [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    b = r * math.sin(e)
    k = math.sqrt(b * b + radius_m**2 - r * r) - b
    return [
        receiver[i]
        + k * (math.cos(e) * (math.sin(a) * east[i] + math.cos(a) * north[i]) + math.sin(e) * receiver[i] / r)
        for i in range(3)
    ]


def make_layer(height: int, degree: int, order: int, seed: int, c00: int = 4000) -> dict:
    cosine, sine, index = [], [], 0
    for m in range(order + 1):
        for n in range(m, degree + 1):
            raw = ((seed * 31 + n * 17 + m * 13 + index * 7) % 401) - 200
            cosine.append(c00 if n == 0 else int(raw / (1 + n // 3)))
            index += 1
    for m in range(1, order + 1):
        for n in range(m, degree + 1):
            raw = ((seed * 29 + n * 19 - m * 11 + index * 5) % 301) - 150
            sine.append(int(raw / (1 + n // 3)))
            index += 1
    return {"height": height, "degree": degree, "order": order, "cosine": cosine, "sine": sine}


def constant_layer(c00: int) -> dict:
    return {"height": 45, "degree": 1, "order": 1, "cosine": [c00, 0, 0], "sine": [0]}


def random_layer(rng, height, degree, order, c00, amplitude) -> dict:
    layer = make_layer(height, degree, order, 0, c00)
    for name in ("cosine", "sine"):
        first = 1 if name == "cosine" else 0
        layer[name][first:] = [rng.randint(-amplitude, amplitude) for _ in layer[name][first:]]
    return layer


def named_cases():
    r_sat, r_e, shell_45 = 26_560_000.0, 6_370_000.0, 6_820_000.0
    below = math.nextafter(shell_45, 0.0)
    noon = 50_400.0
    # (3/2) times the rotation rate, a tie: the angle of rotation for a distance of 3 c / 2.
    tie_distance = 3 * 149_896_229.0
    return [
        ("midlat_4x4_l1", [make_layer(45, 4, 4, 1)], ecef_wgs84(50.1, 8.7, 150.0), ecef_sphere(62.0, 28.0, r_sat), noon, F_L1),
        ("midlat_sphere_4x4_l1", [make_layer(45, 4, 4, 1)], ecef_sphere(50.1, 8.7, r_e), ecef_sphere(62.0, 28.0, r_sat), noon, F_L1),
        ("midlat_low_4x4_l2", [make_layer(45, 4, 4, 2)], ecef_wgs84(45.0, -75.0, 50.0), ecef_sphere(10.0, -15.0, r_sat), 21600.0, F_L2),
        ("equator_time_zero_l5", [make_layer(45, 4, 4, 3)], ecef_wgs84(0.0, 0.0, 0.0), ecef_sphere(20.0, 35.0, r_sat), 0.0, F_L5),
        ("southern_6x4_b1i", [make_layer(35, 6, 4, 4)], ecef_wgs84(-35.3, 149.1, 600.0), ecef_sphere(-15.0, 170.0, r_sat), 75600.0, F_B1I),
        ("across_north_pole", [make_layer(45, 4, 4, 5)], ecef_wgs84(80.0, 15.0, 100.0), ecef_sphere(45.0, -165.0, r_sat), 43200.0, F_L1),
        ("across_south_pole", [make_layer(45, 4, 4, 12)], ecef_wgs84(-82.0, -30.0, 200.0), ecef_sphere(-40.0, 150.0, r_sat), 18000.0, F_L1),
        ("antimeridian_eastward", [make_layer(45, 5, 5, 13)], ecef_sphere(15.0, 176.0, r_e), ecef_sphere(25.0, -165.0, r_sat), 60000.0, F_L1),
        ("antimeridian_westward", [make_layer(45, 5, 5, 14)], ecef_sphere(-20.0, -177.0, r_e), ecef_sphere(-10.0, 165.0, r_sat), 30000.0, F_L2),
        ("north_pole_zenith", [make_layer(45, 4, 4, 6)], [0.0, 0.0, 6_356_752.3142], [0.0, 0.0, r_sat], noon, F_L1),
        ("south_pole_oblique", [make_layer(45, 4, 4, 7)], [0.0, 0.0, -6_356_752.3142], ecef_sphere(-55.0, 120.0, r_sat), 10800.0, F_L1),
        ("midlat_16x16", [make_layer(45, 16, 16, 8)], ecef_wgs84(40.0, 116.4, 80.0), ecef_sphere(55.0, 130.0, r_sat), 36000.0, F_L1),
        ("near_pole_16x16", [make_layer(45, 16, 16, 9)], ecef_sphere(85.0, 20.0, r_e), ecef_sphere(88.0, 40.0, r_sat), 64800.0, F_L1),
        ("nearer_pole_16x16", [make_layer(45, 16, 16, 15)], ecef_sphere(89.5, -45.0, r_e), ecef_sphere(89.9, 135.0, r_sat), 72000.0, F_L1),
        ("two_layers", [make_layer(35, 5, 5, 10), make_layer(55, 3, 2, 11)], ecef_wgs84(35.7, 139.7, 40.0), ecef_sphere(15.0, 155.0, r_sat), 86399.5, F_L1),
        ("four_layers_two_negative", [make_layer(25, 2, 2, 16, -5000), make_layer(45, 3, 2, 17, 3000), make_layer(65, 2, 1, 18, -4000), make_layer(85, 4, 3, 19, 2500)], ecef_sphere(30.0, -100.0, r_e), ecef_sphere(40.0, -85.0, r_sat), 54000.0, F_L1),
        ("negative_vtec", [make_layer(45, 3, 3, 20, -10000)], ecef_sphere(25.0, 45.0, r_e), ecef_sphere(35.0, 55.0, r_sat), 40000.0, F_L1),
        ("grazing_eastward", [make_layer(45, 2, 2, 21)], [r_e, 0.0, 0.0], [r_e, 20_000_000.0, 0.0], noon, F_L1),
        ("just_inside_shell_zenith", [make_layer(45, 1, 1, 22, 2000)], [below, 0.0, 0.0], [26_000_000.0, 0.0, 0.0], noon, F_L1),
        ("just_inside_shell_grazing", [make_layer(45, 1, 1, 22, 2000)], [0.0, 0.0, below], [20_000_000.0, 0.0, below], noon, F_L1),
        ("frequency_1e160", [make_layer(45, 1, 1, 23, 100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], noon, 1.0e160),
        ("frequency_1e165_subnormal_delay", [make_layer(45, 1, 1, 23, 100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], noon, 1.0e165),
        ("frequency_1e200_zero_delay", [make_layer(45, 1, 1, 23, 100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], noon, 1.0e200),
        ("frequency_1e-130", [make_layer(45, 1, 1, 23, 100)], [0.0, 0.0, r_e], [0.0, 0.0, 26_000_000.0], noon, 1.0e-130),
        ("range_1e200", [make_layer(45, 2, 2, 24)], [0.0, 0.0, r_e], [1.0e200, 0.0, 1.0e200], noon, F_L1),
        ("subnormal_positions", [make_layer(45, 2, 2, 25)], [1.0e-320, 0.0, 0.0], [2.0e-320, 1.0e-320, 1.0e-320], noon, F_L1),
        ("rotation_angle_9e5", [make_layer(45, 2, 2, 26)], [r_e, 0.0, 0.0], [3.7e18, 0.0, 0.0], noon, F_L1),
        ("near_shell", [make_layer(45, 2, 2, 27)], [3937528.835865373] * 3, [-6062471.164134627, 13937528.835865373, 3937528.835865373], noon, F_L1),
        ("height_zero_at_sea_level", [make_layer(0, 3, 3, 28)], [4977408.933982137, 0.0, 3974864.887394978], [4977408.933982137, 20_000_000.0, 3974864.887394978], noon, F_L1),
        ("near_shell_and_horizon", [make_layer(45, 2, 2, 29)], [4822468.247692254, 4822468.247692253, 0.06366676783589593], [-5177600.551040063, 14822468.247692253, 0.06366676783589593], noon, F_L1),
        # Longitudes that are multiples of pi/4 and times that cancel them.
        ("axis_satellite_sun_longitude_zero", [make_layer(45, 3, 3, 30)], [-2.0e6, 0.0, 6.0e6], [0.0, 0.0, r_sat], 7200.0, F_L1),
        ("axis_satellite_diagonal", [make_layer(45, 3, 3, 31)], [2.0e6, -2.0e6, 5.5e6], [0.0, 0.0, r_sat], 61200.0, F_L1),
        ("axis_satellite_diagonal_behind", [make_layer(45, 3, 3, 32)], [-2.0e6, 2.0e6, -5.5e6], [0.0, 0.0, -r_sat], 18000.0, F_L1),
        ("axis_satellite_below_shell", [make_layer(45, 3, 3, 33)], [1.0e6, 1.0e6, 6.0e6], [0.0, 0.0, 6.7e6], 82800.0, F_L1),
        ("axis_satellite_on_shell", [make_layer(45, 3, 3, 34)], [1.0e6, 2.0e6, 5.5e6], [0.0, 0.0, shell_45], 7200.0, F_L1),
        ("axis_satellite_quarter", [make_layer(45, 3, 3, 35)], [0.0, 3.0e6, 5.5e6], [0.0, 0.0, r_sat], 28800.0, F_L1),
        ("equatorial_plane", [make_layer(45, 6, 6, 36)], [3.0e6, 5.0e6, 0.0], [1.5e7, 2.0e7, 0.0], 12345.0, F_L1),
        ("equator_overhead", [make_layer(45, 2, 2, 37)], [r_e, 0.0, 0.0], [r_sat, 0.0, 0.0], noon, F_L1),
        ("vanishing_harmonics_at_pole", [{"height": 45, "degree": 4, "order": 4, "cosine": [3, 0, 0, 0, -1] + [700] * 10, "sine": [-900] * 10}], [0.0, 0.0, r_e], [0.0, 0.0, r_sat], noon, F_L1),
        ("all_zero_coefficients", [constant_layer(0)], ecef_wgs84(10.0, 20.0, 30.0), ecef_sphere(20.0, 40.0, r_sat), noon, F_L1),
        ("largest_coefficients", [{"height": 45, "degree": 16, "order": 16, "cosine": [32767] * 153, "sine": [32767] * 136}], ecef_wgs84(47.0, 8.0, 500.0), ecef_sphere(40.0, 30.0, r_sat), 50000.0, F_L1),
        ("tie_longitude", [constant_layer(2000)], [0.0, 0.0, r_e], [tie_distance, 0.0, r_e], noon, F_L1, ("longitude",)),
        ("tie_delay", [constant_layer(32767)], [0.0, 0.0, r_e], [0.0, 0.0, r_sat], noon, 2.0**30, ("delay",)),
    ]


def random_cases():
    rng = random.Random(4501)
    for index in range(60):
        receiver = ecef_wgs84(math.degrees(math.asin(rng.uniform(-1, 1))), rng.uniform(-180, 180), rng.uniform(-50, 4000))
        elevation, azimuth = rng.uniform(5, 90), rng.uniform(0, 360)
        seconds, frequency = float(rng.randrange(0, 86400, 5)), rng.choice([F_L1, F_L2, F_L5, F_B1I])
        name, radius, count, c00 = "ordinary", 26_560_000.0, 1, rng.randint(1500, 12000)
        heights = [45, 80, 25, 120]
        if index % 10 == 1:
            # Eastward, where the rotation raises the satellite.
            name, elevation, azimuth = "low", 10 ** rng.uniform(-8, 0), azimuth / 2
        elif index % 10 == 3:
            name, count = "layers", rng.randint(2, 4)
        elif index % 10 == 5:
            name, radius = "far", 10 ** rng.uniform(8, 11)
        elif index % 10 == 7:
            name, c00 = "small_vtec", rng.randint(-300, 300)
        elif index % 10 == 9:
            name, radius, heights = "low_satellite", rng.uniform(6.9e6, 8.0e6), [rng.randint(40, 200)]
        layers = []
        for height in heights[:count]:
            degree = rng.randint(1, 16)
            layers.append(random_layer(rng, height, degree, rng.randint(1, degree), c00, 300))
        satellite = satellite_at(receiver, elevation, azimuth, radius)
        yield (f"{name}_{index}", layers, receiver, satellite, seconds, frequency)


def main() -> None:
    mp.mp.dps = DIGITS
    check_legendre()
    default = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/rtcm/ssr_vtec_mpmath.json"
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default
    lines = []
    for index, (name, layers, receiver, satellite, seconds, frequency, *ties) in enumerate([*named_cases(), *random_cases()]):
        case = {
            "name": name,
            # Both messages carry the same model.
            "message_number": 4076 if index % 2 else 1264,
            "igs_ssr_version": 1 if index % 2 else None,
            "layers": layers,
            "receiver_ecef_m": receiver,
            "satellite_transmit_ecef_m": satellite,
            "gps_seconds_of_day": seconds,
            "frequency_hz": frequency,
            "expected": evaluate(layers, receiver, satellite, seconds, frequency, *ties),
        }
        lines.append(json.dumps(case, separators=(",", ":")))
    provenance = {
        "specification": "IGS State Space Representation (SSR) Format Version 1.00 (2020-10-05), section 4.5.1",
        "tool": f"mpmath {mp.__version__}",
        "digits": DIGITS,
        "generator": "fixtures-generators/generate_ssr_vtec_mpmath.py",
    }
    text = '{"provenance":%s,\n"cases":[\n%s\n]}\n' % (json.dumps(provenance), ",\n".join(lines))
    path.write_text(text, encoding="utf-8")
    print(f"{len(lines)} cases", file=sys.stderr)


if __name__ == "__main__":
    main()
