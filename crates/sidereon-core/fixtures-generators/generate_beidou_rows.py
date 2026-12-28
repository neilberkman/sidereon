#!/usr/bin/env python3
"""Pseudoranges of BeiDou satellites for the shared cases of the BeiDou ionosphere set.

A receiver at a stated place sees the medium and inclined orbits of
`interface/files/esbc_20200625_beidou.nav` at 2020-06-25 00:00:00 GPS time, which is day
there. The orbits and clocks are the algorithm of BDS-SIS-ICD-B1I-3.0, 5.2.4.9 to
5.2.4.12, the delays that of 5.2.4.7 (`generate_beidou_klobuchar.py`), on B1I. The
receiver clock is zero and there is no troposphere.

usage: generate_beidou_rows.py <navigation file>
needs: mpmath
"""

import json
import sys
from math import asin, atan2, cos, degrees, pi, radians, sin, sqrt

from mpmath import mpf

from generate_beidou_klobuchar import delay_b1i_m

LIGHT_M_S = 299792458.0
MU = 3.986004418e14
EARTH_RATE = 7.2921150e-5
RELATIVITY = -2.0 * sqrt(MU) / LIGHT_M_S**2

LATITUDE_DEG, LONGITUDE_DEG, HEIGHT_M = 35.0, 90.0, 0.0
MASK_DEG = 10.0
# Thursday 2020-06-25 00:00:00 GPS time, in BeiDou time.
RECEPTION_BDT_SOW = 4 * 86400.0 - 14.0
SET_OF_THE_FILE = ([2.0e-08, 0.0, 0.0, 0.0], [3.0e05, 0.0, 0.0, 0.0])
STATED_SET = ([1.118e-08, 2.98e-08, -4.172e-07, 6.557e-07], [1.413e05, -5.243e05, 1.638e06, -4.588e05])


def records(path):
    """The latest record of each satellite with a time of ephemeris before reception."""
    lines = open(path, encoding="ascii").read().splitlines()
    body = lines[next(i for i, line in enumerate(lines) if "END OF HEADER" in line) + 1 :]
    best = {}
    for start in range(0, len(body), 8):
        block = body[start : start + 8]
        clock = [float(block[0][23 + 19 * i : 42 + 19 * i]) for i in range(3)]
        orbit = [
            float(line[4 + 19 * i : 23 + 19 * i].strip() or 0.0) for line in block[1:] for i in range(4)
        ]
        satellite, toe = block[0][:3], orbit[8]
        day, hour = int(block[0][12:14]), int(block[0][15:17])
        toc = ((day - 21) * 24 + hour) * 3600.0
        if toe <= RECEPTION_BDT_SOW and (satellite not in best or toe > best[satellite][1][8]):
            best[satellite] = (clock, orbit, toc)
    return best


def state(record, sow):
    """Position in the Earth-fixed frame of `sow`, and the clock offset of B1I."""
    (af0, af1, af2), orbit, toc = record
    crs, delta_n, m0, cuc, ecc, cus, root_a, toe, cic, omega0, cis, i0, crc, omega, omega_dot, idot = orbit[1:17]
    tgd1 = orbit[22]
    a = root_a * root_a
    tk = sow - toe
    mean = m0 + (sqrt(MU / a**3) + delta_n) * tk
    e_k = mean
    for _ in range(30):
        e_k = mean + ecc * sin(e_k)
    phi = atan2(sqrt(1.0 - ecc * ecc) * sin(e_k), cos(e_k) - ecc) + omega
    u = phi + cus * sin(2 * phi) + cuc * cos(2 * phi)
    r = a * (1.0 - ecc * cos(e_k)) + crs * sin(2 * phi) + crc * cos(2 * phi)
    i = i0 + idot * tk + cis * sin(2 * phi) + cic * cos(2 * phi)
    node = omega0 + (omega_dot - EARTH_RATE) * tk - EARTH_RATE * toe
    x, y = r * cos(u), r * sin(u)
    position = (
        x * cos(node) - y * cos(i) * sin(node),
        x * sin(node) + y * cos(i) * cos(node),
        y * sin(i),
    )
    dt = sow - toc
    clock = af0 + af1 * dt + af2 * dt * dt + RELATIVITY * ecc * root_a * sin(e_k) - tgd1
    return position, clock


def receiver():
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon = radians(LATITUDE_DEG), radians(LONGITUDE_DEG)
    n = a / sqrt(1.0 - e2 * sin(lat) ** 2)
    return ((n + HEIGHT_M) * cos(lat) * cos(lon), (n + HEIGHT_M) * cos(lat) * sin(lon), (n * (1.0 - e2) + HEIGHT_M) * sin(lat))


def row(record, coefficients):
    place = receiver()
    lat, lon = radians(LATITUDE_DEG), radians(LONGITUDE_DEG)
    pseudorange = 2.5e7
    for _ in range(12):
        # The label of the transmission is that of the satellite clock.
        label = RECEPTION_BDT_SOW - pseudorange / LIGHT_M_S
        clock = state(record, label)[1]
        clock = state(record, label - clock)[1]
        (x, y, z), _ = state(record, label - clock)
        geometric = sqrt(sum((s - p) ** 2 for s, p in zip((x, y, z), place)))
        for _ in range(4):
            turn = EARTH_RATE * geometric / LIGHT_M_S
            seen = (x * cos(turn) + y * sin(turn), y * cos(turn) - x * sin(turn), z)
            geometric = sqrt(sum((s - p) ** 2 for s, p in zip(seen, place)))
        line = [(s - p) / geometric for s, p in zip(seen, place)]
        east = -sin(lon) * line[0] + cos(lon) * line[1]
        north = -sin(lat) * (cos(lon) * line[0] + sin(lon) * line[1]) + cos(lat) * line[2]
        up = cos(lat) * (cos(lon) * line[0] + sin(lon) * line[1]) + sin(lat) * line[2]
        elevation = asin(up)
        if elevation < radians(MASK_DEG):
            return None
        delay = delay_b1i_m(*coefficients, *map(mpf, (lat, lon, atan2(east, north), elevation, RECEPTION_BDT_SOW)))
        pseudorange = geometric - LIGHT_M_S * clock + float(delay)
    return pseudorange, float(delay), degrees(elevation)


def main():
    sources = records(sys.argv[1])
    print("receiver", json.dumps(receiver()))
    for name, coefficients in (("set of the file", SET_OF_THE_FILE), ("stated set", STATED_SET)):
        print(name)
        for satellite, record in sorted(sources.items()):
            # C01 to C05 are geostationary, with an orbit algorithm of their own.
            found = None if satellite <= "C05" else row(record, coefficients)
            if found:
                pseudorange, delay, elevation = found
                print(f'  {{"satellite": "{satellite}", "pseudorange_m": {pseudorange:.4f}}}  {delay:.3f} m at {elevation:.0f} deg')


if __name__ == "__main__":
    main()
