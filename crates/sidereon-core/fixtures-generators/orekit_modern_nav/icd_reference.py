#!/usr/bin/env python3
"""Evaluate the BeiDou and NavIC interface equations with 80 decimal digits."""

from pathlib import Path

from mpmath import __version__, mp

mp.dps = 80
FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/rinex_nav_modern"


def fields(line, start, count):
    return [mp.mpf(line[start + 19 * i : start + 19 * (i + 1)]) for i in range(count)]


def evaluate(navic, rows, offsets):
    adot, crs, dn, m0 = fields(rows[1], 4, 4)
    cuc, e, cus, sqrt_a0 = fields(rows[2], 4, 4)
    toe, cic, node, cis = fields(rows[3], 4, 4)
    i0, crc, omega, node_rate = fields(rows[4], 4, 4)
    inc_rate, dn_rate = fields(rows[5], 4, 2)
    if navic:
        hour, minute, second = map(int, rows[0][15:23].split())
        # The fixture is at the start of a NavIC week.
        toe = mp.mpf(hour * 3600 + minute * 60 + second)
    mu = mp.mpf("3.986005e14" if navic else "3.986004418e14")
    earth_rate = mp.mpf("7.2921151467e-5" if navic else "7.2921150e-5")
    speed_of_light = mp.mpf(299792458)

    def position_and_relativistic(tk):
        # BDS B1C/B2a Table 7-9, B2b Table 7-7; NavIC L1 Appendices A and B.
        a = sqrt_a0**2 + adot * tk
        a_mean_motion = a if navic else sqrt_a0**2
        mean = m0 + (mp.sqrt(mu / a_mean_motion**3) + dn + dn_rate * tk / 2) * tk
        eccentric = mp.findroot(lambda angle: angle - e * mp.sin(angle) - mean, mean)
        phi = omega + mp.atan2(mp.sqrt(1 - e**2) * mp.sin(eccentric), mp.cos(eccentric) - e)
        s, c = mp.sin(2 * phi), mp.cos(2 * phi)
        radius = a * (1 - e * mp.cos(eccentric)) + crc * c + crs * s
        latitude = phi + cuc * c + cus * s
        inclination = i0 + inc_rate * tk + cic * c + cis * s
        ascending_node = node + (node_rate - earth_rate) * tk - earth_rate * toe
        xp, yp = radius * mp.cos(latitude), radius * mp.sin(latitude)
        x = xp * mp.cos(ascending_node) - yp * mp.cos(inclination) * mp.sin(ascending_node)
        y = xp * mp.sin(ascending_node) + yp * mp.cos(inclination) * mp.cos(ascending_node)
        z = yp * mp.sin(inclination)
        sqrt_a = sqrt_a0 if navic else mp.sqrt(a)
        relativity = -2 * mp.sqrt(mu) / speed_of_light**2 * e * sqrt_a * mp.sin(eccentric)
        return x, y, z, relativity

    for offset in offsets:
        x, y, z, relativity = position_and_relativistic(offset)
        velocity = tuple(
            mp.diff(lambda time: position_and_relativistic(time)[axis], offset)
            for axis in range(3)
        )
        yield offset, (x, y, z, *velocity, relativity)


def main():
    print(f"# mpmath {__version__}, {mp.dps} decimal digits")
    print("# SV message offset_s X Y Z Vx Vy Vz relativistic")
    for filename in ("beidou.rnx", "navic.rnx"):
        frames = (FIXTURES / filename).read_text().split("> EPH ")[1:]
        for frame in frames:
            marker, *rows = frame.splitlines()
            satellite, message = marker.split()
            if message not in ("CNV1", "CNV2", "CNV3", "L1NV"):
                continue
            for offset, result in evaluate(message == "L1NV", rows, (-600, 0, 600)):
                print(satellite, message, offset, *(format(float(value), ".17g") for value in result))


if __name__ == "__main__":
    main()
