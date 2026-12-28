#!/usr/bin/env python3
"""Write three RINEX clock files with made-up clocks in the layouts centers publish.

    python3 made_up_clocks.py ../../tests/fixtures/clk

* made_up_v200_300s.clk: version 2.00, two values per record, receivers and satellites
  at 300 s. R10 is missing at the first epoch. C12 has a letter in column 83 after it,
  past the 80 columns of the record.
* made_up_v200_30s.clk: version 2.00, satellites at 30 s and receivers at 300 s; two
  values per record at the full 300 s and one between them.
* made_up_v300_five_systems.clk: version 3.00 with lowercase station names, no time
  system record, wide-lane values in comments, and one epoch.

Stations, coordinates and clocks are made up from the name of the station or satellite.
"""

import hashlib
import math
import sys
from pathlib import Path


def fraction(*key):
    """A number in [0, 1) that belongs to the key."""
    digest = hashlib.sha256(" ".join(map(str, key)).encode()).digest()
    return int.from_bytes(digest[:6], "big") / 2.0**48


def exponent(value, digits=12):
    """A number as the files write it, with a leading zero: 0.123456789012E-03."""
    if value == 0.0:
        return f"{0.0:.{digits}f}E+00".rjust(19)
    power = math.floor(math.log10(abs(value))) + 1
    mantissa = f"{abs(value) / 10.0**power:.{digits}f}"
    if mantissa.startswith("1"):
        mantissa, power = f"{0.1:.{digits}f}", power + 1
    sign = "-" if value < 0 else ""
    return f"{sign}{mantissa}E{'-' if power < 0 else '+'}{abs(power):02d}".rjust(19)


def header(text, label):
    return f"{text:<60}{label:<20}"


def stations(count, lower):
    names = []
    for i in range(count):
        a, b = divmod(i, 26)
        name = f"Z{chr(65 + a)}{chr(65 + b)}{i % 10}"
        names.append(name.lower() if lower else name)
    return names


def station_line(name):
    longitude = 2.0 * math.pi * fraction(name, "longitude")
    sine = 2.0 * fraction(name, "latitude") - 1.0
    cosine = math.sqrt(1.0 - sine * sine)
    xyz = (cosine * math.cos(longitude), cosine * math.sin(longitude), sine)
    x, y, z = (round(6.371e9 * value) for value in xyz)
    number = 90000 + round(9999 * fraction(name, "number"))
    return header(f"{name:<4} {f'{number:05d}M001':<20}{x:11d} {y:11d} {z:11d}", "SOLN STA NAME / NUM")


def clock(name, seconds):
    """A linear clock: up to 0.9 ms and 1e-11 for satellites, less for receivers."""
    scale = 1.0e-3 if len(name) == 3 else 1.0e-7
    bias = scale * (1.8 * fraction(name, "bias") - 0.9)
    return bias + 1.0e-11 * (2.0 * fraction(name, "drift") - 1.0) * seconds


def satellite_list(satellites):
    return [
        header(" ".join(satellites[i : i + 15]), "PRN LIST") for i in range(0, len(satellites), 15)
    ]


def numbers(system, *ranges):
    return [f"{system}{n:02d}" for first, last in ranges for n in range(first, last + 1)]


def version_200(day, comment, leap, names, satellites, epochs):
    lines = [
        header("     2.00           CLOCK DATA", "RINEX VERSION / TYPE"),
        header("MADE UP             NONE                01-JAN-26 00:00", "PGM / RUN BY / DATE"),
        header(comment, "COMMENT"),
        header("   GPS", "TIME SYSTEM ID"),
        header(f"{leap:6d}", "LEAP SECONDS"),
        header("     2    AR    AS", "# / TYPES OF DATA"),
        header("XXX  MADE UP", "ANALYSIS CENTER"),
        header("     1", "# OF CLK REF"),
        header(f"{names[0]:<4} {'':<20}{'':<15}{exponent(0.0)}", "ANALYSIS CLK REF"),
        header(f"{len(names):6d}    MADEUP", "# OF SOLN STA / TRF"),
    ]
    lines += [station_line(name) for name in names]
    lines.append(header(f"{len(satellites):6d}", "# OF SOLN SATS"))
    lines += satellite_list(satellites)
    lines.append(header("", "END OF HEADER"))
    coarse = epochs[1][0] == 300
    for seconds, values in epochs:
        minute, second = divmod(seconds, 60)
        for kind, name in [("AR", name) for name in names] + [("AS", name) for name in satellites]:
            if kind == "AR" and seconds % 300 or name == "R10" and coarse and seconds == 0:
                continue
            row = f"{kind} {name:<4} {day} 00 {minute:02d} {second:9.6f}  {values}"
            row += f"   {exponent(clock(name, seconds))}"
            if values == 2:
                row += f" {exponent(1.0e-10 * (0.5 + fraction(name, 'sigma', seconds)))}"
            flag = "E" if name == "C12" and coarse and seconds else ""
            lines.append(f"{f'{row:<82}{flag}':<90}")
    return "\n".join(lines) + "\n"


def version_300():
    names = stations(140, True)
    satellites = (
        numbers("G", (2, 32))
        + numbers("R", (2, 9), (11, 12), (14, 22), (24, 24), (26, 26))
        + numbers("E", (1, 30))
        + numbers("C", (6, 40))
        + numbers("J", (2, 4), (7, 7))
    )
    lines = [
        header("     3.00           C", "RINEX VERSION / TYPE"),
        header("MADE UP             NONE                20260101 000000 UTC", "PGM / RUN BY / DATE"),
        header("     2    AS    AR", "# / TYPES OF DATA"),
        header("XXX  MADE UP", "ANALYSIS CENTER"),
        header("     1", "# OF CLK REF"),
        header(names[0], "ANALYSIS CLK REF"),
        header(f"{len(names):6d}    MADEUP", "# OF SOLN STA / TRF"),
    ]
    lines += [station_line(name) for name in names]
    lines.append(header(f"{len(satellites):6d}", "# OF SOLN SATS"))
    lines += satellite_list(satellites)
    for satellite in satellites:
        codes = {"G": "0102", "E": "0105", "C": "0206"}.get(satellite[0])
        if codes:
            value = 2.0 * fraction(satellite, "wide lane") - 1.0
            text = f"WL {satellite} 2026   9 17  0  0  0.000000  1   {value:13.6E}  {codes}"
            lines.append(header(text, "COMMENT"))
    lines.append(header("", "END OF HEADER"))
    lines = [line.rstrip() if "SOLN SATS" not in line and "PRN LIST" not in line else line for line in lines]
    for kind, name in [("AR", name) for name in names] + [("AS", name) for name in satellites]:
        lines.append(f"{kind} {name:<4} 2026  9 17  0  0  0.000000  1   {exponent(clock(name, 0))}")
    return "\n".join(lines) + "\n"


def main():
    folder = Path(sys.argv[1])
    first = numbers("C", (6, 14)) + ["E11", "E12", "E19", "E20"] + numbers("G", (1, 32)) + ["J01"]
    first += numbers("R", (1, 24))
    second = numbers("C", (6, 14)) + numbers("E", (1, 5), (7, 9)) + numbers("G", (1, 32)) + ["J01"]
    second += numbers("R", (1, 24))
    files = {
        "made_up_v200_300s.clk": version_200(
            "2014 01 01", "Clocks at intervals of 300 sec", 16, stations(30, False), first,
            [(0, 2), (300, 2), (600, 2)],
        ),
        "made_up_v200_30s.clk": version_200(
            "2017 08 13", "Clocks at intervals of 30/300 sec", 18, stations(30, False), second,
            [(0, 2), (30, 1), (60, 1)],
        ),
        "made_up_v300_five_systems.clk": version_300(),
    }
    for name, text in files.items():
        (folder / name).write_bytes(text.encode("ascii"))


if __name__ == "__main__":
    main()
