#!/usr/bin/env python3
"""Extract the first C1P/C5P epoch and its BeiDou civilian ephemerides."""

import argparse
import gzip
from pathlib import Path


def first_pilot_codes(source):
    lines = source.read_text().splitlines()
    xyz = next(line[:60].split() for line in lines if line[60:] == "APPROX POSITION XYZ")
    end_header = next(i for i, line in enumerate(lines) if line[60:] == "END OF HEADER")
    codes = next(
        line[7:60].split()
        for line in lines[:end_header]
        if line.startswith("C") and line[60:] == "SYS / # / OBS TYPES"
    )
    marker = lines[end_header + 1]
    assert marker.split()[1:7] == ["2026", "1", "4", "0", "0", "0.0000000"]
    satellites = marker.split()[-1]
    rows = lines[end_header + 3 : end_header + 3 + len(satellites) // 3]
    observations = {}
    for i, row in enumerate(rows):
        sat = satellites[3 * i : 3 * i + 3]
        if not sat.startswith("C"):
            continue
        fields = row.split(" ")
        codes_mm = [fields[codes.index(code)].removeprefix("3&") for code in ("C1P", "C5P")]
        if all(value.isdecimal() for value in codes_mm):
            observations[sat] = [f"{int(value) / 1000:.3f}" for value in codes_mm]
    return xyz, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crx", type=Path)
    parser.add_argument("nav_gzip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    xyz, observations = first_pilot_codes(args.crx)
    nav = gzip.open(args.nav_gzip, "rt").read()
    header = (
        "     4.02           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
    )
    records = {}
    for block in nav.split("> EPH ")[1:]:
        marker, body, *_ = block.splitlines()
        sat, token = marker.split()[:2]
        if sat in observations and token == "CNV1" and body[4:23] == "2026 01 04 00 00 00":
            lines = block.splitlines()[:11]
            if float(lines[6][42:61]) in (2, 3) and float(lines[9][23:42]) == 0:
                records[sat] = "> EPH " + "\n".join(line.rstrip() for line in lines) + "\n"
    codes = "\n".join(f"{sat} {' '.join(observations[sat])}" for sat in sorted(records))
    (args.output / "station.tsv").write_text(f"# NICO00CYP GPST 2026-01-04T00:00:00\n{' '.join(xyz)}\n{codes}\n")
    (args.output / "station.rnx").write_text(header + "".join(records[sat] for sat in sorted(records)))


if __name__ == "__main__":
    main()
