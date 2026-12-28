#!/usr/bin/env python3
"""Write an Earth rotation file with UT1R and LODR for the days of igs10007.erp.

The pole, its rates and UT1 are those of the IGS file. UT1R and LODR are UT1 and LOD
less the zonal tides with periods under 35 days, taken from iers_rg_zont2_oracle.json,
which the IERS routine RG_ZONT2 computed for these days at 12:00 TT. The epochs of the
file are at 12:00 UTC, 64.184 s later: the tides are moved there with their rates. The counts, the sigmas and the
correlations are made up. As in published files, the header names one correlation fewer
than the rows have.

    python3 made_up_ut1r.py ../../tests/fixtures/igs_erp
"""

import json
import struct
import sys
from pathlib import Path

OUTPUT = "made_up_ut1r_10007.erp"
HEADER = """version 2
     MJD   XPole   Ypole  UT1R-UTC   LODR Xsg Ysg UTsg LOsg Nr Nf Nt   Xrt   Yrt   Xrtsg   Yrtsg   XYCor  XUTCor
         10**-6" 10**-6"      .1us .1us/d 10**-6" .1us .1us/d          10**-6"/d    10**-6
"""


def main():
    folder = Path(sys.argv[1])
    number = lambda bits: struct.unpack(">d", bytes.fromhex(bits))[0]
    tides = {}
    for case in json.loads((folder / "iers_rg_zont2_oracle.json").read_text())["cases"]:
        mjd = number(case["t_jc_bits"]) * 36525.0 + 51544.5
        tides[round(mjd, 2)] = [number(bits) for bits in case["ut1r_41_bits"][:2]]
    days = sorted(mjd for mjd in tides if 51244.0 < mjd < 51251.0)
    later = 64.184 / 86400.0
    at_utc = {}
    for i, mjd in enumerate(days):
        before, after = days[max(i - 1, 0)], days[min(i + 1, len(days) - 1)]
        lod_rate = (tides[after][1] - tides[before][1]) / (after - before)
        ut1_s, lod_s = tides[mjd]
        at_utc[mjd] = ut1_s - lod_s * later, lod_s + lod_rate * later
    rows = []
    for line in (folder / "igs10007.erp").read_text().splitlines():
        if not line.startswith("512"):
            continue
        field = line.split()
        day = len(rows)
        ut1_s, lod_s = at_utc[float(field[0])]
        ut1r = round(int(field[3]) - ut1_s * 1.0e7)
        lodr = round(int(field[4]) - lod_s * 1.0e7)
        rows.append(
            f"{field[0]} {field[1]:>7} {field[2]:>7} {ut1r:9d} {lodr:6d}"
            f" {60 + day:3d} {70 + day:3d} {200 + day:4d} {210 + day:4d} 30  0 {20 + day}"
            f" {field[12]:>5} {field[13]:>5} {240 + day:7d} {220 + day:7d}"
            f" {0.125 - 0.01 * day:7.3f} {-0.25 + 0.01 * day:7.3f} {0.375 - 0.01 * day:7.3f}\n"
        )
    assert len(rows) == 7
    (folder / OUTPUT).write_text(HEADER + "".join(rows))


if __name__ == "__main__":
    main()
