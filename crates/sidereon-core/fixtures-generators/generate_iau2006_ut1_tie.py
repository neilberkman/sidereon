#!/usr/bin/env python3
"""Evaluate the IAU 2006 rotations for a half-second IERS UT1−UTC change and
for zero UT1−UTC at noon on MJD 51544.

The second rotation is the one rows of +1e308 s and -1e308 s on MJD 51544
and 51545 interpolate to at noon: their exact interpolant is zero. Astropy's
interpolation of those rows overflows; the fixture records its value.
"""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import astropy
from astropy.time import Time

from astropy_iers_eop import interpolate_bracket

HERE = Path(__file__).resolve().parent
FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math"]
ERFA_ROUTINES = """
anp bpn2xy c2i06a c2ixys c2tcio cal2jd cp cr dat dtf2d era00 erfadatextra
fad03 fae03 faf03 faju03 fal03 falp03 fama03 fame03 faom03 fapa03 fasa03
faur03 fave03 fw2m ir jd2cal nut00a nut06a obl06 pfw06 pnm06a pom00 rx
rxr ry rz sp00 s06 taitt taiut1 utctai utcut1
""".split()


def bits(value):
    return struct.pack(">d", float.fromhex(value)).hex()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erfa-source", type=Path, required=True)
    parser.add_argument("--portable-math", type=Path, required=True)
    args = parser.parse_args()
    zero = 0.0.hex()

    def row(mjd, dut1_s):
        return {"mjd": mjd, "dut1_s": dut1_s, "polar_motion_arcsec": [zero, zero]}

    tie_epoch = Time(40000.5, format="mjd", scale="utc").isot
    tie = interpolate_bracket(tie_epoch, row(40000, zero), row(40001, 0.5.hex()))
    noon = Time(51544.5, format="mjd", scale="utc").isot
    zero_dut1 = interpolate_bracket(noon, row(51544, zero), row(51545, zero))
    extreme = interpolate_bracket(noon, row(51544, 1e308.hex()), row(51545, (-1e308).hex()))
    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "iau2006"
        subprocess.run(
            ["cc", *FLAGS, "-include", HERE / "erfa_math.h", "-I", args.erfa_source,
             "-o", executable, HERE / "erfa_iau2006.c",
             *(args.erfa_source / f"{name}.c" for name in ERFA_ROUTINES),
             args.portable_math, "-lm"],
            check=True,
        )

        def rotation(epoch, eop):
            request = f"{epoch} 0 {eop['dut1_s']} {eop['xp_rad']} {eop['yp_rad']}"
            _, *rows = subprocess.check_output(
                [executable], input=request, text=True
            ).splitlines()
            matrix = [[bits(value) for value in row.split()] for row in rows]
            return [matrix[:3], matrix[3:]]

        tie_rotation = rotation(tie_epoch, tie)
        zero_dut1_rotation = rotation(noon, zero_dut1)
    print(json.dumps({
        "provenance": {
            "astropy": astropy.__version__,
            "erfa": "2.0.1",
            "compiler_flags": FLAGS,
            "libm": "0.2.16",
        },
        "dut1_s": tie["dut1_s"],
        "rotation_bits": tie_rotation,
        "zero_dut1_noon_51544": {
            "epoch": noon,
            "dut1_s": zero_dut1["dut1_s"],
            "rotation_bits": zero_dut1_rotation,
            "astropy_dut1_s_for_rows_pm_1e308": extreme["dut1_s"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
