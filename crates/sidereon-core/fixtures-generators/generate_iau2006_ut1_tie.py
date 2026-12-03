#!/usr/bin/env python3
"""Evaluate the IAU 2006 rotations for a half-second IERS UT1−UTC change."""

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
    epoch = Time(40000.5, format="mjd", scale="utc").isot
    zero = 0.0.hex()
    before = {"mjd": 40000, "dut1_s": zero, "polar_motion_arcsec": [zero, zero]}
    after = {**before, "mjd": 40001, "dut1_s": 0.5.hex()}
    eop = interpolate_bracket(epoch, before, after)
    request = f"{epoch} 0 {eop['dut1_s']} {eop['xp_rad']} {eop['yp_rad']}"
    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "iau2006"
        subprocess.run(
            ["cc", *FLAGS, "-include", HERE / "erfa_math.h", "-I", args.erfa_source,
             "-o", executable, HERE / "erfa_iau2006.c",
             *(args.erfa_source / f"{name}.c" for name in ERFA_ROUTINES),
             args.portable_math, "-lm"],
            check=True,
        )
        _, *rows = subprocess.check_output(
            [executable], input=request, text=True
        ).splitlines()
    matrix = [[bits(value) for value in row.split()] for row in rows]
    print(json.dumps({
        "provenance": {
            "astropy": astropy.__version__,
            "erfa": "2.0.1",
            "compiler_flags": FLAGS,
            "libm": "0.2.16",
        },
        "dut1_s": eop["dut1_s"],
        "rotation_bits": [matrix[:3], matrix[3:]],
    }, indent=2))


if __name__ == "__main__":
    main()
