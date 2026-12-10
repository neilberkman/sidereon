#!/usr/bin/env python3
"""PROJ 9.3.0 vgridshift undulations for the EGM2008 regional raster.

usage: generate_proj_egm2008.py LIBPROJ

LIBPROJ is the shared library that build_proj_930.sh builds from the PROJ
9.3.0 and SQLite 3.49.1 release tarballs whose SHA-256 digests it checks: a
CMake Release build with -ffp-contract=off, SQLite linked statically and no
run path. The library digest is checked before any value is generated.

Points one turn east or west of the window are evaluated as PROJ evaluates
them: its extent test adds or takes one turn before comparing, and the cell
index is formed from the longitude with that turn applied.

Points two or more turns east or west of the window, which the inverse step's
extent test refuses, are evaluated with the forward step at zero height, which
gives 0 + N. The forward step reduces the longitude with adjlon before the
lookup. It refuses a longitude beyond 10 rad, so there it is evaluated at the
longitude PROJ's own adjlon returns, which the forward step's adjlon returns
unchanged, and that longitude is recorded.
"""

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from generate_proj_egm96_930_oracle import (
    DEG_TO_RAD,
    bits_hex,
    load_proj,
    proj_heights,
    proj_values,
)
from generate_proj_geoid_grids import adjlon


PROJ_SHA256 = "24300b27fc418666cab9cb4fafc44162b305c00543ad2781b83f938856d4d96e"
PROJ_SOURCE_SHA256 = "91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d"
SQLITE_SOURCE_SHA256 = "106642d8ccb36c5f7323b64e4152e9b719f7c0215acf5bfeac3d5e7f97b59254"
SOUTH, WEST = 37.0, -123.0
SPACING = 2.5 / 60.0
ROWS = COLS = 25
POINTS = [
    (37.7749, -122.4194),
    (37.5, -122.75),
    (37.875, -122.125),
    (38.0, -122.0),
    (37.0, -123.0),
    (37.3382, -122.0311),
    (37.8715, -122.2730),
    (37.9429, -122.6598),
    # One turn east or west of the window, inside PROJ's extent test.
    (37.5, 237.000833),
    (37.5, 237.5),
    (37.875, 237.875),
    (37.2, 237.999),
    (37.25, -482.75),
]
# Two or more turns east or west of the window, outside PROJ's extent test.
POINTS_BEYOND_A_TURN = [
    (37.5, 597.5),
    (37.5, -842.5),
    (37.7749, 957.5806),
    (37.875, -1202.125),
    (37.25, -842.75),
    (37.5, 598.0),
]


def gtx_bytes(source):
    record_size = COLS * 4
    record = record_size + 8
    assert len(source) == ROWS * record
    endian = "<" if int.from_bytes(source[:4], "little") == record_size else ">"
    header = struct.pack(">ddddii", SOUTH, WEST, SPACING, SPACING, ROWS, COLS)
    rows = []
    for row in reversed(range(ROWS)):
        start = row * record
        leading, *samples, trailing = struct.unpack_from(f"{endian}I{COLS}fI", source, start)
        assert leading == trailing == record_size
        rows.append(struct.pack(f">{COLS}f", *samples))
    return header + b"".join(rows)


def beyond_a_turn_cases(proj, grid):
    radians = [(lon * DEG_TO_RAD, lat * DEG_TO_RAD) for lat, lon in POINTS_BEYOND_A_TURN]
    forward_radians = [
        (adjlon(proj, lon) if abs(lon) > 10.0 else lon, lat) for lon, lat in radians
    ]
    inverse = proj_heights(proj, grid, radians, 0.0, inverse=True)
    forward = proj_heights(proj, grid, forward_radians, 0.0, inverse=False)
    cases = []
    for (lat, lon), (lon_rad, _), (forward_lon, _), (z_inv, errno_inv), (z_fwd, errno_fwd) in zip(
        POINTS_BEYOND_A_TURN, radians, forward_radians, inverse, forward, strict=True
    ):
        assert errno_inv != 0 and not math.isfinite(z_inv)
        case = {
            "lat_deg": lat,
            "lon_deg": lon,
            "refused": {"proj_errno": errno_inv, "z_bits": bits_hex(z_inv)},
        }
        if forward_lon != lon_rad:
            case["forward_lon_rad_bits"] = bits_hex(forward_lon)
        if math.isfinite(z_fwd) and errno_fwd == 0:
            case["forward_undulation_bits"] = bits_hex(z_fwd)
        else:
            case["forward_refused"] = {"proj_errno": errno_fwd, "z_bits": bits_hex(z_fwd)}
        cases.append(case)
    return cases


def main():
    library = Path(sys.argv[1]).resolve(strict=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    if digest != PROJ_SHA256:
        raise RuntimeError(f"PROJ library SHA-256 {digest} does not match {PROJ_SHA256}")
    proj = load_proj(library)
    directory = Path(__file__).resolve().parent
    source = (directory / "egm2008_25_norcal_crop.bin").read_bytes()
    radians = [(lon * DEG_TO_RAD, lat * DEG_TO_RAD) for lat, lon in POINTS]
    with TemporaryDirectory() as tmp:
        grid = Path(tmp) / "egm2008.gtx"
        grid.write_bytes(gtx_bytes(source))
        delays = proj_values(proj, grid, radians)
        beyond_a_turn = beyond_a_turn_cases(proj, grid)
    assert all(map(math.isfinite, delays))
    output = {
        "provenance": {
            "reference": "PROJ 9.3.0 vgridshift",
            "library_sha256": digest,
            "library_build": {
                "script": "build_proj_930.sh",
                "proj_source": "proj-9.3.0.tar.gz",
                "proj_source_sha256": PROJ_SOURCE_SHA256,
                "sqlite_source": "sqlite-autoconf-3490100.tar.gz",
                "sqlite_source_sha256": SQLITE_SOURCE_SHA256,
                "cmake_build_type": "Release",
                "compiler": "GCC 16.2.1, AArch64 Linux",
            },
            "grid": "NGA EGM2008 2.5-arcminute regional raster",
            "grid_sha256": hashlib.sha256(source).hexdigest(),
            "fp_flags": ["-ffp-contract=off"],
        },
        "cases": [
            {
                "lat_deg": lat,
                "lon_deg": lon,
                "undulation_bits": struct.pack(">d", value).hex(),
            }
            for (lat, lon), value in zip(POINTS, delays, strict=True)
        ],
        "cases_beyond_a_turn": beyond_a_turn,
    }
    (directory / "proj_egm2008.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
