#!/usr/bin/env python3
"""PROJ 9.3.0 vgridshift values for GTX images of the crate's own geoid grids.

usage: generate_proj_geoid_grids.py LIBPROJ

LIBPROJ is the library build_proj_930.sh builds with FP_CONTRACT=off; its
SHA-256 digest is checked before any value is generated.

Four grids are written as GTX files: the embedded EGM96 1-degree grid
(src/egm96_geoid_1deg.bin), the coarse 30-degree grid (BUILTIN_VALUES_M in
src/geoid.rs), a WW15MGH.DAC sample holding the SPARSE_EGM96_DAC_NODES_CM
nodes of the src/geoid.rs tests with every other node zero, and a 1-degree
regional grid from 170 to 190 degrees east, across the antimeridian, with
quarter-metre samples from a fixed formula. Each GTX keeps the crate's grid
origin, spacing, dimensions and latitude-ascending row order and stores each
sample rounded to binary32, the only sample type PROJ's vertical grids hold.
The coarse and regional grids' samples are binary32 values, so their GTX files
hold them exactly; the centimetre samples of the other two are not binary32
values.

Each case is evaluated with five pipeline steps. The inverse step evaluates
the grid at the coordinates as given: at zero height it gives 0 - N, from
which N is recovered exactly unless it is -0, and at HEIGHT_M it gives
HEIGHT_M - N. The forward step refuses a latitude more than 1e-12 rad beyond
a pole or a longitude beyond 10 rad, and reduces the longitude with adjlon
before the lookup: at zero height it gives 0 + N, at HEIGHT_M it gives
HEIGHT_M + N, and at -HEIGHT_M it gives -(HEIGHT_M - N), recorded negated.
For a longitude beyond 10 rad, the forward step is evaluated at the longitude
PROJ's own adjlon returns, which the forward step's adjlon returns unchanged,
and that longitude is recorded.

Cases cover interior points, nodes, poles, the antimeridian, longitudes beyond
a turn, the eastern edge of grids whose western edge is 0 degrees, zero-filled
cells of the DAC sample, latitudes beyond the poles and NaN coordinates. The
regional grid's cases cover its interior and edges in both longitude
conventions, longitudes a turn away and longitudes outside it.
"""

import ctypes
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory

from generate_proj_egm96_930_oracle import (
    DEG_TO_RAD,
    LIBRARY_BUILD,
    PROJ_OFF_SHA256,
    bits_hex,
    check_library,
    load_proj,
    proj_heights,
    undulation_from_inverse,
)


HEIGHT_M = 250.0
NAN = float("nan")
TIMBUKTU = (16.0 + 46.0 / 60.0 + 33.0 / 3600.0, -(3.0 + 34.0 / 3600.0))

# (label, latitude degrees, longitude degrees)
CASES = [
    ("San Francisco", 37.7749, -122.4194),
    ("interior", 37.0, -122.0),
    ("interior", 37.5, -122.5),
    ("Timbuktu", *TIMBUKTU),
    ("interior", 45.625, 12.375),
    ("interior", 0.125, -179.875),
    ("interior", -33.8688, 151.2093),
    ("interior", -45.3, -70.2),
    ("interior", 64.1, -21.9),
    ("node", 0.0, 0.0),
    ("node", 0.0, 80.0),
    ("node", 60.0, -30.0),
    ("south pole node", -90.0, 0.0),
    ("north pole node", 90.0, 0.0),
    ("north pole", 90.0, 45.5),
    ("north pole", 90.0, -180.0),
    ("north pole", 90.0, 10.0),
    ("south pole", -90.0, 180.0),
    ("south pole", -90.0, 123.625),
    ("south pole", -90.0, 10.0),
    ("polar row", 89.875, 45.0),
    ("polar row", -89.875, 123.625),
    ("polar row", 89.999, -0.001),
    ("antimeridian", 0.0, 180.0),
    ("antimeridian", 0.0, -180.0),
    ("antimeridian", 0.125, 180.0),
    ("antimeridian", 0.125, -180.0),
    ("antimeridian", -10.5, 179.99),
    ("antimeridian", -10.5, -179.99),
    ("beyond the antimeridian", -10.5, 180.000001),
    ("beyond the antimeridian", -10.5, -180.000001),
    ("beyond the antimeridian", -45.0, 187.35),
    ("beyond a turn", 0.0, 540.0),
    ("beyond a turn", 0.0, -540.0),
    ("beyond a turn", 30.3, 719.3),
    ("beyond a turn", 30.3, -359.3),
    ("between the last column and 360", 12.5, 359.5),
    ("full turn", 12.5, 360.0),
    ("west of 0", 12.5, -0.5),
    ("west of 0", 12.5, -1.0e-9),
    ("eastern column", 30.3, 359.0),
    ("eastern cell", 30.3, 359.75),
    ("eastern cell", 30.3, 359.9999),
    ("partly zero-filled cell", 0.125, 0.375),
    ("partly zero-filled cell", -0.125, 0.125),
    ("zero-filled cell", 10.1, 10.1),
    ("beyond the north pole", 90.5, 10.0),
    ("beyond the south pole", -91.0, 10.0),
    ("NaN latitude", NAN, 10.0),
    ("NaN longitude", 10.0, NAN),
]


# (label, latitude degrees, longitude degrees) on the regional grid
REGIONAL_WEST, REGIONAL_SOUTH, REGIONAL_ROWS, REGIONAL_COLS = 170.0, -20.0, 11, 21
REGIONAL_CASES = [
    ("interior", -15.3, 175.7),
    ("interior east of 180", -15.3, 185.3),
    ("interior east of 180", -15.3, -174.7),
    ("antimeridian", -15.3, 180.0),
    ("antimeridian", -15.3, -180.0),
    ("southwest node", -20.0, 170.0),
    ("northeast node", -10.0, 190.0),
    ("northeast node", -10.0, -170.0),
    ("eastern cell", -12.5, 189.5),
    ("eastern cell", -12.5, -170.5),
    ("a turn east", -12.5, 545.3),
    ("a turn west", -12.5, -184.3),
    ("two turns west", -12.5, -534.7),
    ("two turns east", -12.5, 905.3),
    ("outside", -12.5, 0.0),
    ("outside", -12.5, -169.0),
    ("outside", -12.5, 169.0),
]


def regional_values() -> list[float]:
    return [
        ((row * 37 + col * 11) % 97) * 0.25 - 12.0
        for row in range(REGIONAL_ROWS)
        for col in range(REGIONAL_COLS)
    ]


def builtin_values(source: str) -> list[float]:
    block = re.search(r"const BUILTIN_VALUES_M: \[f64; [^\]]+\] = \[(.*?)\n\];", source, re.S)
    body = re.sub(r"//[^\n]*", "", block.group(1))
    values = [float(token) for token in body.replace("\n", " ").split(",") if token.strip()]
    assert len(values) == 7 * 13
    return values


def sparse_dac_nodes(source: str) -> list[tuple[float, float, int]]:
    block = re.search(r"const SPARSE_EGM96_DAC_NODES_CM: &\[\(f64, f64, i16\)\] = &\[(.*?)\];", source, re.S)
    nodes = [
        (float(lat), float(lon), int(cm))
        for lat, lon, cm in re.findall(r"\(\s*(-?[\d.]+),\s*(-?[\d.]+),\s*(-?\d+)\)", block.group(1))
    ]
    assert nodes
    return nodes


def gtx_bytes(south, west, dlat, dlon, rows, cols, samples):
    assert len(samples) == rows * cols
    header = struct.pack(">ddddii", south, west, dlat, dlon, rows, cols)
    return header + struct.pack(f">{len(samples)}f", *samples)


def binary32_exact(samples) -> bool:
    return all(struct.unpack(">f", struct.pack(">f", value))[0] == value for value in samples)


def adjlon(lib, longitude: float) -> float:
    function = lib._Z6adjlond
    function.argtypes = [ctypes.c_double]
    function.restype = ctypes.c_double
    return function(longitude)


def evaluate(lib, gtx_path: Path, case_list):
    radians = [(lon * DEG_TO_RAD, lat * DEG_TO_RAD) for _, lat, lon in case_list]
    forward_radians = [
        (adjlon(lib, lon) if abs(lon) > 10.0 else lon, lat) for lon, lat in radians
    ]
    undulation = proj_heights(lib, gtx_path, radians, 0.0, inverse=True)
    orthometric = proj_heights(lib, gtx_path, radians, HEIGHT_M, inverse=True)
    forward_undulation = proj_heights(lib, gtx_path, forward_radians, 0.0, inverse=False)
    ellipsoidal = proj_heights(lib, gtx_path, forward_radians, HEIGHT_M, inverse=False)
    forward_orthometric = proj_heights(lib, gtx_path, forward_radians, -HEIGHT_M, inverse=False)
    cases = []
    for (label, lat, lon), (lon_rad, _), (forward_lon, _), inverse0, inverse_h, fwd0, fwd_h, fwd_neg in zip(
        case_list,
        radians,
        forward_radians,
        undulation,
        orthometric,
        forward_undulation,
        ellipsoidal,
        forward_orthometric,
        strict=True,
    ):
        case = {"label": label, "lat_bits": bits_hex(lat), "lon_bits": bits_hex(lon)}
        (z0, errno0), (zo, errno_o) = inverse0, inverse_h
        if math.isfinite(z0) and errno0 == 0:
            assert math.isfinite(zo) and errno_o == 0
            case["undulation_bits"] = bits_hex(undulation_from_inverse(z0))
            case["orthometric_bits"] = bits_hex(zo)
        else:
            case["refused"] = {"proj_errno": errno0, "z_bits": bits_hex(z0)}
        (zf0, errno_f0), (zfh, errno_fh), (zfn, errno_fn) = fwd0, fwd_h, fwd_neg
        if math.isfinite(zf0) and errno_f0 == 0:
            assert math.isfinite(zfh) and errno_fh == 0
            assert math.isfinite(zfn) and errno_fn == 0
            if forward_lon != lon_rad:
                case["forward_lon_rad_bits"] = bits_hex(forward_lon)
            case["forward_undulation_bits"] = bits_hex(zf0)
            case["ellipsoidal_bits"] = bits_hex(zfh)
            case["forward_orthometric_bits"] = bits_hex(-zfn)
        else:
            case["forward_refused"] = {"proj_errno": errno_f0, "z_bits": bits_hex(zf0)}
        cases.append(case)
    return cases


def main():
    library = check_library(Path(sys.argv[1]), PROJ_OFF_SHA256)
    proj = load_proj(library)
    directory = Path(__file__).resolve().parent
    crate = directory.parents[2]
    geoid_source = (crate / "src" / "geoid.rs").read_text()

    embedded_source = (crate / "src" / "egm96_geoid_1deg.bin").read_bytes()
    embedded = [cm / 100.0 for cm in struct.unpack(f">{181 * 360}h", embedded_source)]

    coarse = builtin_values(geoid_source)
    regional = regional_values()

    nodes = sparse_dac_nodes(geoid_source)
    dac = [0.0] * (721 * 1440)
    for lat, lon_east, cm in nodes:
        row = round((lat + 90.0) / 0.25)
        col = round((lon_east % 360.0) / 0.25)
        dac[row * 1440 + col] = cm / 100.0

    grids = {
        "egm96_1deg": {
            "description": "embedded EGM96 1-degree grid",
            "source": "src/egm96_geoid_1deg.bin",
            "source_sha256": hashlib.sha256(embedded_source).hexdigest(),
            "gtx": gtx_bytes(-90.0, 0.0, 1.0, 1.0, 181, 360, embedded),
            "samples": embedded,
        },
        "coarse_30deg": {
            "description": "coarse 30-degree built-in grid",
            "source": "BUILTIN_VALUES_M in src/geoid.rs",
            "samples_m": coarse,
            "gtx": gtx_bytes(-90.0, -180.0, 30.0, 30.0, 7, 13, coarse),
            "samples": coarse,
        },
        "egm96_dac_sample": {
            "description": "WW15MGH.DAC sample, zero outside the listed nodes",
            "source": "SPARSE_EGM96_DAC_NODES_CM in src/geoid.rs",
            "nodes_cm": [[lat, lon, cm] for lat, lon, cm in nodes],
            "gtx": gtx_bytes(-90.0, 0.0, 0.25, 0.25, 721, 1440, dac),
            "samples": dac,
        },
        "regional_antimeridian": {
            "description": "1-degree regional grid from 170 to 190 degrees east",
            "source": "((row * 37 + col * 11) % 97) * 0.25 - 12.0 metres",
            "origin_deg": [REGIONAL_SOUTH, REGIONAL_WEST],
            "spacing_deg": 1.0,
            "dimensions": [REGIONAL_ROWS, REGIONAL_COLS],
            "gtx": gtx_bytes(
                REGIONAL_SOUTH, REGIONAL_WEST, 1.0, 1.0, REGIONAL_ROWS, REGIONAL_COLS, regional
            ),
            "samples": regional,
            "case_list": REGIONAL_CASES,
        },
    }

    output_grids = {}
    with TemporaryDirectory() as tmp:
        for name, grid in grids.items():
            path = Path(tmp) / f"{name}.gtx"
            path.write_bytes(grid.pop("gtx"))
            samples = grid.pop("samples")
            case_list = grid.pop("case_list", CASES)
            output_grids[name] = {
                **grid,
                "gtx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "samples_exact_in_binary32": binary32_exact(samples),
                "cases": evaluate(proj, path, case_list),
            }

    output = {
        "provenance": {
            "reference": "PROJ 9.3.0 vgridshift",
            "library_sha256": PROJ_OFF_SHA256,
            "library_build": LIBRARY_BUILD,
            "fp_flags": ["-ffp-contract=off"],
            "height_m": HEIGHT_M,
        },
        "grids": output_grids,
    }
    (directory / "proj_geoid_grids.json").write_text(json.dumps(output, indent=2) + "\n")
    for name, grid in output_grids.items():
        refused = sum("refused" in case for case in grid["cases"])
        print(f"{name}: {len(grid['cases'])} cases, {refused} refused, exact={grid['samples_exact_in_binary32']}")


if __name__ == "__main__":
    main()
