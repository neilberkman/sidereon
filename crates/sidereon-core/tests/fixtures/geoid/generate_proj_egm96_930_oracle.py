#!/usr/bin/env python3
"""Generate the dense PROJ 9.3.0 EGM96 bit oracle used by geoid.rs tests.

usage: generate_proj_egm96_930_oracle.py --proj-lib LIBPROJ_OFF
           --proj-lib-on LIBPROJ_ON --gtx egm96_15.gtx --output BIN

Both libraries come from build_proj_930.sh, which builds PROJ 9.3.0 and
SQLite 3.49.1 from the release tarballs whose SHA-256 digests it checks:
LIBPROJ_OFF with FP_CONTRACT=off and LIBPROJ_ON with FP_CONTRACT=on. Each
library digest is checked before any value is generated, as is the digest of
OSGeo's egm96_15.gtx
(https://download.osgeo.org/proj/vdatum/egm96_15/egm96_15.gtx).

Every point is evaluated by both libraries through an inverse vgridshift
pipeline step. The -ffp-contract=off values are the
ProjVgridshiftArithmetic::SeparateMultiplyAdd oracle and the -ffp-contract=on
values are the FusedMultiplyAdd oracle. With -ffp-contract=on GCC also fuses
the grid extent expressions in the GTX reader, but every extent of egm96_15.gtx
is exact in binary64 either way.

BIN layout, big-endian: the magic b"SIDGE932", the node count and point count
as u32, then (u32 node index, binary32 GTX sample) per node, then
(longitude bits, latitude bits, -ffp-contract=off bits, -ffp-contract=on bits)
as u64 per point. BIN with a .json suffix records the provenance.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path


MAGIC = b"SIDGE932"
DEG_TO_RAD = 0.017453292519943296
PJ_FWD = 1
PJ_INV = -1

PROJ_SOURCE_SHA256 = "91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d"
SQLITE_SOURCE_SHA256 = "106642d8ccb36c5f7323b64e4152e9b719f7c0215acf5bfeac3d5e7f97b59254"
PROJ_OFF_SHA256 = "24300b27fc418666cab9cb4fafc44162b305c00543ad2781b83f938856d4d96e"
PROJ_ON_SHA256 = "aa72995a34d822277ef5088bcf2ece359018cee7e5dc1c0ae4106beda2d73084"
EGM96_GTX_SHA256 = "c02a6eb70a7a78efebe5adf3ade626eb75390e170bb8b3f36136a2c28f5326a0"

LIBRARY_BUILD = {
    "script": "build_proj_930.sh",
    "proj_source": "proj-9.3.0.tar.gz",
    "proj_source_sha256": PROJ_SOURCE_SHA256,
    "sqlite_source": "sqlite-autoconf-3490100.tar.gz",
    "sqlite_source_sha256": SQLITE_SOURCE_SHA256,
    "cmake_build_type": "Release",
    "compiler": "GCC 16.2.1, AArch64 Linux",
}


class PjInfo(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_int),
        ("minor", ctypes.c_int),
        ("patch", ctypes.c_int),
        ("release", ctypes.c_char_p),
        ("version", ctypes.c_char_p),
        ("searchpath", ctypes.c_char_p),
        ("paths", ctypes.POINTER(ctypes.c_char_p)),
        ("path_count", ctypes.c_size_t),
    ]


class PjXyzt(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("x", "y", "z", "t")]


class PjCoord(ctypes.Union):
    _fields_ = [("v", ctypes.c_double * 4), ("xyzt", PjXyzt)]


def bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def bits_hex(value: float) -> str:
    return f"{bits(value):016x}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_library(path: Path, expected: str) -> Path:
    path = path.resolve(strict=True)
    digest = sha256(path.read_bytes())
    if digest != expected:
        raise RuntimeError(f"PROJ library {path} SHA-256 {digest} does not match {expected}")
    return path


def dense_points() -> list[tuple[float, float]]:
    points = [
        (-180.0, -90.0),
        (180.0, -90.0),
        (-180.0, 90.0),
        (180.0, 90.0),
        (-540.0, 0.0),
        (540.0, 0.0),
        (-180.000001, -10.5),
        (180.000001, -10.5),
        (0.0, 0.0),
        (-122.4194, 37.7749),
    ]
    for lat_i in range(81):
        lat_deg = -89.999 + lat_i * (179.998 / 80.0)
        for lon_i in range(161):
            lon_deg = -179.999 + lon_i * (359.998 / 160.0)
            points.append((lon_deg, lat_deg))
    return [(lon * DEG_TO_RAD, lat * DEG_TO_RAD) for lon, lat in points]


def load_proj(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.proj_info.restype = PjInfo
    info = lib.proj_info()
    version = (info.major, info.minor, info.patch)
    if version != (9, 3, 0):
        raise RuntimeError(f"oracle requires PROJ 9.3.0, loaded {version}")
    lib.proj_context_create.restype = ctypes.c_void_p
    lib.proj_context_destroy.argtypes = [ctypes.c_void_p]
    lib.proj_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.proj_create.restype = ctypes.c_void_p
    lib.proj_destroy.argtypes = [ctypes.c_void_p]
    lib.proj_errno.argtypes = [ctypes.c_void_p]
    lib.proj_errno.restype = ctypes.c_int
    lib.proj_errno_reset.argtypes = [ctypes.c_void_p]
    lib.proj_errno_reset.restype = ctypes.c_int
    lib.proj_coord.argtypes = [ctypes.c_double] * 4
    lib.proj_coord.restype = PjCoord
    lib.proj_trans.argtypes = [ctypes.c_void_p, ctypes.c_int, PjCoord]
    lib.proj_trans.restype = PjCoord
    return lib


def proj_heights(
    lib: ctypes.CDLL,
    gtx_path: Path,
    points: list[tuple[float, float]],
    height: float,
    inverse: bool,
) -> list[tuple[float, int]]:
    """Output height and PROJ error number of one vgridshift step per point.

    The inverse step returns height - N and the forward step height + N. The
    forward step first refuses a latitude more than 1e-12 rad beyond a pole or
    a longitude beyond 10 rad and reduces the longitude with adjlon; the
    inverse step evaluates the grid at the coordinates as given.
    """
    context = lib.proj_context_create()
    step = "+inv " if inverse else ""
    definition = (
        f"+proj=pipeline +step {step}+proj=vgridshift "
        f"+grids={gtx_path.resolve()} +multiplier=1"
    ).encode()
    pipeline = lib.proj_create(context, definition)
    if not pipeline:
        raise RuntimeError("PROJ could not create the vgridshift pipeline")
    try:
        results = []
        for lon_rad, lat_rad in points:
            lib.proj_errno_reset(pipeline)
            coordinate = lib.proj_coord(lon_rad, lat_rad, height, 0.0)
            output = lib.proj_trans(pipeline, PJ_FWD, coordinate)
            results.append((output.v[2], lib.proj_errno(pipeline)))
        return results
    finally:
        lib.proj_destroy(pipeline)
        lib.proj_context_destroy(context)


def undulation_from_inverse(z: float) -> float:
    """N from the inverse step's output 0 - N at zero height.

    0 - (0 - N) is N for every N but -0, whose sign 0 - N does not keep.
    """
    return 0.0 - z


def proj_values(lib: ctypes.CDLL, gtx_path: Path, points: list[tuple[float, float]]) -> list[float]:
    """Undulation N per point from the inverse step at zero height."""
    return [
        undulation_from_inverse(z)
        for z, _ in proj_heights(lib, gtx_path, points, 0.0, inverse=True)
    ]


def required_nodes(gtx: bytes, points: list[tuple[float, float]]) -> dict[int, bytes]:
    south, west, res_y, res_x, height, width = struct.unpack(">ddddii", gtx[:40])
    west_rad = west * DEG_TO_RAD
    south_rad = south * DEG_TO_RAD
    res_x_rad = res_x * DEG_TO_RAD
    res_y_rad = res_y * DEG_TO_RAD
    east_rad = (west + res_x * (width - 1)) * DEG_TO_RAD
    inv_res_x = 1.0 / res_x_rad
    inv_res_y = 1.0 / res_y_rad
    full_world = east_rad - west_rad + res_x_rad >= 2.0 * math.pi - 1.0e-10
    nodes: dict[int, bytes] = {}
    for lon_rad, lat_rad in points:
        grid_x = (lon_rad - west_rad) * inv_res_x
        if lon_rad < west_rad or lon_rad > east_rad:
            if full_world:
                grid_x = math.fmod(
                    math.fmod(grid_x + width, width) + width,
                    width,
                )
            elif lon_rad < west_rad:
                grid_x = (lon_rad + 2.0 * math.pi - west_rad) * inv_res_x
            else:
                grid_x = (lon_rad - 2.0 * math.pi - west_rad) * inv_res_x
        grid_y = (lat_rad - south_rad) * inv_res_y
        ix = math.floor(grid_x)
        iy = math.floor(grid_y)
        ix2 = 0 if ix + 1 >= width and full_world else min(ix + 1, width - 1)
        iy2 = min(iy + 1, height - 1)
        for row, col in ((iy, ix), (iy, ix2), (iy2, ix), (iy2, ix2)):
            index = row * width + col
            offset = 40 + index * 4
            nodes[index] = gtx[offset : offset + 4]
    return nodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proj-lib", required=True, type=Path)
    parser.add_argument("--proj-lib-on", required=True, type=Path)
    parser.add_argument("--gtx", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    gtx = args.gtx.read_bytes()
    if len(gtx) != 40 + 721 * 1440 * 4:
        raise RuntimeError("unexpected egm96_15.gtx byte length")
    digest = sha256(gtx)
    if digest != EGM96_GTX_SHA256:
        raise RuntimeError(f"unexpected egm96_15.gtx SHA-256: {digest}")

    separate_lib = load_proj(check_library(args.proj_lib, PROJ_OFF_SHA256))
    fused_lib = load_proj(check_library(args.proj_lib_on, PROJ_ON_SHA256))
    points = dense_points()
    separate = proj_values(separate_lib, args.gtx, points)
    fused = proj_values(fused_lib, args.gtx, points)
    if not all(map(math.isfinite, separate + fused)):
        raise RuntimeError("PROJ refused a dense oracle point")
    differing = sum(bits(a) != bits(b) for a, b in zip(separate, fused, strict=True))
    nodes = required_nodes(gtx, points)

    payload = bytearray(MAGIC)
    payload.extend(struct.pack(">II", len(nodes), len(points)))
    for index, sample in sorted(nodes.items()):
        payload.extend(struct.pack(">I", index))
        payload.extend(sample)
    for (lon_rad, lat_rad), a, b in zip(points, separate, fused, strict=True):
        payload.extend(struct.pack(">QQQQ", bits(lon_rad), bits(lat_rad), bits(a), bits(b)))
    args.output.write_bytes(payload)

    provenance = {
        "reference": "PROJ 9.3.0 vgridshift, inverse step",
        "grid": "egm96_15.gtx",
        "grid_url": "https://download.osgeo.org/proj/vdatum/egm96_15/egm96_15.gtx",
        "grid_sha256": digest,
        "library_build": LIBRARY_BUILD,
        "separate_multiply_add": {
            "fp_flags": ["-ffp-contract=off"],
            "library_sha256": PROJ_OFF_SHA256,
        },
        "fused_multiply_add": {
            "fp_flags": ["-ffp-contract=on"],
            "library_sha256": PROJ_ON_SHA256,
        },
        "fixture": args.output.name,
        "fixture_sha256": sha256(bytes(payload)),
        "nodes": len(nodes),
        "points": len(points),
        "points_where_builds_differ": differing,
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"wrote {args.output}: {len(points)} points, {len(nodes)} nodes, "
        f"{len(payload)} bytes; the two builds differ at {differing} points"
    )


if __name__ == "__main__":
    main()
