#!/usr/bin/env python3
"""Cut small real agency geoid grid windows and generate pinned reference oracles.

Usage:
    PROJ_NETWORK=OFF generate_regional_geoid_fixtures.py \
        --sources-dir DIR \
        --intg-src-dir DIR \
        --proj-lib PATH \
        --output-dir DIR

The script checks the SHA-256 digest of every upstream agency file under
`--sources-dir`, verifies the pinned PROJ 9.3.0 `-ffp-contract=off` shared
library (`--proj-lib`, version 9.3.0, SHA-256, and ELF `.GCC.command.line`
compiler switches with `PROJ_NETWORK=OFF`), verifies the SHA-256 digest of
every NOAA `INTG` v3.4 C source and header file under `--intg-src-dir`, cuts
small regional windows, and evaluates:

1. PROJ 9.3.0 `vgridshift` (`-ffp-contract=off -fno-fast-math`,
   `PROJ_NETWORK=OFF`), matching `ProjVgridshiftArithmetic::SeparateMultiplyAdd`
   and `GeoidInterpolation::Bilinear` bit for bit;
2. High-precision (50-digit `mpmath`) nine-point biquadratic interpolation of
   the NOAA Technical Memorandum NOS NGS 84 Section 2 equations with derived
   binary64 rounding bounds, cross-checked against the published legacy
   `real*4` Fortran listing (`biquad.f` / `qterp.f`) compiled with
   `gfortran -O2 -ffp-contract=off` and its derived binary32 rounding bound;
3. NOAA NGS `INTG` v3.4 (`interg.c`, `spline6.c`, `spline4.c`, `bilin.c`,
   `spline.c`, `initsp.c`) compiled with `cc -O2 -ffp-contract=off`.

All window files and `regional_geoid_oracles.json` are written to `--output-dir`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import tempfile
from pathlib import Path

import mpmath as mp

DEG_TO_RAD = 0.017453292519943296
PJ_FWD = 1
GTX_NODATA_F32 = struct.unpack(">f", struct.pack(">f", -88.8888))[0]

PROJ_VERSION = "9.3.0"
# libproj.so.25.9.3.0 built on aarch64 Linux with GCC 16.2.1
# (-O3 -ffp-contract=off -fno-fast-math -frecord-gcc-switches).
PROJ_LIBRARY_SHA256 = "a9d08b8b8fc7f728a55efdab2b605133b55dfa58536e33af440f3a2159651a47"
PROJ_COMPILER_FLAGS = ("-ffp-contract=off", "-fno-fast-math")
UNSAFE_SWITCHES = (
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-freciprocal-math",
    "-ffp-contract=fast",
    "-ffp-contract=on",
)

MPMATH_DPS = 50
U64 = 2.0**-53
U32 = 2.0**-24

UPSTREAM_SOURCES = {
    "g2018p0_le.bin": {
        "url": "https://geodesy.noaa.gov/PC_PROD/GEOID18/Format_pc/g2018p0.bin",
        "date": "2019-11-25",
        "license": "U.S. Government Public Domain (17 U.S.C. 105)",
        "sha256": "2c5237a442837890435a6bf381a32ee450f9a15c02076d967dc0bc3be8551919",
    },
    "g2018p0_be.bin": {
        "url": "https://geodesy.noaa.gov/PC_PROD/GEOID18/Format_unix/g2018p0.bin",
        "date": "2019-11-25",
        "license": "U.S. Government Public Domain (17 U.S.C. 105)",
        "sha256": "e9c5b82348bedd1e3aecf9887e830e6da92f8452cdd42848ff0cb98efee39362",
    },
    "g2012ba1_le.bin": {
        "url": "https://geodesy.noaa.gov/PC_PROD/GEOID12B/Format_pc/g2012ba1.bin",
        "date": "2014-11-03",
        "license": "U.S. Government Public Domain (17 U.S.C. 105)",
        "sha256": "c2b428970ce98c73e1a7ac7b763f4c51fccd4811f219c319f47bf7ae2b616455",
    },
    "g2018p0.gtx": {
        "url": "https://raw.githubusercontent.com/OSGeo/proj-datumgrid/master/north-america/g2018p0.gtx",
        "date": "2019-11-25",
        "license": "U.S. Government Public Domain (17 U.S.C. 105)",
        "sha256": "cb27d5b4bebb250dd32d57c323ae661312f1e024194bb66d54d92dce3bf2c554",
    },
    "usa_geoid2012/g2012a_alaska.gtx": {
        "url": "https://download.osgeo.org/proj/vdatum/usa_geoid2012b.zip (usa_geoid2012/g2012a_alaska.gtx)",
        "date": "2012-11-27",
        "license": "U.S. Government Public Domain (17 U.S.C. 105)",
        "sha256": "909daf2ea2565d750a7ee711de8da5ef3be21ccf44534ea3d5fef9b84b66889b",
    },
    "RAF18.gtx": {
        "url": "https://raw.githubusercontent.com/OSGeo/proj-datumgrid/master/europe/RAF18.gtx",
        "date": "2019-01-21",
        "license": "Etalab Licence Ouverte v2.0 (IGN France)",
        "sha256": "9d92e13da29246fdc2a4d14c75f149042a705b39b2b3d9b1466ca7253beb2f17",
    },
    "HT2_2010v70.gtx": {
        "url": "https://raw.githubusercontent.com/OSGeo/proj-datumgrid/master/north-america/HT2_2010v70.gtx",
        "date": "2018-10-16",
        "license": "Open Government Licence - Canada (Natural Resources Canada)",
        "sha256": "4b5f68ec0fac630783f7869960bf0176f7cf2c986c6f3f6bd900eea373aa4061",
    },
    "Colorado_2020_ColFFTWG2020_gravQ_20200908.isg": {
        "url": "https://www.isgeoid.polimi.it/Geoid/America/USA/public/Colorado_2020_ColFFTWG2020_gravQ_20200908.isg",
        "date": "2020-09-08",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "sha256": "f69eeebb1355dac79c509753b8a9ec051c0381c39674d2289365693ed8008343",
    },
    "Colombia_2023_QGeoidCOL2023_gravQ_20260622.isg": {
        "url": "https://www.isgeoid.polimi.it/Geoid/America/Colombia/public/Colombia_2023_QGeoidCOL2023_gravQ_20260622.isg",
        "date": "2026-06-22",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "sha256": "d9ce47d0280ec0a89726e284125c6e6ef5a6ab4603ad3549e640ef9529fc6b5b",
    },
}

INTG_V34_ARCHIVE_SHA256 = "7593d2355f3cfff96fcb1f618601fcfcaccfae5290e5f0e388cc703a6ec3e29d"

# Exact SHA-256 digests of the NOAA NGS INTG v3.4 C source and header files
# compiled by `build_intg_executable`.
INTG_V34_COMPILED_C_FILES = (
    "getheaders.c",
    "interg.c",
    "spline6.c",
    "spline4.c",
    "spline.c",
    "initsp.c",
    "bilin.c",
    "flip_endian_d.c",
    "flip_endian_f.c",
    "flip_endian_l.c",
)

INTG_V34_SOURCE_SHA256 = {
    "grid_header.h": "25b4d6ffbf7600bfd91107abe97338b1d5b80db9139f02252657a3bbd94342a6",
    "getheaders.h": "72062c0d681e958a47df11c17a99d81cf85a7f2289471b0baf0474c7b0cabf48",
    "interg.h": "90111b47111b0f5eb3e827bfa06fc8d7b062bc7ae98e0a5a3480b54512351d8b",
    "bilin.h": "1b6029c106995f9f09d72bc68c0a48891acbeffa26c3adb46d51bfd4a532d25a",
    "initsp.h": "c97c2e570ab93932e83ca1f231d5ba4f2c318587948e8d6823dd05fff902723f",
    "spline.h": "20de3ed4ff87ff19a017596e69a636dc6801bb496fc30e06990582927a7a0139",
    "spline4.h": "b8a3c1c518c7f4e45c3248c32450ebda30fff458ae8d66068cd4b94e0f7ba8df",
    "spline6.h": "899b6da438486f0b0322cabbb9d596ba5294a4053a349e6b1e64331272b7ca7e",
    "flip_endian_d.h": "768de7298ac92b08c00c2704be913d0b7a8036811bfbe7d93bf26de1dc74db45",
    "flip_endian_f.h": "76fb956ee72557d1c0aba19d4f33be72085f404eced122605769cfcfbfe56abf",
    "flip_endian_l.h": "0f147a3a3c6a61abead5c9e1a9550ccb7d252e13f21fd290a12626a78b0ebafb",
    "myconst.h": "95a4299f73a598bcfb868a2be92eec215ccf883729a9a1741822f65f0247840e",
    "getheaders.c": "d96c4d4fc06ee11dff5d2cbffa1892cba99635e867cac3773eec9659cc2c11ed",
    "interg.c": "b8ad79b3ba090c531839b97ce0c55fa3f81a4cc76ec4db4547727fca57de5b22",
    "spline6.c": "d1be62ec1428ab6d2572ccf4ffe6d49559a558446d36f98cbde18e932a255147",
    "spline4.c": "70b76f6e7cac5ed532a78c57a93ec7eac95f04e801a779eb09b50d3dddd7eb0c",
    "spline.c": "2ff6521761ec3797072a7cc2515406959c8e517a2794231ca72a8460af9a3345",
    "initsp.c": "9d53dc1819fa72ed15b0a49f7c3f549d18b7491bed151d17f4f2e78b50272497",
    "bilin.c": "fdd3e5d6ce3cdea1d2e74f25ed4248df1144b6e78a08ffc467b63097ca2a35a5",
    "flip_endian_d.c": "bee32b2f87f81787c7af1c05559a8102d7ed2c24b6bf760829280e61ff1817ef",
    "flip_endian_f.c": "bb5642dfba566e1019770e1ed64f382bbee445f3315f93ac897ad8d3f2b8e1fd",
    "flip_endian_l.c": "bb9cfdfd524ace779d4f15d82a51b8db6e18373fbb6f8d6c98889a83c93b4858",
}


class EnvironmentMismatch(RuntimeError):
    """Raised when the reference library or environment does not match the pinned build."""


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


class PjCoord(ctypes.Union):
    _fields_ = [("v", ctypes.c_double * 4)]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def bits_hex(value: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def recorded_switches(path: Path) -> list[str]:
    """Strings of the ELF section that -frecord-gcc-switches writes."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise EnvironmentMismatch(f"{path} is not a 64-bit little-endian ELF file")
    (section_offset,) = struct.unpack_from("<Q", data, 0x28)
    entry_size, count, names_index = struct.unpack_from("<HHH", data, 0x3A)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)
        for index in range(count)
    ]
    names = sections[names_index][4]
    for name, _, _, _, offset, size, *_ in sections:
        start = names + name
        if data[start : data.index(b"\0", start)] == b".GCC.command.line":
            return [part.decode() for part in data[offset : offset + size].split(b"\0") if part]
    raise EnvironmentMismatch(f"{path} records no compiler switches")


def validate_proj_switches(path: Path) -> list[str]:
    switches = recorded_switches(path)
    if not switches:
        raise EnvironmentMismatch(f"{path.name} records no compiler switches")
    for line in switches:
        options = line.split()
        missing = [flag for flag in PROJ_COMPILER_FLAGS if flag not in options]
        unsafe = [flag for flag in UNSAFE_SWITCHES if flag in options]
        if missing or unsafe:
            raise EnvironmentMismatch(
                f"{path.name} has an object compiled without {missing} or with {unsafe}: {line}"
            )
    return switches


def verify_and_load_proj(path: Path) -> tuple[ctypes.CDLL, dict]:
    """Verify PROJ_NETWORK=OFF, SHA-256, ELF switches, and runtime version 9.3.0."""
    if os.environ.get("PROJ_NETWORK") != "OFF":
        raise EnvironmentMismatch("PROJ_NETWORK must be OFF")
    resolved = path.resolve(strict=True)
    digest = sha256_file(resolved)
    if digest != PROJ_LIBRARY_SHA256:
        raise EnvironmentMismatch(
            f"{resolved.name} SHA-256 is {digest}, the pinned PROJ {PROJ_VERSION} build is {PROJ_LIBRARY_SHA256}"
        )
    switches = validate_proj_switches(resolved)

    lib = ctypes.CDLL(str(resolved))
    lib.proj_info.restype = PjInfo
    info = lib.proj_info()
    runtime_version = f"{info.major}.{info.minor}.{info.patch}"
    if runtime_version != PROJ_VERSION:
        raise EnvironmentMismatch(
            f"PROJ {PROJ_VERSION} is required, found PROJ {runtime_version}"
        )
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

    provenance = {
        "version": runtime_version,
        "file": resolved.name,
        "library_sha256": digest,
        "runtime_version": runtime_version,
        "compiler_flags": " ".join(PROJ_COMPILER_FLAGS),
        "recorded_switches": switches,
        "proj_env": "PROJ_NETWORK=OFF",
        "fp_contraction": "off",
    }
    return lib, provenance


def load_verified_source(sources_dir: Path, rel_path: str) -> bytes:
    raw = (sources_dir / rel_path).read_bytes()
    digest = sha256_bytes(raw)
    expected = UPSTREAM_SOURCES[rel_path]["sha256"]
    if digest != expected:
        raise RuntimeError(f"{rel_path}: SHA-256 {digest} != expected {expected}")
    return raw


def verify_intg_sources(intg_src_dir: Path) -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, expected in INTG_V34_SOURCE_SHA256.items():
        path = intg_src_dir / name
        if not path.is_file():
            raise EnvironmentMismatch(f"missing NOAA INTG v3.4 source file: {path}")
        digest = sha256_file(path)
        if digest != expected:
            raise EnvironmentMismatch(
                f"NOAA INTG v3.4 source {name} SHA-256 is {digest}, expected {expected}"
            )
        verified[name] = digest
    return verified


def cut_ngs_bin(raw: bytes, endian: str, r0: int, c0: int, nr: int, nc: int) -> bytes:
    glamn, glomn, dgla, dglo, nla, nlo, ikind = struct.unpack_from(f"{endian}ddddiii", raw, 0)
    assert ikind == 1
    assert 0 <= r0 and r0 + nr <= nla
    assert 0 <= c0 and c0 + nc <= nlo
    out = bytearray(
        struct.pack(
            f"{endian}ddddiii",
            glamn + r0 * dgla,
            glomn + c0 * dglo,
            dgla,
            dglo,
            nr,
            nc,
            1,
        )
    )
    for r in range(r0, r0 + nr):
        start = 44 + (r * nlo + c0) * 4
        out.extend(raw[start : start + nc * 4])
    return bytes(out)


def cut_gtx(raw: bytes, r0: int, c0: int, nr: int, nc: int) -> bytes:
    south, west, dy, dx, nla, nlo = struct.unpack_from(">ddddii", raw, 0)
    assert 0 <= r0 and r0 + nr <= nla
    assert 0 <= c0 and c0 + nc <= nlo
    out = bytearray(
        struct.pack(">ddddii", south + r0 * dy, west + c0 * dx, dy, dx, nr, nc)
    )
    for r in range(r0, r0 + nr):
        start = 40 + (r * nlo + c0) * 4
        out.extend(raw[start : start + nc * 4])
    return bytes(out)


def cut_isg_dms_colfftwg(raw: bytes, r0_n2s: int, c0: int, nr: int, nc: int) -> bytes:
    text = raw.decode("utf-8")
    before_head, rest = text.split("begin_of_head", 1)
    _, body = rest.split("end_of_head", 1)
    _, body = body.split("\n", 1)
    rows = [line.split() for line in body.splitlines() if line.strip()]
    assert len(rows) == 46 and len(rows[0]) == 151

    def fmt_dms(total_min: int) -> str:
        sign = "-" if total_min < 0 else ""
        m_abs = abs(total_min)
        d, m = divmod(m_abs, 60)
        return f"{sign}{d}°{m:02d}'00\""

    lat_max_min = 38 * 60 - r0_n2s * 2
    lat_min_min = lat_max_min - (nr - 1) * 2
    lon_min_min = -(108 * 60 + 30) + c0 * 2
    lon_max_min = lon_min_min + (nc - 1) * 2
    lines = [
        before_head.rstrip(),
        "",
        "begin_of_head ================================================",
        "model name     : ColFFTWG2020",
        "model year     : 2020",
        "model type     : gravimetric",
        "data type      : quasi-geoid",
        "data format    : grid",
        "data units     : meters",
        "data ordering  : N-to-S, W-to-E",
        "ref ellipsoid  : GRS80",
        "ref frame      : ---",
        "height datum   : ---",
        "tide system    : zero-tide",
        "coord type     : geodetic",
        "coord units    : dms",
        "map projection : ---",
        "EPSG code      : ---",
        f"lat min        =  {fmt_dms(lat_min_min):>10}",
        f"lat max        =  {fmt_dms(lat_max_min):>10}",
        f"lon min        =  {fmt_dms(lon_min_min):>10}",
        f"lon max        =  {fmt_dms(lon_max_min):>10}",
        "delta lat      =      02'00\"",
        "delta lon      =      02'00\"",
        f"nrows          =  {nr:10d}",
        f"ncols          =  {nc:10d}",
        "nodata         =  -9999.0000",
        "creation date  =  08/09/2020",
        "ISG format     =         2.0",
        "end_of_head ==================================================",
    ]
    for r in range(r0_n2s, r0_n2s + nr):
        lines.append(" ".join(f"{tok:>10}" for tok in rows[r][c0 : c0 + nc]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def cut_isg_deg_colombia(raw: bytes, r0_n2s: int, c0: int, nr: int, nc: int) -> bytes:
    text = raw.decode("utf-8")
    before_head, rest = text.split("begin_of_head", 1)
    _, body = rest.split("end_of_head", 1)
    _, body = body.split("\n", 1)
    rows = [line.split() for line in body.splitlines() if line.strip()]
    assert len(rows) == 212 and len(rows[0]) == 152
    lat_max = 12.800000 - r0_n2s * 0.083300
    lat_min = lat_max - (nr - 1) * 0.083300
    lon_min = -79.300000 + c0 * 0.083300
    lon_max = lon_min + (nc - 1) * 0.083300
    lines = [
        before_head.rstrip(),
        "",
        "begin_of_head ================================================",
        "model name     : QGeoidCOL2023",
        "model year     : 2023",
        "model type     : gravimetric",
        "data type      : quasi-geoid",
        "data format    : grid",
        "data units     : meters",
        "data ordering  : N-to-S, W-to-E",
        "ref ellipsoid  : GRS80",
        "ref frame      : MAGNA-SIRGAS",
        "height datum   : ---",
        "tide system    : zero-tide",
        "coord type     : geodetic",
        "coord units    : deg",
        "map projection : ---",
        "EPSG code      : 4997",
        f"lat min        = {lat_min:11.6f}",
        f"lat max        = {lat_max:11.6f}",
        f"lon min        = {lon_min:11.6f}",
        f"lon max        = {lon_max:11.6f}",
        "delta lat      =    0.083300",
        "delta lon      =    0.083300",
        f"nrows          =  {nr:10d}",
        f"ncols          =  {nc:10d}",
        "nodata         =  -9999.0000",
        "creation date  =  22/06/2026",
        "ISG format     =         2.0",
        "end_of_head ==================================================",
    ]
    for r in range(r0_n2s, r0_n2s + nr):
        lines.append(" ".join(f"{tok:>10}" for tok in rows[r][c0 : c0 + nc]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def eval_proj_gtx(lib: ctypes.CDLL, gtx_path: Path, points: list[tuple[float, float]]) -> list[dict]:
    ctx = lib.proj_context_create()
    defn = f"+proj=pipeline +step +inv +proj=vgridshift +grids={gtx_path.resolve()} +multiplier=1".encode()
    pipe = lib.proj_create(ctx, defn)
    if not pipe:
        raise RuntimeError(f"PROJ failed to create pipeline for {gtx_path}")
    results = []
    try:
        for lat_deg, lon_deg in points:
            lib.proj_errno_reset(pipe)
            coord = lib.proj_coord(lon_deg * DEG_TO_RAD, lat_deg * DEG_TO_RAD, 0.0, 0.0)
            out = lib.proj_trans(pipe, PJ_FWD, coord)
            err = lib.proj_errno(pipe)
            n = 0.0 - out.v[2]
            entry = {
                "lat_deg": lat_deg,
                "lon_deg": lon_deg,
                "lat_bits": bits_hex(lat_deg),
                "lon_bits": bits_hex(lon_deg),
                "proj_errno": err,
            }
            if err == 0 and math.isfinite(n):
                entry["undulation_bits"] = bits_hex(n)
                entry["undulation_m"] = n
            results.append(entry)
    finally:
        lib.proj_destroy(pipe)
        lib.proj_context_destroy(ctx)
    return results


def eval_biquadratic_mpmath(
    bin_bytes: bytes, points: list[tuple[float, float]]
) -> list[dict]:
    """Evaluate NOS NGS 84 Section 2 nine-point biquadratic interpolation at 50-digit precision.

    Because NOAA TM NOS NGS 84 Section 4 publishes only a legacy `real*4` Fortran
    listing (`biquad.f` / `qterp.f`) and PROJ 9.3.0 has no biquadratic gridshift,
    this evaluates the mathematical Lagrange/Newton-Gregory biquadratic polynomial
    in 50-digit `mpmath` over the exact binary64 grid values and query coordinates,
    and computes first-principles rounding bounds for both binary64 (`u = 2^-53`)
    and `biquad.f`'s binary32 (`u = 2^-24`).

    Derivation of bounds on a 3x3 stencil `z[0..3][0..3]` with `M = max |z|`,
    `span = max(z) - min(z)`:
    - 1D quadratic on {0, 1, 2} has Lebesgue constant 5/4 and |q'(t)| <= 4*span,
      so 2D partial derivatives satisfy |dN/dx|, |dN/dy| <= 5*span.
    - Binary64 coordinate normalization `x = (lon - dlon*jlo - west)/dlon`
      has error `|dx_64| <= 3*u64*max(|lon|, |west| + dlon*jlo)/dlon + 2*u64`
      (and analogously for `y`); 2D `qterp` rounding adds `<= 8*u64*M + 50*u64*span`.
    - Legacy `biquad.f` casts `x, y` (in [0, 2]) to `real*4` (`|dx_32|, |dy_32| <= 2*u32`)
      and evaluates `qterp` in `real*4`, giving `<= 8*u32*M + 70*u32*span`.
    """
    glamn, glomn, dgla, dglo, nla, nlo, ikind = struct.unpack_from("<ddddiii", bin_bytes, 0)
    assert ikind == 1
    samples = struct.unpack_from(f"<{nla * nlo}f", bin_bytes, 44)

    def window_index(coord: float, origin: float, delta: float, count: int) -> int:
        # Exact NOS NGS 84 Section 4.1 quadrant selection (`int(dif / (delta / 2)) + 1`)
        rat = (coord - origin) / (delta / 2.0)
        i = int(rat) + 1
        j_1based = (i + 1) // 2 - 1 if i % 2 != 0 else i // 2
        return max(1, min(count - 2, j_1based)) - 1

    def lagrange_quad(t: mp.mpf, f0: mp.mpf, f1: mp.mpf, f2: mp.mpf) -> mp.mpf:
        l0 = (t - 1) * (t - 2) / 2
        l1 = -t * (t - 2)
        l2 = t * (t - 1) / 2
        return f0 * l0 + f1 * l1 + f2 * l2

    results = []
    with mp.workdps(MPMATH_DPS):
        mp_south = mp.mpf(glamn)
        mp_west = mp.mpf(glomn)
        mp_dlat = mp.mpf(dgla)
        mp_dlon = mp.mpf(dglo)

        for lat_deg, lon_deg in points:
            jla = window_index(lat_deg, glamn, dgla, nla)
            jlo = window_index(lon_deg, glomn, dglo, nlo)

            x = (mp.mpf(lon_deg) - mp_west) / mp_dlon - jlo
            y = (mp.mpf(lat_deg) - mp_south) / mp_dlat - jla

            stencil = [
                [float(samples[(jla + dr) * nlo + (jlo + dc)]) for dc in range(3)]
                for dr in range(3)
            ]
            row_vals = [
                lagrange_quad(x, mp.mpf(row[0]), mp.mpf(row[1]), mp.mpf(row[2]))
                for row in stencil
            ]
            exact_val = lagrange_quad(y, row_vals[0], row_vals[1], row_vals[2])

            flat = [v for row in stencil for v in row]
            max_abs = max(abs(v) for v in flat)
            span = max(flat) - min(flat)

            dx64 = 3.0 * U64 * max(abs(lon_deg), abs(glomn) + dglo * jlo) / dglo + 2.0 * U64
            dy64 = 3.0 * U64 * max(abs(lat_deg), abs(glamn) + dgla * jla) / dgla + 2.0 * U64
            bound64 = 5.0 * span * (dx64 + dy64) + 8.0 * U64 * max_abs + 50.0 * U64 * span
            bound32 = 8.0 * U32 * max_abs + 70.0 * U32 * span

            results.append(
                {
                    "mpmath_str": mp.nstr(exact_val, 30),
                    "mpmath_f64_m": float(exact_val),
                    "bound_f64_m": bound64,
                    "bound_f32_m": bound32,
                }
            )
    return results


def build_biquad_f32_executable(work: Path) -> tuple[Path, str]:
    """Compile the verbatim NOAA TM NOS NGS 84 Section 4.1-4.2 `biquad.f` / `qterp.f`."""
    gfortran_ver = subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0]
    sdk_flags: list[str] = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        sdk_flags = [f"-Wl,-syslibroot,{sdk}"]

    src32 = work / "biquad32_driver.f"
    src32.write_text(
        """      program biquad32_driver
      implicit none
      integer nla, nlo, ikind, i, j, ios
      real*8 glamn, glomn, dgla, dglo, xla, xlo, val
      real*4 z(64, 64)
      character*512 fname
      call get_command_argument(1, fname)
      open(10, file=trim(fname), access="stream",
     &     form="unformatted", status="old")
      read(10) glamn, glomn, dgla, dglo, nla, nlo, ikind
      do i = 1, nla
        do j = 1, nlo
          read(10) z(i, j)
        end do
      end do
      close(10)
      do
        read(*, *, iostat=ios) xla, xlo
        if (ios .ne. 0) exit
        call biquad(z, glamn, glomn, dgla, dglo, nla, nlo, 64, 64,
     &              xla, xlo, val)
        write(*, "(Z16.16,1X,ES24.16)") transfer(val, 0_8), val
      end do
      end

      subroutine biquad(z,glamn,glomn,dla,dlo,nla,nlo,maxla,maxlo,
     &                  xla,xlo,val)
      implicit real*8 (a-h,o-z)
      real*4 z(maxla,maxlo)
      real*4 x,y,fx0,fx1,fx2,qterp
      difla = (xla - glamn)
      ratla = difla / (dla/2.d0)
      ila = int(ratla)+1
      if(mod(ila,2).ne.0)then
        jla = (ila+1)/2 - 1
      else
        jla = (ila )/2
      endif
      if(jla.lt.1)jla = 1
      if(jla.gt.nla-2)jla = nla-2
      diflo = (xlo - glomn)
      ratlo = diflo / (dlo/2.d0)
      ilo = int(ratlo)+1
      if(mod(ilo,2).ne.0)then
        jlo = (ilo+1)/2 - 1
      else
        jlo = (ilo )/2
      endif
      if(jlo.lt.1)jlo = 1
      if(jlo.gt.nlo-2)jlo = nlo-2
      x=(xlo-dlo*(jlo-1)-glomn)/dlo
      y=(xla-dla*(jla-1)-glamn)/dla
      fx0=qterp(x,z(jla  ,jlo),z(jla  ,jlo+1),z(jla  ,jlo+2))
      fx1=qterp(x,z(jla+1,jlo),z(jla+1,jlo+1),z(jla+1,jlo+2))
      fx2=qterp(x,z(jla+2,jlo),z(jla+2,jlo+1),z(jla+2,jlo+2))
      val=dble(qterp(y,fx0,fx1,fx2))
      return
      end

      real function qterp(x,f0,f1,f2)
      df0 = f1 - f0
      df1 = f2 - f1
      d2f0 = df1 - df0
      qterp = f0 + x*df0 + 0.5*x*(x-1.0)*d2f0
      return
      end
"""
    )
    exe32 = work / "biquad32_driver"
    subprocess.check_call(
        ["gfortran", "-O2", "-ffp-contract=off", *sdk_flags, str(src32), "-o", str(exe32)]
    )
    return exe32, gfortran_ver


def build_intg_executable(work: Path, intg_src_dir: Path) -> tuple[Path, str, dict[str, str]]:
    verified_hashes = verify_intg_sources(intg_src_dir)
    cc_ver = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
    driver = work / "intg_driver.c"
    driver.write_text(
        """#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "grid_header.h"
#include "getheaders.h"
#include "interg.h"

int main(int argc, char **argv) {
    FILE *vec_ifp[50] = {0};
    GRID_HEADER vec_hdr[50];
    vec_ifp[0] = fopen(argv[1], "rb");
    if (!vec_ifp[0]) return 2;
    getheaders(vec_ifp, vec_hdr, 1);
    double lat, lon;
    while (scanf("%lf %lf", &lat, &lon) == 2) {
        double v = interg(lat, lon, vec_hdr, vec_ifp, 0);
        uint64_t bits;
        memcpy(&bits, &v, 8);
        printf("%016llx %.16e\\n", (unsigned long long)bits, v);
    }
    fclose(vec_ifp[0]);
    return 0;
}
"""
    )
    exe = work / "intg_driver"
    sources = [
        str(driver),
        *[str(intg_src_dir / name) for name in INTG_V34_COMPILED_C_FILES],
    ]
    subprocess.check_call(
        ["cc", "-O2", "-ffp-contract=off", "-DNGS_DB_ORACLE", f"-I{intg_src_dir}", *sources, "-lm", "-o", str(exe)]
    )
    return exe, cc_ver, verified_hashes


def run_driver(exe: Path, bin_path: Path, points: list[tuple[float, float]]) -> list[tuple[str, float]]:
    stdin = "".join(f"{lat:.17g} {lon:.17g}\n" for lat, lon in points)
    out = subprocess.check_output([str(exe), str(bin_path)], input=stdin, text=True)
    res = []
    for line in out.splitlines():
        bits_str, val_str = line.split()
        res.append((bits_str.lower(), float(val_str)))
    assert len(res) == len(points)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-dir", required=True, type=Path)
    parser.add_argument("--intg-src-dir", required=True, type=Path)
    parser.add_argument("--proj-lib", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    # Validate the pinned PROJ 9.3.0 library and INTG v3.4 sources before writing anything.
    proj_lib, proj_provenance = verify_and_load_proj(args.proj_lib)
    verify_intg_sources(args.intg_src_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = {k: load_verified_source(args.sources_dir, k) for k in UPSTREAM_SOURCES}

    # 1. NOAA GEOID18 PRVI 10x10 window (lat 18.20..18.35, lon 293.50..293.65, row 192..202, col 150..160)
    # Contains checkpoint (18.28887, -66.43780) = (18.28887, 293.56220).
    prvi_le = cut_ngs_bin(sources["g2018p0_le.bin"], "<", 192, 150, 10, 10)
    prvi_be = cut_ngs_bin(sources["g2018p0_be.bin"], ">", 192, 150, 10, 10)
    prvi_gtx = cut_gtx(sources["g2018p0.gtx"], 192, 150, 10, 10)

    # 2. NOAA GEOID12B Alaska 9x11 window crossing the antimeridian 180 deg
    ak_bin = cut_ngs_bin(sources["g2012ba1_le.bin"], "<", 0, 475, 9, 11)
    ak_gtx = cut_gtx(sources["usa_geoid2012/g2012a_alaska.gtx"], 660, 475, 9, 11)

    # 3. IGN France RAF18 8x9 window crossing Greenwich 0 deg
    raf_gtx = cut_gtx(sources["RAF18.gtx"], 200, 161, 8, 9)

    # 4. NRCan HT2_2010v70 8x8 window with real -88.8888 nodata nodes
    ht2_gtx = cut_gtx(sources["HT2_2010v70.gtx"], 0, 1615, 8, 8)

    # 5. ISG 2.0 real windows (DMS + decimal deg)
    col_dms_isg = cut_isg_dms_colfftwg(
        sources["Colorado_2020_ColFFTWG2020_gravQ_20200908.isg"], 10, 20, 6, 6
    )
    colombia_deg_isg = cut_isg_deg_colombia(
        sources["Colombia_2023_QGeoidCOL2023_gravQ_20260622.isg"], 20, 30, 6, 6
    )

    files = {
        "geoid18_prvi_window_le.bin": ("g2018p0_le.bin", prvi_le),
        "geoid18_prvi_window_be.bin": ("g2018p0_be.bin", prvi_be),
        "geoid12b_alaska_antimeridian_le.bin": ("g2012ba1_le.bin", ak_bin),
        "geoid18_prvi_window.gtx": ("g2018p0.gtx", prvi_gtx),
        "geoid12b_alaska_antimeridian.gtx": ("usa_geoid2012/g2012a_alaska.gtx", ak_gtx),
        "raf18_greenwich_window.gtx": ("RAF18.gtx", raf_gtx),
        "nrcan_ht2_nodata_window.gtx": ("HT2_2010v70.gtx", ht2_gtx),
        "colfftwg2020_dms_window.isg": ("Colorado_2020_ColFFTWG2020_gravQ_20200908.isg", col_dms_isg),
        "qgeoidcol2023_deg_window.isg": ("Colombia_2023_QGeoidCOL2023_gravQ_20260622.isg", colombia_deg_isg),
    }

    fixtures_meta = {}
    for out_name, (src_key, data) in files.items():
        (args.output_dir / out_name).write_bytes(data)
        src = UPSTREAM_SOURCES[src_key]
        fixtures_meta[out_name] = {
            "bytes": len(data),
            "sha256": sha256_bytes(data),
            "source_url": src["url"],
            "source_date": src["date"],
            "source_sha256": src["sha256"],
            "license": src["license"],
        }

    prvi_s, prvi_w, prvi_dy, prvi_dx, _, _, _ = struct.unpack_from("<ddddiii", prvi_le, 0)
    ak_s, ak_w, _, _, _, _, _ = struct.unpack_from("<ddddiii", ak_bin, 0)
    raf_s, raf_w, _, _, _, _ = struct.unpack_from(">ddddii", raf_gtx, 0)

    prvi_pts = [
        (18.28887, -66.43780),
        (18.28887, 293.56220),
        (prvi_s, prvi_w - 360.0),
        (prvi_s + 9.0 * prvi_dy, prvi_w - 360.0 + 9.0 * prvi_dx),
        (18.24123, -66.41234),
        (18.208333, 293.508333),
        (18.3125, -66.475),
    ]
    ak_pts = [
        (60.04, 179.95),
        (60.04, 180.0),
        (60.04, -180.0),
        (60.04, 180.05),
        (60.04, -179.95),
        (60.07123, -179.98765),
        (60.008333, 179.925),
    ]
    raf_pts = [
        (47.05, -0.05),
        (47.05, 0.0),
        (47.05, 0.05),
        (47.05, 359.95),
        (47.11234, -0.09876),
        (raf_s, raf_w),
    ]

    s, w, dy, dx, nr, nc = struct.unpack_from(">ddddii", ht2_gtx, 0)
    ht2_vals = struct.unpack_from(f">{nr * nc}f", ht2_gtx, 40)
    ht2_valid_pts = []
    ht2_partial_pts = []
    ht2_all_nodata_pts = []
    for r in range(nr - 1):
        for c in range(nc - 1):
            corners = [
                ht2_vals[r * nc + c],
                ht2_vals[r * nc + c + 1],
                ht2_vals[(r + 1) * nc + c],
                ht2_vals[(r + 1) * nc + c + 1],
            ]
            nd_cnt = sum(1 for v in corners if v == GTX_NODATA_F32)
            pt = (s + (r + 0.37) * dy, w + (c + 0.61) * dx)
            if nd_cnt == 0 and len(ht2_valid_pts) < 4:
                ht2_valid_pts.append(pt)
            elif 1 <= nd_cnt <= 3 and len(ht2_partial_pts) < 4:
                ht2_partial_pts.append(pt)
            elif nd_cnt == 4 and len(ht2_all_nodata_pts) < 2:
                ht2_all_nodata_pts.append(pt)

    proj_oracles = {
        "geoid18_prvi_window.gtx": eval_proj_gtx(
            proj_lib, args.output_dir / "geoid18_prvi_window.gtx", prvi_pts
        ),
        "geoid12b_alaska_antimeridian.gtx": eval_proj_gtx(
            proj_lib, args.output_dir / "geoid12b_alaska_antimeridian.gtx", ak_pts
        ),
        "raf18_greenwich_window.gtx": eval_proj_gtx(
            proj_lib, args.output_dir / "raf18_greenwich_window.gtx", raf_pts
        ),
        "nrcan_ht2_nodata_window.gtx": {
            "valid_cells": eval_proj_gtx(
                proj_lib, args.output_dir / "nrcan_ht2_nodata_window.gtx", ht2_valid_pts
            ),
            "partial_nodata_cells": [
                {"lat_deg": lat, "lon_deg": lon} for lat, lon in ht2_partial_pts
            ],
            "all_nodata_cells": eval_proj_gtx(
                proj_lib, args.output_dir / "nrcan_ht2_nodata_window.gtx", ht2_all_nodata_pts
            ),
        },
    }

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        biquad32_exe, gfortran_ver = build_biquad_f32_executable(work)
        intg_exe, cc_ver, intg_hashes = build_intg_executable(work, args.intg_src_dir)

        prvi_bin_pts = [
            # Interior 6x6 spline & 3x3 biquadratic (includes official GGXF/NOAA checkpoint)
            (18.28887, 293.56220),
            (18.26234, 293.57123),
            (18.275, 293.5833333333333),
            # Exact grid node
            (18.25, 293.55),
            # Near-node within 1e-4 deg (triggers INTG node snap, NOT biquadratic snap)
            (18.25005, 293.55005),
            # Penultimate ring (triggers INTG 4x4 spline4)
            (18.238, 293.541),
            # Outermost SW ring (triggers INTG bilinear fallback and biquad edge clamp)
            (18.205, 293.505),
            (18.212, 293.512),
            # Exact SW corner
            (prvi_s, prvi_w),
        ]
        ak_bin_pts = [
            # Antimeridian crossing interior (6x6 spline & 3x3 biquadratic)
            (60.055, 179.995),
            (60.055, 180.0),
            (60.055, 180.005),
            (60.06234, 180.01234),
            # Outer SW ring
            (ak_s + 0.005, ak_w + 0.005),
        ]

        prvi_mp = eval_biquadratic_mpmath(prvi_le, prvi_bin_pts)
        prvi_bq32 = run_driver(biquad32_exe, args.output_dir / "geoid18_prvi_window_le.bin", prvi_bin_pts)
        prvi_intg = run_driver(intg_exe, args.output_dir / "geoid18_prvi_window_le.bin", prvi_bin_pts)

        ak_mp = eval_biquadratic_mpmath(ak_bin, ak_bin_pts)
        ak_bq32 = run_driver(biquad32_exe, args.output_dir / "geoid12b_alaska_antimeridian_le.bin", ak_bin_pts)
        ak_intg = run_driver(intg_exe, args.output_dir / "geoid12b_alaska_antimeridian_le.bin", ak_bin_pts)

    def pack_bin_cases(pts, mp_res, bq32, intg):
        cases = []
        for (lat, lon), m, (b32, v32), (bi, vi) in zip(pts, mp_res, bq32, intg, strict=True):
            cases.append(
                {
                    "lat_deg": lat,
                    "lon_deg": lon,
                    "lat_bits": bits_hex(lat),
                    "lon_bits": bits_hex(lon),
                    "biquadratic_mpmath_str": m["mpmath_str"],
                    "biquadratic_mpmath_m": m["mpmath_f64_m"],
                    "biquadratic_f64_bound_m": m["bound_f64_m"],
                    "biquadratic_ngs84_f32_bits": b32,
                    "biquadratic_ngs84_f32_m": v32,
                    "biquadratic_ngs84_f32_bound_m": m["bound_f32_m"],
                    "intg_v34_bits": bi,
                    "intg_v34_m": vi,
                }
            )
        return cases

    oracle_doc = {
        "provenance": {
            "proj": proj_provenance,
            "biquadratic": {
                "reference": "NOAA Technical Memorandum NOS NGS 84 (Dru Smith, Jan 2022), Section 2 equations and Section 4.1-4.2 biquad.f / qterp.f",
                "mpmath_version": mp.__version__,
                "mpmath_dps": MPMATH_DPS,
                "ngs84_f32_compiler": gfortran_ver,
                "ngs84_f32_fp_flags": ["-O2", "-ffp-contract=off"],
                "bound_derivation": (
                    "1D 3-point Lagrange interpolation has Lebesgue constant 5/4 and |q'(t)| <= 4*span; "
                    "binary64 bound = 5*span*(|dx64|+|dy64|) + 8*u64*M + 50*u64*span; "
                    "legacy real*4 biquad.f bound = 8*u32*M + 70*u32*span."
                ),
            },
            "intg": {
                "reference": "NOAA NGS INTG v3.4 (https://geodesy.noaa.gov/PC_PROD/GEOIDPGMS/intg_v34.zip)",
                "archive_sha256": INTG_V34_ARCHIVE_SHA256,
                "compiler": cc_ver,
                "fp_flags": ["-O2", "-ffp-contract=off", "-DNGS_DB_ORACLE"],
                "source_sha256": intg_hashes,
                "note": "INTG v3.4 evaluates 6x6/4x4 Forsberg natural bicubic splines with bilinear border fallback and 1e-4 deg node snap.",
            },
        },
        "fixtures": fixtures_meta,
        "proj_vgridshift": proj_oracles,
        "ngs_bin": {
            "geoid18_prvi_window_le.bin": pack_bin_cases(prvi_bin_pts, prvi_mp, prvi_bq32, prvi_intg),
            "geoid12b_alaska_antimeridian_le.bin": pack_bin_cases(ak_bin_pts, ak_mp, ak_bq32, ak_intg),
        },
    }

    (args.output_dir / "regional_geoid_oracles.json").write_text(
        json.dumps(oracle_doc, indent=2) + "\n", encoding="utf-8"
    )
    print("Generated all regional geoid fixtures and oracles cleanly.")


if __name__ == "__main__":
    main()
