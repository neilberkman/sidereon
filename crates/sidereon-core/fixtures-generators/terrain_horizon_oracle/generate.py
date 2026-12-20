#!/usr/bin/env python3
"""Generate terrain_horizon_gdal_rtklib.json from pinned GDAL 3.10.3, PROJ 9.3.0, and RTKLIB demo5."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

UHL_SIZE = 80
DSI_SIZE = 648
ACC_SIZE = 2700

PROJ_VERSION = "9.3.0"
# libproj.so.25.9.3.0 as generate_geodetic_proj.sh builds it with GCC 16.2.1
# on aarch64 Linux.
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


class EnvironmentMismatch(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def verify_proj_library(
    proj_vgrid: Path,
    expected_proj_lib: Path,
    env: dict[str, str],
) -> dict:
    if env.get("PROJ_NETWORK") != "OFF":
        raise EnvironmentMismatch("PROJ_NETWORK must be OFF")
    info_out = subprocess.check_output([str(proj_vgrid), "--info"], text=True, env=env).strip()
    parts = info_out.split("\t")
    if len(parts) != 2:
        raise EnvironmentMismatch(f"unexpected proj_vgrid --info output: {info_out!r}")
    runtime_version, loaded_name = parts
    if runtime_version != PROJ_VERSION:
        raise EnvironmentMismatch(
            f"PROJ {PROJ_VERSION} is required, found PROJ {runtime_version}"
        )
    loaded_path = Path(loaded_name).resolve(strict=True)
    expected_path = expected_proj_lib.resolve(strict=True)
    if loaded_path.stat().st_ino != expected_path.stat().st_ino:
        raise EnvironmentMismatch(
            f"proj_vgrid loaded {loaded_path}, expected {expected_path}"
        )
    digest = sha256_file(loaded_path)
    if digest != PROJ_LIBRARY_SHA256:
        raise EnvironmentMismatch(
            f"{loaded_path.name} SHA-256 is {digest}, the pinned build is {PROJ_LIBRARY_SHA256}"
        )
    switches = validate_proj_switches(loaded_path)
    return {
        "file": loaded_path.name,
        "sha256": digest,
        "runtime_version": runtime_version,
        "compiler_flags": " ".join(PROJ_COMPILER_FLAGS),
        "recorded_switches": switches,
    }


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def dted_coord(value: float, is_lon: bool) -> bytes:
    hemi = ("E" if value >= 0.0 else "W") if is_lon else ("N" if value >= 0.0 else "S")
    value = abs(value)
    degree = int(value)
    minute_float = (value - degree) * 60.0
    minute = int(minute_float)
    second = (minute_float - minute) * 60.0
    return f"{degree:03}{minute:02}{second:02.0f}{hemi}".encode("ascii")


def signed_magnitude_bytes(value: int) -> bytes:
    if value < 0:
        raw = 0x8000 | abs(value)
    else:
        raw = value
    return raw.to_bytes(2, byteorder="big", signed=False)


def tile_name(lat_idx: int, lon_idx: int) -> str:
    lat_s = f"n{lat_idx:02}" if lat_idx >= 0 else f"s{-lat_idx:02}"
    lon_s = f"e{lon_idx:03}" if lon_idx >= 0 else f"w{-lon_idx:03}"
    return f"{lat_s}_{lon_s}_1arc_v3.dt2"


def write_synthetic_tile(
    directory: Path, lat_idx: int, lon_idx: int, count: int, formula
) -> Path:
    path = directory / tile_name(lat_idx, lon_idx)
    uhl = bytearray(b" " * UHL_SIZE)
    uhl[0:4] = b"UHL1"
    uhl[4:12] = dted_coord(float(lon_idx), is_lon=True)
    uhl[12:20] = dted_coord(float(lat_idx), is_lon=False)
    interval, remainder = divmod(36000, count - 1)
    assert remainder == 0
    uhl[20:28] = f"{interval:04}{interval:04}".encode("ascii")
    uhl[47:55] = f"{count:04}{count:04}".encode("ascii")

    data = bytearray()
    for lon_i in range(count):
        block = bytearray(12 + 2 * count)
        block[0] = 0xAA
        block[1:4] = lon_i.to_bytes(3, byteorder="big")
        block[4:6] = lon_i.to_bytes(2, byteorder="big")
        for lat_i in range(count):
            sample = 8 + lat_i * 2
            block[sample : sample + 2] = signed_magnitude_bytes(
                formula(lat_idx, lon_idx, lon_i, lat_i)
            )
        checksum = sum(block[:-4])
        block[-4:] = checksum.to_bytes(4, byteorder="big", signed=True)
        data.extend(block)

    dsi = b"DSI".ljust(DSI_SIZE)
    acc = b"ACC".ljust(ACC_SIZE)
    path.write_bytes(uhl + dsi + acc + data)
    return path


def write_gtx(path: Path, south: float, west: float, dlat: float, dlon: float, n_lat: int, n_lon: int, values_f32: list[float]) -> None:
    assert len(values_f32) == n_lat * n_lon
    header = struct.pack(">ddddii", south, west, dlat, dlon, n_lat, n_lon)
    body = struct.pack(f">{len(values_f32)}f", *values_f32)
    path.write_bytes(header + body)


def run_cmd(args: list[str], env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(args, text=True, env=env).strip()


def gdal_bilinear(
    dted_point: Path, tile_path: Path, lon_deg: float, lat_deg: float, gdal_env: dict[str, str]
) -> float:
    out = run_cmd([str(dted_point), str(tile_path), lon_deg.hex(), lat_deg.hex()], env=gdal_env)
    return float.fromhex(out.split()[0])


def select_tile(
    tiles: dict[tuple[int, int], Path], lon_deg: float, lat_deg: float
) -> tuple[Path, float, float]:
    lat0 = math.floor(lat_deg)
    lon0 = math.floor(lon_deg)
    candidates: list[tuple[tuple[int, int], float, float]] = [((lat0, lon0), lon_deg, lat_deg)]
    on_lat = lat_deg == float(lat0)
    on_lon = lon_deg == float(lon0)
    if on_lat:
        candidates.append(((lat0 - 1, lon0), lon_deg, lat_deg))
    if on_lon:
        candidates.append(((lat0, lon0 - 1), lon_deg, lat_deg))
    if on_lat and on_lon:
        candidates.append(((lat0 - 1, lon0 - 1), lon_deg, lat_deg))
    if lon_deg == 180.0:
        candidates.append(((lat0, -180), -180.0, lat_deg))
        if on_lat:
            candidates.append(((lat0 - 1, -180), -180.0, lat_deg))
    elif lon_deg == -180.0:
        candidates.append(((lat0, 179), 180.0, lat_deg))
        if on_lat:
            candidates.append(((lat0 - 1, 179), 180.0, lat_deg))

    for grid, qlon, qlat in candidates:
        if grid in tiles:
            return tiles[grid], qlon, qlat
    raise RuntimeError(f"no tile covering ({lon_deg}, {lat_deg})")


def eval_case(
    name: str,
    tiles: dict[tuple[int, int], Path],
    station_kind: str,
    station_args: list[float],
    antenna_height_m: float,
    azimuth_step_deg: float,
    min_range_m: float,
    max_range_m: float,
    range_step_m: float,
    gtx_path: Path | None,
    dted_point: Path,
    rtklib_step: Path,
    proj_vgrid: Path,
    gdal_env: dict[str, str],
) -> dict:
    cmd = [
        str(rtklib_step),
        f"station-{station_kind}",
        *(v.hex() for v in station_args),
        antenna_height_m.hex(),
    ]
    obs_words = [float.fromhex(w) for w in run_cmd(cmd).split()]
    obs_ecef = obs_words[:3]

    sector_count = int(360.0 / azimuth_step_deg + 0.5)
    ranges: list[float] = []
    j = 0
    while True:
        r = min_range_m + j * range_step_m
        if r > max_range_m:
            break
        ranges.append(r)
        j += 1

    sectors = []
    for bin_idx in range(sector_count):
        az_deg = bin_idx * azimuth_step_deg
        pts_out = run_cmd(
            [
                str(rtklib_step),
                "sample-points",
                *(v.hex() for v in obs_ecef),
                az_deg.hex(),
                *(r.hex() for r in ranges),
            ]
        ).splitlines()
        assert len(pts_out) == len(ranges)

        best_el = None
        best_range = None
        best_horiz = None
        for r, line in zip(ranges, pts_out):
            lat_rad, lon_rad, lat_deg, lon_deg = (float.fromhex(w) for w in line.split())
            lat_deg = max(-90.0, min(90.0, lat_deg))
            lon_deg = max(-180.0, min(180.0, lon_deg))
            tile_path, qlon, qlat = select_tile(tiles, lon_deg, lat_deg)
            h_ortho = gdal_bilinear(dted_point, tile_path, qlon, qlat, gdal_env)
            if gtx_path is not None:
                h_ellip = float.fromhex(
                    run_cmd(
                        [str(proj_vgrid), str(gtx_path), h_ortho.hex(), lat_rad.hex(), lon_rad.hex()],
                        env=gdal_env,
                    )
                )
            else:
                h_ellip = h_ortho
            el_words = [
                float.fromhex(w)
                for w in run_cmd(
                    [
                        str(rtklib_step),
                        "elevation",
                        *(v.hex() for v in obs_ecef),
                        lat_rad.hex(),
                        lon_rad.hex(),
                        h_ellip.hex(),
                    ]
                ).split()
            ]
            slant_range, _az_rad, el_rad = el_words
            if best_el is None or el_rad > best_el:
                best_el = el_rad
                best_range = slant_range
                best_horiz = r

        assert best_el is not None and best_range is not None and best_horiz is not None
        sectors.append(
            {
                "azimuth_deg": az_deg,
                "elevation_rad_bits": f64_bits(best_el),
                "range_m_bits": f64_bits(best_range),
                "horizontal_range_m_bits": f64_bits(best_horiz),
            }
        )

    return {
        "name": name,
        "station_kind": station_kind,
        "station_args_bits": [f64_bits(v) for v in station_args],
        "observer_ecef_m_bits": [f64_bits(v) for v in obs_ecef],
        "antenna_height_m": antenna_height_m,
        "azimuth_step_deg": azimuth_step_deg,
        "min_range_m": min_range_m,
        "max_range_m": max_range_m,
        "range_step_m": range_step_m,
        "geoid": "proj_synthetic_gtx" if gtx_path is not None else "zero",
        "sectors": sectors,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dted-point", type=Path, required=True)
    parser.add_argument("--rtklib-step", type=Path, required=True)
    parser.add_argument("--proj-vgrid", type=Path, required=True)
    parser.add_argument("--preload-so", type=Path, required=True)
    parser.add_argument("--rtklib-flags", type=str, required=True)
    parser.add_argument("--gdal-flags", type=str, required=True)
    parser.add_argument("--proj-lib", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dted_point = args.dted_point.resolve(strict=True)
    rtklib_step = args.rtklib_step.resolve(strict=True)
    proj_vgrid = args.proj_vgrid.resolve(strict=True)
    preload_so = args.preload_so.resolve(strict=True)
    rtklib_flags = args.rtklib_flags
    gdal_flags = args.gdal_flags
    proj_lib = args.proj_lib.resolve(strict=True)

    here = Path(__file__).resolve().parent
    fixtures_dted = here.parents[1] / "tests" / "fixtures" / "dted"
    out_path = args.fixture if args.fixture is not None else fixtures_dted / "terrain_horizon_gdal_rtklib.json"

    gdal_env = os.environ.copy()
    gdal_env["LD_PRELOAD"] = str(preload_so)
    gdal_env["DTED_APPLY_PIXEL_IS_POINT"] = "FALSE"
    gdal_env["FLEXIBLAS"] = "netlib"
    gdal_env["PROJ_NETWORK"] = "OFF"

    try:
        proj_library = verify_proj_library(proj_vgrid, proj_lib, gdal_env)
    except EnvironmentMismatch as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    committed_tiles = {
        (36, -107): fixtures_dted / "tiles" / "n36_w107_1arc_v3.dt2",
        (36, -106): fixtures_dted / "tiles" / "n36_w106_1arc_v3.dt2",
    }

    # Global 5x4 binary32-exact geoid grid (spacing 45 deg lat, 90 deg lon,
    # non-zero varying values in metres). Every entry is exact in IEEE binary32.
    gtx_lat_min = -90.0
    gtx_lon_min = -180.0
    gtx_dlat = 45.0
    gtx_dlon = 90.0
    gtx_n_lat = 5
    gtx_n_lon = 4
    gtx_values = [
        -30.25, -18.5, 12.75, -8.125,
        -22.0, -14.25, 24.5, 19.0,
        -11.5, 5.25, 31.75, -4.5,
        -25.5, -16.75, 42.25, 14.5,
        13.25, 13.25, 13.25, 13.25,
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gtx_path = tmp_dir / "synthetic_geoid.gtx"
        write_gtx(
            gtx_path,
            gtx_lat_min,
            gtx_lon_min,
            gtx_dlat,
            gtx_dlon,
            gtx_n_lat,
            gtx_n_lon,
            gtx_values,
        )

        # Synthetic 1201x1201 non-power-of-two tile (n36_w107 replacement) to
        # pin GDAL's 1/1200 inverse-geotransform arithmetic.
        dense_dir = tmp_dir / "dense"
        dense_dir.mkdir()
        dense_formula = lambda _la, _lo, xi, yi: 200 + ((xi * 13 + yi * 29) % 450)
        dense_tiles = {
            (36, -107): write_synthetic_tile(dense_dir, 36, -107, 1201, dense_formula),
        }

        # Antimeridian synthetic tiles (n10_e179 and n10_w180, count=5).
        anti_dir = tmp_dir / "antimeridian"
        anti_dir.mkdir()
        anti_formula = lambda _la, lo, xi, yi: (
            (300 + 25 * xi + 15 * yi) if lo == 179 else (400 - 10 * xi + 20 * yi)
        )
        anti_tiles = {
            (10, 179): write_synthetic_tile(anti_dir, 10, 179, 5, anti_formula),
            (10, -180): write_synthetic_tile(anti_dir, 10, -180, 5, anti_formula),
        }

        # Polar synthetic tiles for North Pole (lat_idx = 89) and South Pole (lat_idx = -90).
        pole_dir = tmp_dir / "poles"
        pole_dir.mkdir()
        pole_formula = lambda la, lo, xi, yi: (
            150 + ((abs(lo) + 17 * xi + 31 * yi) % 300) + (50 if la >= 0 else 0)
        )
        pole_lons = [
            -180, -136, -135, -91, -90, -46, -45, -1, 0, 44, 45, 89, 90, 134, 135, 179
        ]
        north_tiles = {
            (89, lo): write_synthetic_tile(pole_dir, 89, lo, 5, pole_formula)
            for lo in pole_lons
        }
        south_tiles = {
            (-90, lo): write_synthetic_tile(pole_dir, -90, lo, 5, pole_formula)
            for lo in pole_lons
        }

        cases = [
            eval_case(
                name="mid_lat_multi_tile_zero_geoid",
                tiles=committed_tiles,
                station_kind="geodetic",
                station_args=[math.radians(36.45), math.radians(-106.15), -15.0],
                antenna_height_m=0.0,
                azimuth_step_deg=45.0,
                min_range_m=5_000.0,
                max_range_m=25_000.0,
                range_step_m=5_000.0,
                gtx_path=None,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
            eval_case(
                name="mid_lat_tile_edge_antenna_proj_geoid",
                tiles=committed_tiles,
                station_kind="geodetic",
                station_args=[math.radians(36.5), math.radians(-106.0), 20.0],
                antenna_height_m=12.5,
                azimuth_step_deg=45.0,
                min_range_m=5_000.0,
                max_range_m=25_000.0,
                range_step_m=5_000.0,
                gtx_path=gtx_path,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
            eval_case(
                name="dense_1201_interior_gdal_inverse",
                tiles=dense_tiles,
                station_kind="geodetic",
                station_args=[math.radians(36.5), math.radians(-106.5), 100.0],
                antenna_height_m=2.0,
                azimuth_step_deg=45.0,
                min_range_m=1_000.0,
                max_range_m=5_000.0,
                range_step_m=1_000.0,
                gtx_path=gtx_path,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
            eval_case(
                name="antimeridian_crossing",
                tiles=anti_tiles,
                station_kind="geodetic",
                station_args=[math.radians(10.5), math.radians(179.95), 50.0],
                antenna_height_m=3.0,
                azimuth_step_deg=45.0,
                min_range_m=5_000.0,
                max_range_m=25_000.0,
                range_step_m=5_000.0,
                gtx_path=gtx_path,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
            eval_case(
                name="north_pole",
                tiles=north_tiles,
                station_kind="geodetic",
                station_args=[math.pi / 2.0, 0.0, 100.0],
                antenna_height_m=5.0,
                azimuth_step_deg=45.0,
                min_range_m=5_000.0,
                max_range_m=25_000.0,
                range_step_m=5_000.0,
                gtx_path=gtx_path,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
            eval_case(
                name="south_pole",
                tiles=south_tiles,
                station_kind="geodetic",
                station_args=[-math.pi / 2.0, 0.0, 100.0],
                antenna_height_m=5.0,
                azimuth_step_deg=45.0,
                min_range_m=5_000.0,
                max_range_m=25_000.0,
                range_step_m=5_000.0,
                gtx_path=gtx_path,
                dted_point=dted_point,
                rtklib_step=rtklib_step,
                proj_vgrid=proj_vgrid,
                gdal_env=gdal_env,
            ),
        ]

    doc = {
        "schema": "terrain-horizon-gdal-rtklib-v1",
        "provenance": {
            "generator": "fixtures-generators/terrain_horizon_oracle/generate.sh",
            "gdal_version": "3.10.3",
            "gdal_tarball_sha256": "e4bf7f104acbcb3e2d16c97fd1af2b92b28d0ba59d17d976e3ef08b794f4153b",
            "proj_version": proj_library["runtime_version"],
            "proj_library": proj_library,
            "proj_env": "PROJ_NETWORK=OFF",
            "rtklib_revision": "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
            "libm_version": "0.2.16",
            "rtklib_flags": rtklib_flags,
            "gdal_flags": gdal_flags,
            "dted_env": "DTED_APPLY_PIXEL_IS_POINT=FALSE",
        },
        "proj_synthetic_gtx": {
            "lat_min_deg": gtx_lat_min,
            "lon_min_deg": gtx_lon_min,
            "dlat_deg": gtx_dlat,
            "dlon_deg": gtx_dlon,
            "n_lat": gtx_n_lat,
            "n_lon": gtx_n_lon,
            "values_m": gtx_values,
        },
        "cases": cases,
    }
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
