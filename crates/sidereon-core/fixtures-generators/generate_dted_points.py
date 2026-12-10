#!/usr/bin/env python3
"""Generate DTED lookup fixtures from public terrain tile identifiers."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

UHL_SIZE = 80
DSI_SIZE = 648
ACC_SIZE = 2700
DATA_OFFSET = UHL_SIZE + DSI_SIZE + ACC_SIZE


class SyntheticTileSpec:
    def __init__(self, tile_id: str, lon0: float, lat0: float, formula: str, variant: str):
        self.tile_id = tile_id
        self.tile_name = f"{tile_id}_1arc_v3.dt2"
        self.lon0 = lon0
        self.lat0 = lat0
        self.formula = formula
        self.variant = variant

    def elevation(self, lon_i: int, lat_i: int) -> int:
        if self.variant == "primary":
            return -20 + 7 * lon_i - 5 * lat_i + lon_i * lat_i
        if self.variant == "east":
            return 100 + 3 * lon_i + 11 * lat_i - lon_i * lat_i
        if self.variant == "checkerboard":
            return 8849 * ((lon_i + lat_i) % 2)
        raise ValueError(f"unknown synthetic DTED variant {self.variant}")


SYNTHETIC_TILES = [
    SyntheticTileSpec(
        "n36_w107",
        -107.0,
        36.0,
        "z_m = -20 + 7 * lon_i - 5 * lat_i + lon_i * lat_i",
        "primary",
    ),
    SyntheticTileSpec(
        "n36_w106",
        -106.0,
        36.0,
        "z_m = 100 + 3 * lon_i + 11 * lat_i - lon_i * lat_i",
        "east",
    ),
]


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def signed_magnitude(raw: int) -> int:
    if raw & 0x8000:
        return -int(raw & 0x7FFF)
    return int(raw)


def parse_ascii_int(buf: bytes) -> int:
    return int(buf.decode("ascii").strip())


def parse_coord(text: str) -> float:
    hemi = text[-1]
    sign = -1.0 if hemi in {"S", "W"} else 1.0
    coord = text[:-1]
    sec_idx = len(coord) - 4 if coord[-2] == "." else len(coord) - 2
    min_idx = sec_idx - 2
    degree = int(coord[:min_idx])
    minute = int(coord[min_idx:sec_idx])
    second = float(coord[sec_idx:])
    return sign * (degree + (minute + second / 60.0) / 60.0)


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


def write_synthetic_tile(path: Path, spec: SyntheticTileSpec, count: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    uhl = bytearray(b" " * UHL_SIZE)
    uhl[0:4] = b"UHL1"
    uhl[4:12] = dted_coord(spec.lon0, is_lon=True)
    uhl[12:20] = dted_coord(spec.lat0, is_lon=False)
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
                spec.elevation(lon_i, lat_i)
            )
        checksum = sum(block[:-4])
        block[-4:] = checksum.to_bytes(4, byteorder="big", signed=True)
        data.extend(block)

    dsi = b"DSI".ljust(DSI_SIZE)
    acc = b"ACC".ljust(ACC_SIZE)
    path.write_bytes(uhl + dsi + acc + data)


class Tile:
    def __init__(self, path: Path):
        self.path = path
        self.data = path.read_bytes()
        if self.data[:4] != b"UHL1":
            raise ValueError(f"{path} missing UHL1 header")
        self.lon0 = parse_coord(self.data[4:12].decode("ascii"))
        self.lat0 = parse_coord(self.data[12:20].decode("ascii"))
        self.lon_count = parse_ascii_int(self.data[47:51])
        self.lat_count = parse_ascii_int(self.data[51:55])
        self.data_offset = 80 + 648 + 2700
        self.block_len = 12 + 2 * self.lat_count

    def elevation(self, lon: float, lat: float) -> int:
        lon_idx = round((lon - self.lon0) * (self.lon_count - 1))
        lat_idx = round((lat - self.lat0) * (self.lat_count - 1))
        block = self.data[self.data_offset + lon_idx * self.block_len : self.data_offset + (lon_idx + 1) * self.block_len]
        sample = 8 + lat_idx * 2
        raw = int.from_bytes(block[sample : sample + 2], byteorder="big", signed=False)
        return signed_magnitude(raw)


def bilinear_bits(sampler: Path, tile: Path, lon: float, lat: float) -> str:
    value = subprocess.check_output([sampler, tile, lon.hex(), lat.hex()], text=True)
    return f64_bits(float.fromhex(value))


def checkerboard_cases(sampler: Path) -> list[dict]:
    spec = SyntheticTileSpec("s01_w001", -1.0, -1.0, "8849 * ((lon_i + lat_i) % 2)", "checkerboard")
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / spec.tile_name
        write_synthetic_tile(path, spec, count=1201)
        for x, y in (
            ("bf1a36e2eb1c432d", "bf1a36e2eb1c432c"),
            ("bfd73a99165fe501", "bfd73a99165fe500"),
            ("bfdfedcba9876543", "bfdfedcba9876542"),
            ("bfeffffffff24190", "bfeffffffff920c8"),
            ("bd3c25c268497682", "bd4c25c268497682"),
            ("bfe0000000000000", "bfe0000000000000"),
            ("bfd73a99165fe501", "0000000000000000"),
            ("bfd73a99165fe501", "8000000000000001"),
            ("8000000000000001", "bfd73a99165fe500"),
        ):
            lon, lat = (struct.unpack(">d", bytes.fromhex(word))[0] for word in (x, y))
            cases.append({
                "longitude_bits": f64_bits(lon),
                "latitude_bits": f64_bits(lat),
                "elevation_bits": bilinear_bits(sampler, path, lon, lat),
            })
    return cases


def main() -> None:
    sampler = Path(sys.argv[1]).resolve(strict=True)
    out_dir = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dted"
    tile_paths = {}
    for spec in SYNTHETIC_TILES:
        tile_path = out_dir / "tiles" / spec.tile_name
        write_synthetic_tile(tile_path, spec)
        tile_paths[spec.tile_id] = tile_path

    primary_spec = SYNTHETIC_TILES[0]
    tile = Tile(tile_paths[primary_spec.tile_id])
    nearest_cases = []
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
    for lon_frac in fractions:
        for lat_frac in fractions:
            lon = tile.lon0 + lon_frac
            lat = tile.lat0 + lat_frac
            nearest_cases.append(
                {
                    "tile_id": primary_spec.tile_id,
                    "longitude_bits": f64_bits(lon),
                    "latitude_bits": f64_bits(lat),
                    "elevation_bits": f64_bits(float(tile.elevation(lon, lat))),
                }
            )

    bilinear_cases = []
    for lon_frac, lat_frac in (
        (0.125, 0.125), (0.375, 0.625), (0.625, 0.375), (0.875, 0.875),
        (0.865, 0.157), (0.7348589701536383, 0.549723), (0.91234567, 0.213579),
        (0.0, 0.0), (1.0, 1.0), (1.0, 0.37), (0.61, 1.0),
    ):
        lon = tile.lon0 + lon_frac
        lat = tile.lat0 + lat_frac
        bilinear_cases.append(
            {
                "tile_id": primary_spec.tile_id,
                "longitude_bits": f64_bits(lon),
                "latitude_bits": f64_bits(lat),
                "elevation_bits": bilinear_bits(sampler, tile.path, lon, lat),
            }
        )

    tile_by_id = {
        spec.tile_id: Tile(tile_paths[spec.tile_id])
        for spec in SYNTHETIC_TILES
    }
    multi_tile_cases = []
    for case_id, tile_id, lon_frac, lat_frac in (
        ("a_interior_1", "n36_w107", 0.125, 0.125),
        ("a_interior_2", "n36_w107", 0.625, 0.375),
        ("b_interior_1", "n36_w106", 0.125, 0.125),
        ("b_interior_2", "n36_w106", 0.625, 0.375),
        ("a_unequal_weights", "n36_w107", 0.865, 0.157),
        ("b_unequal_weights", "n36_w106", 0.91234567, 0.213579),
        ("shared_meridian_from_b", "n36_w106", 0.0, 0.5),
    ):
        case_tile = tile_by_id[tile_id]
        lon = case_tile.lon0 + lon_frac
        lat = case_tile.lat0 + lat_frac
        multi_tile_cases.append(
            {
                "case_id": case_id,
                "tile_id": tile_id,
                "longitude_bits": f64_bits(lon),
                "latitude_bits": f64_bits(lat),
                "nearest_bits": f64_bits(float(case_tile.elevation(lon, lat))),
                "bilinear_bits": bilinear_bits(sampler, case_tile.path, lon, lat),
            }
        )

    payload = {
        "schema": "gnss-dted-points-v1",
        "checkerboard_cases": checkerboard_cases(sampler),
        "source": {
            "bilinear": "GDAL 3.10.3 GDALRasterInterpolateAtPoint, inverse DTED geotransform",
            "tile_id": primary_spec.tile_id,
            "tile_path": f"tiles/{primary_spec.tile_name}",
            "format": "DTED UHL/DSI/ACC/data-record byte layout",
            "elevation_formula": primary_spec.formula,
        },
        "tiles": [
            {
                "tile_id": spec.tile_id,
                "tile_path": f"tiles/{spec.tile_name}",
                "elevation_formula": spec.formula,
            }
            for spec in SYNTHETIC_TILES
        ],
        "nearest_cases": nearest_cases,
        "bilinear_cases": bilinear_cases,
        "multi_tile_cases": multi_tile_cases,
    }
    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dted" / "dted_points.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
