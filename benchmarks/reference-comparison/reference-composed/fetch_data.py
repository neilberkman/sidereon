"""Download, verify by SHA-256, and prepare inputs for the composed reference chains.

Every downloaded archive and every derived input file (decompressed RINEX,
IONEX, SRTM HGT, and MIL-PRF-89020B DTED Level 2 tile) is verified against
the SHA-256 recorded in config.json. None of these steps call Sidereon.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

UHL_SIZE = 80
DSI_SIZE = 648
ACC_SIZE = 2700
DATA_OFFSET = UHL_SIZE + DSI_SIZE + ACC_SIZE
SRTM1_POSTINGS = 3601
SRTM1_HGT_BYTES = SRTM1_POSTINGS * SRTM1_POSTINGS * 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    if not expected:
        return
    actual = sha256_file(path)
    if actual != expected:
        raise SystemExit(f"{path.name}: SHA-256 {actual} != expected {expected}")


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "sidereon-reference-composed/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def gunzip_file(src: Path, dst: Path) -> None:
    """Decompress .gz or Unix .Z using gzip -dc (handles both DEFLATE and LZW .Z)."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("wb") as out:
        subprocess.run(["gzip", "-dc", str(src)], check=True, stdout=out)
    tmp.replace(dst)


def dted_coord_field(value: int, is_lon: bool) -> bytes:
    if is_lon:
        hemi = "E" if value >= 0 else "W"
        return f"{abs(value):03d}0000{hemi}".encode("ascii")
    hemi = "N" if value >= 0 else "S"
    return f"{abs(value):03d}0000{hemi}".encode("ascii")


def hgt_to_dted2(hgt_path: Path, dted_path: Path, lat_deg: int, lon_deg: int) -> None:
    """Convert a 1-arc-second SRTM HGT tile into MIL-PRF-89020B DTED Level 2."""
    raw = hgt_path.read_bytes()
    if len(raw) != SRTM1_HGT_BYTES:
        raise ValueError(f"{hgt_path} has {len(raw)} bytes, expected {SRTM1_HGT_BYTES}")

    uhl = bytearray(b" " * UHL_SIZE)
    uhl[0:4] = b"UHL1"
    uhl[4:12] = dted_coord_field(lon_deg, is_lon=True)
    uhl[12:20] = dted_coord_field(lat_deg, is_lon=False)
    uhl[20:28] = b"00100010"  # 1.0 arc-second in tenths of an arc-second
    uhl[47:51] = f"{SRTM1_POSTINGS:04d}".encode("ascii")
    uhl[51:55] = f"{SRTM1_POSTINGS:04d}".encode("ascii")

    dsi = bytearray(b" " * DSI_SIZE)
    dsi[0:3] = b"DSI"
    dsi[144:149] = b"WGS84"
    acc = bytearray(b" " * ACC_SIZE)
    acc[0:3] = b"ACC"

    block_len = 12 + 2 * SRTM1_POSTINGS
    out = bytearray(DATA_OFFSET + SRTM1_POSTINGS * block_len)
    out[0:UHL_SIZE] = uhl
    out[UHL_SIZE : UHL_SIZE + DSI_SIZE] = dsi
    out[UHL_SIZE + DSI_SIZE : DATA_OFFSET] = acc

    import numpy as np

    grid = np.frombuffer(raw, dtype=">i2").reshape((SRTM1_POSTINGS, SRTM1_POSTINGS))
    # DTED columns run south-to-north; HGT rows run north-to-south.
    south_to_north = grid[::-1, :]
    void_mask = south_to_north == -32768
    neg_mask = (south_to_north < 0) & (~void_mask)
    mag = np.where(neg_mask, (-south_to_north.astype(np.int32)) | 0x8000, south_to_north.astype(np.int32))
    encoded = np.where(void_mask, 0xFFFF, mag).astype(">u2")

    for lon_i in range(SRTM1_POSTINGS):
        offset = DATA_OFFSET + lon_i * block_len
        out[offset] = 0xAA
        out[offset + 1 : offset + 4] = lon_i.to_bytes(3, "big")
        out[offset + 4 : offset + 6] = lon_i.to_bytes(2, "big")
        out[offset + 6 : offset + 8] = b"\x00\x00"
        col_bytes = encoded[:, lon_i].tobytes()
        out[offset + 8 : offset + 8 + len(col_bytes)] = col_bytes
        checksum = sum(out[offset : offset + block_len - 4])
        out[offset + block_len - 4 : offset + block_len] = checksum.to_bytes(4, "big", signed=True)

    dted_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dted_path.with_suffix(dted_path.suffix + ".part")
    tmp.write_bytes(out)
    tmp.replace(dted_path)


def prepare(config: dict, data_dir: Path, print_hashes: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    dted_dir = data_dir / "dted"
    dted_dir.mkdir(parents=True, exist_ok=True)

    for item in config["inputs"]:
        if "repo_path" in item:
            path = ROOT / item["repo_path"]
            if not path.is_file():
                raise SystemExit(f"missing repository fixture {path}")
            verify_sha256(path, item.get("sha256", ""))
            if print_hashes:
                print(f"{item['role']} (repo): {sha256_file(path)}  {item['repo_path']}")
            continue

        archive_name = item.get("archive_file") or item["file"]
        archive_path = data_dir / archive_name
        if not archive_path.is_file():
            download(item["url"], archive_path)
        verify_sha256(archive_path, item.get("archive_sha256", item.get("sha256", "")))

        role = item["role"]
        if role == "rinex_obs_crx":
            rnx_path = data_dir / item["file"]
            if not rnx_path.is_file():
                import hatanaka

                raw_crx = gzip.decompress(archive_path.read_bytes())
                rnx_bytes = hatanaka.decompress(raw_crx)
                tmp = rnx_path.with_suffix(".rnx.part")
                tmp.write_bytes(rnx_bytes)
                tmp.replace(rnx_path)
            verify_sha256(rnx_path, item.get("sha256", ""))
            if print_hashes:
                print(f"{role} archive: {sha256_file(archive_path)}  {archive_name}")
                print(f"{role} rnx:     {sha256_file(rnx_path)}  {item['file']}")
        elif role == "ionex_z":
            inx_path = data_dir / item["file"]
            if not inx_path.is_file():
                gunzip_file(archive_path, inx_path)
            verify_sha256(inx_path, item.get("sha256", ""))
            if print_hashes:
                print(f"{role} archive: {sha256_file(archive_path)}  {archive_name}")
                print(f"{role} inx:     {sha256_file(inx_path)}  {item['file']}")
        elif role == "dem_hgt":
            hgt_path = data_dir / item["hgt_file"]
            if not hgt_path.is_file():
                gunzip_file(archive_path, hgt_path)
            verify_sha256(hgt_path, item.get("hgt_sha256", ""))
            dted_path = dted_dir / item["dted_file"]
            if not dted_path.is_file():
                hgt_to_dted2(hgt_path, dted_path, int(item["lat_deg"]), int(item["lon_deg"]))
            verify_sha256(dted_path, item.get("dted_sha256", ""))
            if print_hashes:
                print(f"{role} archive: {sha256_file(archive_path)}  {archive_name}")
                print(f"{role} hgt:     {sha256_file(hgt_path)}  {item['hgt_file']}")
                print(f"{role} dted:    {sha256_file(dted_path)}  dted/{item['dted_file']}")
        else:
            dest_path = data_dir / item["file"]
            verify_sha256(dest_path, item.get("sha256", ""))
            if print_hashes:
                print(f"{role}: {sha256_file(dest_path)}  {item['file']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--print-hashes", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    prepare(config, args.data_dir, print_hashes=args.print_hashes)


if __name__ == "__main__":
    main()
