"""Reference Chain 1 Step 2: ECEF -> WGS84 geodetic via PROJ/pyproj (EPSG:4978 -> EPSG:4979).

Reads ECEF binary64 bits strictly from Step 1's output JSON and writes
(longitude_deg, latitude_deg, altitude_m) as 16-hex-digit binary64 bit patterns.

In --mode pinned, verifies pyproj 3.6.1, PROJ 9.3.0, the loaded libproj
SHA-256 and recorded compiler switches (-ffp-contract=off -fno-fast-math),
and that atan, atan2 and hypot resolve to the preloaded portable libm 0.2.16 shim.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import (
    EnvironmentMismatch,
    LIBM_VERSION,
    PROJ_LIBRARY_SHA256,
    PROJ_VERSION,
    PYPROJ_VERSION,
    PreloadedShim,
    f64_to_hex,
    hex_to_f64,
    sha256_file,
    verify_elf_switches,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SHIMMED = ("atan", "atan2", "hypot")
PIPELINE = (
    "proj=pipeline step inv proj=cart ellps=WGS84 "
    "step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m"
)


class ProjInfo(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_int),
        ("minor", ctypes.c_int),
        ("patch", ctypes.c_int),
        ("release", ctypes.c_char_p),
        ("version", ctypes.c_char_p),
        ("searchpath", ctypes.c_char_p),
        ("paths", ctypes.c_void_p),
        ("path_count", ctypes.c_size_t),
    ]


def loaded_proj_library() -> Path:
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        raise EnvironmentMismatch("loaded PROJ library requires /proc/self/maps")
    mapped = {}
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libproj"):
            mapped[fields[5]] = int(fields[4])
    if len(mapped) != 1:
        raise EnvironmentMismatch(f"expected one loaded libproj, found {sorted(mapped) or 'none'}")
    (name, inode), = mapped.items()
    path = Path(name)
    if not path.is_file() or path.stat().st_ino != inode:
        raise EnvironmentMismatch(f"{name} on disk is not the loaded PROJ library")
    return path


def verify_pinned_proj(pyproj) -> tuple[dict, PreloadedShim]:
    if pyproj.__version__ != PYPROJ_VERSION:
        raise EnvironmentMismatch(f"pyproj {PYPROJ_VERSION} required, found {pyproj.__version__}")
    if pyproj.proj_version_str != PROJ_VERSION:
        raise EnvironmentMismatch(f"PROJ {PROJ_VERSION} required, found {pyproj.proj_version_str}")
    path = loaded_proj_library()
    digest = sha256_file(path)
    if digest != PROJ_LIBRARY_SHA256:
        raise EnvironmentMismatch(f"{path.name} SHA-256 is {digest}, expected {PROJ_LIBRARY_SHA256}")
    lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    lib.proj_info.restype = ProjInfo
    runtime = lib.proj_info().version.decode()
    if runtime != PROJ_VERSION:
        raise EnvironmentMismatch(f"loaded PROJ runtime reports {runtime}, expected {PROJ_VERSION}")
    switches = verify_elf_switches(path)
    shim = PreloadedShim(REPO_ROOT, SHIMMED)
    info = {
        "file": path.name,
        "sha256": digest,
        "runtime_version": runtime,
        "recorded_switches_count": len(switches),
        "libm_version": LIBM_VERSION,
        "shim_sha256": sha256_file(shim.path),
    }
    return info, shim


def run_step2(step1_path: Path, out_path: Path, mode: str) -> None:
    import pyproj

    shim = None
    proj_meta: dict = {
        "mode": mode,
        "pyproj_version": pyproj.__version__,
        "proj_version": pyproj.proj_version_str,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    if mode == "pinned":
        try:
            lib_info, shim = verify_pinned_proj(pyproj)
            proj_meta["proj_library"] = lib_info
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_step2_proj.py: {err}") from None

    transformer = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4978), pyproj.CRS.from_epsg(4979), always_xy=True
    )
    proj_meta["pipeline"] = transformer.definition
    if mode == "pinned" and transformer.definition != PIPELINE:
        raise SystemExit(f"unexpected PROJ pipeline: {transformer.definition!r}")

    step1 = json.loads(step1_path.read_text())
    before = shim.read() if shim is not None else None
    rows = []
    for epoch in step1["epochs"]:
        if epoch["status"] != 1:
            continue
        xyz = [hex_to_f64(word) for word in epoch["position_m_bits"]]
        lon, lat, alt = [float(v) for v in transformer.transform(*xyz, errcheck=True)]
        if not (math.isfinite(lon) and math.isfinite(lat) and math.isfinite(alt)):
            raise SystemExit(f"epoch {epoch['epoch_index']}: non-finite PROJ output {(lon, lat, alt)}")
        rows.append(
            {
                "epoch_index": epoch["epoch_index"],
                "lon_deg_bits": f64_to_hex(lon),
                "lat_deg_bits": f64_to_hex(lat),
                "alt_m_bits": f64_to_hex(alt),
            }
        )

    if shim is not None:
        after = shim.read()
        intercepted = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(after)}
        if any(intercepted.get(name, 0) <= 0 for name in SHIMMED) or intercepted["atan2"] != len(rows):
            raise SystemExit(
                f"portable-math shim served {intercepted} for {len(rows)} transforms; "
                "every PROJ atan, atan2 and hypot call must reach it"
            )
        proj_meta["intercepted_during_transform"] = {k: v for k, v in intercepted.items() if v > 0}

    payload = {
        "step": "chain1_step2_geodetic",
        "environment": proj_meta,
        "count": len(rows),
        "epochs": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    args = parser.parse_args()
    run_step2(args.input, args.out, args.mode)


if __name__ == "__main__":
    main()
