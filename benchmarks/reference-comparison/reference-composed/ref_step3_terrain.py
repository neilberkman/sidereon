"""Reference Chain 1 Step 3 wrapper (pinned GDAL 3.10.3 binary or ordinary PyPI rasterio/GDAL).

In --mode pinned: verifies the preloaded portable libm 0.2.16 shim, verifies
compiler switches (-ffp-contract=off -fno-fast-math) on both libgdal.so and the
compiled ref_step3_gdal_dted C driver, and invokes ref_step3_gdal_dted under
DTED_APPLY_PIXEL_IS_POINT=FALSE (which itself verifies the resolved runtime
libgdal path and preloaded shim via dladdr/dlsym), streaming exact 64-bit hex
coordinates.

In --mode ordinary: invokes rasterio's bundled libgdal (GDALInvGeoTransform,
GDALApplyGeoTransform, GDALRasterInterpolateAtPoint with GRIORA_Bilinear and
DTED_APPLY_PIXEL_IS_POINT=FALSE) directly on the DTED tile so compiler FMA
contraction in the ordinary PyPI wheel is measured rather than bypassed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import (
    EnvironmentMismatch,
    GDAL_VERSION,
    LIBM_VERSION,
    PreloadedShim,
    f64_to_hex,
    hex_to_f64,
    sha256_file,
    verify_elf_switches,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
GDAL_SHIMMED = ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "hypot", "pow", "exp")
GDAL_OF_RASTER = 0x02
GRIORA_BILINEAR = 1


def run_pinned(step2_path: Path, tile_path: Path, out_path: Path, gdal_bin: Path, libgdal: Path) -> None:
    if not libgdal.is_file():
        raise SystemExit(f"missing pinned libgdal: {libgdal}")
    if not gdal_bin.is_file():
        raise SystemExit(f"missing pinned gdal driver: {gdal_bin}")
    libgdal_real = libgdal.resolve(strict=True)
    try:
        shim = PreloadedShim(REPO_ROOT, GDAL_SHIMMED)
        libgdal_switches = verify_elf_switches(libgdal_real)
        bin_switches = verify_elf_switches(gdal_bin)
    except EnvironmentMismatch as err:
        raise SystemExit(f"ref_step3_terrain.py: {err}") from None

    step2 = json.loads(step2_path.read_text())
    stdin_lines = [
        f"{row['epoch_index']} {row['lon_deg_bits']} {row['lat_deg_bits']}\n"
        for row in step2["epochs"]
    ]
    env = dict(os.environ)
    env["DTED_APPLY_PIXEL_IS_POINT"] = "FALSE"
    proc = subprocess.run(
        [str(gdal_bin), str(tile_path), str(libgdal_real)],
        input="".join(stdin_lines),
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ref_step3_gdal_dted exited {proc.returncode}: {proc.stderr.strip()}")

    rows = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        idx_s, h_hex, px_hex, ln_hex = line.split()
        rows.append(
            {
                "epoch_index": int(idx_s),
                "terrain_height_m_bits": h_hex,
                "pixel_bits": px_hex,
                "line_bits": ln_hex,
            }
        )
    if len(rows) != len(step2["epochs"]):
        raise SystemExit(f"GDAL returned {len(rows)} rows for {len(step2['epochs'])} inputs")

    payload = {
        "step": "chain1_step3_terrain",
        "environment": {
            "mode": "pinned",
            "gdal_version": GDAL_VERSION,
            "dted_apply_pixel_is_point": "FALSE",
            "libgdal_file": libgdal_real.name,
            "libgdal_sha256": sha256_file(libgdal_real),
            "recorded_switches_count": len(libgdal_switches),
            "gdal_bin_sha256": sha256_file(gdal_bin),
            "gdal_bin_switches_count": len(bin_switches),
            "libm_version": LIBM_VERSION,
            "shim_sha256": sha256_file(shim.path),
            "runtime_libgdal_verified": True,
        },
        "count": len(rows),
        "epochs": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def find_rasterio_libgdal() -> tuple[Path, str, str]:
    """Locate the libgdal shared library loaded by the installed rasterio package."""
    import rasterio

    rio_ver = rasterio.__version__
    gdal_ver = rasterio.__gdal_version__
    libs_dir = Path(rasterio.__file__).resolve().parent.parent / "rasterio.libs"
    if libs_dir.is_dir():
        matches = sorted(libs_dir.glob("libgdal*.so*"))
        if matches:
            return matches[0].resolve(strict=True), rio_ver, gdal_ver
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and Path(fields[5]).name.startswith("libgdal"):
                candidate = Path(fields[5])
                if candidate.is_file():
                    return candidate.resolve(strict=True), rio_ver, gdal_ver
    raise SystemExit("cannot locate rasterio's bundled libgdal shared library")


def bind_gdal_c_api(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.CPLSetConfigOption.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.CPLSetConfigOption.restype = None
    lib.GDALAllRegister.argtypes = []
    lib.GDALAllRegister.restype = None
    lib.GDALVersionInfo.argtypes = [ctypes.c_char_p]
    lib.GDALVersionInfo.restype = ctypes.c_char_p
    lib.GDALOpenEx.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.GDALOpenEx.restype = ctypes.c_void_p
    lib.GDALClose.argtypes = [ctypes.c_void_p]
    lib.GDALClose.restype = None
    lib.GDALGetGeoTransform.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.GDALGetGeoTransform.restype = ctypes.c_int
    lib.GDALInvGeoTransform.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.GDALInvGeoTransform.restype = ctypes.c_int
    lib.GDALGetRasterBand.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.GDALGetRasterBand.restype = ctypes.c_void_p
    lib.GDALApplyGeoTransform.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.GDALApplyGeoTransform.restype = None
    lib.GDALRasterInterpolateAtPoint.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.GDALRasterInterpolateAtPoint.restype = ctypes.c_int
    return lib


def run_ordinary(step2_path: Path, tile_path: Path, out_path: Path) -> None:
    lib_path, rio_ver, gdal_ver = find_rasterio_libgdal()
    lib = bind_gdal_c_api(lib_path)

    lib.CPLSetConfigOption(b"DTED_APPLY_PIXEL_IS_POINT", b"FALSE")
    lib.GDALAllRegister()
    runtime_gdal_ver = lib.GDALVersionInfo(b"RELEASE_NAME").decode()

    drivers = (ctypes.c_char_p * 2)(b"DTED", None)
    ds = lib.GDALOpenEx(str(tile_path).encode(), GDAL_OF_RASTER, drivers, None, None)
    if not ds:
        raise SystemExit(f"GDALOpenEx failed on {tile_path}")

    rows = []
    try:
        gt = (ctypes.c_double * 6)()
        inv = (ctypes.c_double * 6)()
        if lib.GDALGetGeoTransform(ds, gt) != 0 or lib.GDALInvGeoTransform(gt, inv) == 0:
            raise SystemExit(f"GDAL geo-transform failed on {tile_path}")
        band = lib.GDALGetRasterBand(ds, 1)
        if not band:
            raise SystemExit(f"GDALGetRasterBand failed on {tile_path}")

        step2 = json.loads(step2_path.read_text())
        c_px = ctypes.c_double()
        c_ln = ctypes.c_double()
        c_val = ctypes.c_double()
        for row in step2["epochs"]:
            lon = hex_to_f64(row["lon_deg_bits"])
            lat = hex_to_f64(row["lat_deg_bits"])
            lib.GDALApplyGeoTransform(inv, lon, lat, ctypes.byref(c_px), ctypes.byref(c_ln))
            err = lib.GDALRasterInterpolateAtPoint(
                band, c_px.value, c_ln.value, GRIORA_BILINEAR, ctypes.byref(c_val), None
            )
            if err != 0:
                raise SystemExit(
                    f"GDALRasterInterpolateAtPoint failed (err={err}) at epoch {row['epoch_index']}"
                )
            rows.append(
                {
                    "epoch_index": row["epoch_index"],
                    "terrain_height_m_bits": f64_to_hex(c_val.value),
                    "pixel_bits": f64_to_hex(c_px.value),
                    "line_bits": f64_to_hex(c_ln.value),
                }
            )
    finally:
        lib.GDALClose(ds)

    payload = {
        "step": "chain1_step3_terrain",
        "environment": {
            "mode": "ordinary",
            "rasterio_version": rio_ver,
            "gdal_version": runtime_gdal_ver or gdal_ver,
            "dted_apply_pixel_is_point": "FALSE",
            "libgdal_file": lib_path.name,
            "libgdal_sha256": sha256_file(lib_path),
            "interpolation": (
                "GDALInvGeoTransform + GDALApplyGeoTransform + "
                "GDALRasterInterpolateAtPoint(GRIORA_Bilinear)"
            ),
        },
        "count": len(rows),
        "epochs": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    parser.add_argument("--gdal-bin", type=Path)
    parser.add_argument("--libgdal", type=Path)
    args = parser.parse_args()
    if args.mode == "pinned":
        if not args.gdal_bin or not args.libgdal:
            raise SystemExit("--gdal-bin and --libgdal are required in pinned mode")
        run_pinned(args.input, args.tile, args.out, args.gdal_bin, args.libgdal)
    else:
        run_ordinary(args.input, args.tile, args.out)


if __name__ == "__main__":
    main()
