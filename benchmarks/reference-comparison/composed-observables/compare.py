"""Compare the composed-observables outputs and assemble results.json.

Runs in an environment holding both the sidereon binding and the multi-library
stack, so the horizon difference can be split by substituting one input at a
time.

Usage: python compare.py --work WORK_DIR --data DATA_DIR --out results.json
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import io
import json
import math
import os
import platform
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUST_EXAMPLE = ROOT / "crates" / "sidereon-core" / "examples" / "terrain_aware_observables.rs"
PY_EXAMPLE = ROOT / "examples" / "terrain-aware-observables" / "terrain_aware_observables.py"
MULTILIB = HERE / "multilib_observables.py"
FIELDS = ["azimuth_deg", "elevation_deg", "horizon_deg", "terrain_blocked", "range_m",
          "range_rate_m_s", "doppler_hz", "iono_m", "tropo_m"]
J2000 = np.datetime64("2000-01-01T12:00:00", "s")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    rows = {}
    with open(path) as handle:
        for record in csv.DictReader(handle):
            key = (float(record["epoch_j2000_s"]), record["satellite"])
            rows[key] = {f: (float(record[f]) if record[f] != "" else math.nan) for f in FIELDS}
    return rows


def read_horizon(path):
    with open(path) as handle:
        return np.array([float(r["horizon_deg"]) for r in csv.DictReader(handle)])


def gpst(epoch):
    return str(J2000 + np.timedelta64(int(epoch), "s")) + " GPST"


def where(key, row):
    return {"epoch": gpst(key[0]), "satellite": key[1],
            "azimuth_deg": float(f"{row['azimuth_deg']:.3f}"), "elevation_deg": float(f"{row['elevation_deg']:.3f}")}


def agreement(reference, other):
    common = sorted(set(reference) & set(other))
    out = {"rows_reference": len(reference), "rows_other": len(other), "rows_common": len(common)}
    for field in FIELDS:
        a = np.array([reference[k][field] for k in common])
        b = np.array([other[k][field] for k in common])
        both = np.isfinite(a) & np.isfinite(b)
        if field == "terrain_blocked":
            # NaN is an unknown verdict (every horizon sample of the bin a void).
            differ = [k for k, x, y in zip(common, a, b) if x != y and not (math.isnan(x) and math.isnan(y))]
            out[field] = {
                "disagreements": len(differ),
                "of": len(common),
                "unknown": int(np.sum(np.isnan(a) | np.isnan(b))),
                "cases": [dict(where(k, reference[k]), horizon_reference_deg=reference[k]["horizon_deg"],
                               horizon_other_deg=other[k]["horizon_deg"]) for k in differ[:8]],
            }
            continue
        diff = np.abs(a - b)
        if field == "azimuth_deg":
            diff = np.minimum(diff, 360.0 - diff)
        diff[~both] = -1.0
        index = int(np.argmax(diff))
        out[field] = {
            "max_abs_diff": float(diff[index]) if both.any() else None,
            "at": where(common[index], reference[common[index]]),
            "bit_equal": int(np.sum((a == b) & both)),
            "compared": int(both.sum()),
            "missing_in_one": int(np.sum(np.isfinite(a) != np.isfinite(b))),
        }
    return out


def summary_of(report):
    """Largest difference per field, or the number of flipped flags."""
    out = {}
    for field in FIELDS:
        entry = report[field]
        out[field] = entry["disagreements"] if field == "terrain_blocked" else entry["max_abs_diff"]
    return out


def horizon_agreement(a, b, step=1.0):
    """Largest horizon difference over the bins where both horizons are known."""
    unknown = np.isnan(a) | np.isnan(b)
    diff = np.where(unknown, -1.0, np.abs(a - b))
    index = int(np.argmax(diff))
    return {"max_abs_diff_deg": float(diff[index]), "azimuth_deg": index * step,
            "bit_equal_bins": int(np.sum(a == b)), "bins": len(a), "unknown_bins": int(unknown.sum())}


# Moves at or below this size (degrees, metres, m/s, Hz) are within the
# multi-library run-to-run envelope reported under "run_to_run".
NOISE_FLOOR = 1e-6


def changed_fields(careful, variant):
    """Fields a variant run moves, with the input that shows the largest move."""
    report = agreement(careful, variant)
    moved = {}
    for field in FIELDS:
        entry = report[field]
        if field == "terrain_blocked":
            if entry["disagreements"]:
                moved[field] = {"flipped": entry["disagreements"], "example": entry["cases"][:2]}
        elif (entry["max_abs_diff"] or 0.0) > NOISE_FLOOR or entry["missing_in_one"]:
            moved[field] = {"max_abs_diff": entry["max_abs_diff"], "at": entry["at"],
                            "values_lost": entry["missing_in_one"]}
    return moved


def horizon_attribution(config, data, work, rust_horizon, sidereon_example, multilib):
    """Split the multi-library horizon difference by substituting one input at a time."""
    import pyproj
    import sidereon

    settings = multilib.Settings(receiver_ecef_m=np.array(config["station"]["ecef_m"]))
    hgt = [data / p["file"] for p in config["products"] if p["role"] == "dem"]
    terrain = multilib.Terrain(hgt, data)
    lat, lon, bins = multilib.horizon_samples(settings)
    scipy_heights = terrain.orthometric(lon, lat, settings.variants)
    store = sidereon_example.load_terrain(hgt, work / "dted-python")
    gdal_kernel, _ = store.height_batch_with_validity(np.column_stack([lon, lat]))
    n_proj = terrain.ellipsoidal(lon, lat, np.zeros_like(lat))
    n_one_degree = sidereon.egm96_undulations_deg(np.column_stack([lat, lon]))
    full = multilib.horizon_from_heights(settings, lat, lon, scipy_heights + n_proj, bins)
    one_degree = multilib.horizon_from_heights(settings, lat, lon, scipy_heights + n_one_degree, bins)
    kernel = multilib.horizon_from_heights(settings, lat, lon, gdal_kernel + n_one_degree, bins)
    finite = np.isfinite(scipy_heights) & np.isfinite(gdal_kernel)
    return {
        "geoid_grid": {
            "note": "PROJ us_nga_egm96_15.tif (15 arc-minute) against the embedded EGM96 1-degree grid",
            "max_abs_undulation_diff_m": float(np.max(np.abs(n_proj - n_one_degree))),
            "horizon": horizon_agreement(full, one_degree),
        },
        "dem_interpolation": {
            "note": "scipy.ndimage.map_coordinates against the terrain store's GDAL-inverse bilinear kernel",
            "max_abs_height_diff_m": float(np.max(np.abs(scipy_heights - gdal_kernel)[finite])),
            "horizon": horizon_agreement(one_degree, kernel),
        },
        "sample_geometry": {
            "note": "pymap3d sample points and angles against Sidereon's, same heights and geoid",
            "horizon": horizon_agreement(kernel, rust_horizon),
        },
        "pyproj_version": pyproj.__version__,
    }


def ionex_receiver_height(config, data, rust, python, multilib):
    """Split the Rust and binding IONEX difference by the receiver height.

    The multi-library single-layer delay (map epochs not rotated) puts the
    receiver on the base sphere. Raising the base sphere to the receiver height,
    with the shell radius unchanged, gives the pierce point seen from the
    receiver instead.
    """
    import pymap3d

    keys = sorted(k for k in rust if math.isfinite(rust[k]["iono_m"]))
    lat0, lon0, h0 = pymap3d.ecef2geodetic(*config["station"]["ecef_m"])
    az = np.array([rust[k]["azimuth_deg"] for k in keys])
    el = np.array([rust[k]["elevation_deg"] for k in keys])
    t_utc = np.array([k[0] for k in keys]) - multilib.GPS_MINUS_UTC_S
    variants = multilib.Variants(ionex_earth_fixed=True)
    maps = multilib.IonexMaps(next(data / p["file"] for p in config["products"] if p["role"] == "ionex"))
    on_sphere = maps.slant_delay_m(lat0, lon0, az, el, t_utc, config["carrier_hz"], variants)
    maps.base_radius_km += h0 / 1000.0
    maps.shell_km -= h0 / 1000.0
    at_height = maps.slant_delay_m(lat0, lon0, az, el, t_utc, config["carrier_hz"], variants)
    return {
        "note": "the 4.6.0 binding's IONEX requests carry latitude and longitude only, so the binding "
                "evaluates at height 0; sidereon-core uses the receiver's ellipsoidal height",
        "receiver_height_m": float(h0),
        "sidereon_python_vs_height_0": largest(python, rust, keys, "iono_m", on_sphere),
        "sidereon_rust_vs_height_0": largest(rust, rust, keys, "iono_m", on_sphere),
        "sidereon_rust_vs_receiver_height": largest(rust, rust, keys, "iono_m", at_height),
    }


# TT - UTC from 2017-01-01: 37 s of leap seconds plus TT - TAI.
TT_MINUS_UTC_S = 69.184


def tropo_epoch(config, rust, sidereon_example):
    """Split the Rust and binding troposphere difference by the Niell epoch.

    sidereon-core takes Niell's day of year from the GPST label of the receive
    epoch. The binding takes Unix microseconds; the example passes the UTC
    instant (GPST - 18 s). Passing GPST - (TT - UTC) instead shows where the
    binding's day of year lies.
    """
    import sidereon

    receiver = np.array(config["station"]["ecef_m"])
    lat_deg, lon_deg, alt_km = sidereon.ecef_to_geodetic(receiver[None, :] / 1000.0)[0]
    height_m = alt_km * 1000.0
    met = sidereon_example.standard_meteorology(height_m, config["troposphere"]["relative_humidity"])
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    keys, delays, refused = [], [], 0
    for k in sorted(k for k in rust if math.isfinite(rust[k]["tropo_m"])):
        unix_us = math.floor((k[0] - TT_MINUS_UTC_S + sidereon_example.UNIX_J2000_S) * 1e6 + 0.5)
        try:
            delays.append(sidereon.tropo_slant_delay(
                math.radians(rust[k]["elevation_deg"]), lat, lon, height_m, *met, unix_us))
        except ValueError:
            refused += 1
            continue
        keys.append(k)
    return {
        "note": "the binding's Niell day of year lies TT - GPST (51.184 s) after sidereon-core's; "
                "sidereon_python in the agreement table passes the UTC instant",
        "sidereon_rust_vs_binding_at_gpst_minus_tt_minus_utc": largest(rust, rust, keys, "tropo_m",
                                                                       np.array(delays)),
        "binding_refused_epochs": refused,
    }


def largest(values, reference, keys, field, other):
    """Largest |values[k][field] - other| over ``keys``, located in ``reference``."""
    diff = np.abs(np.array([values[k][field] for k in keys]) - other)
    index = int(np.argmax(diff))
    return {"max_abs_diff": float(diff[index]), "at": where(keys[index], reference[keys[index]])}


def seam_probes(config, data, sidereon_example):
    """Direct checks of the library hand-offs that return a wrong value."""
    import georinex
    import pyproj
    import sidereon

    sp3 = next(data / p["file"] for p in config["products"] if p["role"] == "sp3")
    ds = georinex.load_sp3(sp3, None)
    v_records = sum(1 for line in open(sp3) if line.startswith("V"))
    velocity = ds["velocity"].values if "velocity" in ds else None
    sp3_probe = {
        "input": sp3.name,
        "velocity_records_in_file": v_records,
        "velocity_variable_present": velocity is not None,
        "velocity_values_nan": int(np.isnan(velocity).sum()) if velocity is not None else None,
        "velocity_values_total": int(velocity.size) if velocity is not None else None,
        "velocity_first_epoch_G01_dm_s": velocity[0, 0].tolist() if velocity is not None else None,
        "time_system_in_dataset": "time_system" in ds.attrs or "time_scale" in ds.attrs,
    }

    lon, lat = -118.1733, 34.2048
    bare = pyproj.Transformer.from_crs("EPSG:4326+5773", "EPSG:4979", always_xy=True, only_best=True)
    bare_h = bare.transform(lon, lat, 0.0)[2]
    pyproj.datadir.append_data_dir(str(data))
    gridded = pyproj.Transformer.from_crs("EPSG:4326+5773", "EPSG:4979", always_xy=True, only_best=True)
    geoid_probe = {
        "input": {"lon_deg": lon, "lat_deg": lat, "orthometric_height_m": 0.0},
        "without_grid": {"ellipsoidal_height_m": bare_h, "description": bare.description},
        "with_grid": {"ellipsoidal_height_m": gridded.transform(lon, lat, 0.0)[2]},
        "only_best_raised": False,
    }

    failures = []
    for second in range(86_400):
        unix_us = (1_710_892_800 + second) * 1_000_000
        try:
            sidereon.tropo_slant_delay(0.5, 0.6, -2.0, 424.0, 960.0, 285.0, 0.7, unix_us)
        except ValueError as error:
            failures.append((second, str(error)))
    windows = []
    for second, _ in failures:
        if windows and second == windows[-1][1] + 1:
            windows[-1][1] = second
        else:
            windows.append([second, second])
    hms = lambda s: f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    tropo_probe = {
        "function": "sidereon.tropo_slant_delay (sidereon 4.6.0); tropo_mapping_factors shares it",
        "day_scanned_utc": "2024-03-20, every second",
        "failing_seconds": len(failures),
        "failing_windows_utc": [[hms(a), hms(b)] for a, b in windows],
        "example_epoch_unix_us": (1_710_892_800 + failures[0][0]) * 1_000_000 if failures else None,
        "error": failures[0][1] if failures else None,
        "substitution_shift": substitution_shift(config, sidereon_example, windows[0][0] - 61) if windows else None,
    }
    ionex = next(data / p["file"] for p in config["products"] if p["role"] == "ionex")
    header = ionex.read_bytes().split(b"END OF HEADER")[0].decode()
    mapping = next(line[:60].strip() for line in header.splitlines() if "MAPPING FUNCTION" in line)
    return {"georinex_sp3_velocity": sp3_probe, "pyproj_geoid_without_grid": geoid_probe,
            "sidereon_python_tropo_epoch": tropo_probe, "ionex_mapping_function_header": mapping}


def substitution_shift(config, sidereon_example, second):
    """Change of the slant delay over the 60 s the example adds to a refused epoch.

    Measured from ``second`` (UTC seconds of 2024-03-20) to 60 s later, both
    outside the refused window, at the station with the example's meteorology.
    """
    import sidereon

    receiver = np.array(config["station"]["ecef_m"])
    lat_deg, lon_deg, alt_km = sidereon.ecef_to_geodetic(receiver[None, :] / 1000.0)[0]
    height_m = alt_km * 1000.0
    met = sidereon_example.standard_meteorology(height_m, config["troposphere"]["relative_humidity"])
    start_us = (1_710_892_800 + second) * 1_000_000
    shifts = {}
    for elevation_deg in (3.0, 5.0, 10.0, 30.0, 90.0):
        delay = [sidereon.tropo_slant_delay(math.radians(elevation_deg), math.radians(lat_deg),
                                            math.radians(lon_deg), height_m, *met, start_us + offset)
                 for offset in (0, 60_000_000)]
        shifts[f"{elevation_deg:g}"] = delay[1] - delay[0]
    hms = f"{second // 3600:02d}:{second % 3600 // 60:02d}:{second % 60:02d}"
    return {"from_utc": f"2024-03-20T{hms}", "to_utc_offset_s": 60, "delay_change_m_by_elevation_deg": shifts}


def python_code_lines(path):
    """Code lines of a Python file (no blanks, comments or docstrings), total and per definition."""
    source = path.read_text()
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                docstrings.update(range(first.lineno, first.end_lineno + 1))
    code = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                          tokenize.DEDENT, tokenize.ENDMARKER):
            continue
        for line in range(token.start[0], token.end[0] + 1):
            if line not in docstrings:
                code.add(line)
    per = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            per[node.name] = sum(1 for line in code if node.lineno <= line <= node.end_lineno)
    return {"total": len(code), "by_definition": per}


# Definitions that are command-line handling, output writing or timing rather
# than the pipeline itself.
CLI = {"Args", "parse_args", "check_settings", "parse_epoch", "write_rows", "write_horizon", "hgt_tile_id",
       "main", "Row", "Variants", "RepeatTimings", "time_repeats"}
# Steps each version writes itself because no library call covers them.
GLUE = {
    "sidereon_rust": {"horizon_mask", "horizon_samples", "horizon_from_heights", "horizon_at", "terrain_blocked"},
    "sidereon_python": {"horizon_mask", "standard_meteorology", "tropo_delay"},
    "multilib": {"rotate_z", "horizon_samples", "horizon_from_heights", "horizon_mask", "IonexMaps",
                 "_continued_fraction", "niell", "saastamoinen_zenith", "day_of_year", "Sp3Orbits",
                 "observables"},
}


def split_lines(name, counted):
    per = counted["by_definition"]
    cli = sum(v for k, v in per.items() if k in CLI)
    glue = sum(v for k, v in per.items() if k in GLUE[name])
    return dict(counted, cli_and_output=cli, pipeline=counted["total"] - cli, written_by_hand=glue)


def rust_code_lines(path):
    """Code lines of a Rust file before its test module, total and per definition."""
    lines = [line.strip() for line in path.read_text().split("#[cfg(test)]")[0].splitlines()]
    code = [line for line in lines if line and not line.startswith("//")]
    per, current = {}, None
    for line in lines:
        if line.startswith("fn ") or line.startswith("struct "):
            current = line.split()[1].split("(")[0].split("<")[0]
            per[current] = 0
        if current and line and not line.startswith("//"):
            per[current] += 1
    return {"total": len(code), "by_definition": per}


HANDOFFS = {
    "sidereon": {
        "libraries": ["sidereon-core (Rust) or sidereon 4.6.0 (Python binding) with NumPy"],
        "file_formats": ["SP3", "IONEX", "SRTM HGT (converted to DTED and a terrain store by Sidereon)"],
        "steps": [
            {"step": "SP3 -> satellite states", "call": "Sp3::parse / sidereon.load_sp3",
             "conversions": []},
            {"step": "IONEX -> TEC maps", "call": "Ionex::parse / sidereon.load_ionex", "conversions": []},
            {"step": "SRTM -> heights",
             "call": "data::hgt_to_dted, dted_tile_list_to_mmap_store, MmapTerrain::height_batch / MmapTerrain.height_batch_with_validity",
             "conversions": ["HGT tile -> DTED file -> terrain store (inside Sidereon)"]},
            {"step": "orthometric -> ellipsoidal", "call": "OrthometricHeightM::to_ellipsoidal_height_deg "
             "(embedded EGM96 1-degree) / sidereon.egm96_undulations_deg", "conversions": []},
            {"step": "horizon mask", "call": "glue: frame conversions, geometry::azimuth_elevation_rtklib",
             "conversions": ["Python: metres -> kilometres for ecef_to_geodetic/geodetic_to_ecef"]},
            {"step": "range, rate, Doppler, az/el", "call": "observables::predict_batch / sidereon.observe_batch",
             "conversions": []},
            {"step": "IONEX slant + troposphere", "call": "observables::observable_media_corrections / "
             "sidereon.ionex_slant_delay_results_at_instants + sidereon.tropo_slant_delay",
             "conversions": ["degrees -> radians", "Python: GPST J2000 s -> ClockInstant (GPST ns) for IONEX",
                             "Python: GPST J2000 s -> Unix microseconds UTC for the troposphere",
                             "Python: standard-atmosphere pressure and temperature computed by the caller"]},
        ],
    },
    "multilib": {
        "libraries": ["georinex", "SciPy", "NumPy", "pymap3d", "rasterio (GDAL)", "pyproj (PROJ)",
                      "gnssanalysis (pandas)"],
        "file_formats": ["SP3", "IONEX", "SRTM HGT", "GeoTIFF geoid grid (us_nga_egm96_15.tif)"],
        "steps": [
            {"step": "SP3 -> positions", "call": "georinex.load_sp3",
             "conversions": ["xarray.Dataset -> NumPy", "km -> m", "zero position -> NaN",
                             "datetime64 (GPST labels, scale dropped) -> J2000 seconds"]},
            {"step": "positions -> states", "call": "scipy.interpolate.BarycentricInterpolator per satellite "
             "and 11-node window, derivative for velocity", "conversions": ["window-relative seconds"]},
            {"step": "light time and Earth rotation", "call": "hand-written NumPy", "conversions": []},
            {"step": "az/el", "call": "pymap3d.ecef2geodetic, pymap3d.ecef2aer",
             "conversions": ["receiver ECEF -> geodetic tuple"]},
            {"step": "IONEX -> TEC maps", "call": "gnssanalysis.gn_io.ionex.read_ionex, get_param",
             "conversions": ["pandas MultiIndex frame -> NumPy cube", "header bytes -> floats",
                             "GPST -> UTC (18 s, by hand)"]},
            {"step": "IONEX slant delay", "call": "hand-written single-layer model", "conversions":
             ["degrees <-> radians"]},
            {"step": "SRTM -> heights", "call": "rasterio.open, rasterio.merge.merge, Affine inverse, "
             "scipy.ndimage.map_coordinates", "conversions": ["int16 -> float64 with NaN voids",
                                                              "pixel-corner affine -> posting index (half shift)"]},
            {"step": "orthometric -> ellipsoidal", "call": "pyproj.Transformer EPSG:4326+5773 -> EPSG:4979",
             "conversions": ["grid file installed into a PROJ data directory"]},
            {"step": "horizon mask", "call": "pymap3d.enu2ecef, ecef2geodetic, geodetic2ecef, ecef2aer",
             "conversions": []},
            {"step": "troposphere", "call": "hand-written transcription of RTKLIB tropmodel (Saastamoinen, "
             "standard atmosphere) and tropmapf/nmf (Niell)", "conversions": ["datetime64 -> day of year"]},
        ],
    },
}

LIBRARY_CHOICES = [
    {"name": "georinex", "role": "SP3 reader",
     "why": "most downloaded Python RINEX/SP3 reader on PyPI (about 31,000 downloads a month at "
            "selection, against about 2,000 for gnss_lib_py)"},
    {"name": "scipy", "role": "SP3 Lagrange interpolation, DEM bilinear interpolation",
     "why": "standard numerical library; BarycentricInterpolator is the stable form of the "
            "11-point Lagrange interpolation usual for SP3"},
    {"name": "pymap3d", "role": "geodetic, ENU and az/el conversions",
     "why": "the common dependency-free choice for ECEF/ENU/AER in Python (about 640,000 downloads a "
            "month); Skyfield works in celestial frames and has no direct SP3-ECEF path"},
    {"name": "rasterio", "role": "SRTM tile reader",
     "why": "the usual Python front end to GDAL (about 8 million downloads a month); wheels bundle GDAL"},
    {"name": "pyproj", "role": "EGM96 geoid to ellipsoidal heights",
     "why": "the Python front end to PROJ, which ships the EGM96 grid as us_nga_egm96_15.tif"},
    {"name": "gnssanalysis", "role": "IONEX reader",
     "why": "Geoscience Australia's Ginan toolkit reader; the only maintained IONEX parser on PyPI "
            "with more than a few dozen monthly downloads at selection (ionex-reader was first "
            "released weeks before)"},
    {"name": "troposphere", "role": "Saastamoinen + Niell",
     "why": "no maintained Python package with Linux aarch64 wheels (pyrtklib and pygnss ship x86_64 "
            "only), so the model is a transcription of RTKLIB tropmodel and tropmapf/nmf: its standard "
            "atmosphere (273.16 K, Berg's pressure lapse) and vapour-pressure expression are RTKLIB's, "
            "and only the Niell coefficient tables are Niell's published values. sidereon-core "
            "reproduces the same RTKLIB arithmetic, so this field is not an independent model"},
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    work, data = Path(args.work), Path(args.data)
    config = json.loads((HERE / "config.json").read_text())

    rust = read_rows(work / "rust.csv")
    python = read_rows(work / "sidereon-python.csv")
    multi = read_rows(work / "multilib.csv")
    rust_h = read_horizon(work / "rust_horizon.csv")
    python_h = read_horizon(work / "sidereon-python_horizon.csv")
    multi_h = read_horizon(work / "multilib_horizon.csv")
    sidereon_example = load("terrain_aware_observables", PY_EXAMPLE)
    multilib = load("multilib_observables", MULTILIB)

    variants = {}
    for name in ["ionex_earth_fixed", "ionex_gpst_epochs", "dem_corner_registration", "no_geoid_grid",
                 "sp3_velocity_field", "no_light_time"]:
        path = work / f"multilib-{name}.csv"
        if path.exists():
            variants[name] = {"rows": read_rows(path), "horizon": read_horizon(work / f"multilib-{name}_horizon.csv")}

    earth_fixed = variants["ionex_earth_fixed"]["rows"]
    # The probes build a PROJ transformer before any grid directory is installed.
    probes = seam_probes(config, data, sidereon_example)
    results = {
        "row": "composed-observables",
        "sidereon": {"version": "4.6.0", "commit": os.environ.get("SIDEREON_COMMIT") or git_commit(),
                     "rust_example": "crates/sidereon-core/examples/terrain_aware_observables.rs",
                     "python_example": "examples/terrain-aware-observables/terrain_aware_observables.py",
                     "python_package": "sidereon==4.6.0 from PyPI"},
        "inputs": config,
        "rows": {"sidereon_rust": len(rust), "sidereon_python": len(python), "multilib": len(multi),
                 "terrain_blocked": {"sidereon_rust": blocked(rust), "sidereon_python": blocked(python),
                                     "multilib": blocked(multi)}},
        "agreement": {
            "bit_exact_reference": False,
            "note": "the multi-library stack is not a reference Sidereon reproduces; differences are reported",
            "sidereon_rust_vs_sidereon_python": {"rows": agreement(rust, python),
                                                 "horizon": horizon_agreement(rust_h, python_h)},
            "sidereon_rust_vs_multilib": {"rows": agreement(rust, multi), "horizon": horizon_agreement(rust_h, multi_h)},
            "field_notes": {
                "tropo_m": "transcription check, not a cross-library result: the multi-library troposphere "
                           "transcribes RTKLIB tropmodel and tropmapf/nmf, the arithmetic sidereon-core "
                           "reproduces",
            },
            "run_to_run": {
                "note": "the same command run twice in fresh processes, one thread",
                "sidereon_rust": summary_of(agreement(rust, read_rows(work / "rust-repeat.csv"))),
                "multilib": summary_of(agreement(multi, read_rows(work / "multilib-repeat.csv"))),
            },
            "ionex_attribution": {
                "rotation_effect": changed_fields(multi, earth_fixed).get("iono_m"),
                "multilib_earth_fixed_vs_sidereon_python": agreement(python, earth_fixed)["iono_m"],
                "multilib_earth_fixed_vs_sidereon_rust": agreement(rust, earth_fixed)["iono_m"],
                "receiver_height": ionex_receiver_height(config, data, rust, python, multilib),
            },
            "troposphere_attribution": {"niell_epoch": tropo_epoch(config, rust, sidereon_example)},
            "horizon_attribution": horizon_attribution(config, data, work, rust_h, sidereon_example, multilib),
        },
        "seams": {
            "variant_runs": {name: {"moved": changed_fields(multi, v["rows"]),
                                    "horizon": horizon_agreement(multi_h, v["horizon"])}
                             for name, v in variants.items() if name != "ionex_earth_fixed"},
            "probes": probes,
        },
        "code": {
            "note": "code lines without blanks, comments or docstrings; pipeline excludes command-line "
                    "handling, output writing and timing; written_by_hand counts the definitions that do "
                    "a step no library call covers (multilib: also the Niell tables at module level)",
            "sidereon_rust": split_lines("sidereon_rust", rust_code_lines(RUST_EXAMPLE)),
            "sidereon_python": split_lines("sidereon_python", python_code_lines(PY_EXAMPLE)),
            "multilib": split_lines("multilib", python_code_lines(MULTILIB)),
        },
        "handoffs": HANDOFFS,
        "library_choices": LIBRARY_CHOICES,
        "environment": environment(),
    }
    timings, refused = {}, {}
    for path in sorted(work.glob("timing-*.json")):
        timing = json.loads(path.read_text())
        if timing.get("refused"):
            refused[path.stem.removeprefix("timing-")] = timing
            continue
        for stage in ("horizon_s", "window_s", "single_epoch_s"):
            if isinstance(timing.get(stage), list):
                timing[stage.removesuffix("_s")] = summary(timing.pop(stage))
        timings[path.stem.removeprefix("timing-")] = timing
    results["timings"] = timings
    if refused:
        results["timings_refused"] = refused
    Path(args.out).write_text(json.dumps(results, indent=2, default=float) + "\n")


def summary(samples):
    import statistics

    if len(samples) == 1:
        only = samples[0]
        return {"median_s": only, "q1_s": only, "q3_s": only, "iqr_s": 0.0, "min_s": only,
                "n": 1, "samples_s": samples}
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {"median_s": median, "q1_s": q1, "q3_s": q3, "iqr_s": q3 - q1, "min_s": min(samples),
            "n": len(samples), "samples_s": samples}


def blocked(rows):
    return int(sum(1 for r in rows.values() if r["terrain_blocked"] == 1.0))


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    from importlib import metadata

    names = ["sidereon", "numpy", "scipy", "georinex", "xarray", "pandas", "pymap3d", "rasterio",
             "pyproj", "gnssanalysis", "affine"]
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    import pyproj
    import rasterio

    versions["gdal"] = rasterio.__gdal_version__
    versions["proj"] = pyproj.proj_version_str
    cpu = None
    try:
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        cpu = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in cpu.splitlines() if ":" in line)
               if k.strip() in ("Architecture", "Model name", "CPU(s)", "CPU max MHz")}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"python": platform.python_version(), "machine": platform.machine(), "system": platform.platform(),
            "cpu": cpu, "rustc": os.environ.get("RUSTC_VERSION"), "pinned_core": os.environ.get("CORE"),
            "threads": "OMP/OPENBLAS/MKL/RAYON_NUM_THREADS=1, taskset to one core",
            "packages": versions}


if __name__ == "__main__":
    main()
