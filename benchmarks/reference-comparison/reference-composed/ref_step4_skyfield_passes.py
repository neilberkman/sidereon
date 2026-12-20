"""Reference Chain 1 Step 4: satellite passes and topocentric look angles from TLEs.

Uses python-sgp4 under Skyfield `find_events` (rise, culmination, set) and
`(sat - topos).at(t).altaz()` at those event times. Reads station coordinates
strictly as binary64 hex bits from Step 2's output JSON and TLEs from the
original TLE file.

In --mode pinned, enforces Skyfield 1.54, NumPy 2.5.5 (FlexiBLAS NETLIB, scalar
kernels, -ffp-contract=off), python-sgp4 2.22 accelerated C++ extension
importing portable_sin/portable_cos (not platform sin/cos/sincos), and the
preloaded portable libm 0.2.16 shim.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
from functools import partial
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import (
    EnvironmentMismatch,
    LIBM_VERSION,
    NUMPY_VERSION,
    PreloadedShim,
    SGP4_VERSION,
    SKYFIELD_VERSION,
    f64_to_hex,
    hex_to_f64,
    sha256_file,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
SHIMMED = ("sin", "cos", "asin", "acos", "atan2", "hypot")


def unix_us(t) -> int:
    delta = t.utc_datetime() - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def verify_pinned_skyfield_env() -> tuple[dict, PreloadedShim]:
    import jplephem
    import sgp4
    from sgp4 import vallado_cpp
    from sgp4.api import accelerated
    import skyfield
    from numpy._core import _multiarray_umath
    from threadpoolctl import threadpool_info

    if skyfield.__version__ != SKYFIELD_VERSION:
        raise EnvironmentMismatch(f"skyfield {SKYFIELD_VERSION} required, found {skyfield.__version__}")
    if np.__version__ != NUMPY_VERSION:
        raise EnvironmentMismatch(f"numpy {NUMPY_VERSION} required, found {np.__version__}")
    if sgp4.__version__ != SGP4_VERSION or not accelerated:
        raise EnvironmentMismatch(
            f"accelerated sgp4 {SGP4_VERSION} required, found {sgp4.__version__} (accelerated={accelerated})"
        )

    config = np.__config__.CONFIG
    blas = config["Build Dependencies"]["blas"]
    compiler = config["Compilers"]["c"]
    baseline = _multiarray_umath.__cpu_baseline__
    dispatch = _multiarray_umath.__cpu_dispatch__
    if (
        blas["name"] != "flexiblas"
        or "-ffp-contract=off" not in compiler.get("args", "").split()
        or baseline
        or dispatch
    ):
        raise EnvironmentMismatch("NumPy requires FlexiBLAS and scalar kernels with -ffp-contract=off")

    probe = np.ones((16, 16), dtype=np.float64)
    np.dot(probe, probe)
    loaded = [item for item in threadpool_info() if item["internal_api"] == "flexiblas"]
    if not loaded or any(
        item["version"] != blas["version"]
        or item["current_backend"] != "NETLIB"
        or item["loaded_backends"] != ["NETLIB"]
        for item in loaded
    ):
        raise EnvironmentMismatch(f"NumPy must load FlexiBLAS NETLIB, got {loaded!r}")

    ext_path = Path(vallado_cpp.__file__).resolve(strict=True)
    nm_out = subprocess.check_output(["nm", "-u", str(ext_path)], text=True)
    imports = {line.split()[-1].split("@")[0] for line in nm_out.splitlines() if line.strip()}
    for required in ("portable_sin", "portable_cos"):
        if required not in imports:
            raise EnvironmentMismatch(f"{ext_path} does not import {required}")
    for forbidden in ("sin", "cos", "sincos"):
        if forbidden in imports:
            raise EnvironmentMismatch(f"{ext_path} imports platform {forbidden}")

    shim = PreloadedShim(REPO_ROOT, SHIMMED)
    lib_path = os.environ.get("PORTABLE_MATH_LIBRARY")
    if not lib_path or Path(lib_path).resolve(strict=True) != shim.path:
        raise EnvironmentMismatch("PORTABLE_MATH_LIBRARY must point to the preloaded shim")
    process = ctypes.CDLL(None)
    from hexfloat import symbol_owner
    for pname in ("portable_sin", "portable_cos", "portable_atan2", "portable_pow"):
        if symbol_owner(getattr(process, pname)) != shim.path:
            raise EnvironmentMismatch(f"{pname} does not resolve to the preloaded shim {shim.path}")

    info = {
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_accelerated": bool(accelerated),
        "sgp4_extension_sha256": sha256_file(ext_path),
        "jplephem": jplephem.__version__,
        "numpy": np.__version__,
        "flexiblas_version": loaded[0]["version"],
        "flexiblas_backend": loaded[0]["current_backend"],
        "libm_version": LIBM_VERSION,
        "shim_sha256": sha256_file(shim.path),
    }
    return info, shim


def configure_pinned_skyfield() -> None:
    from skyfield import functions, relativity

    shim = ctypes.CDLL(os.environ["PORTABLE_MATH_LIBRARY"])
    transcendentals = {}
    for name, native, arity in (
        ("sin", "sin", 1),
        ("cos", "cos", 1),
        ("arcsin", "asin", 1),
        ("arccos", "acos", 1),
        ("arctan2", "atan2", 2),
        ("hypot", "hypot", 2),
    ):
        func = getattr(shim, native)
        func.restype = ctypes.c_double
        func.argtypes = [ctypes.c_double] * arity
        transcendentals[name] = np.vectorize(func, otypes=[np.float64])
    for module_name in (
        "earthlib",
        "eclipselib",
        "framelib",
        "functions",
        "nutationlib",
        "positionlib",
        "precessionlib",
        "relativity",
        "sgp4lib",
        "timelib",
        "toposlib",
    ):
        module = importlib.import_module("skyfield." + module_name)
        for attr, value in transcendentals.items():
            if hasattr(module, attr):
                setattr(module, attr, value)
    functions.einsum = relativity.einsum = partial(np.einsum, dtype=np.float64, optimize=False)


def parse_tle_catalog(path: Path) -> dict[str, tuple[str, str, str]]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    out = {}
    for idx in range(0, len(lines), 3):
        name, l1, l2 = lines[idx], lines[idx + 1], lines[idx + 2]
        norad = l1[2:7].strip()
        out[norad] = (name, l1, l2)
    return out


def group_passes(times, codes, peaks, start_t, end_t, opening_el, closing_el, mask_deg: float):
    """Group Skyfield find_events rise(0)/culmination(1)/set(2) into complete passes."""
    up_at_open = (opening_el[1] > mask_deg) if opening_el[0] == mask_deg else (opening_el[0] > mask_deg)
    down_at_close = closing_el[1] == mask_deg and closing_el[0] > mask_deg

    groups: list[list[tuple[object, int]]] = []
    current: list[tuple[object, int]] = []
    for t_ev, code in zip(times, codes):
        current.append((t_ev, int(code)))
        if int(code) == 2:
            groups.append(current)
            current = []
    if current or not groups:
        groups.append(current)

    passes = []
    for group_idx, rows in enumerate(groups):
        if rows and rows[-1][1] == 2:
            set_t = rows[-1][0]
        elif down_at_close:
            set_t = end_t
        else:
            continue
        rise_pair = next((pair for pair in rows if pair[1] == 0), None)
        clamped = group_idx == 0 and rise_pair is None and up_at_open
        if clamped:
            rise_t = start_t
        elif rise_pair is not None:
            rise_t = rise_pair[0]
        else:
            continue
        rise_us = unix_us(rise_t)
        candidates = [
            (t_ev, float(peaks[float(t_ev.tt)]))
            for t_ev, code in rows
            if code == 1 and unix_us(t_ev) >= rise_us
        ]
        if clamped:
            candidates.append((start_t, float(opening_el[0])))
        if not candidates:
            continue
        culm_t, max_el = max(candidates, key=lambda item: (item[1], -unix_us(item[0])))
        passes.append((rise_t, culm_t, set_t, max_el))
    return passes


def utc_parts(t) -> tuple[list[int], str]:
    y, mo, da, hr, mn, sec = t.utc
    return [int(y), int(mo), int(da), int(hr), int(mn)], f64_to_hex(float(sec))


def run_step4(
    step2_path: Path,
    tle_path: Path,
    config_path: Path,
    out_path: Path,
    mode: str,
    whole_us_events: bool,
) -> None:
    import sgp4
    from sgp4.api import accelerated
    import skyfield
    from skyfield import sgp4lib
    from skyfield.api import EarthSatellite, load, wgs84

    shim = None
    env_meta: dict = {
        "mode": mode,
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_accelerated": bool(accelerated),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "whole_us_events": whole_us_events,
    }
    if mode == "pinned":
        try:
            pinned_info, shim = verify_pinned_skyfield_env()
            env_meta.update(pinned_info)
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_step4_skyfield_passes.py: {err}") from None
        configure_pinned_skyfield()

    config = json.loads(config_path.read_text())
    chain1_cfg = config["chain1"]
    step2 = json.loads(step2_path.read_text())
    station_idx = int(chain1_cfg["station_epoch_index"])
    station_row = next(row for row in step2["epochs"] if row["epoch_index"] == station_idx)
    lon_deg = hex_to_f64(station_row["lon_deg_bits"])
    lat_deg = hex_to_f64(station_row["lat_deg_bits"])
    alt_m = hex_to_f64(station_row["alt_m_bits"])
    mask_deg = hex_to_f64(chain1_cfg["elevation_mask_deg_bits"])

    catalog = parse_tle_catalog(tle_path)
    ts = load.timescale(builtin=True)
    topos = wgs84.latlon(lat_deg, lon_deg, elevation_m=alt_m)
    t0 = ts.utc(*chain1_cfg["pass_window_utc"]["start"])
    t1 = ts.utc(*chain1_cfg["pass_window_utc"]["end"])

    before = shim.read() if shim is not None else None
    passes_out = []
    events_out = []

    for norad in chain1_cfg["satellites"]:
        name, l1, l2 = catalog[norad]
        sat = EarthSatellite(l1, l2, ts=ts)
        peaks: dict[float, float] = {}
        opening_el = None
        closing_el = None
        orig_find_maxima = sgp4lib.find_maxima

        def collect_maxima(a_t0, a_t1, altitude, epsilon, num):
            nonlocal opening_el, closing_el
            m_times, m_vals = orig_find_maxima(a_t0, a_t1, altitude, epsilon, num)
            for tt_v, val in zip(m_times.tt, m_vals):
                peaks[float(tt_v)] = float(val)
            opening_el = altitude(ts.tt_jd(np.array([t0.tt, np.nextafter(t0.tt, t1.tt)])))
            closing_el = altitude(ts.tt_jd(np.array([np.nextafter(t1.tt, t0.tt), t1.tt])))
            return m_times, m_vals

        sgp4lib.find_maxima = collect_maxima
        try:
            ev_times, ev_codes = sat.find_events(topos, t0, t1, altitude_degrees=mask_deg)
        finally:
            sgp4lib.find_maxima = orig_find_maxima

        grouped = group_passes(ev_times, ev_codes, peaks, t0, t1, opening_el, closing_el, mask_deg)
        for pass_idx, (rise_t, culm_t, set_t, max_el) in enumerate(grouped):
            passes_out.append(
                {
                    "norad": norad,
                    "name": name,
                    "pass_index": pass_idx,
                    "aos_unix_us": unix_us(rise_t),
                    "culmination_unix_us": unix_us(culm_t),
                    "los_unix_us": unix_us(set_t),
                    "aos_tt_jd_bits": f64_to_hex(float(rise_t.tt)),
                    "culmination_tt_jd_bits": f64_to_hex(float(culm_t.tt)),
                    "los_tt_jd_bits": f64_to_hex(float(set_t.tt)),
                    "max_elevation_deg_bits": f64_to_hex(max_el),
                }
            )
            for kind, t_ev in (("rise", rise_t), ("culmination", culm_t), ("set", set_t)):
                ev_us = unix_us(t_ev)
                t_eval = (
                    ts.from_datetime(EPOCH + timedelta(microseconds=ev_us))
                    if whole_us_events
                    else t_ev
                )
                alt, az, dist = (sat - topos).at(t_eval).altaz()
                civil, sec_bits = utc_parts(t_eval)
                events_out.append(
                    {
                        "norad": norad,
                        "pass_index": pass_idx,
                        "kind": kind,
                        "unix_us": ev_us,
                        "eval_tt_jd_bits": f64_to_hex(float(t_eval.tt)),
                        "utc_civil": civil,
                        "utc_sec_bits": sec_bits,
                        "elevation_deg_bits": f64_to_hex(float(alt.degrees)),
                        "azimuth_deg_bits": f64_to_hex(float(az.degrees)),
                        "range_km_bits": f64_to_hex(float(dist.km)),
                    }
                )

    if shim is not None:
        after = shim.read()
        intercepted = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(after)}
        if any(intercepted.get(sym, 0) <= 0 for sym in ("sin", "cos", "atan2", "hypot")):
            raise SystemExit(f"portable-math shim intercepted too few calls: {intercepted}")
        env_meta["intercepted_during_run"] = {k: v for k, v in intercepted.items() if v > 0}

    payload = {
        "step": "chain1_step4_passes",
        "environment": env_meta,
        "station": {
            "epoch_index": station_idx,
            "lon_deg_bits": station_row["lon_deg_bits"],
            "lat_deg_bits": station_row["lat_deg_bits"],
            "alt_m_bits": station_row["alt_m_bits"],
        },
        "pass_count": len(passes_out),
        "event_count": len(events_out),
        "passes": passes_out,
        "events": events_out,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step2", type=Path, required=True)
    parser.add_argument("--tle", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    parser.add_argument("--whole-us-events", action="store_true")
    args = parser.parse_args()
    run_step4(args.step2, args.tle, args.config, args.out, args.mode, args.whole_us_events)


if __name__ == "__main__":
    main()
