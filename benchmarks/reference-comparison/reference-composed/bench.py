"""Timing harness for the reference-composed workflows (invoked by run.sh --timings).

Follows the benchmark method:
- Compares ordinary installs of the reference libraries against Sidereon Rust
  (release build) and the published `sidereon==4.6.0` Python package.
- Single-threaded everywhere (`OMP/OPENBLAS/MKL/RAYON/FLEXIBLAS_NUM_THREADS=1`,
  JVM `-XX:ActiveProcessorCount=1`), pinned to one core via `taskset -c`.
- Uses each reference's documented fast path (vectorized pyproj/NumPy/Skyfield,
  C-accelerated `SatrecArray.sgp4`, compiled RTKLIB with `-O2` parsing inputs
  once before warm iterations, in-JVM warmed Orekit), with zero disk re-reads,
  subprocess spawns, or JSON/hex serialization inside timed warm loops.
- Reports warm median and interquartile range after real warm-up, and cold
  start separately.
- Waits until the 1-minute load average is below `--max-load` (default 4.0)
  before each measurement and records the load before and after. If the host
  stays busy for `--max-wait` seconds, writes a refusal record and exits 3.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from hexfloat import f64_to_hex, hex_to_f64

REFUSED_EXIT = 3


class LoadTooHigh(Exception):
    """The one-minute load average stayed at or above max_load for max_wait_s."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wait_for_quiet(max_load: float, log: list, max_wait_s: float, poll_s: float = 30.0) -> None:
    waited = 0.0
    started = utc_now()
    seen = []
    while (load := os.getloadavg()[0]) >= max_load:
        seen.append(load)
        if waited >= max_wait_s:
            raise LoadTooHigh(
                {
                    "max_load": max_load,
                    "waited_s": waited,
                    "from_utc": started,
                    "to_utc": utc_now(),
                    "one_minute_load_min": min(seen),
                    "one_minute_load_max": max(seen),
                    "polls": len(seen),
                }
            )
        time.sleep(poll_s)
        waited += poll_s
    log.append({"waited_s": waited, "load_before": os.getloadavg()})


def summary(samples: list[float]) -> dict:
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return {
        "median_s": median,
        "q1_s": q1,
        "q3_s": q3,
        "iqr_s": q3 - q1,
        "min_s": min(samples),
        "n": len(samples),
        "samples_s": samples,
    }


def eval_step2_geodetic_vec(transformer, xs, ys, zs):
    """Vectorized pyproj ECEF -> WGS84 geodetic transform."""
    import numpy as np

    lons, lats, alts = transformer.transform(xs, ys, zs, errcheck=True)
    return (
        np.asarray(lons, dtype=np.float64),
        np.asarray(lats, dtype=np.float64),
        np.asarray(alts, dtype=np.float64),
    )


def eval_step3_terrain_vec(band, inv_transform, lons, lats):
    """Vectorized NumPy bilinear interpolation on a rasterio DTED band with edge clamping."""
    import numpy as np

    height, width = band.shape
    px = inv_transform.a * lons + inv_transform.b * lats + inv_transform.c
    ln = inv_transform.d * lons + inv_transform.e * lats + inv_transform.f
    x = px - 0.5
    y = ln - 0.5
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    fx = x - x0
    fy = y - y0
    x0c = np.clip(x0, 0, width - 1)
    x1c = np.clip(x0 + 1, 0, width - 1)
    y0c = np.clip(y0, 0, height - 1)
    y1c = np.clip(y0 + 1, 0, height - 1)
    return (1.0 - fy) * ((1.0 - fx) * band[y0c, x0c] + fx * band[y0c, x1c]) + fy * (
        (1.0 - fx) * band[y1c, x0c] + fx * band[y1c, x1c]
    )


def select_complete_pass_indices(codes) -> list[int]:
    """Extract (rise=0, culmination=1, set=2) indices from Skyfield find_events output."""
    indices: list[int] = []
    current: list[tuple[int, int]] = []
    for idx, code in enumerate(codes):
        c = int(code)
        current.append((idx, c))
        if c == 2:
            rise_idx = next((i for i, k in current if k == 0), None)
            culm_idx = next((i for i, k in current if k == 1 and (rise_idx is None or i >= rise_idx)), None)
            if rise_idx is not None and culm_idx is not None:
                indices.extend((rise_idx, culm_idx, idx))
            current = []
    return indices


def eval_step4_passes_vec(sats, topos, t0_win, t1_win, mask_deg: float):
    """Vectorized Skyfield find_events + altaz without monkey-patching or hex formatting."""
    results = []
    for sat in sats:
        ev_t, ev_c = sat.find_events(topos, t0_win, t1_win, altitude_degrees=mask_deg)
        keep = select_complete_pass_indices(ev_c)
        if not keep:
            continue
        sel_t = ev_t[keep]
        alt, az, dist = (sat - topos).at(sel_t).altaz()
        results.append((sel_t, alt.degrees, az.degrees, dist.km))
    return results


def eval_chain2_steps12_vec(tle_entries, ts, t0, t1, grid_jd0, grid_jd1):
    """Vectorized python-sgp4 SatrecArray grid propagation + Skyfield find_minima TCA."""
    import numpy as np
    from sgp4.api import WGS72, Satrec, SatrecArray
    from skyfield import searchlib
    from skyfield.api import EarthSatellite
    from skyfield.constants import tau
    from skyfield.functions import length_of
    from ref_chain2_sgp4_tca import teme

    recs = [Satrec.twoline2rv(l1, l2, WGS72) for _, l1, l2 in tle_entries]
    errors, r_grid, v_grid = SatrecArray(recs).sgp4(grid_jd0, grid_jd1)
    if np.any(errors != 0):
        raise RuntimeError(f"SGP4 error in grid propagation: {int(errors.max())}")

    earth_sats = [EarthSatellite(l1, l2, ts=ts) for _, l1, l2 in tle_entries]
    rates = [1440.0 * (sat.model.no_kozai / tau) for sat in earth_sats]
    encounter_batches = []
    for i in range(len(earth_sats)):
        a = earth_sats[i]
        rate_a = rates[i]
        for j in range(i + 1, len(earth_sats)):
            b = earth_sats[j]
            rate_b = rates[j]

            def distance(t):
                return length_of(teme(a, t)[0] - teme(b, t)[0])

            distance.step_days = 0.05 / max(1.0, rate_a, rate_b)
            times, _ = searchlib.find_minima(t0, t1, distance)
            if len(times) == 0:
                continue
            pa, va = teme(a, times)
            pb, vb = teme(b, times)
            encounter_batches.append((pa, va, pb, vb))
    return r_grid, v_grid, encounter_batches


def warm_sidereon_python(args) -> dict:
    import sidereon_python_chains as spc

    config = json.loads(Path(args.config).read_text())
    log: list = []
    wait_for_quiet(args.max_load, log, args.max_wait)
    t0 = time.perf_counter()
    if args.chain == "chain1":
        loaded = spc.load_chain1_inputs(
            Path(args.obs), Path(args.nav), Path(args.dted_dir), Path(args.tle), Path(args.ionex)
        )
        run_fn = lambda: spc.run_chain1(config, loaded)
    else:
        loaded = spc.load_chain2_inputs(config, Path(args.tle))
        run_fn = lambda: spc.run_chain2(config, loaded)
    load_s = time.perf_counter() - t0
    log[-1]["load_after"] = os.getloadavg()

    for _ in range(args.warmup):
        run_fn()

    wait_for_quiet(args.max_load, log, args.max_wait)
    samples = []
    last = None
    for _ in range(args.repeat):
        began = time.perf_counter()
        last = run_fn()
        samples.append(time.perf_counter() - began)
    log[-1]["load_after"] = os.getloadavg()
    return {
        "implementation": "sidereon-python",
        "chain": args.chain,
        "load_s": load_s,
        "samples_s": samples,
        "summary": summary(samples),
        "last_counts": last,
        "load_average": log,
    }


def warm_ref_chain1(args) -> dict:
    """Time ordinary-install Chain 1 warm with in-process RTKLIB loops and vectorized Python steps."""
    import numpy as np
    import pyproj
    import rasterio
    from skyfield.api import EarthSatellite, load, wgs84
    from ref_step4_skyfield_passes import parse_tle_catalog, utc_parts

    config = json.loads(Path(args.config).read_text())
    c1 = config["chain1"]
    station_idx = int(c1["station_epoch_index"])
    mask_deg = hex_to_f64(c1["elevation_mask_deg_bits"])

    log: list = []
    wait_for_quiet(args.max_load, log, args.max_wait)
    t_load = time.perf_counter()
    transformer = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4978), pyproj.CRS.from_epsg(4979), always_xy=True
    )
    catalog = parse_tle_catalog(Path(args.tle))
    tle_entries = [(norad, catalog[norad][1], catalog[norad][2]) for norad in c1["satellites"]]
    ts = load.timescale(builtin=True)
    t0_win = ts.utc(*c1["pass_window_utc"]["start"])
    t1_win = ts.utc(*c1["pass_window_utc"]["end"])
    with rasterio.open(args.tile) as ds:
        band = ds.read(1).astype(np.float64)
        inv_transform = ~ds.transform
    py_load_s = time.perf_counter() - t_load
    log[-1]["load_after"] = os.getloadavg()

    # Step 1.1: RTKLIB SPP loads RINEX once and runs warmup + repeat in-process in C.
    with tempfile.TemporaryDirectory() as tmp_s:
        step1_bench_path = Path(tmp_s) / "step1_bench.json"
        wait_for_quiet(args.max_load, log, args.max_wait)
        subprocess.run(
            [
                str(args.spp_bin),
                str(args.obs),
                str(args.nav),
                c1["spp_mode"],
                c1["spp_elevation_mask_deg_bits"],
                str(step1_bench_path),
                "--bench-warmup",
                str(args.warmup),
                "--bench-repeat",
                str(args.repeat),
            ],
            check=True,
        )
        log[-1]["load_after"] = os.getloadavg()
        step1_doc = json.loads(step1_bench_path.read_text())

    step1_load_s = float(step1_doc["load_s"])
    step1_s = [float(x) for x in step1_doc["samples_s"]]
    solved_epochs = [ep for ep in step1_doc["epochs"] if ep["status"] == 1]
    xs = np.array([hex_to_f64(ep["position_m_bits"][0]) for ep in solved_epochs], dtype=np.float64)
    ys = np.array([hex_to_f64(ep["position_m_bits"][1]) for ep in solved_epochs], dtype=np.float64)
    zs = np.array([hex_to_f64(ep["position_m_bits"][2]) for ep in solved_epochs], dtype=np.float64)
    station_pos = next(i for i, ep in enumerate(solved_epochs) if ep["epoch_index"] == station_idx)

    # Steps 1.2, 1.3, 1.4: vectorized in-process Python (no subprocesses, no JSON/hex formatting).
    def run_py_steps():
        t_s = time.perf_counter()
        lons, lats, alts = eval_step2_geodetic_vec(transformer, xs, ys, zs)
        t2 = time.perf_counter() - t_s

        t_s = time.perf_counter()
        _heights = eval_step3_terrain_vec(band, inv_transform, lons, lats)
        t3 = time.perf_counter() - t_s

        t_s = time.perf_counter()
        lon_s = float(lons[station_pos])
        lat_s = float(lats[station_pos])
        alt_s = float(alts[station_pos])
        topos = wgs84.latlon(lat_s, lon_s, elevation_m=alt_s)
        sats = [EarthSatellite(l1, l2, ts=ts) for _, l1, l2 in tle_entries]
        pass_results = eval_step4_passes_vec(sats, topos, t0_win, t1_win, mask_deg)
        t4 = time.perf_counter() - t_s
        return (t2, t3, t4), (lon_s, lat_s, alt_s), pass_results

    station_geo = None
    pass_results = None
    for _ in range(args.warmup):
        _, station_geo, pass_results = run_py_steps()

    wait_for_quiet(args.max_load, log, args.max_wait)
    step2_s: list[float] = []
    step3_s: list[float] = []
    step4_s: list[float] = []
    for _ in range(args.repeat):
        (t2, t3, t4), station_geo, pass_results = run_py_steps()
        step2_s.append(t2)
        step3_s.append(t3)
        step4_s.append(t4)
    log[-1]["load_after"] = os.getloadavg()

    # Format Step 1.5 stdin once outside all timed loops.
    lon_s, lat_s, alt_s = station_geo
    media_stdin: list[str] = []
    for sel_t, alt_degs, az_degs, _ in pass_results:
        for idx in range(len(sel_t)):
            civil, sec_bits = utc_parts(sel_t[idx])
            media_stdin.append(
                f"epoch {civil[0]} {civil[1]} {civil[2]} {civil[3]} {civil[4]} "
                f"{sec_bits} {f64_to_hex(float(az_degs[idx]))} {f64_to_hex(float(alt_degs[idx]))}\n"
            )

    # Step 1.5: RTKLIB media loads IONEX once and runs warmup + repeat in-process in C.
    wait_for_quiet(args.max_load, log, args.max_wait)
    proc = subprocess.run(
        [
            str(args.media_bin),
            str(args.ionex),
            f64_to_hex(lat_s),
            f64_to_hex(lon_s),
            f64_to_hex(alt_s),
            c1["relative_humidity_bits"],
            c1["carrier_hz_bits"],
            "--bench-warmup",
            str(args.warmup),
            "--bench-repeat",
            str(args.repeat),
        ],
        input="".join(media_stdin),
        text=True,
        capture_output=True,
        check=True,
    )
    log[-1]["load_after"] = os.getloadavg()
    step5_doc = json.loads(proc.stdout.strip().splitlines()[-1])
    step5_load_s = float(step5_doc["load_s"])
    step5_s = [float(x) for x in step5_doc["samples_s"]]

    totals = [
        step1_s[r] + step2_s[r] + step3_s[r] + step4_s[r] + step5_s[r]
        for r in range(args.repeat)
    ]
    return {
        "implementation": "ordinary-reference",
        "chain": "chain1",
        "load_s": step1_load_s + py_load_s + step5_load_s,
        "load_breakdown_s": {
            "step1_rinex_s": step1_load_s,
            "python_setup_and_dted_s": py_load_s,
            "step5_ionex_s": step5_load_s,
        },
        "step3_method": "rasterio band + vectorized NumPy bilinear",
        "event_count": len(media_stdin),
        "samples_s": totals,
        "summary": summary(totals),
        "per_step_summary": {
            "step1_spp_s": summary(step1_s),
            "step2_geodetic_s": summary(step2_s),
            "step3_terrain_s": summary(step3_s),
            "step4_passes_s": summary(step4_s),
            "step5_media_s": summary(step5_s),
        },
        "load_average": log,
    }


def warm_ref_chain2(args) -> dict:
    """Time ordinary-install Chain 2 warm: vectorized sgp4+skyfield + in-JVM warmed Orekit."""
    import numpy as np
    from skyfield.api import load
    from skyfield.constants import DAY_S
    from ref_step4_skyfield_passes import parse_tle_catalog

    config = json.loads(Path(args.config).read_text())
    c2 = config["chain2"]
    catalog = parse_tle_catalog(Path(args.tle))
    selected = c2["satellites"]
    tle_entries = [(norad, catalog[norad][1], catalog[norad][2]) for norad in selected]
    start_jd = (hex_to_f64(c2["window_utc_jd"]["start"][0]), hex_to_f64(c2["window_utc_jd"]["start"][1]))
    end_jd = (hex_to_f64(c2["window_utc_jd"]["end"][0]), hex_to_f64(c2["window_utc_jd"]["end"][1]))
    grid_count = int(c2["state_grid_count"])
    grid_step_s = float(c2["state_grid_step_s"])
    grid_jd0 = np.full(grid_count, start_jd[0], dtype=np.float64)
    grid_jd1 = start_jd[1] + (np.arange(grid_count, dtype=np.float64) * grid_step_s) / DAY_S

    log: list = []
    wait_for_quiet(args.max_load, log, args.max_wait)
    t_load = time.perf_counter()
    ts = load.timescale(builtin=True)
    t0 = ts._utc_jd(*start_jd)
    t1 = ts._utc_jd(*end_jd)
    load_s = time.perf_counter() - t_load
    log[-1]["load_after"] = os.getloadavg()

    encounter_batches = []
    for _ in range(args.warmup):
        _, _, encounter_batches = eval_chain2_steps12_vec(
            tle_entries, ts, t0, t1, grid_jd0, grid_jd1
        )

    wait_for_quiet(args.max_load, log, args.max_wait)
    steps12_s = []
    for _ in range(args.repeat):
        began = time.perf_counter()
        _, _, encounter_batches = eval_chain2_steps12_vec(
            tle_entries, ts, t0, t1, grid_jd0, grid_jd1
        )
        steps12_s.append(time.perf_counter() - began)
    log[-1]["load_after"] = os.getloadavg()

    # Format Orekit stdin once outside the timed loop.
    orekit_lines: list[str] = []
    for pa, va, pb, vb in encounter_batches:
        for k in range(pa.shape[1]):
            words = [
                *(f64_to_hex(float(pa[ax, k])) for ax in range(3)),
                *(f64_to_hex(float(va[ax, k])) for ax in range(3)),
                *(f64_to_hex(float(pb[ax, k])) for ax in range(3)),
                *(f64_to_hex(float(vb[ax, k])) for ax in range(3)),
            ]
            orekit_lines.append(" ".join(words) + "\n")

    # Step 2.3: real in-JVM warm-up + repeat timing inside one JVM process.
    cov_a = [c for row in c2["covariance_a_km2_bits"] for c in row]
    cov_b = [c for row in c2["covariance_b_km2_bits"] for c in row]
    header = " ".join(cov_a + cov_b + [c2["hard_body_radius_km_bits"]]) + "\n"
    wait_for_quiet(args.max_load, log, args.max_wait)
    proc = subprocess.run(
        [
            args.java,
            "-XX:ActiveProcessorCount=1",
            "-cp",
            f"{args.classes}:{args.orekit_cp}",
            "RefStep3OrekitPc",
            "ordinary",
            "--bench-warmup",
            str(max(args.warmup, 3)),
            "--bench-repeat",
            str(args.repeat),
        ],
        input=header + "".join(orekit_lines),
        text=True,
        capture_output=True,
        check=True,
    )
    log[-1]["load_after"] = os.getloadavg()
    data_lines = [line for line in proc.stdout.splitlines() if line and not line.startswith("#")]
    orekit_doc = json.loads(data_lines[-1])
    step3_s = [float(x) for x in orekit_doc["samples_s"]]
    totals = [a + b for a, b in zip(steps12_s, step3_s)]
    return {
        "implementation": "ordinary-reference",
        "chain": "chain2",
        "load_s": load_s,
        "encounter_count": len(orekit_lines),
        "samples_s": totals,
        "summary": summary(totals),
        "per_step_summary": {
            "steps12_sgp4_tca_s": summary(steps12_s),
            "step3_orekit_pc_s": summary(step3_s),
        },
        "orekit_warmup_iterations": orekit_doc["warmup"],
        "load_average": log,
    }


def run_rust_warm(args) -> dict:
    log: list = []
    wait_for_quiet(args.max_load, log, args.max_wait)
    subprocess.run(shlex.split(args.command), check=True)
    log[-1]["load_after"] = os.getloadavg()
    doc = json.loads(Path(args.rust_timings).read_text())
    doc["summary"] = summary(doc["samples_s"])
    doc["load_average"] = log
    return doc


def cold(args) -> dict:
    log: list = []
    samples = []
    for _ in range(args.runs):
        wait_for_quiet(args.max_load, log, args.max_wait)
        began = time.perf_counter()
        subprocess.run(["bash", "-c", args.command], check=True)
        samples.append(time.perf_counter() - began)
        log[-1]["load_after"] = os.getloadavg()
    return {
        "command": args.command,
        "samples_s": samples,
        "summary": summary(samples),
        "load_average": log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    sp = sub.add_parser("warm-sidereon-python")
    sp.add_argument("--chain", choices=("chain1", "chain2"), required=True)
    sp.add_argument("--config", required=True)
    sp.add_argument("--obs")
    sp.add_argument("--nav")
    sp.add_argument("--dted-dir")
    sp.add_argument("--tle", required=True)
    sp.add_argument("--ionex")
    sp.add_argument("--warmup", type=int, default=2)
    sp.add_argument("--repeat", type=int, default=7)

    r1 = sub.add_parser("warm-ref-chain1")
    r1.add_argument("--config", required=True)
    r1.add_argument("--obs", required=True)
    r1.add_argument("--nav", required=True)
    r1.add_argument("--tile", required=True)
    r1.add_argument("--tle", required=True)
    r1.add_argument("--ionex", required=True)
    r1.add_argument("--spp-bin", required=True)
    r1.add_argument("--media-bin", required=True)
    r1.add_argument("--warmup", type=int, default=1)
    r1.add_argument("--repeat", type=int, default=7)

    r2 = sub.add_parser("warm-ref-chain2")
    r2.add_argument("--config", required=True)
    r2.add_argument("--tle", required=True)
    r2.add_argument("--java", required=True)
    r2.add_argument("--classes", required=True)
    r2.add_argument("--orekit-cp", required=True)
    r2.add_argument("--warmup", type=int, default=1)
    r2.add_argument("--repeat", type=int, default=7)

    rw = sub.add_parser("warm-rust")
    rw.add_argument("--command", required=True)
    rw.add_argument("--rust-timings", required=True)

    c = sub.add_parser("cold")
    c.add_argument("--command", required=True)
    c.add_argument("--runs", type=int, default=5)

    for p in (sp, r1, r2, rw, c):
        p.add_argument("--max-load", type=float, default=4.0)
        p.add_argument("--max-wait", type=float, default=4 * 3600.0)
        p.add_argument("--out", required=True)

    args = parser.parse_args()
    dispatch = {
        "warm-sidereon-python": warm_sidereon_python,
        "warm-ref-chain1": warm_ref_chain1,
        "warm-ref-chain2": warm_ref_chain2,
        "warm-rust": run_rust_warm,
        "cold": cold,
    }
    try:
        result = dispatch[args.mode](args)
    except LoadTooHigh as refusal:
        record = {
            "refused": True,
            "reason": "one-minute load average at or above max_load for max_wait_s",
            "max_wait_s": args.max_wait,
            **refusal.args[0],
        }
        Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
        sys.exit(REFUSED_EXIT)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
