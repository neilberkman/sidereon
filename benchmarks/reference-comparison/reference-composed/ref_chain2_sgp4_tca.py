"""Reference Chain 2 Steps 1 & 2: python-sgp4 TEME states and Skyfield find_minima TCA.

Step 1 evaluates python-sgp4 2.22 (`Satrec.twoline2rv` + `satrec.sgp4`) across a
regular epoch grid for every satellite in the Chain 2 catalog.
Step 2 runs Skyfield `searchlib.find_minima` on TEME distance over every pair of
those satellites, exactly as `generate_skyfield_tca.py` runs it, and records
both objects' TEME states at each TCA as 16-hex-digit binary64 bit patterns.

In --mode pinned, enforces Skyfield 1.54, NumPy 2.5.5 (FlexiBLAS NETLIB, scalar
kernels, -ffp-contract=off), accelerated python-sgp4 2.22 compiled against
portable libm 0.2.16, and the preloaded portable-math shim.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import EnvironmentMismatch, f64_to_hex, hex_to_f64
from ref_step4_skyfield_passes import parse_tle_catalog, verify_pinned_skyfield_env


def teme(satellite, t):
    position, velocity, errors = satellite._position_and_velocity_TEME_km(t)
    if any(errors):
        raise SystemExit(f"SGP4 propagation error: {errors}")
    return position, velocity


def run_chain2_steps12(
    tle_path: Path,
    config_path: Path,
    step1_out: Path,
    step2_out: Path,
    mode: str,
) -> None:
    import sgp4
    from sgp4.api import WGS72, Satrec, accelerated
    import skyfield
    from skyfield import searchlib
    from skyfield.api import EarthSatellite, load
    from skyfield.constants import DAY_S, tau
    from skyfield.functions import length_of

    shim = None
    env_meta: dict = {
        "mode": mode,
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_accelerated": bool(accelerated),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    if mode == "pinned":
        try:
            pinned_info, shim = verify_pinned_skyfield_env()
            env_meta.update(pinned_info)
        except EnvironmentMismatch as err:
            raise SystemExit(f"ref_chain2_sgp4_tca.py: {err}") from None

    config = json.loads(config_path.read_text())
    c2 = config["chain2"]
    catalog = parse_tle_catalog(tle_path)
    selected = c2["satellites"]

    ts = load.timescale(builtin=True)
    start_jd = (hex_to_f64(c2["window_utc_jd"]["start"][0]), hex_to_f64(c2["window_utc_jd"]["start"][1]))
    end_jd = (hex_to_f64(c2["window_utc_jd"]["end"][0]), hex_to_f64(c2["window_utc_jd"]["end"][1]))
    t0 = ts._utc_jd(*start_jd)
    t1 = ts._utc_jd(*end_jd)

    before = shim.read() if shim is not None else None

    # Step 2.1: python-sgp4 TEME states on a regular grid across the window.
    grid_count = int(c2["state_grid_count"])
    grid_step_s = float(c2["state_grid_step_s"])
    grid_jds = [(start_jd[0], start_jd[1] + (k * grid_step_s) / DAY_S) for k in range(grid_count)]
    sat_recs = {}
    step1_rows = []
    for norad in selected:
        _, l1, l2 = catalog[norad]
        rec = Satrec.twoline2rv(l1, l2, WGS72)
        sat_recs[norad] = rec
        for g_idx, (jd, fr) in enumerate(grid_jds):
            err, r, v = rec.sgp4(jd, fr)
            if err != 0:
                raise SystemExit(f"SGP4 error {err} for {norad} at grid {g_idx}")
            step1_rows.append(
                {
                    "norad": norad,
                    "grid_index": g_idx,
                    "jd_bits": [f64_to_hex(jd), f64_to_hex(fr)],
                    "position_km_bits": [f64_to_hex(c) for c in r],
                    "velocity_km_s_bits": [f64_to_hex(c) for c in v],
                }
            )

    # Step 2.2: Skyfield find_minima on TEME distance over every pair.
    earth_sats = {norad: EarthSatellite(catalog[norad][1], catalog[norad][2], ts=ts) for norad in selected}
    encounters = []
    pair_count = 0
    for i in range(len(selected)):
        first = selected[i]
        a = earth_sats[first]
        rate_a = 1440.0 * (a.model.no_kozai / tau)
        for j in range(i + 1, len(selected)):
            second = selected[j]
            b = earth_sats[second]
            rate_b = 1440.0 * (b.model.no_kozai / tau)
            pair_count += 1

            def distance(t):
                return length_of(teme(a, t)[0] - teme(b, t)[0])

            distance.step_days = 0.05 / max(1.0, rate_a, rate_b)
            times, _sampled = searchlib.find_minima(t0, t1, distance)
            if len(times) == 0:
                continue
            pa, va = teme(a, times)
            pb, vb = teme(b, times)
            rel_p = pa - pb
            rel_v = va - vb
            ranges = length_of(rel_p)
            fractions = times.tai_fraction - times._leap_seconds() / DAY_S
            elapsed = (times - t0) * DAY_S
            for k in range(len(times)):
                encounters.append(
                    {
                        "pair": [first, second],
                        "event_index": k,
                        "jd_bits": [f64_to_hex(float(times.whole[k])), f64_to_hex(float(fractions[k]))],
                        "seconds_bits": f64_to_hex(float(elapsed[k])),
                        "miss_distance_km_bits": f64_to_hex(float(ranges[k])),
                        "rel_pos_km_bits": [f64_to_hex(float(rel_p[axis, k])) for axis in range(3)],
                        "rel_vel_km_s_bits": [f64_to_hex(float(rel_v[axis, k])) for axis in range(3)],
                        "pos_a_km_bits": [f64_to_hex(float(pa[axis, k])) for axis in range(3)],
                        "vel_a_km_s_bits": [f64_to_hex(float(va[axis, k])) for axis in range(3)],
                        "pos_b_km_bits": [f64_to_hex(float(pb[axis, k])) for axis in range(3)],
                        "vel_b_km_s_bits": [f64_to_hex(float(vb[axis, k])) for axis in range(3)],
                    }
                )

    if shim is not None:
        after = shim.read()
        intercepted = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(after)}
        env_meta["intercepted_during_run"] = {k: v for k, v in intercepted.items() if v > 0}
        env_meta["sgp4_math_note"] = (
            "vallado_cpp calls portable_sin/portable_cos directly from libgeometry_oracle_math.so "
            "(verified via nm -u and dladdr)"
        )

    step1_out.write_text(
        json.dumps(
            {
                "step": "chain2_step1_sgp4",
                "environment": env_meta,
                "satellite_count": len(selected),
                "grid_count": grid_count,
                "state_count": len(step1_rows),
                "states": step1_rows,
            },
            indent=2,
        )
        + "\n"
    )
    step2_out.write_text(
        json.dumps(
            {
                "step": "chain2_step2_tca",
                "environment": env_meta,
                "pair_count": pair_count,
                "encounter_count": len(encounters),
                "encounters": encounters,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tle", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--step1-out", type=Path, required=True)
    parser.add_argument("--step2-out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pinned", "ordinary"), required=True)
    args = parser.parse_args()
    run_chain2_steps12(args.tle, args.config, args.step1_out, args.step2_out, args.mode)


if __name__ == "__main__":
    main()
