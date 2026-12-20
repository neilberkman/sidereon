"""Sidereon 4.6.0 Python package implementations of Chain 1 and Chain 2.

Used by the timing harness (bench.py / run.sh --timings) to measure the
published `sidereon==4.6.0` Python package alongside Sidereon Rust and the
ordinary-install reference chains.

Notes on API coverage in `sidereon==4.6.0`:
- Step 1.2 uses `itrf_to_geodetic` (`geodetic_from_ecef_proj` is Rust-only).
- Step 2.1 and Step 2.3 propagate TLEs via `Tle.propagate(epochs_unix_us)`
  (split-JD `propagate_jd` is Rust-only; `find_tca_candidates` itself uses the
  exact split-JD search inside Rust).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import sidereon

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hexfloat import hex_to_f64

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
UNIX_J2000_S = 946_728_000
DAY_US = 86_400_000_000
JD_UNIX_EPOCH = 2_440_587.5


def parse_tle_catalog(path: Path) -> dict[str, tuple[str, str, str]]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    out = {}
    for idx in range(0, len(lines), 3):
        name, l1, l2 = lines[idx], lines[idx + 1], lines[idx + 2]
        out[l1[2:7].strip()] = (name, l1, l2)
    return out


def civil_to_unix_us(fields: list[int]) -> int:
    dt = datetime(*fields, tzinfo=timezone.utc)
    delta = dt - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def standard_met(height_m: float) -> tuple[float, float]:
    """Standard-atmosphere pressure (hPa) and temperature (K) matching Met::standard."""
    h = max(height_m, 0.0)
    pressure_hpa = 1013.25 * (1.0 - 2.2557e-5 * h) ** 5.2568
    temperature_k = 288.15 - 6.5e-3 * h
    return pressure_hpa, temperature_k


def load_chain1_inputs(
    obs_path: Path,
    nav_path: Path,
    dted_dir: Path,
    tle_path: Path,
    ionex_path: Path,
) -> dict:
    return {
        "obs": sidereon.load_rinex_obs(str(obs_path)),
        "nav": sidereon.load_rinex_nav(str(nav_path)),
        "terrain": sidereon.DtedTerrain(str(dted_dir)),
        "catalog": parse_tle_catalog(tle_path),
        "ionex": sidereon.load_ionex(str(ionex_path)),
    }


def run_chain1(config: dict, loaded: dict) -> dict:
    c1 = config["chain1"]
    spp_mode = c1["spp_mode"]
    elmin_deg = hex_to_f64(c1["spp_elevation_mask_deg_bits"])
    mask_deg = hex_to_f64(c1["elevation_mask_deg_bits"])
    humi = hex_to_f64(c1["relative_humidity_bits"])
    carrier_hz = hex_to_f64(c1["carrier_hz_bits"])
    station_idx = int(c1["station_epoch_index"])

    if spp_mode == "gps":
        policy = sidereon.SignalPolicy().with_override(sidereon.GnssSystem.GPS, ["C1C"])
    else:
        policy = (
            sidereon.SignalPolicy()
            .with_override(sidereon.GnssSystem.GPS, ["C1C"])
            .with_override(sidereon.GnssSystem.GALILEO, ["C1C"])
            .with_override(sidereon.GnssSystem.BEIDOU, ["C2I"])
        )

    rinex_opts = sidereon.RinexSppOptions(
        signal_policy=policy,
        corrections=sidereon.SppCorrections(ionosphere=True, troposphere=True),
    )
    assembled = sidereon.spp_inputs_from_rinex_obs(loaded["nav"], loaded["obs"], rinex_opts)
    rtk_opts = sidereon.RtklibSppOptions(elevation_mask_rad=math.radians(elmin_deg))

    # Steps 1.1 & 1.2: SPP + ECEF -> geodetic
    solved_indices: list[int] = []
    geodetic_deg: list[tuple[float, float, float]] = []
    station_geo: tuple[float, float, float] | None = None
    for idx, ep_in in enumerate(assembled):
        ep = ep_in.epoch
        rtk_epoch = sidereon.RtklibEpoch.from_civil(
            ep.year, ep.month, ep.day, ep.hour, ep.minute, ep.second
        )
        try:
            sol = sidereon.solve_rtklib(loaded["nav"], ep_in.inputs, rtk_epoch, rtk_opts)
        except sidereon.RtklibSppError:
            continue
        pos = sol.position_m
        geo = sidereon.itrf_to_geodetic(sidereon.ItrfPositionM(pos[0], pos[1], pos[2]))
        lon_deg = math.degrees(geo.lon_rad)
        lat_deg = math.degrees(geo.lat_rad)
        alt_m = float(geo.height_m)
        solved_indices.append(idx)
        geodetic_deg.append((lon_deg, lat_deg, alt_m))
        if idx == station_idx:
            station_geo = (lon_deg, lat_deg, alt_m)

    if station_geo is None:
        raise RuntimeError("station_epoch_index did not produce a solved position")

    # Step 1.3: DTED terrain height (batched)
    pts = np.array([(lon, lat) for lon, lat, _ in geodetic_deg], dtype=np.float64)
    terrain_heights = loaded["terrain"].height_batch(pts)

    # Step 1.4: satellite passes and look angles
    lon_deg, lat_deg, alt_m = station_geo
    station = sidereon.GroundStation(lat_deg, lon_deg, alt_m)
    start_us = civil_to_unix_us(c1["pass_window_utc"]["start"])
    end_us = civil_to_unix_us(c1["pass_window_utc"]["end"])

    pass_count = 0
    events: list[tuple[str, int, str, int, float, float, float]] = []
    for norad in c1["satellites"]:
        _, l1, l2 = loaded["catalog"][norad]
        tle = sidereon.Tle(l1, l2, opsmode=sidereon.OpsMode.IMPROVED)
        found = tle.find_passes(station, start_us, end_us, elevation_mask_deg=mask_deg)
        pass_count += len(found)
        for pass_idx, p in enumerate(found):
            insts = np.array(
                [p.aos_unix_us, p.culmination_unix_us, p.los_unix_us], dtype=np.int64
            )
            looks = tle.look_angles(station, insts)
            for k, kind in enumerate(("rise", "culmination", "set")):
                events.append(
                    (
                        norad,
                        pass_idx,
                        kind,
                        int(insts[k]),
                        float(looks.elevation_deg[k]),
                        float(looks.azimuth_deg[k]),
                        float(looks.range_km[k]),
                    )
                )

    # Step 1.5: troposphere + IONEX slant delays
    lat_rad = math.radians(lat_deg)
    lon_rad = math.radians(lon_deg)
    p_hpa, t_k = standard_met(alt_m)
    media_rows = []
    for norad, pass_idx, kind, us, el_deg, az_deg, _range_km in events:
        el_rad = math.radians(el_deg)
        z_dry, _ = sidereon.tropo_zenith_delay(lat_rad, alt_m, p_hpa, t_k, 0.0)
        z_dry2, z_wet = sidereon.tropo_zenith_delay(lat_rad, alt_m, p_hpa, t_k, humi)
        mh, mw = sidereon.tropo_mapping_factors(el_rad, lat_rad, alt_m, us)
        s_dry = sidereon.tropo_slant_delay(el_rad, lat_rad, lon_rad, alt_m, p_hpa, t_k, 0.0, us)
        s_tot = sidereon.tropo_slant_delay(el_rad, lat_rad, lon_rad, alt_m, p_hpa, t_k, humi, us)
        j2000_ns = (us - UNIX_J2000_S * 1_000_000) * 1000
        inst = sidereon.ClockInstant.from_nanos(sidereon.TimeScale.UTC, j2000_ns)
        iono = sidereon.ionex_slant_delay_at_instant(
            loaded["ionex"], lat_deg, lon_deg, az_deg, el_deg, inst, carrier_hz
        )
        media_rows.append((z_dry, z_dry2 + z_wet, mh, mw, s_dry, s_tot, iono))

    return {
        "chain": "station_and_passes",
        "implementation": "sidereon_python",
        "sidereon_version": sidereon.__version__,
        "solved_epochs": len(solved_indices),
        "terrain_count": len(terrain_heights),
        "pass_count": pass_count,
        "event_count": len(events),
        "media_count": len(media_rows),
    }


def load_chain2_inputs(config: dict, tle_path: Path) -> dict:
    catalog = parse_tle_catalog(tle_path)
    selected = config["chain2"]["satellites"]
    return {
        "tles": [(norad, catalog[norad][1], catalog[norad][2]) for norad in selected],
    }


def run_chain2(config: dict, loaded: dict) -> dict:
    c2 = config["chain2"]
    start_jd = (
        hex_to_f64(c2["window_utc_jd"]["start"][0]),
        hex_to_f64(c2["window_utc_jd"]["start"][1]),
    )
    end_jd = (
        hex_to_f64(c2["window_utc_jd"]["end"][0]),
        hex_to_f64(c2["window_utc_jd"]["end"][1]),
    )
    grid_count = int(c2["state_grid_count"])
    grid_step_s = float(c2["state_grid_step_s"])
    cov_a = np.array([[hex_to_f64(c) for c in row] for row in c2["covariance_a_km2_bits"]], dtype=np.float64)
    cov_b = np.array([[hex_to_f64(c) for c in row] for row in c2["covariance_b_km2_bits"]], dtype=np.float64)
    radius_km = hex_to_f64(c2["hard_body_radius_km_bits"])

    # Step 2.1: SGP4 states on the regular grid
    start_us = int(((start_jd[0] - JD_UNIX_EPOCH) + start_jd[1]) * DAY_US + 0.5)
    grid_us = np.array([start_us + int(k * grid_step_s * 1_000_000) for k in range(grid_count)], dtype=np.int64)
    tles = loaded["tles"]
    tle_objs = [sidereon.Tle(l1, l2, opsmode=sidereon.OpsMode.IMPROVED) for _, l1, l2 in tles]
    state_count = 0
    for obj in tle_objs:
        prop = obj.propagate(grid_us)
        state_count += prop.epoch_count

    # Step 2.2 & Step 2.3: pairwise TCA candidates -> states at TCA -> collision probability
    pair_count = 0
    encounter_count = 0
    nonzero_pc = 0
    for i in range(len(tles)):
        _, l1_a, l2_a = tles[i]
        obj_a = tle_objs[i]
        for j in range(i + 1, len(tles)):
            _, l1_b, l2_b = tles[j]
            obj_b = tle_objs[j]
            pair_count += 1
            cands = sidereon.find_tca_candidates(l1_a, l2_a, l1_b, l2_b, start_jd, end_jd)
            if not cands:
                continue
            tca_us = np.array(
                [
                    int(((c.tca_time_jd_whole - JD_UNIX_EPOCH) + c.tca_time_jd_fraction) * DAY_US + 0.5)
                    for c in cands
                ],
                dtype=np.int64,
            )
            pa = obj_a.propagate(tca_us)
            pb = obj_b.propagate(tca_us)
            for k in range(len(cands)):
                st_a = sidereon.ConjunctionState(pa.position_km[k], pa.velocity_km_s[k], cov_a)
                st_b = sidereon.ConjunctionState(pb.position_km[k], pb.velocity_km_s[k], cov_b)
                pc = sidereon.collision_probability(
                    st_a, st_b, radius_km, sidereon.PcMethod.ALFANO_2005
                )
                encounter_count += 1
                if pc.pc > 0.0:
                    nonzero_pc += 1

    return {
        "chain": "close_approach",
        "implementation": "sidereon_python",
        "sidereon_version": sidereon.__version__,
        "state_count": state_count,
        "pair_count": pair_count,
        "encounter_count": encounter_count,
        "nonzero_pc": nonzero_pc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chain", choices=("chain1", "chain2"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--obs", type=Path)
    parser.add_argument("--nav", type=Path)
    parser.add_argument("--dted-dir", type=Path)
    parser.add_argument("--tle", type=Path, required=True)
    parser.add_argument("--ionex", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    t0 = time.perf_counter()
    if args.chain == "chain1":
        loaded = load_chain1_inputs(args.obs, args.nav, args.dted_dir, args.tle, args.ionex)
        summary = run_chain1(config, loaded)
    else:
        loaded = load_chain2_inputs(config, args.tle)
        summary = run_chain2(config, loaded)
    summary["elapsed_s"] = time.perf_counter() - t0
    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
