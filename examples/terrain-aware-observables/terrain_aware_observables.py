"""Terrain- and ionosphere-aware predicted observables for one ground receiver.

For every satellite of the chosen constellations at every epoch of a window,
this writes one CSV row with:

- whether terrain blocks it, from a horizon mask computed from SRTM tiles
  around the receiver;
- its azimuth and elevation;
- the predicted range, range rate and Doppler;
- the ionospheric slant delay from an IONEX map;
- the tropospheric slant delay.

Satellite states come from an SP3 product. Times are GPST. Rows are written for
satellites above the ellipsoidal horizon; the two media delays are left empty
below ``--media-min-elevation``, the lower limit of the Niell mapping.
``terrain_blocked`` is left empty in an azimuth bin where every terrain sample
falls on a void, because the horizon there is unknown.

    pip install sidereon==4.6.0 numpy
    python terrain_aware_observables.py \\
        --sp3 COD0MGXFIN_20240800000_01D_05M_ORB.SP3 \\
        --ionex COD0OPSFIN_20240800000_01D_01H_GIM.INX \\
        --hgt N33W119.hgt --hgt N33W118.hgt --hgt N34W119.hgt --hgt N34W118.hgt \\
        --dted-dir dted \\
        --receiver=-2493304.97980461,-4655214.78236173,3565497.67473755 \\
        --start 2024-03-20T01:00:00 --end 2024-03-20T23:00:00 --step 30 \\
        --output observables.csv --horizon-output horizon.csv

Two pieces are written here because the package does not expose them: the
horizon mask over ``MmapTerrain`` (as in the Rust example) and the
standard-atmosphere meteorology for the troposphere.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sidereon
import sidereon.data

# Unix time of the J2000 epoch, 2000-01-01T12:00:00.
UNIX_J2000_S = 946_728_000
MAX_HORIZON_SAMPLES = 10_000_000
MAX_EPOCHS = 10_000_000


def _interval_count(start: float, end: float, step: float, max_count: int, name: str) -> int:
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError(f"{name} must be a positive finite number, got {step}")
    if not (math.isfinite(start) and math.isfinite(end) and start <= end):
        raise ValueError(f"invalid interval [{start}, {end}] for {name}")
    quotient = (end - start) / step
    if not math.isfinite(quotient) or math.floor(quotient) < 0 or math.floor(quotient) >= max_count:
        raise ValueError(f"{name} {step} exceeds {max_count} samples")
    return math.floor(quotient) + 1


def _horizon_counts(settings: Settings) -> tuple[int, int]:
    step = settings.azimuth_step_deg
    if not (math.isfinite(step) and 0.0 < step <= 360.0):
        raise ValueError(f"azimuth_step_deg must be in (0, 360], got {step}")
    quotient = 360.0 / step + 0.5
    if not math.isfinite(quotient) or not (1 <= math.floor(quotient) <= MAX_HORIZON_SAMPLES):
        raise ValueError(f"azimuth_step_deg {step} exceeds {MAX_HORIZON_SAMPLES} bins")
    bins = math.floor(quotient)
    if not (math.isfinite(settings.min_range_m) and math.isfinite(settings.max_range_m)
            and 0.0 <= settings.min_range_m <= settings.max_range_m):
        raise ValueError("min_range_m and max_range_m must satisfy 0 <= min <= max")
    ranges = _interval_count(
        settings.min_range_m, settings.max_range_m, settings.range_step_m,
        MAX_HORIZON_SAMPLES, "range_step_m",
    )
    if bins * ranges > MAX_HORIZON_SAMPLES:
        raise ValueError(f"horizon grid exceeds {MAX_HORIZON_SAMPLES} samples")
    return bins, ranges


@dataclass
class Inputs:
    sp3: sidereon.Sp3
    ionex: sidereon.Ionex
    terrain: sidereon.MmapTerrain


@dataclass
class Settings:
    receiver_ecef_m: np.ndarray
    carrier_hz: float = 1575.42e6
    relative_humidity: float = 0.7
    azimuth_step_deg: float = 1.0
    min_range_m: float = 300.0
    max_range_m: float = 30_000.0
    range_step_m: float = 30.0
    media_min_elevation_deg: float = 3.0

    def __post_init__(self):
        receiver = np.asarray(self.receiver_ecef_m, dtype=np.float64)
        if receiver.shape != (3,) or not np.all(np.isfinite(receiver)):
            raise ValueError("receiver_ecef_m must hold three finite coordinates in metres")
        if not (math.isfinite(self.carrier_hz) and self.carrier_hz > 0.0):
            raise ValueError(f"carrier_hz must be positive and finite, got {self.carrier_hz}")
        if not (math.isfinite(self.relative_humidity) and 0.0 <= self.relative_humidity <= 1.0):
            raise ValueError(f"relative_humidity must be in [0, 1], got {self.relative_humidity}")
        if not math.isfinite(self.media_min_elevation_deg):
            raise ValueError(f"media_min_elevation_deg must be finite, got {self.media_min_elevation_deg}")
        _horizon_counts(self)


def load_terrain(hgt_paths, dted_dir=None) -> sidereon.MmapTerrain:
    """Build a terrain store from SRTM HGT tiles.

    Each tile is converted to DTED in ``dted_dir`` once and reused; when
    ``dted_dir`` is omitted a temporary directory holds the DTED files while
    the store is built.
    """
    if dted_dir is None:
        with tempfile.TemporaryDirectory() as directory:
            return load_terrain(hgt_paths, directory)
    cache = Path(dted_dir)
    cache.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in hgt_paths:
        lat_index, lon_index = sidereon.data.parse_skadi_tile_id(Path(path).stem.upper())
        dted_path = cache / sidereon.data.dted_tile_filename(lat_index, lon_index)
        if not dted_path.exists():
            dted_path.write_bytes(
                sidereon.data.hgt_to_dted(lat_index, lon_index, Path(path).read_bytes())
            )
        entries.append(sidereon.DtedTileListEntry.from_indices(lat_index, lon_index, str(dted_path)))
    return sidereon.MmapTerrain.from_vec(sidereon.dted_tile_list_to_mmap_store(entries))


def load_inputs(sp3_path, ionex_path, hgt_paths, dted_dir=None) -> Inputs:
    return Inputs(
        sp3=sidereon.load_sp3(str(sp3_path)),
        ionex=sidereon.load_ionex(str(ionex_path)),
        terrain=load_terrain(hgt_paths, dted_dir),
    )


def horizon_mask(terrain: sidereon.MmapTerrain, settings: Settings) -> np.ndarray:
    """Largest terrain elevation angle per azimuth bin, degrees.

    Sample points lie along each azimuth in the receiver's horizontal plane and
    are moved to the terrain surface along their own ellipsoid normal,
    ``h = H + N`` with the embedded EGM96 grid. Voids are skipped; a bin whose
    samples are all voids gives NaN, an unknown horizon. A point outside the
    loaded tiles raises ``sidereon.TerrainError``.
    """
    receiver = settings.receiver_ecef_m
    lat_deg, lon_deg, _ = sidereon.ecef_to_geodetic(receiver[None, :] / 1000.0)[0]
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])

    bins, count = _horizon_counts(settings)
    ranges = settings.min_range_m + np.arange(count) * settings.range_step_m
    azimuth = np.radians(np.arange(bins) * settings.azimuth_step_deg)
    direction = np.sin(azimuth)[:, None] * east + np.cos(azimuth)[:, None] * north
    points = receiver + ranges[None, :, None] * direction[:, None, :]

    samples = sidereon.ecef_to_geodetic(points.reshape(-1, 3) / 1000.0)
    lat_s, lon_s = samples[:, 0], samples[:, 1]
    height, known = terrain.height_batch_with_validity(np.column_stack([lon_s, lat_s]))
    elevation = np.full(known.shape, np.nan)
    if known.any():
        lat_k, lon_k = lat_s[known], lon_s[known]
        ellipsoidal = height[known] + sidereon.egm96_undulations_deg(np.column_stack([lat_k, lon_k]))
        surface = sidereon.geodetic_to_ecef(np.column_stack([lat_k, lon_k, ellipsoidal / 1000.0])) * 1000.0
        receiver_list = receiver.tolist()
        elevation[known] = [
            sidereon.azimuth_elevation_rtklib(receiver_list, point)[1] for point in surface.tolist()
        ]
    # fmax skips NaN, so only a bin with no known sample stays NaN.
    return np.degrees(np.fmax.reduce(elevation.reshape(bins, count), axis=1))


def standard_meteorology(height_m: float, relative_humidity: float):
    """Standard-atmosphere pressure (hPa) and temperature (K) at a height."""
    height = max(height_m, 0.0)
    pressure = 1013.25 * (1.0 - 2.2557e-5 * height) ** 5.2568
    temperature = 15.0 - 6.5e-3 * height + 273.16
    return pressure, temperature, relative_humidity


def tropo_delay(elevation_rad, lat_rad, lon_rad, height_m, met, unix_us):
    """Saastamoinen and Niell slant delay, metres.

    sidereon 4.6.0 refuses an epoch whose UTC time of day lies between 11:58:51
    and 11:59:22 ("invalid time model fraction"). The epoch only sets Niell's
    seasonal day of year, so there it is read 60 s later. On 2024-03-20 at JPLM
    that moves the delay by less than 1e-6 m at 3 degrees elevation and less than
    1e-7 m above 10 degrees.
    """
    try:
        return sidereon.tropo_slant_delay(elevation_rad, lat_rad, lon_rad, height_m, *met, unix_us)
    except ValueError as error:
        if "time model fraction" not in str(error):
            raise
        return sidereon.tropo_slant_delay(
            elevation_rad, lat_rad, lon_rad, height_m, *met, unix_us + 60_000_000)


def observables(inputs: Inputs, settings: Settings, horizon: np.ndarray, satellites, epochs):
    """Predict every satellite at every epoch; add media and the terrain verdict."""
    if not epochs:
        return []
    receiver = settings.receiver_ecef_m
    sat_ids = [sat for _ in epochs for sat in satellites]
    times = np.repeat(np.asarray(epochs, dtype=np.float64), len(satellites))
    receivers = np.broadcast_to(receiver, (len(sat_ids), 3))
    predicted = sidereon.observe_batch(
        inputs.sp3, sat_ids, receivers, times, settings.carrier_hz, light_time=True, sagnac=True
    )

    lat_deg, lon_deg, alt_km = sidereon.ecef_to_geodetic(receiver[None, :] / 1000.0)[0]
    height_m = alt_km * 1000.0
    pressure, temperature, humidity = standard_meteorology(height_m, settings.relative_humidity)
    first_jd = 2451545.0 + float(epochs[0]) / 86400.0
    utc_minus_gpst = sidereon.timescale_offset_at(sidereon.TimeScale.GPST, sidereon.TimeScale.UTC, first_jd)

    rows = []
    requests = []
    for sat, epoch, p in zip(sat_ids, times.tolist(), predicted):
        if p is None or p.elevation_deg <= 0.0:
            continue
        azimuth, elevation = p.azimuth_deg, p.elevation_deg
        bin_index = int(math.floor(azimuth / settings.azimuth_step_deg + 0.5)) % len(horizon)
        row = [epoch, sat, azimuth, elevation, horizon[bin_index],
               p.geometric_range_m, p.range_rate_m_s, p.doppler_hz, None, None]
        if elevation >= settings.media_min_elevation_deg:
            whole = math.floor(epoch)
            nanos = whole * 1_000_000_000 + math.floor((epoch - whole) * 1e9 + 0.5)
            instant = sidereon.ClockInstant.from_nanos(sidereon.TimeScale.GPST, nanos)
            requests.append((len(rows), sidereon.IonexInstantSlantRequest(
                lat_deg, lon_deg, azimuth, elevation, instant, settings.carrier_hz)))
            unix_us = math.floor((epoch + utc_minus_gpst + UNIX_J2000_S) * 1e6 + 0.5)
            row[9] = tropo_delay(math.radians(elevation), math.radians(lat_deg), math.radians(lon_deg),
                                 height_m, (pressure, temperature, humidity), unix_us)
        rows.append(row)

    results = sidereon.ionex_slant_delay_results_at_instants(inputs.ionex, [r for _, r in requests])
    for (index, _), result in zip(requests, results):
        rows[index][8] = result.unwrap().delay_m
    return rows


def window_epochs(start: float, end: float, step: float):
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError(f"step must be a positive finite number of seconds, got {step}")
    if not (math.isfinite(start) and math.isfinite(end) and start <= end):
        raise ValueError("the window end is before its start")
    count = _interval_count(start, end, step, MAX_EPOCHS, "step")
    return [start + i * step for i in range(count)]


def selected_satellites(sp3, systems: str):
    return [sat for sat in sp3.satellites if sat[0] in systems]


def parse_epoch(text: str) -> float:
    date, clock = text.split("T")
    year, month, day = (int(v) for v in date.split("-"))
    hour, minute, second = clock.split(":")
    return sidereon.j2000_seconds(year, month, day, int(hour), int(minute), float(second))


def write_rows(path, rows):
    with open(path, "w") as out:
        out.write("epoch_j2000_s,satellite,azimuth_deg,elevation_deg,horizon_deg,terrain_blocked,"
                  "range_m,range_rate_m_s,doppler_hz,iono_m,tropo_m\n")
        for epoch, sat, az, el, hz, rng, rate, dop, iono, tropo in rows:
            verdict = "" if math.isnan(hz) else str(int(el < hz))
            fields = [repr(epoch), sat, repr(az), repr(el), repr(float(hz)), verdict,
                      repr(rng), repr(rate), repr(dop),
                      "" if iono is None else repr(iono), "" if tropo is None else repr(tropo)]
            out.write(",".join(fields) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sp3", required=True)
    parser.add_argument("--ionex", required=True)
    parser.add_argument("--hgt", action="append", required=True)
    parser.add_argument("--dted-dir", help="directory to cache DTED tiles converted from HGT")
    parser.add_argument("--receiver", required=True, help="X,Y,Z in metres")
    parser.add_argument("--start", required=True, help="GPST YYYY-MM-DDTHH:MM:SS")
    parser.add_argument("--end", required=True, help="GPST YYYY-MM-DDTHH:MM:SS")
    parser.add_argument("--step", type=float, default=30.0)
    parser.add_argument("--systems", default="GE")
    parser.add_argument("--carrier-hz", type=float, default=1575.42e6)
    parser.add_argument("--humidity", type=float, default=0.7)
    parser.add_argument("--azimuth-step", type=float, default=1.0)
    parser.add_argument("--min-range", type=float, default=300.0)
    parser.add_argument("--max-range", type=float, default=30_000.0)
    parser.add_argument("--range-step", type=float, default=30.0)
    parser.add_argument("--media-min-elevation", type=float, default=3.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon-output")
    args = parser.parse_args(argv)

    try:
        settings = Settings(
            receiver_ecef_m=np.array([float(v) for v in args.receiver.split(",")]),
            carrier_hz=args.carrier_hz,
            relative_humidity=args.humidity,
            azimuth_step_deg=args.azimuth_step,
            min_range_m=args.min_range,
            max_range_m=args.max_range,
            range_step_m=args.range_step,
            media_min_elevation_deg=args.media_min_elevation,
        )
        epochs = window_epochs(parse_epoch(args.start), parse_epoch(args.end), args.step)
    except ValueError as error:
        parser.error(str(error))
    inputs = load_inputs(args.sp3, args.ionex, args.hgt, args.dted_dir)
    horizon = horizon_mask(inputs.terrain, settings)
    satellites = selected_satellites(inputs.sp3, args.systems)
    rows = observables(inputs, settings, horizon, satellites, epochs)
    write_rows(args.output, rows)
    if args.horizon_output:
        with open(args.horizon_output, "w") as out:
            out.write("azimuth_deg,horizon_deg\n")
            for k, value in enumerate(horizon):
                out.write(f"{k * settings.azimuth_step_deg!r},{float(value)!r}\n")
    blocked = sum(1 for row in rows if row[3] < row[4])
    print(f"{len(epochs)} epochs, {len(satellites)} satellites, {len(rows)} rows above the horizon, "
          f"{blocked} blocked by terrain")


if __name__ == "__main__":
    main()
