"""Terrain- and ionosphere-aware predicted observables from established libraries.

The same task as the Sidereon example, built the way a Python user without
Sidereon would build it:

- georinex reads the SP3 product, SciPy interpolates it;
- pymap3d gives geodetic, ENU and azimuth/elevation conversions;
- rasterio (GDAL) reads the SRTM tiles, SciPy interpolates them;
- pyproj (PROJ) applies the EGM96 geoid;
- gnssanalysis reads the IONEX maps.

No maintained package covers the remaining pieces, so they are written here:
the light-time and Earth-rotation solution and the IONEX single-layer slant
delay (IONEX 1.0, Schaer et al. 1998) from their published definitions, and the
troposphere as a transcription of RTKLIB ``tropmodel`` (Saastamoinen with its
standard atmosphere) and ``tropmapf``/``nmf`` (the Niell 1996 tables). sidereon-core
reproduces that same RTKLIB arithmetic, so the troposphere field checks the
transcription; it is not an independent model.

Each ``Variants`` switch turns one hand-off into the direct use of a library
result, so ``compare.py`` can measure what that hand-off costs.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import georinex
import numpy as np
import pymap3d
import pyproj
import pyproj.datadir
import rasterio
import rasterio.merge
from gnssanalysis.gn_io import ionex as gn_ionex
from scipy.interpolate import BarycentricInterpolator
from scipy.ndimage import map_coordinates

C_M_S = 299_792_458.0
OMEGA_E_RAD_S = 7.2921151467e-5
J2000 = np.datetime64("2000-01-01T12:00:00", "ns")
# GPST - UTC since 2017-01-01 (IERS Bulletin C 52).
GPS_MINUS_UTC_S = 18.0
LIGHT_TIME_ITERATIONS = 3
SP3_NODES = 11
IONO_K = 40.3e16


@dataclass
class Variants:
    """Hand-offs that can be switched to the direct use of a library result."""

    sp3_velocity_field: bool = False  # georinex ``velocity`` instead of the interpolant derivative
    no_light_time: bool = False  # SP3 position at the receive epoch straight into ecef2aer
    ionex_gpst_epochs: bool = False  # IONEX maps read at GPST labels, not UTC
    dem_corner_registration: bool = False  # affine inverse without the half-posting shift
    ionex_earth_fixed: bool = False  # map epochs blended without the IONEX map rotation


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
    variants: Variants = field(default_factory=Variants)


# --- SP3 ---------------------------------------------------------------------


class Sp3Orbits:
    """georinex SP3 positions with 11-point Lagrange interpolation."""

    def __init__(self, path, systems: str):
        ds = georinex.load_sp3(Path(path), None)
        self.satellites = [str(sv) for sv in ds.sv.values if str(sv)[0] in systems]
        sel = ds.sel(sv=self.satellites)
        self.node_s = (sel.time.values - J2000) / np.timedelta64(1, "s")
        self.step_s = float(self.node_s[1] - self.node_s[0])
        positions = sel["position"].values * 1000.0
        positions[np.all(positions == 0.0, axis=-1)] = np.nan
        self.positions = positions
        self.velocity_field = sel["velocity"].values * 0.1 if "velocity" in sel else None

    def states(self, sat: int, t: np.ndarray, cache: dict, variants: Variants):
        """Position (m) and velocity (m/s) of satellite ``sat`` at GPST J2000 seconds."""
        half = SP3_NODES // 2
        last = len(self.node_s) - half - 1
        node = np.clip(np.floor((t - self.node_s[0]) / self.step_s).astype(int), half, last)
        position = np.empty((len(t), 3))
        velocity = np.empty((len(t), 3))
        for m in np.unique(node):
            rows = node == m
            key = (sat, m)
            if key not in cache:
                window = slice(m - half, m + half + 1)
                cache[key] = BarycentricInterpolator(
                    self.node_s[window] - self.node_s[m], self.positions[window, sat]
                )
            x = t[rows] - self.node_s[m]
            position[rows] = cache[key](x)
            velocity[rows] = cache[key].derivative(x)
        if variants.sp3_velocity_field:
            velocity = self.velocity_field[np.clip(node, 0, len(self.node_s) - 1), sat]
        return position, velocity


def rotate_z(vectors: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate ECEF vectors by ``angle`` about the z axis (Earth rotation)."""
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    return np.column_stack([c * x + s * y, -s * x + c * y, z])


# --- terrain -----------------------------------------------------------------


class Terrain:
    """SRTM mosaic read with rasterio, bilinear heights with SciPy."""

    def __init__(self, hgt_paths, geoid_dir=None):
        """``geoid_dir`` holds ``us_nga_egm96_15.tif``; without it PROJ falls back to
        a ballpark transformation that leaves heights unchanged."""
        datasets = [rasterio.open(path) for path in hgt_paths]
        mosaic, self.transform = rasterio.merge.merge(datasets)
        for dataset in datasets:
            dataset.close()
        heights = mosaic[0].astype(np.float64)
        heights[heights == -32768] = np.nan
        self.heights = heights
        if geoid_dir is not None:
            pyproj.datadir.append_data_dir(str(geoid_dir))
        self.to_ellipsoid = pyproj.Transformer.from_crs(
            "EPSG:4326+5773", "EPSG:4979", always_xy=True, only_best=True
        )

    def orthometric(self, lon_deg, lat_deg, variants: Variants):
        col, row = ~self.transform * (lon_deg, lat_deg)
        if not variants.dem_corner_registration:
            col, row = col - 0.5, row - 0.5
        return map_coordinates(self.heights, [row, col], order=1, mode="nearest")

    def ellipsoidal(self, lon_deg, lat_deg, orthometric):
        return self.to_ellipsoid.transform(lon_deg, lat_deg, orthometric)[2]


def horizon_samples(settings: Settings):
    """Geodetic sample points along each azimuth in the receiver's horizontal plane."""
    lat0, lon0, h0 = pymap3d.ecef2geodetic(*settings.receiver_ecef_m)
    bins = int(360.0 / settings.azimuth_step_deg + 0.5)
    count = int((settings.max_range_m - settings.min_range_m) // settings.range_step_m) + 1
    ranges = settings.min_range_m + np.arange(count) * settings.range_step_m
    azimuth = np.radians(np.arange(bins) * settings.azimuth_step_deg)
    east = (np.sin(azimuth)[:, None] * ranges[None, :]).ravel()
    north = (np.cos(azimuth)[:, None] * ranges[None, :]).ravel()
    x, y, z = pymap3d.enu2ecef(east, north, np.zeros_like(east), lat0, lon0, h0)
    lat, lon, _ = pymap3d.ecef2geodetic(x, y, z)
    return lat, lon, bins


def horizon_from_heights(settings: Settings, lat, lon, ellipsoidal, bins) -> np.ndarray:
    """Largest elevation angle of the terrain points per azimuth bin, degrees.

    Void samples are skipped; a bin whose samples are all voids gives NaN.
    """
    lat0, lon0, h0 = pymap3d.ecef2geodetic(*settings.receiver_ecef_m)
    xs, ys, zs = pymap3d.geodetic2ecef(lat, lon, ellipsoidal)
    _, elevation, _ = pymap3d.ecef2aer(xs, ys, zs, lat0, lon0, h0)
    return np.fmax.reduce(elevation.reshape(bins, -1), axis=1)


def horizon_mask(terrain: Terrain, settings: Settings) -> np.ndarray:
    """Largest terrain elevation angle per azimuth bin, degrees."""
    lat, lon, bins = horizon_samples(settings)
    orthometric = terrain.orthometric(lon, lat, settings.variants)
    ellipsoidal = terrain.ellipsoidal(lon, lat, orthometric)
    return horizon_from_heights(settings, lat, lon, ellipsoidal, bins)


# --- IONEX -------------------------------------------------------------------


class IonexMaps:
    """gnssanalysis IONEX TEC maps with the single-layer slant delay."""

    def __init__(self, path):
        frame = gn_ionex.read_ionex(path)
        tec = frame.xs("TEC", level="Type")
        self.epochs = np.unique(tec.index.get_level_values("DateTime")).astype(np.float64)
        self.lats = np.unique(tec.index.get_level_values("Lat"))[::-1]
        self.lons = tec.columns.values.astype(np.float64)
        self.maps = tec.values.reshape(len(self.epochs), len(self.lats), len(self.lons))
        header = Path(path).read_bytes().split(b"END OF HEADER")[0]
        self.base_radius_km = gn_ionex.get_param(header, b"BASE RADIUS")
        self.shell_km = gn_ionex.get_param(header, b"HGT1 / HGT2 / DHGT")

    def _bilinear(self, m, lat, lon):
        dlat = self.lats[1] - self.lats[0]
        dlon = self.lons[1] - self.lons[0]
        lon = (lon - self.lons[0]) % 360.0 + self.lons[0]
        p = (lon - self.lons[0]) / dlon
        q = (lat - self.lats[0]) / dlat
        i = np.clip(np.floor(p).astype(int), 0, len(self.lons) - 2)
        j = np.clip(np.floor(q).astype(int), 0, len(self.lats) - 2)
        p, q = p - i, q - j
        g = self.maps
        return ((1 - p) * (1 - q) * g[m, j, i] + p * (1 - q) * g[m, j, i + 1]
                + q * (1 - p) * g[m, j + 1, i] + p * q * g[m, j + 1, i + 1])

    def slant_delay_m(self, lat_deg, lon_deg, az_deg, el_deg, t_utc_j2000, frequency_hz, variants):
        lat, lon = math.radians(lat_deg), math.radians(lon_deg)
        az, el = np.radians(az_deg), np.radians(el_deg)
        sin_zp = self.base_radius_km / (self.base_radius_km + self.shell_km) * np.cos(el)
        psi = np.pi / 2 - el - np.arcsin(sin_zp)
        lat_p = np.arcsin(math.sin(lat) * np.cos(psi) + math.cos(lat) * np.sin(psi) * np.cos(az))
        lon_p = lon + np.arcsin(np.sin(psi) * np.sin(az) / np.cos(lat_p))
        lat_p, lon_p = np.degrees(lat_p), np.degrees(lon_p)

        step = self.epochs[1] - self.epochs[0]
        i = np.clip(np.floor((t_utc_j2000 - self.epochs[0]) / step).astype(int), 0, len(self.epochs) - 2)
        t0, t1 = self.epochs[i], self.epochs[i + 1]
        rotation = 0.0 if variants.ionex_earth_fixed else 360.0 / 86400.0
        vtec = ((t1 - t_utc_j2000) / step * self._bilinear(i, lat_p, lon_p + (t_utc_j2000 - t0) * rotation)
                + (t_utc_j2000 - t0) / step * self._bilinear(i + 1, lat_p, lon_p + (t_utc_j2000 - t1) * rotation))
        return IONO_K * vtec / np.sqrt(1.0 - sin_zp**2) / frequency_hz**2


# --- troposphere -------------------------------------------------------------

NIELL_LATITUDES = np.array([15.0, 30.0, 45.0, 60.0, 75.0])
NIELL_HYDRO_AVG = np.array([
    [1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3],
    [2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3],
    [62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3],
])
NIELL_HYDRO_AMP = np.array([
    [0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5],
    [0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5],
    [0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5],
])
NIELL_WET = np.array([
    [5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4],
    [1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3],
    [4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2],
])
NIELL_HEIGHT = (2.53e-5, 5.49e-3, 1.14e-3)


def _continued_fraction(sin_el, a, b, c):
    return (1.0 + a / (1.0 + b / (1.0 + c))) / (sin_el + a / (sin_el + b / (sin_el + c)))


def niell(el_rad, lat_deg, height_m, doy):
    """Niell (1996) hydrostatic and wet mapping factors, in RTKLIB ``nmf`` form."""
    abs_lat = min(max(abs(lat_deg), 15.0), 75.0)
    interp = lambda table: np.array([np.interp(abs_lat, NIELL_LATITUDES, row) for row in table])
    season = (doy - 28.0) / 365.25 + (0.5 if lat_deg < 0 else 0.0)
    a, b, c = interp(NIELL_HYDRO_AVG) - interp(NIELL_HYDRO_AMP) * math.cos(2 * math.pi * season)
    aw, bw, cw = interp(NIELL_WET)
    sin_el = np.sin(el_rad)
    dry = _continued_fraction(sin_el, a, b, c)
    dry = dry + (1.0 / sin_el - _continued_fraction(sin_el, *NIELL_HEIGHT)) * height_m / 1000.0
    return dry, _continued_fraction(sin_el, aw, bw, cw)


def saastamoinen_zenith(lat_rad, height_m, relative_humidity):
    """Hydrostatic and wet zenith delays as RTKLIB ``tropmodel`` computes them.

    The standard atmosphere (15 C + 273.16 K, the 2.2557e-5 pressure lapse) and
    the vapour-pressure expression are RTKLIB's, not Saastamoinen's.
    """
    h = max(height_m, 0.0)
    pressure = 1013.25 * (1.0 - 2.2557e-5 * h) ** 5.2568
    temperature = 15.0 - 6.5e-3 * h + 273.16
    e = 6.108 * relative_humidity * math.exp((17.15 * temperature - 4684.0) / (temperature - 38.45))
    dry = 0.0022768 * pressure / (1.0 - 0.00266 * math.cos(2.0 * lat_rad) - 0.00028 * h / 1000.0)
    wet = 0.002277 * (1255.0 / temperature + 0.05) * e
    return dry, wet


def day_of_year(t_j2000_s):
    """Fractional day of year of a J2000 second count (calendar labels), as RTKLIB
    ``time2doy`` takes it from GPST."""
    stamp = J2000 + (np.asarray(t_j2000_s) * 1e9).astype("timedelta64[ns]")
    year_start = stamp.astype("datetime64[Y]").astype("datetime64[ns]")
    return 1.0 + (stamp - year_start) / np.timedelta64(86_400, "s")


# --- pipeline ----------------------------------------------------------------


@dataclass
class Inputs:
    orbits: Sp3Orbits
    ionex: IonexMaps
    terrain: Terrain


def load_inputs(sp3_path, ionex_path, hgt_paths, geoid_dir, systems="GE") -> Inputs:
    return Inputs(Sp3Orbits(sp3_path, systems), IonexMaps(ionex_path), Terrain(hgt_paths, geoid_dir))


def observables(inputs: Inputs, settings: Settings, horizon: np.ndarray, epochs):
    """Rows of (epoch, satellite, az, el, horizon, range, rate, Doppler, iono, tropo)."""
    variants = settings.variants
    receiver = settings.receiver_ecef_m
    lat0, lon0, h0 = pymap3d.ecef2geodetic(*receiver)
    zenith_dry, zenith_wet = saastamoinen_zenith(math.radians(lat0), h0, settings.relative_humidity)
    t_rx = np.asarray(epochs, dtype=np.float64)
    t_utc = t_rx if variants.ionex_gpst_epochs else t_rx - GPS_MINUS_UTC_S
    doy = day_of_year(t_rx)
    cache: dict = {}

    columns = []
    for sat_index, sat in enumerate(inputs.orbits.satellites):
        flight = np.zeros_like(t_rx)
        if not variants.no_light_time:
            for _ in range(LIGHT_TIME_ITERATIONS):
                position, _ = inputs.orbits.states(sat_index, t_rx - flight, cache, variants)
                flight = np.linalg.norm(rotate_z(position, OMEGA_E_RAD_S * flight) - receiver, axis=1) / C_M_S
        position, velocity = inputs.orbits.states(sat_index, t_rx - flight, cache, variants)
        position = rotate_z(position, OMEGA_E_RAD_S * flight)
        velocity = rotate_z(velocity, OMEGA_E_RAD_S * flight)
        line = position - receiver
        distance = np.linalg.norm(line, axis=1)
        rate = np.einsum("ij,ij->i", line / distance[:, None], velocity)
        az, el, _ = pymap3d.ecef2aer(position[:, 0], position[:, 1], position[:, 2], lat0, lon0, h0)

        keep = np.isfinite(distance) & (el > 0.0)
        media = keep & (el >= settings.media_min_elevation_deg)
        iono = np.full(len(t_rx), np.nan)
        tropo = np.full(len(t_rx), np.nan)
        if media.any():
            iono[media] = inputs.ionex.slant_delay_m(
                lat0, lon0, az[media], el[media], t_utc[media], settings.carrier_hz, variants)
            for k in np.flatnonzero(media):
                dry, wet = niell(math.radians(el[k]), lat0, h0, doy[k])
                tropo[k] = zenith_dry * dry + zenith_wet * wet
        bins = np.floor(az / settings.azimuth_step_deg + 0.5).astype(int) % len(horizon)
        columns.append((t_rx[keep], np.full(keep.sum(), sat), az[keep], el[keep], horizon[bins[keep]],
                        distance[keep], rate[keep], -rate[keep] * settings.carrier_hz / C_M_S,
                        iono[keep], tropo[keep]))

    stacked = [np.concatenate([c[i] for c in columns]) for i in range(10)]
    order = np.lexsort((np.array([inputs.orbits.satellites.index(s) for s in stacked[1]]), stacked[0]))
    return [m[order] for m in stacked]


def window_epochs(start, end, step_s):
    first = (np.datetime64(start, "ns") - J2000) / np.timedelta64(1, "s")
    last = (np.datetime64(end, "ns") - J2000) / np.timedelta64(1, "s")
    return first + np.arange(int((last - first) // step_s) + 1) * step_s


def write_rows(path, rows):
    epoch, sat, az, el, hz, rng, rate, dop, iono, tropo = rows
    text = lambda v: "" if not np.isfinite(v) else repr(float(v))
    with open(path, "w") as out:
        out.write("epoch_j2000_s,satellite,azimuth_deg,elevation_deg,horizon_deg,terrain_blocked,"
                  "range_m,range_rate_m_s,doppler_hz,iono_m,tropo_m\n")
        for k in range(len(epoch)):
            verdict = "" if np.isnan(hz[k]) else str(int(el[k] < hz[k]))
            out.write(",".join([repr(float(epoch[k])), str(sat[k]), repr(float(az[k])), repr(float(el[k])),
                                repr(float(hz[k])), verdict, repr(float(rng[k])),
                                repr(float(rate[k])), repr(float(dop[k])), text(iono[k]), text(tropo[k])]) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sp3", required=True)
    parser.add_argument("--ionex", required=True)
    parser.add_argument("--hgt", action="append", required=True)
    parser.add_argument("--geoid-dir", help="directory holding us_nga_egm96_15.tif")
    parser.add_argument("--receiver", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--step", type=float, default=30.0)
    parser.add_argument("--systems", default="GE")
    parser.add_argument("--variant", action="append", default=[], choices=list(Variants.__dataclass_fields__))
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon-output")
    args = parser.parse_args(argv)

    settings = Settings(receiver_ecef_m=np.array([float(v) for v in args.receiver.split(",")]),
                        variants=Variants(**{name: True for name in args.variant}))
    inputs = load_inputs(args.sp3, args.ionex, args.hgt, args.geoid_dir, args.systems)
    horizon = horizon_mask(inputs.terrain, settings)
    rows = observables(inputs, settings, horizon, window_epochs(args.start, args.end, args.step))
    write_rows(args.output, rows)
    if args.horizon_output:
        with open(args.horizon_output, "w") as out:
            out.write("azimuth_deg,horizon_deg\n")
            for k, value in enumerate(horizon):
                out.write(f"{k * settings.azimuth_step_deg!r},{float(value)!r}\n")
    print(f"{len(rows[0])} rows above the horizon, {int(np.sum(rows[3] < rows[4]))} blocked by terrain")


if __name__ == "__main__":
    main()
