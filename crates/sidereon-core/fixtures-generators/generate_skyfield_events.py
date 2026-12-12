"""Skyfield almanac events, satellite passes, sidereal angles and range rates."""

import ctypes
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
import importlib
import json
import os
from pathlib import Path
import re

import jplephem
import numpy as np
from numpy._core import _multiarray_umath
import sgp4
import skyfield
from sgp4.api import accelerated
from skyfield import almanac, eclipselib, functions, relativity, searchlib, sgp4lib
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.constants import C, DAY_S, T0, tau
from skyfield.data import iers
from skyfield.framelib import ecliptic_frame
from skyfield.jpllib import SpiceKernel
from skyfield.timelib import Timescale
from skyfield.units import Angle, Distance, Velocity
from skyfield.vectorlib import VectorFunction
from statistics_arithmetic import bits, portable_math_provenance
from threadpoolctl import threadpool_info

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
PASS_INPUTS = FIXTURES / "skyfield_passes" / "skyfield_passes.json"
UT1_TABLE = Path(__file__).resolve().parents[1] / "src" / "astro" / "data" / "iers.rs"


def unix_us(t):
    delta = t.utc_datetime() - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def epoch(ts, micros):
    return ts.from_datetime(EPOCH + timedelta(microseconds=micros))


def numerical_kernels():
    config = np.__config__.CONFIG
    blas = config["Build Dependencies"]["blas"]
    compiler = config["Compilers"]["c"]
    contraction = "-ffp-contract=off"
    baseline = _multiarray_umath.__cpu_baseline__
    dispatch = _multiarray_umath.__cpu_dispatch__
    if (blas["name"] != "flexiblas" or contraction not in compiler.get("args", "").split()
            or baseline or dispatch):
        raise RuntimeError("NumPy requires FlexiBLAS and scalar kernels with FP contraction disabled")
    matrix = np.ones((16, 16), dtype=np.float64)
    np.dot(matrix, matrix)
    loaded = [item for item in threadpool_info() if item["internal_api"] == "flexiblas"]
    if not loaded or any(
        item["version"] != blas["version"] or item["current_backend"] != "NETLIB"
        or item["loaded_backends"] != ["NETLIB"]
        for item in loaded
    ):
        raise RuntimeError("NumPy must load Netlib as its FlexiBLAS backend")
    return {
        "flexiblas_version": loaded[0]["version"],
        "flexiblas_backend": loaded[0]["current_backend"],
        "numpy_contraction": "binary64 einsum, optimize=False, scalar, -ffp-contract=off",
    }


def configure_skyfield():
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
        prefix = "portable_preload_" if os.name == "posix" and os.uname().sysname == "Darwin" else ""
        f = getattr(shim, prefix + native)
        f.restype = ctypes.c_double
        f.argtypes = [ctypes.c_double] * arity
        transcendentals[name] = np.vectorize(f, otypes=[np.float64])
    for name in (
        "earthlib", "eclipselib", "framelib", "functions", "nutationlib",
        "positionlib", "precessionlib", "relativity", "sgp4lib", "timelib",
        "toposlib",
    ):
        module = importlib.import_module("skyfield." + name)
        for attr, value in transcendentals.items():
            if hasattr(module, attr):
                setattr(module, attr, value)
    functions.einsum = relativity.einsum = partial(np.einsum, dtype=np.float64, optimize=False)


def embedded_ut1_timescale():
    """Skyfield's finals2000A.all timescale built from the embedded UT1 rows.

    Skyfield's bundled table ends in January 2027 and the embedded one in
    July 2027, so windows near the embedded table's ends use the timescale
    Skyfield builds from those rows (``load.timescale(builtin=False)``).
    """
    text = UT1_TABLE.read_text()
    rows = re.findall(r"mjd: (\d+),\s+ut1_utc: (-?[0-9.]+(?:e-?[0-9]+)?),", text)
    declared, = re.findall(r"UT1_DATA: \[Ut1Entry; (\d+)\]", text)
    assert len(rows) == int(declared)
    utc_mjd = np.array([float(mjd) for mjd, _ in rows])
    dut1 = np.array([float(value) for _, value in rows])
    daily_tt, daily_delta_t, leap_dates, leap_offsets = iers.build_timescale_arrays(utc_mjd, dut1)
    provenance = {
        "source": "src/astro/data/iers.rs",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "first_mjd": int(utc_mjd[0]),
        "last_mjd": int(utc_mjd[-1]),
    }
    return Timescale((daily_tt, daily_delta_t), leap_dates, leap_offsets), provenance


def pass_inputs(ts):
    inputs = json.loads(PASS_INPUTS.read_text())
    satellites = {
        name: EarthSatellite(row["line1"], row["line2"], ts=ts)
        for name, row in inputs["satellites"].items()
    }
    stations = {
        name: wgs84.latlon(row["latitude_deg"], row["longitude_deg"], row["altitude_m"])
        for name, row in inputs["stations"].items()
    }
    return inputs, satellites, stations


def teme_states(ts, inputs, satellites):
    for name, satellite in satellites.items():
        row = next(row for row in inputs["epochs"] if row["satellite"] == name)
        at = epoch(ts, row["unix_us"])
        position, velocity, error = satellite._position_and_velocity_TEME_km(at)
        assert not error
        yield name, [row["unix_us"], [bits(x) for x in position], [bits(x) for x in velocity]]


def teme_axes(ts):
    for micros, axis in [(1150834546123456, 0), (1530646260000000, 1), (1151223945123456, 2)]:
        rotation = sgp4lib.TEME.rotation_at(epoch(ts, micros))
        yield [micros, axis, [bits(value) for value in rotation[axis]]]


def gmst1982_from_j2000_seconds(ts):
    """UT1 seconds from J2000, split at noon before adding the epoch."""
    sample = (ts.utc(2020, 6, 24, 12, 34, 56.25).ut1 - T0) * DAY_S
    for seconds in (
        -36525.0 * DAY_S, -133481148.48, -DAY_S, -0.125, 0.0, 0.125,
        DAY_S - 1e-6, DAY_S, DAY_S + 1e-6, sample, 36525.0 * DAY_S,
    ):
        days, fraction = divmod(seconds / DAY_S, 1.0)
        theta, _ = sgp4lib.theta_GMST1982(T0 + days, fraction)
        yield [bits(seconds), bits(theta)]


class GcrsState(VectorFunction):
    """A satellite's input state at the observation instant."""
    center = 399
    target = -1

    def __init__(self, position_km, velocity_km_s):
        self.position = Distance(km=position_km)
        self.velocity = Velocity(km_per_s=velocity_km_s)

    def _at(self, t):
        return self.position.au, self.velocity.au_per_d, None, None


def doppler_rows(ts):
    leo = [3700.2112112039954, 2015.9122181206055, 5309.513078070448]
    velocity = [-3.398428894395407, 6.869656830559572, -0.239850181126689]
    cases = [
        (1530662400000000, leo, velocity, [40.0, -74.0, 0.0], 437e6),
        (1530662430000000, leo, velocity, [40.0, -74.0, 0.0], 437e6),
        (915148800125000, [7000.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 145e6),
        (946728000000000, [-2200.5, 6884.25, 371.0], [0.5, -1.25, 7.3],
         [-33.8688, 151.2093, 0.058], 1.57542e9),
        (1150834546123456, [13520.2, -17200.5, 14812.0], [-1.93, 0.54, -3.17],
         [19.8206, -155.4681, 4.205], 1.2276e9),
        (1704110400000000, [42164.0, 0.0, 0.0], [0.0, 3.0746, 0.0],
         [31.5, 35.5, -0.43], 12e9),
        (1735689600500000, [20.0, -61.0, 7020.0], [7.1, 1.3, -0.2],
         [90.0, 180.0, 0.02], 2.2e9),
    ]
    for micros, position, speed, station, frequency in cases:
        t = epoch(ts, micros)
        sat = GcrsState(position, speed)
        lat, lon, height = station
        topos = wgs84.latlon(lat, lon, height * 1000.0)
        rate = (sat - topos).at(t).frame_latlon_and_rates(topos)[5].km_per_s
        # The dimensionless ratio and carrier shift use Skyfield's speed of light.
        ratio = -rate / (C / 1000.0)
        yield {
            "unix_us": micros,
            "position_km": [bits(x) for x in position],
            "velocity_km_s": [bits(x) for x in speed],
            "station_deg_deg_km": [bits(x) for x in station],
            "frequency_hz": bits(frequency),
            "range_rate_km_s": bits(rate),
            "doppler_ratio": bits(ratio),
            "doppler_hz": bits(ratio * frequency),
        }


def satellite_events(ts, window, satellite, station, step_seconds=None):
    start = epoch(ts, window["start_unix_us"])
    end = epoch(ts, window["end_unix_us"])
    mask = window["mask_deg"]
    search = sgp4lib.find_maxima
    peaks = {}
    opening = None
    closing_elevation = None

    def collect_maxima(t0, t1, altitude, epsilon, num):
        nonlocal opening, closing_elevation
        if step_seconds is not None:
            altitude.step_days = min(altitude.step_days, step_seconds / DAY_S)
        times, values = search(t0, t1, altitude, epsilon, num)
        peaks.update(zip(times.tt, values))
        opening = altitude(ts.tt_jd(np.array([start.tt, np.nextafter(start.tt, end.tt)])))
        closing_elevation = altitude(
            ts.tt_jd(np.array([np.nextafter(end.tt, start.tt), end.tt]))
        )
        return times, values

    sgp4lib.find_maxima = collect_maxima
    try:
        times, events = satellite.find_events(station, start, end, mask)
    finally:
        sgp4lib.find_maxima = search

    row = {
        "opening_elevation": [bits(x) for x in opening],
        "closing_elevation": [bits(x) for x in closing_elevation],
    }
    row["events"] = [
        [unix_us(t), int(event), bits(peaks[t.tt]) if event == 1 else None]
        for t, event in zip(times, events)
    ]
    return row


def with_checksum(line):
    total = sum(int(c) if c.isdigit() else c == "-" for c in line[:68])
    return line[:68] + str(total % 10)


def special_pass_windows(ts, embedded_ts):
    tle = [
        "1 25544U 98067A   24354.52609954  .00020888  00000-0  37042-3 0  9993",
        "2 25544  51.6393 213.2584 0006955  37.7614  87.9783 15.49970085000007",
    ]
    satellite = EarthSatellite(*tle, ts=ts)
    london = {"latitude_deg": 51.5074, "longitude_deg": -0.1278, "altitude_m": 11.0}
    north_pole = {"latitude_deg": 90.0, "longitude_deg": 0.0, "altitude_m": 0.0}
    south_pacific = {"latitude_deg": -28.3838, "longitude_deg": -167.3958, "altitude_m": 0.0}
    north_pacific = {"latitude_deg": 21.9468, "longitude_deg": -173.3288, "altitude_m": 0.0}

    def place(coordinates):
        return wgs84.latlon(
            coordinates["latitude_deg"], coordinates["longitude_deg"], coordinates["altitude_m"]
        )

    station = place(london)

    def window(start, end, mask=0.0):
        return {"start_unix_us": unix_us(start), "end_unix_us": unix_us(end), "mask_deg": mask}

    def from_bits(word):
        return np.uint64(int(word, 16)).view(np.float64).item()

    def record(bounds, lines=tle, coordinates=london, timescale=ts):
        satellite = EarthSatellite(*lines, ts=timescale)
        events = satellite_events(timescale, bounds, satellite, place(coordinates))
        return {"window": bounds, "tle": lines, "station": coordinates, **events}

    def table_record(start, end, coordinates=london):
        bounds = window(embedded_ts.utc(*start), embedded_ts.utc(*end))
        return record(bounds, drag_free, coordinates=coordinates, timescale=embedded_ts)

    start, end = ts.utc(2024, 12, 19, 10, 42), ts.utc(2024, 12, 19, 10, 52, 30)
    baseline = satellite_events(ts, window(start, end), satellite, station)["events"]
    peak, = [from_bits(word) for _, code, word in baseline if code == 1]
    falling = ts.utc(2024, 12, 19, 10, 50)
    opening = satellite_events(ts, window(falling, end), satellite, station)["opening_elevation"]
    rising = ts.utc(2024, 12, 19, 10, 44)
    rising_opening = satellite_events(
        ts, window(rising, end), satellite, station
    )["opening_elevation"]
    setting = ts.utc(2024, 12, 19, 10, 51)
    setting_closing = satellite_events(
        ts, window(start, setting), satellite, station
    )["closing_elevation"]
    rising_closing = satellite_events(
        ts, window(start, rising), satellite, station
    )["closing_elevation"]
    early = [tle[0].replace("24354.52609954", "95282.52609954")[:-1] + "1", tle[1]]
    drag_free = [
        with_checksum(tle[0].replace(".00020888  00000-0  37042-3", ".00000000  00000-0  00000-0")),
        tle[1],
    ]
    inputs = json.loads(PASS_INPUTS.read_text())
    molniya = [inputs["satellites"]["08195"][key] for key in ("line1", "line2")]
    return {
        "iss_december": record(window(ts.utc(2024, 12, 19), ts.utc(2024, 12, 19, 12))),
        "grazing": record(window(start, end, peak)),
        "falling_at_open": record(window(falling, end, from_bits(opening[0]))),
        "rising_at_open": record(window(rising, end, from_bits(rising_opening[0]))),
        "setting_at_close": record(window(start, setting, from_bits(setting_closing[1]))),
        "rising_at_close": record(window(start, rising, from_bits(rising_closing[1]))),
        "pre_j2000": record(window(ts.utc(1995, 10, 9), ts.utc(1995, 10, 10)), early),
        "north_pole": record(
            window(epoch(ts, 1151222400000000), epoch(ts, 1151308800000000)),
            molniya,
            north_pole,
        ),
        # Windows ending at, or two minutes before, the last day of the
        # embedded UT1 table (2027-07-03), and starting at, or two minutes
        # after, its first day (1973-01-02), including passes already above
        # the horizon and sloping monotonically at those table boundaries.
        "table_end": table_record((2027, 6, 30), (2027, 7, 3)),
        "table_end_early": table_record((2027, 6, 30), (2027, 7, 2, 23, 58)),
        "table_start": table_record((1973, 1, 2), (1973, 1, 5)),
        "table_start_late": table_record((1973, 1, 2, 0, 2), (1973, 1, 5)),
        "table_start_descending": table_record((1973, 1, 2), (1973, 1, 5), south_pacific),
        "table_start_descending_short": table_record(
            (1973, 1, 2), (1973, 1, 2, 0, 10), south_pacific
        ),
        "table_end_ascending": table_record((2027, 6, 30), (2027, 7, 3), north_pacific),
    }


def almanac_events(ts):
    eph = SpiceKernel(str(FIXTURES / "almanac" / "almanac_de421.spk"))
    windows = (
        ("seasons", (2025, 1, 1), (2026, 1, 1), almanac.seasons(eph), None),
        ("phases", (2025, 1, 1), (2025, 2, 1), almanac.moon_phases(eph), None),
        *(
            (name, start, end, almanac.oppositions_conjunctions(eph, eph[target]), target)
            for name, start, end, target in (
                ("mars", (2025, 1, 1), (2025, 2, 1), "mars barycenter"),
                ("saturn", (2025, 9, 1), (2025, 10, 15), "saturn barycenter"),
                ("venus", (2025, 3, 1), (2025, 4, 15), "venus barycenter"),
                ("mercury", (2025, 1, 1), (2026, 9, 1), "mercury barycenter"),
                ("jupiter", (2025, 1, 1), (2026, 9, 1), "jupiter barycenter"),
                ("uranus", (2025, 1, 1), (2026, 9, 1), "uranus barycenter"),
                ("neptune", (2025, 1, 1), (2026, 9, 1), "neptune barycenter"),
            )
        ),
    )

    def elongation(t, target):
        # One time per evaluation: the vector light-time loop iterates until
        # every element settles, so batching events changes their bits.
        earth = eph["earth"].at(t)
        sun = earth.observe(eph["sun"]).apparent().frame_latlon(ecliptic_frame)[1]
        planet = earth.observe(eph[target]).apparent().frame_latlon(ecliptic_frame)[1]
        return Angle(radians=(planet.radians - sun.radians) % tau).degrees

    for name, start, end, f, target in windows:
        f.step_days = 21600.0 / DAY_S
        times, states = almanac.find_discrete(ts.utc(*start), ts.utc(*end), f)
        if target is None:
            yield name, [[unix_us(t), int(state)] for t, state in zip(times, states)]
        else:
            yield name, [
                [unix_us(t), int(state), bits(elongation(t, target))]
                for t, state in zip(times, states)
            ]


def almanac_window_edges(ts, seasons):
    """Season searches whose window starts or ends near the March equinox."""
    f = almanac.seasons(SpiceKernel(str(FIXTURES / "almanac" / "almanac_de421.spk")))
    f.step_days = 21600.0 / DAY_S
    equinox = seasons[0][0]
    for offset in (-40, -1, 0, 1, 40):
        for start, end in (
            (unix_us(ts.utc(2025, 3, 1)), equinox + offset),
            (equinox + offset, unix_us(ts.utc(2025, 4, 1))),
        ):
            times, states = almanac.find_discrete(epoch(ts, start), epoch(ts, end), f)
            yield {
                "window": [start, end],
                "events": [[unix_us(t), int(state)] for t, state in zip(times, states)],
            }


def lunar_eclipse_rows(ts):
    """Lunar eclipses over the kernel's span and in shorter windows.

    ``eclipselib.lunar_eclipses`` searches with ``step_days = 5.0`` and the
    one-second ``find_maxima`` tolerance. Each window replaces both with its
    own step and tolerance, as the other almanac searches replace
    ``step_days`` and the ``find_discrete`` tolerance. Every window records
    each maximum ``find_maxima`` returns, and for each eclipse its TT, code,
    umbral and penumbral magnitudes, and the Moon's apparent ecliptic
    latitude at that TT.
    """
    eph = SpiceKernel(str(FIXTURES / "almanac" / "almanac_de421.spk"))
    earth, moon = eph["earth"], eph["moon"]
    search = eclipselib.find_maxima

    def run(start, end, step_seconds, tolerance_seconds):
        maxima = []

        def find_maxima(t0, t1, f, num):
            f.step_days = step_seconds / DAY_S
            times, values = search(t0, t1, f, tolerance_seconds / DAY_S, num)
            maxima.extend([bits(tt), bits(y)] for tt, y in zip(times.tt, values))
            return times, values

        eclipselib.find_maxima = find_maxima
        try:
            times, codes, details = eclipselib.lunar_eclipses(start, end, eph)
        finally:
            eclipselib.find_maxima = search
        eclipses = []
        for i, code in enumerate(codes):
            t = ts.tt_jd(times.tt[i])
            latitude = earth.at(t).observe(moon).apparent().frame_latlon(ecliptic_frame)[0]
            eclipses.append([
                unix_us(t),
                bits(times.tt[i]),
                int(code),
                bits(details["umbral_magnitude"][i]),
                bits(details["penumbral_magnitude"][i]),
                bits(latitude.degrees),
            ])
        return {
            "window": [unix_us(start), unix_us(end)],
            "step_seconds": step_seconds,
            "tolerance_seconds": tolerance_seconds,
            "maxima": maxima,
            "eclipses": eclipses,
        }

    span = run(ts.utc(2024, 12, 2), ts.utc(2026, 9, 29), 21600.0, 1.0)
    rows = [
        span,
        run(ts.utc(2025, 1, 1), ts.utc(2026, 1, 1), 259200.0, 0.001),
        run(ts.utc(2025, 9, 1), ts.utc(2025, 9, 14), 3600.0, 1.0),
    ]
    # Windows ending or starting at the March 2025 maximum's UTC
    # microsecond, and a minute short of it.
    maximum = span["eclipses"][0][0]
    day = 86_400_000_000
    for start, end in (
        (maximum - 2 * day, maximum),
        (maximum - 2 * day, maximum - 60_000_000),
        (maximum, maximum + 2 * day),
        (maximum + 60_000_000, maximum + 2 * day),
    ):
        rows.append(run(epoch(ts, start), epoch(ts, end), 21600.0, 1.0))
    return rows


def plateau_maxima():
    """``searchlib.find_maxima`` on a function with flat tops.

    ``-floor(2 |tt - c|)`` is exact in binary64 and holds its maximum over a
    day around each centre; the second hump sits one lower. The search
    brackets each edge of a flat top and reports the midpoint of the samples
    either side of it.
    """
    ts = load.timescale(builtin=True)

    def f(t):
        tt = t.tt
        return np.maximum(
            -np.floor(np.abs(tt - 2460705.3) * 2.0),
            -np.floor(np.abs(tt - 2460712.6) * 2.0) - 1.0,
        )

    f.step_days = 0.7
    times, values = searchlib.find_maxima(ts.tt_jd(2460700.0), ts.tt_jd(2460720.0), f)
    return [[bits(tt), bits(y)] for tt, y in zip(times.tt, values)]


TRANSIT_WINDOWS = (
    # Station, latitude and longitude in degrees, altitude in kilometres,
    # UTC window, step and tolerance in seconds, and NAIF targets.
    ("greenwich", 51.4769, 0.0, 0.046, (2025, 3, 19), (2025, 3, 22), 3600.0, 0.001,
     (10, 301, 2, 4, 5)),
    ("cape_town", -33.9249, 18.4241, 0.010, (2025, 6, 20), (2025, 6, 22), 3600.0, 0.001,
     (10, 301, 6)),
    ("tromso", 69.6492, 18.9553, 0.100, (2025, 12, 20), (2025, 12, 22), 600.0, 1.0,
     (10, 301, 4)),
    ("mauna_kea", 19.8207, -155.4681, 4.205, (2026, 4, 1), (2026, 4, 3), 3600.0, 0.001,
     (10, 301, 5)),
    ("mcmurdo", -77.846, 166.676, 0.010, (2026, 1, 10), (2026, 1, 12), 3600.0, 1.0,
     (10, 301)),
)


def meridian_transit_rows(ts):
    """Meridian and antimeridian transits, and the altitude at each.

    ``almanac.meridian_transits`` sets ``step_days = 0.4``; each window
    replaces it and the ``find_discrete`` tolerance with its own. The
    altitude is ``altaz()`` of the apparent position at the transit TT.
    """
    eph = SpiceKernel(str(FIXTURES / "almanac" / "almanac_de421.spk"))
    rows = []
    for name, lat, lon, alt_km, start, end, step, tolerance, targets in TRANSIT_WINDOWS:
        topos = wgs84.latlon(lat, lon, alt_km * 1000.0)
        observer = eph["earth"] + topos
        for code in targets:
            target = eph[code]
            f = almanac.meridian_transits(eph, target, topos)
            f.step_days = step / DAY_S
            t0, t1 = ts.utc(*start), ts.utc(*end)
            times, states = almanac.find_discrete(t0, t1, f, tolerance / DAY_S)
            events = []
            for tt, state in zip(times.tt, states):
                t = ts.tt_jd(tt)
                altitude = observer.at(t).observe(target).apparent().altaz()[0]
                events.append([unix_us(t), bits(tt), int(state), bits(altitude.degrees)])
            rows.append({
                "station": name,
                "coordinates": {"latitude_deg": lat, "longitude_deg": lon, "altitude_km": alt_km},
                "target": code,
                "window": [unix_us(t0), unix_us(t1)],
                "step_seconds": step,
                "tolerance_seconds": tolerance,
                "events": events,
            })
    return rows


def main():
    assert skyfield.__version__ == "1.54"
    assert np.__version__ == "2.5.5"
    assert sgp4.__version__ == "2.22" and accelerated
    assert jplephem.__version__ == "2.24"
    kernels = numerical_kernels()
    configure_skyfield()
    ts = load.timescale(builtin=True)
    almanac_rows = dict(almanac_events(ts))
    almanac_rows["seasons_window_edges"] = list(almanac_window_edges(ts, almanac_rows["seasons"]))
    almanac_rows["lunar_eclipses"] = lunar_eclipse_rows(ts)
    almanac_rows["find_maxima_plateaus"] = plateau_maxima()
    embedded_ts, ut1_table = embedded_ut1_timescale()
    # UT1 from the rows the crate embeds, which extend past the predictions
    # Skyfield bundles.
    almanac_rows["meridian_transits"] = meridian_transit_rows(embedded_ts)
    inputs, satellites, stations = pass_inputs(ts)
    windows = [(w, satellites[w["satellite"]], stations[w["station"]]) for w in inputs["passes"]]
    pass_rows = {
        key: [satellite_events(ts, *args, step) for args in windows]
        for key, step in (
            ("passes", None),
            ("passes_30_seconds", 30.0),
            ("passes_10_seconds", 10.0),
        )
    }
    special_windows = special_pass_windows(ts, embedded_ts)
    gmst = sgp4lib.theta_GMST1982(2450000.0, 0.0793)[0]
    gmst_seconds = list(gmst1982_from_j2000_seconds(embedded_ts))
    doppler = list(doppler_rows(embedded_ts))
    state_rows = dict(teme_states(ts, inputs, satellites))
    axes = list(teme_axes(ts))
    station_rows = {
        name: {"coordinates": inputs["stations"][name],
               "itrs_au": [bits(x) for x in station.itrs_xyz.au]}
        for name, station in stations.items()
    }
    provenance = portable_math_provenance()
    if not provenance["libc"].strip():
        del provenance["libc"]
    document = {
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_flags": "-O2 -ffp-contract=off -fno-fast-math",
        "jplephem": jplephem.__version__,
        "numpy": np.__version__,
        **kernels,
        **provenance,
        "almanac": almanac_rows,
        **pass_rows,
        "special_pass_windows": special_windows,
        "table_edge_ut1": ut1_table,
        "gmst1982_pre_j2000": bits(gmst),
        "gmst1982_from_j2000_seconds": gmst_seconds,
        "doppler": doppler,
        "teme_states": state_rows,
        "teme_axes": axes,
        "stations": station_rows,
    }
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
