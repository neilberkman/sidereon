"""Full-precision satellite pass event times and topocentric look angles from Skyfield 1.54.

Run generate_skyfield_events.sh with the SGP4 2.22 source directory and exact_passes.
"""

from datetime import datetime, timezone
import json
import math
import os
import platform

import numpy as np
import sgp4
import skyfield
from sgp4.api import accelerated
from skyfield import sgp4lib
from skyfield.api import EarthSatellite, load, wgs84

from generate_skyfield_events import (
    EPOCH,
    PASS_INPUTS,
    configure_skyfield,
    epoch,
    numerical_kernels,
    unix_us,
)
from statistics_arithmetic import bits, portable_math_provenance

UNIX_J2000_S = 946_728_000


def from_bits(word):
    return np.uint64(int(word, 16)).view(np.float64).item()


def utc_epoch_parts(t):
    """Whole J2000 UTC second and binary64 subsecond matching RTKLIB epoch2time(t.utc)."""
    y, mo, da, hr, mn, sec = t.utc
    whole_sec = math.floor(sec)
    frac_sec = sec - whole_sec
    base_unix_s = int((datetime(int(y), int(mo), int(da), int(hr), int(mn), tzinfo=timezone.utc) - EPOCH).total_seconds())
    j2000_s = base_unix_s + whole_sec - UNIX_J2000_S
    return j2000_s, frac_sec


def event_record(satellite, station, t):
    alt, az, dist = (satellite - station).at(t).altaz()
    utc_j2000_s, utc_frac_s = utc_epoch_parts(t)
    return {
        "whole_bits": bits(float(t.whole)),
        "tt_fraction_bits": bits(float(t.tt_fraction)),
        "unix_us": unix_us(t),
        "utc_j2000_s": utc_j2000_s,
        "utc_frac_s_bits": bits(utc_frac_s),
        "elevation_deg_bits": bits(float(alt.degrees)),
        "azimuth_deg_bits": bits(float(az.degrees)),
        "range_km_bits": bits(float(dist.km)),
    }


def collect_passes(ts, satellite, station, start, end, mask):
    """Run Skyfield find_events and pair rise/culmination/set with exact Times."""
    search = sgp4lib.find_maxima
    peaks = {}
    opening = None
    closing = None

    def capture_maxima(t0, t1, altitude, epsilon, num):
        nonlocal opening, closing
        times, values = search(t0, t1, altitude, epsilon, num)
        peaks.update(zip(times.tt, values))
        opening = altitude(ts.tt_jd(np.array([start.tt, np.nextafter(start.tt, end.tt)])))
        closing = altitude(ts.tt_jd(np.array([np.nextafter(end.tt, start.tt), end.tt])))
        return times, values

    sgp4lib.find_maxima = capture_maxima
    try:
        times, codes = satellite.find_events(station, start, end, mask)
    finally:
        sgp4lib.find_maxima = search

    open_el = float(opening[0])
    after_open_el = float(opening[1])
    up_at_opening = (after_open_el > mask) if open_el == mask else (open_el > mask)
    before_close_el = float(closing[0])
    close_el = float(closing[1])
    down_at_closing = (close_el == mask) and (before_close_el > mask)

    raw_events = [(t, int(code)) for t, code in zip(times, codes)]
    groups = []
    current = []
    for item in raw_events:
        current.append(item)
        if item[1] == 2:
            groups.append(current)
            current = []
    groups.append(current)

    passes = []
    for idx, rows in enumerate(groups):
        if rows and rows[-1][1] == 2:
            set_t = rows[-1][0]
        elif down_at_closing:
            set_t = end
        else:
            continue

        rise_item = next((item for item in rows if item[1] == 0), None)
        clamped = (idx == 0) and (rise_item is None) and up_at_opening
        if clamped:
            rise_t = start
        elif rise_item is not None:
            rise_t = rise_item[0]
        else:
            continue

        candidates = []
        if clamped:
            candidates.append((start, open_el))
        for t, code in rows:
            if code == 1 and float(t.tt) >= float(rise_t.tt):
                candidates.append((t, float(peaks[t.tt])))
        if not candidates:
            continue

        peak_t, max_el = candidates[0]
        for t, height in candidates[1:]:
            if height > max_el:
                peak_t, max_el = t, height

        passes.append({
            "aos": event_record(satellite, station, rise_t),
            "culmination": event_record(satellite, station, peak_t),
            "los": event_record(satellite, station, set_t),
            "max_elevation_deg_bits": bits(max_el),
        })

    return {
        "opening_elevation": [bits(open_el), bits(after_open_el)],
        "closing_elevation": [bits(before_close_el), bits(close_el)],
        "passes": passes,
    }


def main():
    assert skyfield.__version__ == "1.54"
    assert sgp4.__version__ == "2.22" and accelerated
    assert np.__version__ == "2.5.5"
    kernels = numerical_kernels()
    configure_skyfield()
    ts = load.timescale(builtin=True)

    inputs = json.loads(PASS_INPUTS.read_text())
    tles = {
        name: [row["line1"], row["line2"]]
        for name, row in inputs["satellites"].items()
    }
    tles["25544_dec2024"] = [
        "1 25544U 98067A   24354.52609954  .00020888  00000-0  37042-3 0  9993",
        "2 25544  51.6393 213.2584 0006955  37.7614  87.9783 15.49970085000007",
    ]
    satellites = {name: EarthSatellite(*lines, ts=ts) for name, lines in tles.items()}

    # Place a station directly beneath the Dec 2024 ISS pass so elevation exceeds 88 deg.
    sub = wgs84.subpoint(satellites["25544_dec2024"].at(ts.utc(2024, 12, 19, 10, 47, 0)))
    zenith_lat = math.floor(sub.latitude.degrees * 1e4) / 1e4
    zenith_lon = math.floor(sub.longitude.degrees * 1e4) / 1e4

    station_coords = {
        "london": inputs["stations"]["london"],
        "kampala": inputs["stations"]["kampala"],
        "sydney": {"latitude_deg": -33.8688, "longitude_deg": 151.2093, "altitude_m": 58.0},
        "north_pole": {"latitude_deg": 90.0, "longitude_deg": 0.0, "altitude_m": 0.0},
        "iss_zenith": {"latitude_deg": zenith_lat, "longitude_deg": zenith_lon, "altitude_m": 0.0},
    }
    stations = {
        name: wgs84.latlon(row["latitude_deg"], row["longitude_deg"], row["altitude_m"])
        for name, row in station_coords.items()
    }

    def run_case(name, sat_name, st_name, start_t, end_t, mask_deg):
        result = collect_passes(ts, satellites[sat_name], stations[st_name], start_t, end_t, mask_deg)
        return {
            "name": name,
            "satellite": sat_name,
            "station": st_name,
            "start_unix_us": unix_us(start_t),
            "end_unix_us": unix_us(end_t),
            "mask_deg_bits": bits(float(mask_deg)),
            **result,
        }

    # Probe exact opening/closing elevations on the Dec 2024 London ISS pass.
    probe_start = ts.utc(2024, 12, 19, 10, 42)
    probe_end = ts.utc(2024, 12, 19, 10, 52, 30)
    t_rising = ts.utc(2024, 12, 19, 10, 44)
    t_falling = ts.utc(2024, 12, 19, 10, 50)
    t_setting = ts.utc(2024, 12, 19, 10, 51)
    rising_open_mask = from_bits(
        collect_passes(ts, satellites["25544_dec2024"], stations["london"], t_rising, probe_end, 0.0)[
            "opening_elevation"
        ][0]
    )
    setting_close_mask = from_bits(
        collect_passes(ts, satellites["25544_dec2024"], stations["london"], probe_start, t_setting, 0.0)[
            "closing_elevation"
        ][1]
    )

    cases = [
        run_case("iss_london", "25544", "london", ts.utc(2018, 7, 4), ts.utc(2018, 7, 5), 10.0),
        run_case("molniya_london", "08195", "london", ts.utc(2006, 6, 25), ts.utc(2006, 6, 26), 5.0),
        run_case("deepspace_kampala", "23599", "kampala", ts.utc(2006, 6, 20), ts.utc(2006, 6, 21), 10.0),
        run_case("iss_sydney", "25544", "sydney", ts.utc(2018, 7, 4), ts.utc(2018, 7, 5), 5.0),
        run_case(
            "molniya_north_pole",
            "08195",
            "north_pole",
            epoch(ts, 1151222400000000),
            epoch(ts, 1151308800000000),
            0.0,
        ),
        run_case(
            "iss_high_elevation",
            "25544_dec2024",
            "iss_zenith",
            ts.utc(2024, 12, 19, 10, 35),
            ts.utc(2024, 12, 19, 10, 59),
            0.0,
        ),
        run_case("clipped_start_ascending", "25544_dec2024", "london", t_rising, probe_end, 0.0),
        run_case("clipped_start_descending", "25544_dec2024", "london", t_falling, probe_end, 0.0),
        run_case("clipped_start_at_mask", "25544_dec2024", "london", t_rising, probe_end, rising_open_mask),
        run_case("clipped_end_at_mask", "25544_dec2024", "london", probe_start, t_setting, setting_close_mask),
        run_case(
            "clipped_end_unclosed",
            "25544",
            "london",
            ts.utc(2018, 7, 4, 2, 45),
            ts.utc(2018, 7, 4, 4, 34),
            0.0,
        ),
    ]

    by_name = {c["name"]: c for c in cases}
    assert len(by_name["iss_london"]["passes"]) >= 3
    assert len(by_name["molniya_london"]["passes"]) >= 2
    assert len(by_name["deepspace_kampala"]["passes"]) >= 3
    assert len(by_name["iss_sydney"]["passes"]) >= 3
    assert len(by_name["molniya_north_pole"]["passes"]) >= 1
    high_pass, = by_name["iss_high_elevation"]["passes"]
    assert from_bits(high_pass["max_elevation_deg_bits"]) > 88.0
    assert len(by_name["clipped_start_ascending"]["passes"]) == 1
    assert len(by_name["clipped_start_descending"]["passes"]) == 1
    assert by_name["clipped_start_descending"]["passes"][0]["aos"]["whole_bits"] == by_name["clipped_start_descending"]["passes"][0]["culmination"]["whole_bits"]
    assert by_name["clipped_start_descending"]["passes"][0]["aos"]["tt_fraction_bits"] == by_name["clipped_start_descending"]["passes"][0]["culmination"]["tt_fraction_bits"]
    assert len(by_name["clipped_start_at_mask"]["passes"]) == 1
    assert len(by_name["clipped_end_at_mask"]["passes"]) == 1
    assert from_bits(by_name["clipped_end_unclosed"]["closing_elevation"][1]) > 0.0
    assert len(by_name["clipped_end_unclosed"]["passes"]) >= 1

    provenance = portable_math_provenance()
    if not provenance["libc"].strip():
        del provenance["libc"]
    document = {
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_flags": os.environ["SGP4_CXXFLAGS"].split() + ["-include", "portable-math/math.h"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        **kernels,
        **provenance,
        "timescale": "load.timescale(builtin=True)",
        "satellites": tles,
        "stations": station_coords,
        "cases": cases,
    }
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
