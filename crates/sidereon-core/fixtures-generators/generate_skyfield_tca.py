"""TEME range minima of EarthSatellite pairs in Skyfield 1.54.

Run generate_skyfield_events.sh with the SGP4 2.22 source directory and tca.
"""

import hashlib
import inspect
import json
import os
import platform

import numpy as np
import sgp4
import skyfield
from sgp4.api import accelerated
from skyfield import searchlib
from skyfield.api import EarthSatellite, load
from skyfield.constants import DAY_S, tau
from skyfield.functions import length_of

from generate_skyfield_events import FIXTURES, numerical_kernels
from statistics_arithmetic import bits, portable_math_provenance


def elements():
    lines = (FIXTURES / "celestrak/stations.tle").read_text().splitlines()
    stations = {name.strip(): lines[i + 1:i + 3] for i, name in enumerate(lines) if i % 3 == 0}
    passes = json.loads((FIXTURES / "skyfield_passes/skyfield_passes.json").read_text())
    tles = {name: [row["line1"], row["line2"]] for name, row in passes["satellites"].items()}
    for name in ("ISS (ZARYA)", "POISK", "CSS (TIANHE)"):
        tles[name] = stations[name]
    # The coplanar pairs in astro::tca.
    tles["fast"] = [
        tles["25544"][0],
        "2 25544  51.6414 295.8524 0003435 262.6267 202.7868 15.64005638121100",
    ]
    tles["opposite"] = [
        tles["25544"][0],
        "2 25544  51.6414 295.8524 0003435 262.6267  24.2868 15.54005638121106",
    ]
    return tles


def teme(satellite, t):
    position, velocity, errors = satellite._position_and_velocity_TEME_km(t)
    if any(errors):
        raise ValueError(errors)
    return position, velocity


def search(ts, satellites, name, first, second, start, end, *, digest=False):
    a, b = satellites[first], satellites[second]

    def distance(t):
        return length_of(teme(a, t)[0] - teme(b, t)[0])

    # EarthSatellite.find_events cadence of the faster satellite.
    rates = [1440 * (sat.model.no_kozai / tau) for sat in (a, b)]
    distance.step_days = 0.05 / max(1.0, *rates)
    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    times, sampled = searchlib.find_minima(t0, t1, distance)
    row = {
        "name": name,
        "pair": [first, second],
        "start": list(map(bits, start)),
        "end": list(map(bits, end)),
        "step_days": bits(distance.step_days),
    }
    events = []
    if len(times):
        pa, va = teme(a, times)
        pb, vb = teme(b, times)
        # A flat minimum can lie between the samples that define its range.
        ranges = length_of(pa - pb)
        fractions = times.tai_fraction - times._leap_seconds() / DAY_S
        elapsed = (times - t0) * DAY_S
        if digest:
            # Each event contributes four big-endian binary64 values in time order.
            data = np.column_stack((times.whole, fractions, elapsed, ranges)).astype(">f8")
            return dict(row, count=len(times), sha256=hashlib.sha256(data.tobytes()).hexdigest())
        for i, value in enumerate(ranges):
            events.append({
                "jd": [bits(times.whole[i]), bits(fractions[i])],
                "seconds": bits(elapsed[i]),
                "sampled_km": bits(sampled[i]),
                "km": bits(value),
                "position": list(map(bits, (pa - pb)[:, i])),
                "velocity": list(map(bits, (va - vb)[:, i])),
            })
    return dict(row, events=events)


def main():
    assert skyfield.__version__ == "1.54"
    assert sgp4.__version__ == "2.22" and accelerated
    assert np.__version__ == "2.5.5"
    kernels = numerical_kernels()
    kernels["numpy_contraction"] = "length_of, scalar, -ffp-contract=off"
    ts = load.timescale(builtin=True)
    tles = elements()
    satellites = {name: EarthSatellite(*tle, ts=ts) for name, tle in tles.items()}

    def window(name, first, second, start, end):
        model = satellites[first].model

        def jd(seconds):
            return model.jdsatepoch, model.jdsatepochF + seconds / DAY_S

        return search(ts, satellites, name, first, second, jd(start), jd(end))

    # A two-tick window puts both endpoints on the five-sample TT grid.
    # The opposite-phase pair has two equal low samples between higher ones.
    def utc(tt):
        t = ts.tt_jd(tt)
        return t.whole, t.tai_fraction - t._leap_seconds() / DAY_S

    def ticks(name, second, start):
        end = start + 2 * np.spacing(start)
        return search(ts, satellites, name, "25544", second, utc(start), utc(end))

    minimum = float.fromhex("0x1.2c15fad1376d2p+21")
    plateau = float.fromhex("0x1.2c15fab78cb64p+21")
    rows = [
        window("stations", "ISS (ZARYA)", "CSS (TIANHE)", -7200, 10800),
        window("eccentric", "08195", "23599", 0, 86400),
        window("coplanar", "25544", "fast", 0, 12000),
        window("left", "25544", "fast", 3599.83476, 3601.03476),
        window("right", "25544", "fast", 3598.63476, 3599.83476),
        window("before", "25544", "fast", 3000, 3599),
        window("after", "25544", "fast", 3601, 4200),
        ticks("start", "fast", minimum),
        ticks("end", "fast", minimum - 2 * np.spacing(minimum)),
        ticks("plateau", "opposite", plateau),
        search(ts, satellites, "flat_midpoint", "25544", "opposite",
               (2458303.0, 0.3388231077012475), (2458303.0, 0.3388231090982314)),
        window("constant", "ISS (ZARYA)", "POISK", 0, 12000),
        search(ts, satellites, "leap_second", "opposite", "25544",
               (2457754.5, -0.05), (2457754.5, 0.05)),
        # One station minimum near the window end, with the end in two splits.
        search(ts, satellites, "station_end", "ISS (ZARYA)", "CSS (TIANHE)",
               (2461136.0, 0.19155175969298238), (2461136.0, 0.21238509302631572)),
        search(ts, satellites, "station_split_end", "ISS (ZARYA)", "CSS (TIANHE)",
               (2461136.0, 0.19155175969298238), (2461136.212385092, 1.1535582718904076e-9)),
        # The start of the "start" row in another split. Its single TT date
        # admits the minimum, which precedes the split TT start.
        search(ts, satellites, "start_resplit", "25544", "fast",
               (2458303.3513557557, 2.0270105038910913e-9), utc(minimum + 2 * np.spacing(minimum))),
    ]
    by_name = {row["name"]: row for row in rows}
    for edge in ("start", "end"):
        row = by_name[edge]
        event, = row["events"]
        assert event["jd"] == row[edge]
    station, = by_name["station_end"]["events"]
    assert by_name["station_split_end"]["events"] == [station]
    resplit, = by_name["start_resplit"]["events"]
    at_start, = by_name["start"]["events"]
    assert resplit["jd"] == at_start["jd"] and resplit["km"] == at_start["km"]
    for name in ("before", "after", "constant"):
        assert not by_name[name]["events"]
    grid = ts.tt_jd(plateau + np.arange(-1, 3) * np.spacing(plateau))
    a, b = (teme(satellites[name], grid)[0] for name in ("25544", "opposite"))
    left, low, equal, right = length_of(a - b)
    assert left > low == equal < right
    assert by_name["plateau"]["events"][0]["sampled_km"] == bits(low)
    midpoint, = by_name["flat_midpoint"]["events"]
    assert midpoint["sampled_km"] != midpoint["km"]
    # The TT search retains these extrema even though their SGP4 dates
    # fall outside the split UTC interval.
    outside_utc = [
        search(ts, satellites, "split_start", "25544", "fast",
               (2458303.3513557576, 1.8e-10), utc(minimum + 2 * np.spacing(minimum))),
        search(ts, satellites, "leap_end", "25544", "fast",
               (2457754.5, -0.05 / DAY_S), (2457754.5, 0.0)),
    ]
    assert all(len(row["events"]) == 1 for row in outside_utc)
    long_window = search(ts, satellites, "long", "25544", "fast",
                         (2455102.5, 0.80969102), (2458302.5, 0.80969102), digest=True)
    defaults = inspect.signature(searchlib.find_minima).parameters
    document = {
        "skyfield": skyfield.__version__,
        "sgp4": sgp4.__version__,
        "sgp4_flags": os.environ["SGP4_CXXFLAGS"].split() + ["-include", "portable-math/math.h"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        **kernels,
        **portable_math_provenance(),
        "timescale": "load.timescale(builtin=True)",
        "epsilon_days": defaults["epsilon"].default,
        "num": defaults["num"].default,
        "tles": tles,
        "windows": rows,
        "outside_utc": outside_utc,
        "long_window": long_window,
    }
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
