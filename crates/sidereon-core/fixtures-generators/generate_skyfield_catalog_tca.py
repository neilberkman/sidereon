"""All-against-all TEME range minima of the CelesTrak stations catalog in Skyfield 1.54.

Run generate_skyfield_events.sh with the SGP4 2.22 source directory and catalog_tca.
"""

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


def two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return (s, e)


def teme(satellite, t):
    position, velocity, errors = satellite._position_and_velocity_TEME_km(t)
    if any(errors):
        raise ValueError(errors)
    return position, velocity


def load_stations():
    lines = [line.strip() for line in (FIXTURES / "celestrak/stations.tle").read_text().splitlines() if line.strip()]
    records = []
    for i in range(0, len(lines), 3):
        records.append((lines[i], lines[i + 1], lines[i + 2]))
    return records


def main():
    assert skyfield.__version__ == "1.54"
    assert sgp4.__version__ == "2.22" and accelerated
    assert np.__version__ == "2.5.5"
    kernels = numerical_kernels()
    kernels["numpy_contraction"] = "length_of, scalar, -ffp-contract=off"
    ts = load.timescale(builtin=True)
    records = load_stations()
    satellites = [EarthSatellite(l1, l2, name, ts=ts) for name, l1, l2 in records]

    # 24-hour window starting at ISS (ZARYA)'s epoch.
    iss_model = satellites[0].model
    start = (iss_model.jdsatepoch, iss_model.jdsatepochF)
    end = (iss_model.jdsatepoch, iss_model.jdsatepochF + 1.0)
    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    lo_sum = two_sum(*start)
    hi_sum = two_sum(*end)
    threshold_km = 250.0

    hits = []
    for i in range(len(satellites)):
        for j in range(i + 1, len(satellites)):
            a, b = satellites[i], satellites[j]

            def distance(t, a=a, b=b):
                return length_of(teme(a, t)[0] - teme(b, t)[0])

            rates = [1440 * (sat.model.no_kozai / tau) for sat in (a, b)]
            distance.step_days = 0.05 / max(1.0, *rates)
            times, _sampled = searchlib.find_minima(t0, t1, distance)
            if not len(times):
                continue
            pa, va = teme(a, times)
            pb, vb = teme(b, times)
            ranges = length_of(pa - pb)
            fractions = times.tai_fraction - times._leap_seconds() / DAY_S
            elapsed = (times - t0) * DAY_S
            for k, value in enumerate(ranges):
                jd_sum = two_sum(float(times.whole[k]), float(fractions[k]))
                if jd_sum < lo_sum or jd_sum > hi_sum:
                    continue
                if float(value) <= threshold_km:
                    hits.append({
                        "primary_index": i,
                        "primary_name": records[i][0],
                        "secondary_index": j,
                        "secondary_name": records[j][0],
                        "jd": [bits(float(times.whole[k])), bits(float(fractions[k]))],
                        "seconds": bits(float(elapsed[k])),
                        "km": bits(float(value)),
                        "position": [bits(float(x)) for x in (pa - pb)[:, k]],
                        "velocity": [bits(float(x)) for x in (va - vb)[:, k]],
                    })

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
        "catalog": "celestrak/stations.tle",
        "start": [bits(start[0]), bits(start[1])],
        "end": [bits(end[0]), bits(end[1])],
        "threshold_km": threshold_km,
        "hits": hits,
    }
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
