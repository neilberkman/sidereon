"""Skyfield topocentric observations with Sun-only deflection, frame
rotations, and IAU 2000A nutation with the complementary equinox terms."""

import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import skyfield
from skyfield.api import load, wgs84
from skyfield.constants import tau
from skyfield.framelib import itrs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "fixtures-generators"))
from skyfield_reference import blas_provenance, configure, timescale
from statistics_arithmetic import bits, portable_math_provenance
from sun_moon_series_mpmath.generate import Dual, mean_sun_position

SITES = {
    "greenwich": (51.4779, -0.0015, 46.0),
    "sydney": (-33.8568, 151.2153, 40.0),
}

CASES = [
    (4, "greenwich", (2024, 1, 1, 0, 0, 0)),
    (5, "greenwich", (2024, 1, 1, 0, 0, 0)),
    (4, "sydney", (2024, 1, 1, 0, 0, 0)),
    (5, "sydney", (2024, 1, 1, 0, 0, 0)),
    (4, "greenwich", (2023, 11, 18, 0, 0, 0)),
]

EPOCHS = [(2000, 1, 1, 12, 0, 0), (2020, 6, 24, 12, 34, 56),
          (2024, 1, 1, 0, 0, 0), (2026, 7, 1, 0, 0, 0)]


def equatorial(value):
    ra, dec, distance = value
    return list(map(bits, (ra.degrees, ra.hours, dec.degrees, distance.km)))


def angles(value):
    lat, lon, distance = value
    return list(map(bits, (lon.degrees, lat.degrees, distance.km)))


def observe(ts, ephemeris, target, site_name, utc):
    topo = wgs84.latlon(*SITES[site_name])
    t = ts.utc(*utc)
    astrometric = (ephemeris[399] + topo).at(t).observe(ephemeris[target])
    apparent = astrometric.apparent(deflectors=(10,))
    result = {
        "target": target,
        "site": site_name,
        "utc": utc,
        "astrometric": equatorial(astrometric.radec()),
        "apparent_icrs": equatorial(apparent.radec()),
        "apparent": equatorial(apparent.radec(epoch="date")),
        "horizontal": angles(apparent.altaz()),
        "refracted": angles(apparent.altaz(temperature_C=10.0, pressure_mbar=1013.25)),
        "hour_angle": list(map(bits, (apparent.hadec()[0].degrees, apparent.hadec()[0].hours))),
        "ecliptic": angles(apparent.ecliptic_latlon(epoch="date")),
    }
    if site_name == "greenwich" and target == 5:
        pressure = 1_520_000.0
        result["slow_refraction"] = {
            "pressure_mbar": pressure,
            "horizontal": angles(apparent.altaz(temperature_C=10.0, pressure_mbar=pressure)),
        }
    return result


# TT Julian dates from 1900 to 2100 at 761-day steps, plus J2000.
NUTATION_JD_TT = [2415020.5 + 761.0 * k for k in range(97)] + [2451545.0]


def nutation(ts):
    from skyfield import nutationlib

    rows = []
    for jd_tt in NUTATION_JD_TT:
        dpsi, deps = nutationlib.iau2000a_radians(ts.tt_jd(jd_tt))
        terms = nutationlib.equation_of_the_equinoxes_complimentary_terms(jd_tt)
        rows.append({"jd_tt": bits(jd_tt), "dpsi_deps_terms": list(map(bits, (dpsi, deps, terms)))})
    return rows


def frame(ts, utc):
    t = ts.utc(*utc)
    return {
        "utc": utc,
        "gast": bits(t.gast * tau / 24.0),
        "true_of_date": [list(map(bits, row)) for row in t.M],
        "itrs": [list(map(bits, row)) for row in itrs.rotation_at(t)],
    }


def analytic_sun(ts):
    t = ts.utc(2024, 6, 20, 12, 1, 42)
    with mp.workdps(80):
        centuries = (mp.mpf(float(t.tt)) - 2451545) / 36525
        mean = mp.matrix([value.v for value in mean_sun_position(Dual(centuries))])
        nutation = mp.matrix(t.N.tolist())
        gast = mp.mpf(float(t.gast)) * mp.pi / 12
        c, s = mp.cos(gast), mp.sin(gast)
        terrestrial = mp.matrix([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * nutation * mean

        lat = mp.radians(mp.mpf("51.4769"))
        cl, sl = mp.cos(lat), mp.sin(lat)
        f = 1 / mp.mpf("298.257223563")
        e2 = f * (2 - f)
        n = 6378137 / mp.sqrt(1 - e2 * sl**2)
        site = mp.matrix([(n + 46) * cl, 0, (n * (1 - e2) + 46) * sl])
        x, y, z = terrestrial - site
        north, east, up = cl * z - sl * x, y, sl * z + cl * x
        az = mp.degrees(mp.atan2(east, north)) % 360
        el = mp.degrees(mp.atan2(up, mp.hypot(north, east)))
        return list(map(bits, (az, el, mp.norm([north, east, up]) / 1000)))


def main():
    assert skyfield.__version__ == "1.54"
    blas, = blas_provenance()
    configure()
    ts = timescale()
    ephemeris = load(str(HERE / "observe_de.bsp"))
    observations = [observe(ts, ephemeris, *case) for case in CASES]
    frames = [frame(ts, utc) for utc in EPOCHS]
    nutation_rows = nutation(ts)
    sun = analytic_sun(ts)
    result = {
        "skyfield": skyfield.__version__,
        "numpy": np.__version__,
        "blas": blas,
        "ut1": "IERS finals2000A.all",
        **portable_math_provenance(),
        "observations": observations,
        "frames": frames,
        "nutation": nutation_rows,
        "station_signed_zero": list(map(bits, wgs84.latlon(-0.0, -0.0).itrs_xyz.km)),
        "analytic_sun": {"mpmath_digits": 80, "az_el_range": sun},
    }
    (HERE / "observe_skyfield.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
