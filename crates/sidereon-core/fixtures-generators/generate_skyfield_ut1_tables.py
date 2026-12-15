"""Skyfield time scales from two-row UT1-UTC tables around 2000-01-01.

Run through ``generate_skyfield_events.sh <SGP4 2.22 source> ut1_tables``,
which builds the portable libm shim and loads NumPy's Netlib backend, and
redirect the output to ``tests/fixtures/time/skyfield_ut1_tables.json``.

Each table holds the UT1-UTC rows of MJD 51544 and 51545 with TAI-UTC = 32 s
on both, arranged as Skyfield 1.54 ``iers.build_timescale_arrays`` arranges
``finals2000A.all`` rows. Skyfield evaluates UTC midnight and noon on MJD
51544 with each table:

- ``ordinary``: the IERS rows of those days. Every time part is pinned.
- ``dut1_1e302``: both rows 1e302 s. NumPy's ``round(7)`` multiplies by 1e7
  and overflows, so Skyfield's delta-T is -inf and its UT1 is not finite.
  Delta-T is -1e302 without the overflowing product (64.184 s is far below
  half the spacing of binary64 values near 1e302). With a zero slope, UT1 is
  then exactly ``tt_fraction + 1e302 / 86400``; the fixture records the
  binary64 nearest to that value, computed in exact rational arithmetic.
- ``dut1_pm_1e308``: rows of +1e308 s and -1e308 s. The slope overflows and
  Skyfield's UT1 is not finite. The fixture records the exact interpolant in
  rational arithmetic and the bound derived below.

Bound for ``dut1_pm_1e308``. With binary64 unit roundoff ``u = 2^-53`` and
rows ``(x1, y1)``, ``(x2, y2)``, the query ``x`` and its TT fraction ``f``:
``x - x1`` and ``x2 - x1`` are exact (Sterbenz), the slope
``(y2 - y1) / (x2 - x1)`` takes two roundings and its product with
``x - x1`` a third, so the product is within ``((1 + u)^3 - 1) |p|`` of the
exact ``p = (y2 - y1)(x - x1) / (x2 - x1)``, with ``|p| <= |y2 - y1|``. The
sum with ``y1``, the division by 86400 and the subtraction from ``f`` each
round once more. The UT1 fraction is therefore within
``(3.01 u |y2 - y1| + u |v| ) / 86400 + 2.01 u |ut1|`` of the exact value,
where ``v`` is the exact delta-T and ``ut1`` the exact UT1 fraction; the
fixture states it with the larger ``4 u |y2 - y1| / 86400 + 3 u |ut1|``.
"""

from fractions import Fraction
import json

import numpy as np
import skyfield
from skyfield.api import load
from skyfield.constants import DAY_S
from skyfield.timelib import Timescale

from generate_skyfield_events import configure_skyfield, numerical_kernels
from statistics_arithmetic import bits, portable_math_provenance

ROWS_MJD = np.array([51544.0, 51545.0])
TAI_MINUS_UTC = 32.0
QUERIES = ((2000, 1, 1, 0, 0, 0.0), (2000, 1, 1, 12, 0, 0.0))
UNIT_ROUNDOFF = Fraction(1, 2**53)


def text(value):
    value = float(value)
    return bits(value) if np.isfinite(value) else repr(value)


def timescale(dut1, builtin):
    # iers.build_timescale_arrays with TAI-UTC fixed at 32 s.
    tt_minus_utc = np.full(len(ROWS_MJD), TAI_MINUS_UTC) + 32.184
    daily_tt = ROWS_MJD + tt_minus_utc / DAY_S + 2400000.5
    with np.errstate(over="ignore", invalid="ignore"):
        daily_delta_t = (tt_minus_utc - dut1).round(7)
        ts = Timescale((daily_tt, daily_delta_t), builtin.leap_dates, builtin.leap_offsets)
    return ts, daily_tt, daily_delta_t


def time_parts(t):
    with np.errstate(over="ignore", invalid="ignore"):
        return {
            "whole": text(t.whole),
            "tt_fraction": text(t.tt_fraction),
            "tdb_fraction": text(t.tdb_fraction),
            "ut1_fraction": text(t.ut1_fraction),
            "tt": text(t.tt),
            "tdb": text(t.tdb),
            "ut1": text(t.ut1),
        }


def table(name, dut1, builtin, exact):
    ts, daily_tt, daily_delta_t = timescale(dut1, builtin)
    cases = []
    for utc in QUERIES:
        t = ts.utc(*utc)
        case = {"utc": list(utc), "skyfield": time_parts(t)}
        case.update(exact(t, daily_tt))
        cases.append(case)
    return {
        "name": name,
        "dut1_s": [text(value) for value in dut1],
        "daily_tt": [text(value) for value in daily_tt],
        "daily_delta_t": [text(value) for value in daily_delta_t],
        "cases": cases,
    }


def no_exact(t, daily_tt):
    return {}


def constant_1e302(t, daily_tt):
    delta_t = Fraction(TAI_MINUS_UTC + 32.184) - Fraction(1e302)
    assert float(delta_t) == -1e302
    ut1_fraction = Fraction(float(t.tt_fraction)) - Fraction(-1e302) / 86400
    nearest = float(ut1_fraction)
    assert nearest == float(Fraction(1e302) / 86400)
    jd_ut1 = Fraction(float(t.whole)) + Fraction(nearest)
    return {
        "exact_ut1_fraction": bits(nearest),
        "exact_jd_ut1": bits(float(jd_ut1)),
    }


def opposite_1e308(t, daily_tt):
    x1, x2 = (Fraction(float(value)) for value in daily_tt)
    y1 = Fraction(-1e308)
    y2 = Fraction(1e308)
    assert float(Fraction(TAI_MINUS_UTC + 32.184) - Fraction(1e308)) == -1e308
    x = Fraction(float(t.tt))
    delta_t = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    ut1_fraction = Fraction(float(t.tt_fraction)) - delta_t / 86400
    bound = 4 * UNIT_ROUNDOFF * abs(y2 - y1) / 86400 + 3 * UNIT_ROUNDOFF * abs(ut1_fraction)
    return {
        "exact_delta_t": bits(float(delta_t)),
        "exact_ut1_fraction": bits(float(ut1_fraction)),
        "ut1_fraction_bound": bits(float(bound) * (1 + 2**-50)),
    }


def main():
    assert skyfield.__version__ == "1.54"
    assert np.__version__ == "2.5.5"
    kernels = numerical_kernels()
    configure_skyfield()
    builtin = load.timescale(builtin=True)
    ordinary = np.array([0.3554779, 0.3546013])
    tables = [
        table("ordinary", ordinary, builtin, no_exact),
        table("dut1_1e302", np.array([1e302, 1e302]), builtin, constant_1e302),
        table("dut1_pm_1e308", np.array([1e308, -1e308]), builtin, opposite_1e308),
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        delta_t_round = {
            text(dut1): text(np.array([TAI_MINUS_UTC + 32.184 - dut1]).round(7)[0])
            for dut1 in (0.3554779, 1e301, 1e302, -1e302, 1e308)
        }
    provenance = portable_math_provenance()
    if not provenance["libc"].strip():
        del provenance["libc"]
    print(json.dumps({
        "skyfield": skyfield.__version__,
        "numpy": np.__version__,
        **kernels,
        **provenance,
        "rows_mjd": [int(mjd) for mjd in ROWS_MJD],
        "tai_minus_utc_s": TAI_MINUS_UTC,
        "delta_t_round_7_by_dut1": delta_t_round,
        "tables": tables,
    }, indent=2))


if __name__ == "__main__":
    main()
