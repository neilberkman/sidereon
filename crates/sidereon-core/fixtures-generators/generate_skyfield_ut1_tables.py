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

``long_term`` evaluates Skyfield's long-term delta-T splice (``timelib
.build_delta_t``) after and before two-row tables of extreme rows, with the
leap seconds Skyfield bundles. The rows' delta-T is ``tt_minus_utc - dut1``
without NumPy's overflowing decimal rounding to 1e-7 s, which leaves values
of these magnitudes unchanged. Where Skyfield's binary64 splice is finite
the fixture records Skyfield's delta-T and time parts. Where it is not, it
records the exact construction: the segment Skyfield's ``Splines`` selects,
with every operation of ``build_delta_t`` and ``build_spline_given_ends``
after their binary64 inputs carried out in rational arithmetic and rounded
once to the nearest binary64, or ``overflow`` where that value lies beyond
the binary64 range. The inputs are the rows, the years Skyfield computes for
the table's ends and the query, Table S15, and Skyfield's binary64 values of
Table S15 at the first year and of the parabola and its slope at the right
cubic's end. The UT1 fraction and UT1 then follow from that delta-T by
Skyfield's ``Time.ut1_fraction`` and ``Time.ut1`` expressions, with division
by the seconds per day performed before conversion when delta-T overflows
in seconds.
"""

from decimal import Decimal, localcontext
from fractions import Fraction
import json

import numpy as np
import skyfield
from skyfield.api import load
from skyfield.constants import DAY_S
from skyfield.curvelib import Splines
from skyfield.functions import load_bundled_npy
from skyfield.timelib import (
    Timescale,
    delta_t_parabola_stephenson_morrison_hohenkerk_2016,
)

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


S15 = load_bundled_npy("delta_t.npz")["Table-S15.2020.txt"]
PARABOLA = delta_t_parabola_stephenson_morrison_hohenkerk_2016

# Name, rows as (MJD, UTC date), TAI-UTC on the rows (s), UT1-UTC rows (s)
# and UTC queries.
LONG_TERM = (
    ("pm_1e308", ((51544, (2000, 1, 1)), (51545, (2000, 1, 2))), 32.0, (1e308, -1e308), (
        (1999, 12, 31, 0, 0, 0.0),
        (2000, 1, 3, 0, 0, 0.0),
        (2000, 1, 31, 0, 0, 0.0),
        (2001, 1, 1, 0, 0, 0.0),
        (2150, 1, 1, 0, 0, 0.0),
        (2400, 1, 1, 0, 0, 0.0),
    )),
    ("constant_minus_1e308", ((51544, (2000, 1, 1)), (51545, (2000, 1, 2))), 32.0,
     (-1e308, -1e308), ((2000, 1, 3, 0, 0, 0.0),)),
    ("constant_1e308", ((51544, (2000, 1, 1)), (51545, (2000, 1, 2))), 32.0,
     (1e308, 1e308), ((2000, 1, 3, 0, 0, 0.0),)),
    # The first row's year lies 2e-6 years after the Table S15 knot at 1998,
    # so the adjustment of the joining segment's linear term overflows.
    ("after_s15_knot", ((50814, (1998, 1, 1)), (50815, (1998, 1, 2))), 31.0,
     (-1e308, -1e308), (
        (1997, 12, 31, 23, 58, 0.0),
        (1997, 12, 31, 23, 59, 59.0),
    )),
)


def horner(coefficients, t):
    # curvelib.Splines.__call__ from the highest power down.
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * t + coefficient
    return value


def exact(value):
    return Fraction(float(value))


def exact_right(curve, daily_tt, delta_t, year):
    # build_delta_t: the cubic from the table's last row to the parabola.
    x0 = (daily_tt[-1] - 1721045.0) / 365.25
    x1 = (x0 + 800.0) // 100.0 * 100.0
    assert (curve.lower[-2], curve.upper[-2]) == (x0, x1)
    y0 = exact(delta_t[-1])
    lookback = min(366, len(delta_t))
    slope = (y0 - exact(delta_t[-lookback])) * lookback / Fraction(365)
    # build_spline_given_ends(x0, y0, slope, x1, p(x1), pd(x1)).
    y1 = exact(PARABOLA(x1))
    width = exact(x1) - exact(x0)
    slope0 = slope * width
    slope1 = exact(PARABOLA.derivative(x1)) * width
    a0 = y0
    a1 = slope0
    a2 = -2 * slope0 - slope1 - 3 * y0 + 3 * y1
    a3 = slope0 + slope1 + 2 * y0 - 2 * y1
    return horner((a3, a2, a1, a0), (exact(year) - exact(x0)) / width)


def exact_joining(curve, daily_tt, delta_t, year):
    # build_delta_t: the last kept Table S15 segment, its linear term
    # adjusted to meet the table's first value.
    x = (daily_tt[0] - 1721045.0) / 365.25
    i = int(np.searchsorted(S15[0], x))
    assert (curve.lower[i + 1], curve.upper[i + 1]) == (S15[0][i - 1], S15[1][i - 1])
    lower, upper, a3, a2, a1, a0 = (exact(value) for value in S15[:, i - 1])
    current_y = exact(Splines(S15)(x))
    width = upper - lower
    t = (exact(x) - lower) / width
    a1 = a1 + (exact(delta_t[0]) - current_y) / t
    return horner((a3, a2, a1, a0), (exact(year) - lower) / width)


def decimal_text(value):
    with localcontext() as context:
        context.prec = 7
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def long_term_table(name, rows, tai_minus_utc, dut1, queries, builtin):
    rows_mjd = np.array([float(mjd) for mjd, _ in rows])
    dut1 = np.array(dut1)
    tt_minus_utc = np.full(len(rows_mjd), tai_minus_utc) + 32.184
    daily_tt = rows_mjd + tt_minus_utc / DAY_S + 2400000.5
    delta_t = tt_minus_utc - dut1
    with np.errstate(over="ignore"):
        assert not np.isfinite(delta_t * 1e7).any()
    assert (np.abs(delta_t) >= 2.0**29).all()
    with np.errstate(over="ignore", invalid="ignore"):
        ts = Timescale((daily_tt, delta_t), builtin.leap_dates, builtin.leap_offsets)
    curve = ts.delta_t_function.long_term_function
    for (_, date), tt in zip(rows, daily_tt):
        # The rows' TAI-UTC is Skyfield's.
        assert abs(float(ts.utc(*date).tt) - float(tt)) < 1e-6
    joining = int(np.searchsorted(S15[0], (daily_tt[0] - 1721045.0) / 365.25)) + 1
    cases = []
    for utc in queries:
        t = ts.utc(*utc)
        with np.errstate(over="ignore", invalid="ignore"):
            skyfield_delta_t = float(t.delta_t)
        # DeltaT.__call__ and Splines.__call__.
        year = (t.tt - 1721045.0) / 365.25
        index = int(np.interp(year, curve.lower, curve._n))
        segment = {len(curve.lower) - 2: "right", joining: "joining"}.get(index, "table_free")
        case = {
            "utc": list(utc),
            "segment": segment,
            "skyfield": time_parts(t),
            "skyfield_delta_t": text(skyfield_delta_t),
        }
        if np.isfinite(skyfield_delta_t):
            case["delta_t"] = bits(skyfield_delta_t)
            case["ut1_fraction"] = bits(float(t.ut1_fraction))
            case["ut1"] = bits(float(t.ut1))
        else:
            construction = {"right": exact_right, "joining": exact_joining}[segment]
            value = construction(curve, daily_tt, delta_t, year)
            case["exact_delta_t_decimal"] = decimal_text(value)
            try:
                nearest = float(value)
            except OverflowError:
                case["delta_t"] = "overflow"
                offset_days = float(value / int(DAY_S))
            else:
                case["delta_t"] = bits(nearest)
                offset_days = nearest / DAY_S
            ut1_fraction = float(t.tt_fraction) - offset_days
            case["ut1_fraction"] = bits(ut1_fraction)
            case["ut1"] = bits(float(t.whole) + ut1_fraction)
        cases.append(case)
    return {
        "name": name,
        "rows_mjd": [int(mjd) for mjd, _ in rows],
        "dut1_s": [text(value) for value in dut1],
        "daily_tt": [text(value) for value in daily_tt],
        "daily_delta_t": [text(value) for value in delta_t],
        "cases": cases,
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
        "long_term": [long_term_table(*spec, builtin) for spec in LONG_TERM],
    }, indent=2))


if __name__ == "__main__":
    main()
