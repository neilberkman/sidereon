#!/usr/bin/env python3
"""Write tests/fixtures/sbas_grid_points.json: the GIVE variance of ionospheric pierce
points for each rule by which grid points are selected.

The rules are ICAO Annex 10, Volume I, Appendix B, 3.5.5.5.4 a) to e), the weights 3.5.5.5.3,
and the variance 3.5.5.6.3.1 with RSS_iono 0. The points each rule selects are written out by
hand in the cases below; the weights are exact fractions, and the square roots of the GIVE
variances have 50 digits.

    python3 generate_sbas_grid_points.py > ../tests/fixtures/sbas_grid_points.json
"""

import json
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 50

GIVE = (
    "0.0084 0.0333 0.0749 0.1331 0.2079 0.2994 0.4075 0.5322 0.6735 0.8315 1.1974 1.8709 "
    "3.3260 20.7870 187.0826"
).split()
EPS_IONO_M = "0.75"
NOT_MONITORED, DO_NOT_USE, NOT_SENT = 15, 511, -1


def variance(terms, eps):
    """Sum of weight times (sigma_GIVE + eps)^2 over (weight, GIVEI)."""
    total = Decimal(0)
    for weight, givei in terms:
        assert 0 <= weight <= 1 and 0 <= givei <= 14
        sigma = Decimal(GIVE[givei]).sqrt() + Decimal(eps)
        total += Decimal(weight.numerator) / Decimal(weight.denominator) * sigma * sigma
    assert sum(weight for weight, _ in terms) == 1
    return str(+total)


def east(lon, west):
    """Degrees of longitude from `west` eastwards to `lon`."""
    return (lon - west) % 360


def cell(p, lat, lon, points):
    """3.5.5.5.3.1: points in the order SW, SE, NW, NE."""
    sw, se, nw, _ = points
    x = Fraction(east(lon, sw[1])) / east(se[1], sw[1])
    y = (lat - sw[0]) / Fraction(nw[0] - sw[0])
    weights = [(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]
    return [(w, p[q]) for w, q in zip(weights, points)]


def triangle(p, lat, lon, points):
    """3.5.5.5.3.3 and 3.5.5.5.3.4: IGP1, IGP2 (at the right angle), IGP3."""
    one, two, three = points
    assert one[1] == two[1] and three[0] == two[0]
    dx = (three[1] - two[1] + 180) % 360 - 180
    x = Fraction((lon - two[1] + 180) % 360 - 180) / dx
    y = (lat - two[0]) / Fraction(one[0] - two[0])
    return [(w, p[q]) for w, q in zip([y, 1 - x - y, x], points)]


def ring(p, lat, lon, points):
    """c): the points at 85 degrees, interpolated to the longitudes of those at 75."""
    a, b, c, d = points
    x = Fraction(east(lon, a[1])) / 10
    y = (abs(lat) - 75) / 10
    span = east(d[1], c[1])
    result = [((1 - x) * (1 - y), p[a]), (x * (1 - y), p[b])]
    for weight, at in (((1 - x) * y, a), (x * y, b)):
        t = Fraction(east(at[1], c[1])) / span
        result += [(weight * (1 - t), p[c]), (weight * t, p[d])]
    return result


def cap(p, lat, lon, points):
    """3.5.5.5.3.2: lambda 1 (second to the east), 2 (second to the west), 3 (west), 4 (east)."""
    y = (abs(lat) - 85) / 10
    x = Fraction(east(lon, points[2][1])) / 90 * (1 - 2 * y) + y
    weights = [x * y, (1 - x) * y, (1 - x) * (1 - y), x * (1 - y)]
    return [(w, p[q]) for w, q in zip(weights, points)]


def points(rows, lons, givei):
    """Points row by row with the given indices."""
    keys = [(lat, lon) for lat in rows for lon in lons]
    assert len(keys) == len(givei)
    return dict(zip(keys, givei))


CASES = []


def case(name, p, at, rule=None, selected=None, polar=False):
    lat, lon = Fraction(at[0]), Fraction(at[1])
    record = {
        "name": name,
        "polar_bands": polar,
        "points": [[lat_, lon_, givei] for (lat_, lon_), givei in p.items()],
        "lat_deg": float(lat),
        "lon_deg": float(lon),
        "variance_m2": None,
        "degraded_variance_m2": None,
    }
    if rule:
        terms = rule(p, lat, lon, selected)
        record["variance_m2"] = variance(terms, 0)
        record["degraded_variance_m2"] = variance(terms, EPS_IONO_M)
    CASES.append(record)


def without(p, *keys):
    return {key: givei for key, givei in p.items() if key not in keys}


def corners(south, west, height, width):
    e = (west + width + 180) % 360 - 180
    return [(south, west), (south, e), (south + height, west), (south + height, e)]


NARROW = points((20, 25), (0, 5), (3, 5, 7, 9))
WIDE = points((20, 30), (0, 10), (2, 6, 8, 11))

# a) up to 60 degrees.
block = points((15, 20, 25, 30), (-5, 0, 5, 10), (1, 2, 4, 6, 8, 3, 5, 10, 11, 7, 9, 12, 13, 14, 0, 2))
case("a1 cell of 5 by 5 before every larger one", block, ("21.25", "1.5"), cell, corners(20, 0, 5, 5))
case("a1 south and west", points((-40, -35), (-65, -60), (12, 1, 4, 10)), ("-38.75", "-63.5"), cell, corners(-40, -65, 5, 5))
case("a1 row at 60", points((55, 60), (15, 20), (12, 1, 4, 10)), ("58.5", "16.25"), cell, corners(55, 15, 5, 5), polar=True)
case("a1 across 180", points((10, 15), (175, -180), (3, 5, 7, 9)), ("12.5", "178.75"), cell, corners(10, 175, 5, 5))
case("a2 triangle without NE", without(NARROW, (25, 5)), ("21.25", "1.5"), triangle, [(25, 0), (20, 0), (20, 5)])
case("a2 triangle without NW", without(NARROW, (25, 0)), ("21.25", "3.5"), triangle, [(25, 5), (20, 5), (20, 0)])
case("a2 triangle without SE", without(NARROW, (20, 5)), ("23.75", "1.5"), triangle, [(20, 0), (25, 0), (25, 5)])
case("a2 triangle without SW", without(NARROW, (20, 0)), ("23.75", "3.5"), triangle, [(20, 5), (25, 5), (25, 0)])
case("a2 before a3", without(NARROW | WIDE, (25, 5)), ("21.25", "1.5"), triangle, [(25, 0), (20, 0), (20, 5)])
case("a3 cell of 10 by 10 outside the smaller triangle", without(NARROW | WIDE, (25, 5)), ("24.5", "3.5"), cell, corners(20, 0, 10, 10))
case("a3 cell of 10 by 10 from 15 degrees", points((15, 25), (-5, 5), (2, 6, 8, 11)), ("21.25", "1.5"), cell, corners(15, -5, 10, 10))
case("a3 across 180", points((10, 20), (175, -175), (3, 5, 7, 9)), ("12.5", "-178.75"), cell, corners(10, 175, 10, 10))
# Several cells of 10 by 10: the nearest south-west corner, in latitude first.
case("a3 the nearer of two rows", points((15, 20, 25, 30), (0, 10), (1, 2, 4, 6, 8, 3, 5, 10)), ("22.5", "2.5"), cell, corners(20, 0, 10, 10))
case("a3 the nearer of two columns", points((20, 30), (-5, 0, 5, 10), (1, 2, 4, 6, 8, 3, 5, 10)), ("22.5", "2.5"), cell, corners(20, 0, 10, 10))
case("a3 latitude before longitude", points((15, 25), (0, 10), (1, 2, 4, 6)) | points((20, 30), (-5, 5), (8, 3, 5, 10)), ("22.5", "2.5"), cell, corners(20, -5, 10, 10))
case("a4 triangle of 10 by 10", without(WIDE, (30, 10)), ("23.75", "4.5"), triangle, [(30, 0), (20, 0), (20, 10)])
case("a5 outside the triangle of 10 by 10", without(WIDE, (30, 10)), ("27.5", "6.5"))
case("a5 rows 15 degrees apart", points((15, 30), (0, 5), (5, 5, 5, 5)), ("22.5", "2.5"))
case("a5 cell of 5 by 10", points((20, 25), (0, 10), (5, 5, 5, 5)), ("22.5", "2.5"))

# b) up to 75 degrees.
case("b1 cell of 5 by 10", points((60, 65, 70), (0, 10), (3, 5, 7, 9, 11, 13)), ("62.5", "7.5"), cell, corners(60, 0, 5, 10), polar=True)
case("b1 south", points((-70, -65), (170, -180), (3, 5, 7, 9)), ("-68.75", "172.5"), cell, corners(-70, 170, 5, 10), polar=True)
case("b2 triangle of 5 by 10", points((65,), (0, 10), (3, 5)) | {(70, 0): 7}, ("66.25", "2.5"), triangle, [(70, 0), (65, 0), (65, 10)], polar=True)
case("b3 cell of 10 by 10 from 55", points((55, 65, 75), (0, 10), (3, 5, 7, 9, 11, 13)), ("62.5", "3.75"), cell, corners(55, 0, 10, 10))
case("b3 cell of 10 by 10 from 65", points((55, 65, 75), (0, 10), (3, 5, 7, 9, 11, 13)), ("72.5", "3.75"), cell, corners(65, 0, 10, 10))
case("b4 triangle of 10 by 10", without(points((65, 75), (0, 10), (3, 5, 7, 9)), (65, 0)), ("72.5", "7.5"), triangle, [(65, 10), (75, 10), (75, 0)])
case("b5 outside the triangle", without(points((65, 75), (0, 10), (3, 5, 7, 9)), (65, 0)), ("67.5", "2.5"))

# c) up to 85 degrees.
quarters = points((85,), (-180, -90, 0, 90), (3, 5, 7, 9))
case("c1 90 degrees apart", points((75,), (20, 30), (2, 12)) | quarters, ("81.25", "22.5"), ring, [(75, 20), (75, 30), (85, 0), (85, 90)])
case("c1 30 degrees apart", points((75,), (40, 50), (2, 12)) | points((85,), (30, 60), (4, 10)) | quarters, ("77.5", "47.5"), ring, [(75, 40), (75, 50), (85, 30), (85, 60)], polar=True)
case("c1 south, 30 degrees apart, across 180", points((-75,), (-180, -170), (2, 12)) | points((-85,), (160, -170), (4, 10)), ("-78.75", "-177.5"), ring, [(-75, -180), (-75, -170), (-85, 160), (-85, -170)], polar=True)
case("c1 south, 90 degrees apart, across 180", points((-75,), (170, -180), (2, 12)) | points((-85,), (130, -140), (4, 10)), ("-83.75", "177.5"), ring, [(-75, 170), (-75, -180), (-85, 130), (-85, -140)])
case("c2 no point 30 degrees apart", points((75,), (40, 50), (2, 12)) | quarters, ("77.5", "47.5"), polar=True)
case("c2 three points", points((75,), (20,), (2,)) | quarters, ("77.5", "22.5"))

# d) and e) beyond 85 degrees.
case("d1 north", quarters, ("87.5", "-157.5"), cap, [(85, 0), (85, 90), (85, -180), (85, -90)])
case("d1 pole", quarters, ("90", "12.5"), cap, [(85, -180), (85, -90), (85, 0), (85, 90)])
case("d2 three points", without(quarters, (85, 0)), ("87.5", "-157.5"))
south = points((-85,), (-140, -50, 40, 130), (3, 5, 7, 9))
case("e1 south", south, ("-86.25", "107.5"), cap, [(-85, -140), (-85, -50), (-85, 40), (-85, 130)])
case("e1 south, across 180", south, ("-88.75", "-162.5"), cap, [(-85, -50), (-85, 40), (-85, 130), (-85, -140)])
case("e2 three points", without(south, (-85, 130)), ("-86.25", "62.5"))

# Selected points that are not usable.
sw_out = NARROW | {(20, 0): NOT_MONITORED}
case("not monitored, inside the triangle", sw_out, ("23.75", "3.5"), triangle, [(20, 5), (25, 5), (25, 0)])
case("not monitored, outside the triangle", points((20, 25), (0, 5), (15, 5, 5, 9)), ("21.40625", "1.40625"))
case("not monitored, outside, unequal", points((20, 25), (0, 5), (15, 0, 0, 5)), ("20.5", "0.5"))
case("not monitored, no larger cell", WIDE | sw_out, ("21.25", "1.5"))
case("two not monitored", NARROW | {(20, 0): NOT_MONITORED, (25, 5): NOT_MONITORED}, ("22.5", "2.5"))
case("rows not monitored, no larger cell", points((15, 20, 25, 30), (0, 5), (5, 5, 15, 15, 15, 15, 5, 5)), ("22.5", "2.5"))
case("not monitored in a triangle", without(NARROW, (25, 5)) | {(25, 0): NOT_MONITORED}, ("21.25", "1.5"))
case("not monitored in a cell of 5 by 10", points((60, 65), (0, 10), (3, 5, 7, 15)), ("61.25", "2.5"), triangle, [(65, 0), (60, 0), (60, 10)], polar=True)
case("not monitored beyond 75 degrees", points((75,), (0, 10), (15, 2)) | quarters, ("82.5", "7.5"))
case("not monitored beyond 85 degrees", quarters | {(85, 0): NOT_MONITORED}, ("87.5", "-157.5"))
case("do not use", NARROW | {(20, 0): DO_NOT_USE}, ("23.75", "3.5"))
case("do not use, no larger cell", WIDE | NARROW | {(25, 5): DO_NOT_USE}, ("21.25", "1.5"))
case("do not use in a cell from 55 to 65 degrees", points((55, 65), (0, 10), (3, 5, 511, 7)), ("61.25", "7.5"))
case("do not use beyond 85 degrees", quarters | {(85, 0): DO_NOT_USE}, ("87.5", "-157.5"))
# The meridian at 25 W is in band 3 and the one at 20 W in band 4.
case("no delay so far", points((20, 25), (-25, -20), (-1, 5, -1, 9)), ("23.75", "-21.5"))

print(json.dumps({"eps_iono_m": float(EPS_IONO_M), "cases": CASES}, indent=1))
