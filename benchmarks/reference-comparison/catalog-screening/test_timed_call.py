"""The skyfield side's timed call gives the same bits as generate_skyfield_tca.search
and writes no hexadecimal text during the timed call.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import python_side  # noqa: E402


class TimedCallTests(unittest.TestCase):
    def test_screen_catalog_matches_generator_search_without_formatting(self):
        import generate_skyfield_tca
        from sgp4.api import Satrec
        from skyfield.api import EarthSatellite

        records = python_side.read_tle_file(python_side.STATIONS)[:6]
        ts = python_side.timescale()
        names = [name for name, _, _ in records]
        satellites = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in records]
        satrec = Satrec.twoline2rv(records[0][1], records[0][2])
        start = (satrec.jdsatepoch, satrec.jdsatepochF)
        end = (satrec.jdsatepoch, satrec.jdsatepochF + 1.0)
        threshold_km = 5000.0

        calls = []

        def counted(fn):
            def wrapper(val):
                calls.append(val)
                return fn(val)
            return wrapper

        with mock.patch.object(generate_skyfield_tca, "bits", counted(generate_skyfield_tca.bits)), \
                mock.patch.object(python_side, "to_bits", counted(python_side.to_bits)):
            raw = python_side.screen_catalog(ts, satellites, start, end, threshold_km)
        self.assertEqual(calls, [])
        self.assertGreater(len(raw), 0)

        formatted = python_side.format_hits(raw, names)
        expected = []
        for i in range(len(satellites)):
            for j in range(i + 1, len(satellites)):
                expected.extend(python_side.search_pair_hits(
                    ts, satellites[i], satellites[j], i, j, names, start, end, threshold_km
                ))
        self.assertEqual(formatted, expected)

    def test_pair_hits_numeric_rejects_nan_miss_distance(self):
        import generate_skyfield_tca
        import numpy as np
        from skyfield import searchlib

        ts = python_side.timescale()
        start = python_side.START_JD
        end = python_side.END_JD
        t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
        lo_sum = python_side.two_sum(*start)
        hi_sum = python_side.two_sum(*end)
        event_times = ts._utc_jd(start[0], np.array([0.25, 0.5]))

        def fake_find_minima(_t0, _t1, _distance):
            return event_times, np.array([5.0, float("nan")])

        def fake_teme(sat, _t):
            if sat == "a":
                pos = np.array([[5.0, float("nan")], [0.0, 0.0], [0.0, 0.0]])
                vel = np.array([[0.0, 0.0], [7.5, 7.5], [0.0, 0.0]])
            else:
                pos = np.zeros((3, 2))
                vel = np.zeros((3, 2))
            return pos, vel

        with mock.patch.object(searchlib, "find_minima", fake_find_minima), \
                mock.patch.object(generate_skyfield_tca, "teme", fake_teme):
            hits = python_side.pair_hits_numeric(
                ts, "a", "b", 15.0, 15.0, t0, t1, lo_sum, hi_sum, 10.0
            )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][3], 5.0)


if __name__ == "__main__":
    unittest.main()
