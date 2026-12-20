"""The skyfield side's timed call calls EarthSatellite.find_events directly and
matches the raw events collected by collect_passes_pair bit for bit.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import python_side  # noqa: E402


class TimedCallTests(unittest.TestCase):
    def test_find_events_all_matches_collect_passes_raw_events(self):
        from skyfield.api import EarthSatellite, wgs84

        records = python_side.read_tle_file(python_side.FIXTURE_STATIONS_TLE)[:2]
        spec = python_side.load_stations_spec()
        ts = python_side.timescale()
        t0, t1 = ts.utc(2025, 1, 9, 0, 0, 0), ts.utc(2025, 1, 10, 0, 0, 0)
        stations = [
            wgs84.latlon(st["latitude_deg"], st["longitude_deg"], elevation_m=st["altitude_m"])
            for st in spec["stations"][:2]
        ]
        sats = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in records]

        raw = python_side.find_events_all(stations, sats, t0, t1, 10.0)
        self.assertEqual(len(raw), 4)
        idx = 0
        total_passes = 0
        for st_idx, st in enumerate(stations):
            for sat_idx, sat in enumerate(sats):
                passes, _, (ev_t, ev_c) = python_side.collect_passes_pair(
                    ts, sat, st, t0, t1, 10.0
                )
                total_passes += len(passes)
                raw_t, raw_c = raw[idx]
                self.assertEqual(
                    [python_side.to_bits(float(v)) for v in raw_t.whole],
                    [python_side.to_bits(float(v)) for v in ev_t.whole],
                )
                self.assertEqual(
                    [python_side.to_bits(float(v)) for v in raw_t.tt_fraction],
                    [python_side.to_bits(float(v)) for v in ev_t.tt_fraction],
                )
                self.assertEqual([int(c) for c in raw_c], [int(c) for c in ev_c])
                for p in passes:
                    encoded = python_side.pass_row_with_looks(st_idx, sat_idx, sat, st, p)
                    self.assertEqual(len(encoded), 21)
                idx += 1
        self.assertGreater(total_passes, 0)


if __name__ == "__main__":
    unittest.main()
