"""Unit tests for station-passes station list, LEO selection, and outcomes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import python_side  # noqa: E402


class SelectionTests(unittest.TestCase):
    def test_twenty_valid_igs_stations(self):
        spec = python_side.load_stations_spec()
        stations = spec["stations"]
        self.assertEqual(len(stations), 20)
        ids = [s["id"] for s in stations]
        self.assertEqual(len(set(ids)), 20)
        for st in stations:
            self.assertTrue(-90.0 <= st["latitude_deg"] <= 90.0)
            self.assertTrue(-180.0 <= st["longitude_deg"] <= 180.0)
            self.assertEqual(python_side.from_bits(st["latitude_deg_bits"]), st["latitude_deg"])
            self.assertEqual(python_side.from_bits(st["longitude_deg_bits"]), st["longitude_deg"])
            self.assertEqual(python_side.from_bits(st["altitude_m_bits"]), st["altitude_m"])
        # Global spread: both Arctic and Antarctic stations present.
        lats = [s["latitude_deg"] for s in stations]
        self.assertGreater(max(lats), 70.0)
        self.assertLess(min(lats), -70.0)

    def test_sample_pair_indices_cover_grid(self):
        pairs = python_side.sample_pair_indices(20, 1000, 100)
        self.assertEqual(len(pairs), 100)
        self.assertEqual(len(set(pairs)), 100)
        for st_idx, sat_idx in pairs:
            self.assertTrue(0 <= st_idx < 20)
            self.assertTrue(0 <= sat_idx < 1000)

    def test_compare_outcomes(self):
        names = ["A", "B", "C", "D", "E"]
        by_side = {
            "skyfield-pinned": {
                "outcomes": ["ok", "code 6", "ok", "non-finite", python_side.NON_FINITE_RESULT],
                "details": {},
            },
            "skyfield": {
                "outcomes": ["ok", "code 6", "code 6", "non-finite", python_side.NON_FINITE_RESULT],
                "details": {},
            },
            "rust": {
                "outcomes": [
                    "ok",
                    "code 6",
                    "ok",
                    python_side.NON_FINITE_RESULT,
                    python_side.NON_FINITE_RESULT,
                ],
                "details": {},
            },
        }
        self.assertIn(python_side.NON_FINITE_RESULT, python_side.OUTCOMES)
        kept, excluded, disagreements = python_side.compare_outcomes(names, by_side, offset=0)
        self.assertEqual(kept, [0])
        self.assertEqual(excluded, {python_side.EVERY_SIDE_ERRORS: 1})
        self.assertEqual([d["index"] for d in disagreements], [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
