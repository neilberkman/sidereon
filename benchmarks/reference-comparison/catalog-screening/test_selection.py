"""Unit tests for LEO catalog selection and outcome agreement rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import python_side  # noqa: E402


def make_tle(norad: int, mean_motion: float, ecc_str: str = "0003435",
             eph_type: str = "0") -> tuple[str, str, str]:
    l1 = f"1 {norad:05d}U 98067A   25008.50000000  .00001614  00000-0  31745-4 {eph_type}  9993"
    l2 = f"2 {norad:05d}  51.6414 295.8524 {ecc_str} 262.6267 204.2868 {mean_motion:11.8f}121106"
    return (f"SAT-{norad}", l1, l2)


class SelectionTests(unittest.TestCase):
    def test_leo_filter_and_norad_sort(self):
        records = [
            make_tle(30000, 15.10),                  # valid LEO
            make_tle(10000, 1.0027),                 # GEO -> excluded
            make_tle(15000, 12.00, "3000000"),       # ecc 0.30 >= 0.25 -> excluded
            make_tle(20000, 14.50, eph_type="4"),    # SGP4-XP -> excluded
            make_tle(12000, 11.25),                  # boundary LEO -> included
            make_tle(25000, 15.50, eph_type="2"),    # eph type 2 -> included
        ]
        selected = python_side.select_leo_candidates(records)
        self.assertEqual([row[0] for row in selected], ["SAT-12000", "SAT-25000", "SAT-30000"])

    def test_sample_pair_indices_are_distinct_ordered_and_in_bounds(self):
        for n in (10, 100, 1000):
            pairs = python_side.sample_pair_indices(n, 100)
            self.assertEqual(len(pairs), min(n * (n - 1) // 2, 100))
            self.assertEqual(len(set(pairs)), len(pairs))
            for i, j in pairs:
                self.assertTrue(0 <= i < j < n)

    def test_compare_outcomes_keeps_agreeing_ok_and_flags_disagreements(self):
        names = ["A", "B", "C", "D"]
        by_side = {
            "skyfield-pinned": {"outcomes": ["ok", "code 6", "ok", "non-finite"], "details": {}},
            "skyfield": {"outcomes": ["ok", "code 6", "code 6", "non-finite"], "details": {}},
            "rust": {"outcomes": ["ok", "code 6", "ok", "non-finite state returned as a result"],
                     "details": {}},
        }
        kept, excluded, disagreements = python_side.compare_outcomes(names, by_side, offset=10)
        self.assertEqual(kept, [0])
        self.assertEqual(excluded, {python_side.EVERY_SIDE_ERRORS: 1})
        self.assertEqual([d["index"] for d in disagreements], [12, 13])


if __name__ == "__main__":
    unittest.main()
