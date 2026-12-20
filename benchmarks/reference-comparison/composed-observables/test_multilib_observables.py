"""Checks of the multi-library horizon mask, output and timing summary.

    python -m unittest discover -s benchmarks/reference-comparison/composed-observables
"""

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bench
import multilib_observables as multilib

JPLM_ECEF_M = np.array([-2493304.97980461, -4655214.78236173, 3565497.67473755])


class HorizonTest(unittest.TestCase):
    def test_bin_of_void_samples_has_an_unknown_horizon(self):
        settings = multilib.Settings(receiver_ecef_m=JPLM_ECEF_M, azimuth_step_deg=180.0,
                                     min_range_m=300.0, max_range_m=600.0, range_step_m=300.0)
        lat, lon, bins = multilib.horizon_samples(settings)
        ellipsoidal = np.array([math.nan, math.nan, 500.0, 900.0])
        north, south = multilib.horizon_from_heights(settings, lat, lon, ellipsoidal, bins)
        self.assertTrue(math.isnan(north), north)
        self.assertTrue(math.isfinite(south), south)


class OutputTest(unittest.TestCase):
    def test_unknown_verdict_is_written_empty(self):
        columns = [np.zeros(3), np.array(["G01", "G02", "G03"]), np.full(3, 90.0), np.full(3, 10.0),
                   np.array([math.nan, 20.0, 5.0]), np.full(3, 2.0e7), np.zeros(3), np.zeros(3),
                   np.full(3, math.nan), np.full(3, math.nan)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            multilib.write_rows(path, columns)
            with open(path) as handle:
                verdicts = [record["terrain_blocked"] for record in csv.DictReader(handle)]
        self.assertEqual(verdicts, ["", "1", "0"])


class SummaryTest(unittest.TestCase):
    def test_single_sample_summary_succeeds(self):
        stats = bench.summary([1.25])
        self.assertEqual(stats["median_s"], 1.25)
        self.assertEqual(stats["iqr_s"], 0.0)
        self.assertEqual(stats["n"], 1)

    def test_multi_sample_summary_computes_quartiles(self):
        stats = bench.summary([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["median_s"], 3.0)
        self.assertEqual(stats["q1_s"], 2.0)
        self.assertEqual(stats["q3_s"], 4.0)
        self.assertEqual(stats["iqr_s"], 2.0)
        self.assertEqual(stats["n"], 5)


if __name__ == "__main__":
    unittest.main()
