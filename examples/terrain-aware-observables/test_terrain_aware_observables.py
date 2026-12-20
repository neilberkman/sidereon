"""Checks of the example's terrain lookup, horizon mask, troposphere and input checks.

    python -m unittest discover -s examples/terrain-aware-observables
"""

import contextlib
import csv
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sidereon

import terrain_aware_observables as example

POSTINGS = 3601
VOID = -32768


class TerrainTest(unittest.TestCase):
    """One synthetic N34W119 tile: 100 m everywhere, void from 34.5 degrees north."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        postings = np.full((POSTINGS, POSTINGS), 100, dtype=">i2")
        # HGT rows run north to south, so rows 0..1800 cover 35.0 down to 34.5.
        postings[: (POSTINGS - 1) // 2 + 1, :] = VOID
        path = Path(cls.directory.name) / "N34W119.hgt"
        postings.tofile(path)
        cls.terrain = example.load_terrain([path], Path(cls.directory.name) / "dted")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_point_in_an_unloaded_tile_is_refused(self):
        points = np.array([[-118.5, 34.25], [-117.5, 34.25]])
        with self.assertRaises(sidereon.TerrainError) as raised:
            self.terrain.height_batch_with_validity(points)
        self.assertEqual(raised.exception.detail.kind, "MissingTerrainTile")
        heights, valid = self.terrain.height_batch_with_validity(points[:1])
        self.assertTrue(valid[0])
        np.testing.assert_allclose(heights, [100.0], rtol=0.0, atol=1e-9)

    def test_horizon_mask_refuses_an_unloaded_tile(self):
        receiver_km = sidereon.geodetic_to_ecef(np.array([[34.25, -118.001, 0.2]]))[0]
        settings = example.Settings(receiver_ecef_m=receiver_km * 1000.0, azimuth_step_deg=90.0,
                                    min_range_m=300.0, max_range_m=900.0, range_step_m=300.0)
        with self.assertRaises(sidereon.TerrainError) as raised:
            example.horizon_mask(self.terrain, settings)
        self.assertEqual(raised.exception.detail.kind, "MissingTerrainTile")

    def test_void_posting_gives_nan(self):
        heights, valid = self.terrain.height_batch_with_validity(np.array([[-118.5, 34.75]]))
        self.assertFalse(valid[0])
        self.assertTrue(np.isnan(heights[0]))

    def test_bin_of_void_samples_has_an_unknown_horizon(self):
        receiver_km = sidereon.geodetic_to_ecef(np.array([[34.5, -118.5, 0.2]]))[0]
        settings = example.Settings(receiver_ecef_m=receiver_km * 1000.0, azimuth_step_deg=180.0,
                                    min_range_m=300.0, max_range_m=900.0, range_step_m=300.0)
        north, south = example.horizon_mask(self.terrain, settings)
        self.assertTrue(math.isnan(north), north)
        self.assertTrue(math.isfinite(south), south)

    def test_all_void_horizon_mask_is_all_nan(self):
        receiver_km = sidereon.geodetic_to_ecef(np.array([[34.75, -118.5, 0.2]]))[0]
        settings = example.Settings(receiver_ecef_m=receiver_km * 1000.0, azimuth_step_deg=180.0,
                                    min_range_m=300.0, max_range_m=900.0, range_step_m=300.0)
        horizon = example.horizon_mask(self.terrain, settings)
        self.assertTrue(np.all(np.isnan(horizon)), horizon)


class TroposphereTest(unittest.TestCase):
    def test_refused_epoch_is_substituted_within_one_micrometre_at_three_degrees(self):
        receiver = np.array([-2493304.97980461, -4655214.78236173, 3565497.67473755])
        lat_deg, lon_deg, alt_km = sidereon.ecef_to_geodetic(receiver[None, :] / 1000.0)[0]
        height_m = alt_km * 1000.0
        met = example.standard_meteorology(height_m, 0.7)
        # 2024-03-20T11:59:12 UTC lies inside the 32 s refused window (11:58:51..11:59:22 UTC).
        refused_us = (1_710_892_800 + 11 * 3600 + 59 * 60 + 12) * 1_000_000
        el = math.radians(3.0)
        lat, lon = math.radians(lat_deg), math.radians(lon_deg)
        with self.assertRaises(ValueError):
            sidereon.tropo_slant_delay(el, lat, lon, height_m, *met, refused_us)
        substituted = example.tropo_delay(el, lat, lon, height_m, met, refused_us)
        later = sidereon.tropo_slant_delay(el, lat, lon, height_m, *met, refused_us + 60_000_000)
        self.assertEqual(substituted, later)
        # Check the 60 s shift across an adjacent unrefused pair at 3 degrees.
        start_us = (1_710_892_800 + 11 * 3600 + 57 * 60 + 50) * 1_000_000
        d0 = sidereon.tropo_slant_delay(el, lat, lon, height_m, *met, start_us)
        d1 = sidereon.tropo_slant_delay(el, lat, lon, height_m, *met, start_us + 60_000_000)
        self.assertLess(abs(d1 - d0), 1e-6)
        self.assertGreater(abs(d1 - d0), 1e-7)

    def test_other_value_errors_still_raise(self):
        with self.assertRaises(ValueError):
            example.tropo_delay(math.radians(10.0), 0.5, -2.0, 400.0, (960.0, 285.0, 1.5), 1_710_892_800_000_000)


class OutputTest(unittest.TestCase):
    def test_unknown_verdict_is_written_empty(self):
        rows = [[0.0, "G01", 90.0, 10.0, math.nan, 2.0e7, 0.0, 0.0, None, None],
                [0.0, "G02", 90.0, 10.0, 20.0, 2.0e7, 0.0, 0.0, None, None],
                [0.0, "G03", 90.0, 10.0, 5.0, 2.0e7, 0.0, 0.0, None, None]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            example.write_rows(path, rows)
            with open(path) as handle:
                verdicts = [record["terrain_blocked"] for record in csv.DictReader(handle)]
        self.assertEqual(verdicts, ["", "1", "0"])


class InputCheckTest(unittest.TestCase):
    def test_sampling_without_a_finite_number_of_points_is_refused(self):
        min_pos = sys.float_info.min
        for settings in [dict(azimuth_step_deg=0.0), dict(azimuth_step_deg=-1.0),
                         dict(azimuth_step_deg=math.inf), dict(azimuth_step_deg=720.0),
                         dict(azimuth_step_deg=1e-308), dict(azimuth_step_deg=min_pos),
                         dict(azimuth_step_deg=1e-10),
                         dict(range_step_m=0.0), dict(range_step_m=-30.0), dict(range_step_m=math.nan),
                         dict(range_step_m=1e-308), dict(range_step_m=min_pos), dict(range_step_m=1e-10),
                         dict(azimuth_step_deg=0.001, min_range_m=0.0, max_range_m=100_000.0, range_step_m=1.0),
                         dict(min_range_m=-10.0), dict(max_range_m=math.nan),
                         dict(min_range_m=500.0, max_range_m=400.0)]:
            with self.subTest(**settings), self.assertRaises(ValueError):
                example.Settings(receiver_ecef_m=np.zeros(3), **settings)

    def test_invalid_carrier_humidity_and_media_elevation_are_refused(self):
        for settings in [dict(carrier_hz=0.0), dict(carrier_hz=-1575.42e6),
                         dict(carrier_hz=math.nan), dict(carrier_hz=math.inf),
                         dict(relative_humidity=-0.01), dict(relative_humidity=1.01),
                         dict(relative_humidity=math.nan), dict(relative_humidity=math.inf),
                         dict(media_min_elevation_deg=math.nan),
                         dict(media_min_elevation_deg=math.inf),
                         dict(media_min_elevation_deg=-math.inf)]:
            with self.subTest(**settings), self.assertRaises(ValueError):
                example.Settings(receiver_ecef_m=np.zeros(3), **settings)
        with self.assertRaises(ValueError):
            example.Settings(receiver_ecef_m=np.array([math.nan, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            example.Settings(receiver_ecef_m=np.array([1.0, 2.0]))
        example.Settings(receiver_ecef_m=np.zeros(3), relative_humidity=0.0)
        example.Settings(receiver_ecef_m=np.zeros(3), relative_humidity=1.0)
        example.Settings(receiver_ecef_m=np.zeros(3), media_min_elevation_deg=0.0)

    def test_degenerate_window_is_refused(self):
        min_pos = sys.float_info.min
        for start, end, step in [(0.0, 10.0, 0.0), (0.0, 10.0, -30.0), (0.0, 10.0, math.inf),
                                 (0.0, 3600.0, 1e-308), (0.0, 3600.0, min_pos),
                                 (0.0, 1.0, 1e-308), (0.0, 3600.0, 1e-10),
                                 (10.0, 0.0, 30.0)]:
            with self.subTest(start=start, end=end, step=step), self.assertRaises(ValueError):
                example.window_epochs(start, end, step)
        self.assertEqual(example.window_epochs(0.0, 0.0, 30.0), [0.0])
        self.assertEqual(example.window_epochs(0.0, 0.0, 1e-308), [0.0])
        self.assertEqual(example.window_epochs(0.0, 60.0, 30.0), [0.0, 30.0, 60.0])

    def test_command_line_refuses_degenerate_inputs_before_reading_files(self):
        base = ["--sp3", "missing.sp3", "--ionex", "missing.inx", "--hgt", "N34W119.hgt",
                "--receiver=-2493304.98,-4655214.78,3565497.67", "--start", "2024-03-20T01:00:00",
                "--end", "2024-03-20T02:00:00", "--output", "unused.csv"]
        for extra in (["--step", "0"], ["--step", "1e-308"], ["--end", "2024-03-20T00:59:59"],
                      ["--azimuth-step", "0"], ["--azimuth-step", "1e-308"],
                      ["--range-step", "1e-308"], ["--carrier-hz", "0"], ["--carrier-hz", "NaN"],
                      ["--humidity", "NaN"], ["--media-min-elevation", "NaN"],
                      ["--systems", "", "--carrier-hz", "NaN", "--humidity", "NaN"]):
            with self.subTest(extra=extra):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    example.main(base + extra)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
