#!/usr/bin/env python3
"""Schema, agreement and timing-update tests over the committed results.json files."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

COMMON = Path(__file__).resolve().parent
BENCH_ROOT = COMMON.parent
REPO_ROOT = BENCH_ROOT.parent.parent
sys.path.insert(0, str(COMMON))
import bench  # noqa: E402

ROWS = ("rtklib-spp", "rtklib-rinex-read", "rtklib-ephemeris")
RTKLIB_COMMIT = "75a2e56275485b21a67bd35bc94bbeb8936e1a74"


class CommittedResultsTest(unittest.TestCase):
    def load(self, row):
        path = BENCH_ROOT / row / "results.json"
        self.assertTrue(path.is_file(), f"missing {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_common_schema_and_measure_command(self):
        for row in ROWS:
            with self.subTest(row=row):
                doc = self.load(row)
                self.assertEqual(doc["row"], row)
                self.assertEqual(doc["sidereon"]["crate"], "sidereon-core")
                self.assertEqual(doc["sidereon"]["version"], "4.6.0")
                commit = doc["sidereon"]["commit"]
                self.assertEqual(len(commit), 40)
                int(commit, 16)
                self.assertEqual(doc["reference"]["commit"], RTKLIB_COMMIT)
                self.assertEqual(
                    doc["reference"]["builds"]["reference"]["multiply_add"], "separate"
                )
                self.assertIsInstance(doc["timings"], list)
                cmd = doc["measurements"]["measure_command"]
                self.assertEqual(
                    cmd, f"benchmarks/reference-comparison/{row}/run.sh --measure"
                )
                script = REPO_ROOT / cmd.split()[0]
                self.assertTrue(script.is_file())
                self.assertTrue(os.access(script, os.X_OK))

    def test_rtklib_spp_agreement_record(self):
        doc = self.load("rtklib-spp")
        self.assertEqual(doc["agreement"]["status"], "pass")
        for station in ("esbc", "wtzr"):
            results = doc["agreement"]["results"][station]
            for impl in ("sidereon-default-solve", "sidereon-solve-rtklib"):
                entry = results[f"{impl}_vs_rtklib-demo5-reference-arithmetic"]
                self.assertTrue(entry["bit_exact"])
                self.assertEqual(entry["solved_by_both"], 120)
                self.assertEqual(entry["bit_equal_position"], 120)
                self.assertEqual(entry["bit_equal_clock"], 120)
                self.assertEqual(entry["max_position_diff_3d_m"], 0.0)
                self.assertEqual(entry["max_abs_diff_clock_s"], 0.0)

    def test_rtklib_rinex_read_agreement_record(self):
        doc = self.load("rtklib-rinex-read")
        self.assertEqual(doc["agreement"]["status"], "pass")
        self.assertTrue(doc["agreement"]["nav_24h_counts_match"])
        nav_counts = doc["agreement"]["results"]["nav_24h_record_counts"]
        self.assertEqual(
            nav_counts["sidereon"], nav_counts["rtklib-demo5-reference-arithmetic"]
        )
        self.assertNotIn("undecoded", nav_counts["sidereon"])
        self.assertNotIn("other", nav_counts["sidereon"])
        for label, expected in (("obs_24h", 1343672), ("obs_1h", 52784)):
            entry = doc["agreement"]["results"][label][
                "sidereon_vs_rtklib-demo5-reference-arithmetic"
            ]
            self.assertTrue(entry["bit_exact_on_compared_values"])
            self.assertEqual(entry["values_compared"], expected)
            self.assertEqual(entry["values_bit_equal"], expected)
            self.assertEqual(entry["rtklib_values_without_sidereon_value"], 0)

    def test_rtklib_ephemeris_agreement_record(self):
        doc = self.load("rtklib-ephemeris")
        sp3 = doc["agreement"]["results"]["sp3"][
            "sidereon_vs_rtklib-demo5-reference-arithmetic"
        ]
        self.assertTrue(sp3["bit_exact_on_defined_fields"])
        self.assertEqual(sp3["totals"]["placed_by_both"], 259200)
        self.assertEqual(
            sp3["totals"]["reference_sentinel_clock_rate_not_given_by_candidate"], 90
        )
        self.assertTrue(all(v == 0 for v in sp3["totals"]["bit_different"].values()))
        self.assertTrue(all(v == 0 for v in sp3["totals"]["value_only_in_reference"].values()))
        self.assertTrue(all(v == 0 for v in sp3["totals"]["value_only_in_candidate"].values()))

        broadcast = doc["agreement"]["results"]["broadcast"][
            "sidereon_vs_rtklib-demo5-reference-arithmetic"
        ]
        for system in ("G", "R", "I"):
            entry = broadcast["per_system"][system]
            self.assertEqual(entry["placed_by_reference_only"], 0)
            self.assertEqual(entry["placed_by_candidate_only"], 0)
            self.assertTrue(all(v == 0 for v in entry["bit_different"].values()))
            self.assertTrue(all(v == 0 for v in entry["value_only_in_reference"].values()))
            self.assertTrue(all(v == 0 for v in entry["value_only_in_candidate"].values()))
        expected_status = (
            "pass"
            if (
                sp3["bit_exact_on_defined_fields"]
                and broadcast["bit_exact_on_defined_fields"]
            )
            else "fail"
        )
        self.assertEqual(doc["agreement"]["status"], expected_status)

    def test_update_timings_on_copies_of_committed_results_preserves_every_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            for row in ROWS:
                with self.subTest(row=row):
                    src = BENCH_ROOT / row / "results.json"
                    dst = Path(tmp) / f"{row}.json"
                    shutil.copyfile(src, dst)
                    before = json.loads(dst.read_text(encoding="utf-8"))
                    sample_timings = [
                        {
                            "implementation": "sidereon",
                            "kind": "warm",
                            "measurement": "sample",
                            "calls_per_sample": 1,
                            "warmup_calls": 1,
                            "unit": "ns",
                            "summary": {"n": 3, "median": 100, "q1": 90, "q3": 110, "iqr": 20, "min": 80, "max": 120},
                            "samples_ns": [80, 100, 120],
                        }
                    ]
                    after = bench.update_results_with_timings(
                        dst,
                        row,
                        sample_timings,
                        {
                            "reference": dict(before["reference"]),
                            "sidereon": dict(before["sidereon"], commit="unknown"),
                            "measurements": dict(before["measurements"]),
                            "host": dict(before["host"]),
                            "generated_utc": "2026-12-20T00:00:00Z",
                        },
                    )
                    self.assertEqual(set(before.keys()), set(after.keys()))
                    self.assertEqual(after["agreement"], before["agreement"])
                    self.assertEqual(after["inputs"], before["inputs"])
                    self.assertEqual(after["sidereon"]["commit"], before["sidereon"]["commit"])
                    self.assertEqual(after["timings"], sample_timings)
                    if "configuration" in before:
                        self.assertEqual(after["configuration"], before["configuration"])


if __name__ == "__main__":
    unittest.main()
