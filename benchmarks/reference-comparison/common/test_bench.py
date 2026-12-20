#!/usr/bin/env python3
"""Unit tests for benchmarks/reference-comparison/common helpers."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

COMMON = Path(__file__).resolve().parent
ROOT = COMMON.parent.parent.parent
sys.path.insert(0, str(COMMON))
import bench  # noqa: E402


class BenchHelpersTest(unittest.TestCase):
    def test_core_env_override_and_fallback(self):
        with mock.patch.dict(os.environ, {"BENCH_CORE": "0"}, clear=False):
            self.assertEqual(bench.core(), "0")
        with mock.patch.dict(os.environ, {"BENCH_CORE": "3"}, clear=False):
            self.assertEqual(bench.core(), "3")
        env = {k: v for k, v in os.environ.items() if k != "BENCH_CORE"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(os, "cpu_count", return_value=4):
                self.assertEqual(bench.core(), "3")
            with mock.patch.object(os, "cpu_count", return_value=10):
                self.assertEqual(bench.core(), "9")
            with mock.patch.object(os, "cpu_count", return_value=16):
                self.assertEqual(bench.core(), "9")

    def test_pinned_prefixes_taskset(self):
        with mock.patch.dict(os.environ, {"BENCH_CORE": "2"}, clear=False):
            self.assertEqual(
                bench.pinned([Path("/bin/true"), 42]),
                ["taskset", "-c", "2", "/bin/true", "42"],
            )

    def test_summary_multi_and_single(self):
        stats = bench.summary([40, 10, 30, 20, 50])
        self.assertEqual(stats["n"], 5)
        self.assertEqual(stats["median"], 30)
        self.assertEqual(stats["q1"], 20)
        self.assertEqual(stats["q3"], 40)
        self.assertEqual(stats["iqr"], 20)
        self.assertEqual(stats["min"], 10)
        self.assertEqual(stats["max"], 50)

        single = bench.summary([123])
        self.assertEqual(single["n"], 1)
        self.assertEqual(single["median"], 123)
        self.assertEqual(single["iqr"], 0)

    def test_write_results_atomic_and_no_temp_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "results.json"
            bench.write_results(target, {"row": "demo", "timings": []})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["row"], "demo")
            self.assertEqual([p.name for p in target.parent.iterdir()], ["results.json"])

    def test_require_existing_results_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "results.json"
            with self.assertRaises(SystemExit):
                bench.require_existing_results(missing, "rtklib-spp")

            missing.write_text("{not json", encoding="utf-8")
            with self.assertRaises(SystemExit):
                bench.require_existing_results(missing, "rtklib-spp")

            missing.write_text("[]", encoding="utf-8")
            with self.assertRaises(SystemExit):
                bench.require_existing_results(missing, "rtklib-spp")

            missing.write_text(json.dumps({"row": "other-row"}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                bench.require_existing_results(missing, "rtklib-spp")

    def test_update_results_with_timings_preserves_every_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "results.json"
            initial = {
                "row": "rtklib-spp",
                "description": "desc",
                "reference": {
                    "library": "RTKLIB",
                    "function": "pntpos",
                    "commit": "75a2e562",
                    "extra_ref_key": "keep",
                },
                "sidereon": {
                    "crate": "sidereon-core",
                    "version": "4.6.0",
                    "commit": "abcdef123456",
                    "extra_sid_key": "keep",
                },
                "configuration": {"elevation_mask_deg": 10},
                "inputs": {"navigation": {"sha256": "deadbeef"}},
                "measurements": {"epoch": "one solve", "extra_meas_key": True},
                "agreement": {"status": "pass", "results": {"esbc": {"bit_exact": True}}},
                "timings": [],
                "host": {"machine": "old"},
                "generated_utc": "2026-01-01T00:00:00Z",
                "custom_top_key": {"nested": 7},
            }
            bench.write_results(target, initial)

            new_timings = [{"implementation": "sidereon", "kind": "warm", "summary": {"median": 5}}]
            updated = bench.update_results_with_timings(
                target,
                "rtklib-spp",
                new_timings,
                {
                    "reference": {"compiler": "gcc 16", "commit": "75a2e562"},
                    "sidereon": {"version": "4.6.0", "commit": "unknown"},
                    "measurements": {"cold_repetitions": 20},
                    "host": {"machine": "aarch64"},
                    "generated_utc": "2026-12-19T23:00:00Z",
                },
            )

            disk = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(disk, updated)
            self.assertTrue(set(initial.keys()).issubset(disk.keys()))
            self.assertEqual(disk["timings"], new_timings)
            self.assertEqual(disk["host"], {"machine": "aarch64"})
            self.assertEqual(disk["generated_utc"], "2026-12-19T23:00:00Z")
            self.assertEqual(disk["agreement"], initial["agreement"])
            self.assertEqual(disk["inputs"], initial["inputs"])
            self.assertEqual(disk["configuration"], initial["configuration"])
            self.assertEqual(disk["custom_top_key"], initial["custom_top_key"])
            self.assertEqual(disk["reference"]["extra_ref_key"], "keep")
            self.assertEqual(disk["reference"]["compiler"], "gcc 16")
            self.assertEqual(disk["sidereon"]["extra_sid_key"], "keep")
            # Unknown commit must not overwrite a known recorded commit.
            self.assertEqual(disk["sidereon"]["commit"], "abcdef123456")
            self.assertTrue(disk["measurements"]["extra_meas_key"])
            self.assertEqual(disk["measurements"]["cold_repetitions"], 20)

            # Explicit commit updates sidereon.commit.
            updated2 = bench.update_results_with_timings(
                target,
                "rtklib-spp",
                new_timings,
                {
                    "sidereon": {"version": "4.6.0", "commit": "999999999999"},
                    "host": {"machine": "aarch64"},
                    "generated_utc": "2026-12-19T23:01:00Z",
                },
            )
            self.assertEqual(updated2["sidereon"]["commit"], "999999999999")

    def test_shell_helpers_syntax_and_build_json_under_pipefail(self):
        for script in ("rtklib.sh", "data.sh"):
            proc = subprocess.run(
                ["bash", "-n", str(COMMON / script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # Verify rtklib_build_json succeeds under `set -euo pipefail` with no SIGPIPE.
        cmd = (
            "set -euo pipefail; "
            f"ROOT={str(ROOT)!r}; CACHE=/tmp; "
            f"source {str(COMMON / 'rtklib.sh')!r}; "
            'PORTABLE_MATH_H="$ROOT/crates/sidereon-core/fixtures-generators/portable-math/math.h"; '
            "rtklib_build_json"
        )
        proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["commit"], "75a2e56275485b21a67bd35bc94bbeb8936e1a74")
        self.assertEqual(set(doc["builds"].keys()), {"reference", "stock"})
        self.assertEqual(doc["builds"]["reference"]["multiply_add"], "separate")
        self.assertIn(doc["builds"]["stock"]["multiply_add"], ("separate", "fused"))


if __name__ == "__main__":
    unittest.main()
