"""Tests for the orekit-frames row harness and committed agreement results."""

import json
import os
import runpy
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROW_DIR = Path(__file__).resolve().parent
COMMON_DIR = ROW_DIR.parent / "common"
sys.path.insert(0, str(COMMON_DIR))
import measure  # noqa: E402


def write_executable(path, content):
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def assert_keys_preserved(testcase, before, after, path="root"):
    testcase.assertIsInstance(after, type(before), f"type changed at {path}")
    if isinstance(before, dict):
        missing = set(before.keys()) - set(after.keys())
        testcase.assertFalse(missing, f"dropped keys at {path}: {sorted(missing)}")
        for key, value in before.items():
            if key == "timings":
                continue
            assert_keys_preserved(testcase, value, after[key], f"{path}.{key}")
    elif isinstance(before, list) and before and isinstance(before[0], dict) and "name" in before[0]:
        by_name = {item["name"]: item for item in after}
        for item in before:
            testcase.assertIn(item["name"], by_name, f"missing case {item['name']} at {path}")
            assert_keys_preserved(testcase, item, by_name[item["name"]], f"{path}[{item['name']}]")


class OrekitFramesRowTests(unittest.TestCase):
    def test_committed_results_460_agreement(self):
        results = json.loads((ROW_DIR / "results.json").read_text())
        self.assertEqual(results["row"], "orekit-frames")
        self.assertEqual(results["sidereon"]["version"], "4.6.0")
        self.assertRegex(results["sidereon"]["commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(results["reference"]["library"], "Orekit")
        self.assertEqual(results["reference"]["version"], "13.1.10")
        self.assertEqual(results["reference"]["hipparchus"], "4.0.3")
        fixture = results["committed_fixture"]
        self.assertTrue(fixture["regenerated_with_orekit_identical"])
        self.assertGreater(fixture["sidereon_values_checked"], 0)
        self.assertEqual(fixture["sidereon_values_differing"], 0)

        by_name = {case["name"]: case for case in results["cases"]}
        self.assertEqual(set(by_name.keys()), {"transform-1", "transform-10000"})
        for name, expected_values in [("transform-1", 6), ("transform-10000", 60000)]:
            case = by_name[name]
            self.assertEqual(case["timings"], {})
            raw = case["agreement"]["orekit-raw"]
            self.assertTrue(raw["bit_identical"])
            self.assertEqual(raw["values"], expected_values)
            self.assertNotIn("failed", raw)
            for stats in raw["fields"].values():
                self.assertEqual(stats["differing_values"], 0)
                self.assertEqual(stats["max_ulp"], 0)
            factory = case["agreement"]["orekit-factory"]
            self.assertEqual(factory["check"], "largest difference per field")
            self.assertEqual(factory["values"], expected_values)
            self.assertNotIn("failed", factory)

    def test_run_sh_help_and_unknown_arg(self):
        help_res = subprocess.run([str(ROW_DIR / "run.sh"), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0)
        bad_res = subprocess.run([str(ROW_DIR / "run.sh"), "--bogus"], capture_output=True, text=True)
        self.assertEqual(bad_res.returncode, 2)

    def _run_bench(self, work, out_path, mode_env, raw_pos_hex="3ff0000000000000", fixture_regen="identical"):
        bin_dir = work / "bin"
        bin_dir.mkdir(exist_ok=True)
        sid = bin_dir / "sidereon"
        write_executable(
            sid,
            "#!/bin/sh\n"
            "set -eu\n"
            "reps=\"$(eval printf '%s' \\${$(( $# - 1 ))})\"\n"
            "out=\"$(eval printf '%s' \\${$#})\"\n"
            "awk -v n=\"$reps\" 'BEGIN { for (i = 0; i < n; i++) print 1000 + i }'\n"
            "if [ \"$out\" != \"-\" ]; then\n"
            "  printf 'position_km 3ff0000000000000 4000000000000000 4008000000000000\\n"
            "velocity_km_s 3fe0000000000000 3fd0000000000000 3fc0000000000000\\n' > \"$out\"\n"
            "fi\n",
        )
        fake_java = bin_dir / "java"
        write_executable(
            fake_java,
            "#!/bin/sh\n"
            "set -eu\n"
            "frame=\"$(eval printf '%s' \\${$(( $# - 4 ))})\"\n"
            "reps=\"$(eval printf '%s' \\${$(( $# - 1 ))})\"\n"
            "out=\"$(eval printf '%s' \\${$#})\"\n"
            "awk -v n=\"$reps\" 'BEGIN { for (i = 0; i < n; i++) print 2000 + i }'\n"
            "if [ \"$out\" != \"-\" ]; then\n"
            "  if [ \"$frame\" = \"raw\" ]; then\n"
            f"    p0={raw_pos_hex}\n"
            "  else\n"
            "    p0=3ff0000000000001\n"
            "  fi\n"
            "  printf 'position_km %s 4000000000000000 4008000000000000\\n"
            "velocity_km_s 3fe0000000000000 3fd0000000000000 3fc0000000000000\\n' \"$p0\" > \"$out\"\n"
            "fi\n",
        )
        inputs = work / "inputs.txt"
        inputs.write_text("eop 59025 0 0 0 0 0 0 0 0\n")
        argv = [
            str(ROW_DIR / "bench.py"),
            "--work", str(work),
            "--sidereon", str(sid),
            "--classpath", str(work),
            "--orekit-data", str(work),
            "--inputs", str(inputs),
            "--fixture-check", "2088 0",
            "--fixture-regenerated", fixture_regen,
            "--out", str(out_path),
        ]
        env = {
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "BENCH_CORE": "0",
            "BENCH_JVM_FLAGS": "-XX:ActiveProcessorCount=1",
            "BENCH_JAVA_SETTINGS": json.dumps(["openjdk 21"]),
            "OREKIT_VERSION": "13.1.10",
            "HIPPARCHUS_VERSION": "4.0.3",
            "RUST_TOOLCHAIN": "1.98.1",
            "SIDEREON_COMMIT": "5fcff301b860baa5a94c49ba6056d1e5a1ab9d06",
            "BENCH_SMOKE": "0",
            **mode_env,
        }
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(sys, "argv", argv), \
                mock.patch.object(measure, "pinned", side_effect=lambda cmd: [str(x) for x in cmd]), \
                mock.patch.object(measure, "loadavg", return_value=[0.5, 0.4, 0.3]), \
                mock.patch.object(measure, "command_output", return_value="stub"):
            runpy.run_path(str(ROW_DIR / "bench.py"), run_name="__main__")

    def test_measure_mode_populates_timings_without_dropping_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            out_path = work / "results.json"
            self._run_bench(work, out_path, {"BENCH_AGREEMENT_ONLY": "1"})
            agreement_doc = json.loads(out_path.read_text())
            for case in agreement_doc["cases"]:
                self.assertEqual(case["timings"], {})
                self.assertTrue(case["agreement"]["orekit-raw"]["bit_identical"])
                self.assertFalse(case["agreement"]["orekit-factory"]["bit_identical"])

            self._run_bench(work, out_path, {"BENCH_AGREEMENT_ONLY": "0"})
            measured_doc = json.loads(out_path.read_text())
            assert_keys_preserved(self, agreement_doc, measured_doc)
            self.assertRegex(measured_doc["sidereon"]["commit"], r"^[0-9a-f]{40}$")
            for case in measured_doc["cases"]:
                self.assertEqual(set(case["timings"].keys()), {"sidereon", "orekit-raw", "orekit-factory"})
                for impl in case["timings"].values():
                    self.assertIn("median_ns", impl["warm"]["call"])
                    self.assertIn("iqr_ns", impl["warm"]["call"])
                    self.assertIn("load_before", impl["warm"])
                    self.assertIn("load_after", impl["warm"])
                    self.assertIn("median_ns", impl["cold"]["process"])

    def test_raw_mismatch_and_fixture_mismatch_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaises(SystemExit):
                self._run_bench(work, work / "r1.json", {"BENCH_AGREEMENT_ONLY": "1"}, raw_pos_hex="3ff0000000000001")
            with self.assertRaises(SystemExit):
                self._run_bench(work, work / "r2.json", {"BENCH_AGREEMENT_ONLY": "1"}, fixture_regen="different")


if __name__ == "__main__":
    unittest.main()
