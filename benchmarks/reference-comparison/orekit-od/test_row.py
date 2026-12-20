"""Tests for the orekit-od row harness and committed agreement results."""

import errno
import json
import os
import runpy
import stat
import subprocess
import sys
import tempfile
import threading
import time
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


class OrekitOdRowTests(unittest.TestCase):
    def test_committed_results_460_agreement(self):
        results = json.loads((ROW_DIR / "results.json").read_text())
        self.assertEqual(results["row"], "orekit-od")
        self.assertEqual(results["sidereon"]["version"], "4.6.0")
        self.assertRegex(results["sidereon"]["commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(results["reference"]["library"], "Orekit")
        self.assertEqual(results["reference"]["version"], "13.1.10")
        self.assertEqual(results["reference"]["hipparchus"], "4.0.3")
        satellites = results["inputs"]["gps_satellites"]
        self.assertEqual(len(satellites), 31)
        self.assertIn("G03", satellites)

        by_name = {case["name"]: case for case in results["cases"]}
        self.assertEqual(set(by_name.keys()), {"g03-analytic", "g03-de440", "gps-analytic", "gps-de440"})
        expected_fields = {
            "position_km",
            "velocity_km_s",
            "covariance",
            "iterations",
            "seed_rms_3d_m",
            "rtn_rms_m",
            "rtn_rms_3d_m",
        }
        for name, expected_values in [
            ("g03-analytic", 48),
            ("g03-de440", 48),
            ("gps-analytic", 1488),
            ("gps-de440", 1488),
        ]:
            case = by_name[name]
            self.assertEqual(case["timings"], {})
            agreement = case["agreement"]["orekit"]
            self.assertTrue(agreement["bit_identical"])
            self.assertEqual(agreement["values"], expected_values)
            self.assertNotIn("failed", agreement)
            self.assertEqual(set(agreement["fields"].keys()), expected_fields)
            for stats in agreement["fields"].values():
                self.assertEqual(stats["differing_values"], 0)
                self.assertEqual(stats["max_ulp"], 0)

    def test_run_sh_help_and_unknown_arg(self):
        help_res = subprocess.run([str(ROW_DIR / "run.sh"), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0)
        bad_res = subprocess.run([str(ROW_DIR / "run.sh"), "--bogus"], capture_output=True, text=True)
        self.assertEqual(bad_res.returncode, 2)

    def _run_bench(self, work, out_path, mode_env, orekit_rms_hex="3ff0000000000000"):
        bin_dir = work / "bin"
        bin_dir.mkdir(exist_ok=True)
        sid = bin_dir / "sidereon"
        write_executable(
            sid,
            "#!/bin/sh\n"
            "set -eu\n"
            "reps=\"$(eval printf '%s' \\${$(( $# - 1 ))})\"\n"
            "out=\"$(eval printf '%s' \\${$#})\"\n"
            "awk -v n=\"$reps\" 'BEGIN { for (i = 0; i < n; i++) print 10000 + i }'\n"
            "if [ \"$out\" != \"-\" ]; then\n"
            "  printf 'position_km 3ff0000000000000 0 0\\nrtn_rms_3d_m 3ff0000000000000\\n' > \"$out\"\n"
            "fi\n",
        )
        fake_java = bin_dir / "java"
        write_executable(
            fake_java,
            "#!/bin/sh\n"
            "set -eu\n"
            "reps=\"$(eval printf '%s' \\${$(( $# - 1 ))})\"\n"
            "out=\"$(eval printf '%s' \\${$#})\"\n"
            "awk -v n=\"$reps\" 'BEGIN { for (i = 0; i < n; i++) print (40000 + i), (5000 + i) }'\n"
            "if [ \"$out\" != \"-\" ]; then\n"
            f"  printf 'position_km 3ff0000000000000 0 0\\nrtn_rms_3d_m {orekit_rms_hex}\\n' > \"$out\"\n"
            "fi\n",
        )
        inputs = work / "inputs.txt"
        inputs.write_text("satellites G01 G03\neop 59024 0 0 0 0 0 0 0 0\n")
        argv = [
            str(ROW_DIR / "bench.py"),
            "--work", str(work),
            "--sidereon", str(sid),
            "--classpath", str(work),
            "--orekit-data", str(work),
            "--sp3", str(work / "stub.sp3"),
            "--inputs", str(inputs),
            "--de440", str(work / "lnxp1990.440"),
            "--series-math", str(work / "libseries_math.so"),
            "--series-math-build", "libm 0.2.16",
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

    def test_measure_mode_populates_timings_and_derived_columns_without_dropping_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            out_path = work / "results.json"
            self._run_bench(work, out_path, {"BENCH_AGREEMENT_ONLY": "1"})
            agreement_doc = json.loads(out_path.read_text())
            for case in agreement_doc["cases"]:
                self.assertEqual(case["timings"], {})
                self.assertTrue(case["agreement"]["orekit"]["bit_identical"])

            self._run_bench(work, out_path, {"BENCH_AGREEMENT_ONLY": "0"})
            measured_doc = json.loads(out_path.read_text())
            assert_keys_preserved(self, agreement_doc, measured_doc)
            self.assertRegex(measured_doc["sidereon"]["commit"], r"^[0-9a-f]{40}$")
            for case in measured_doc["cases"]:
                self.assertEqual(set(case["timings"].keys()), {"sidereon", "orekit"})
                orekit_warm = case["timings"]["orekit"]["warm"]
                self.assertIn("call", orekit_warm)
                self.assertIn("residual_pass", orekit_warm)
                self.assertEqual(orekit_warm["call_without_residual_pass"]["min_ns"], 35000)
                self.assertIn("median_ns", case["timings"]["orekit"]["cold"]["process"])
                self.assertIn("median_ns", case["timings"]["sidereon"]["warm"]["call"])

    def test_bit_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaises(SystemExit):
                self._run_bench(
                    work,
                    work / "results.json",
                    {"BENCH_AGREEMENT_ONLY": "1"},
                    orekit_rms_hex="3ff0000000000001",
                )

    def test_orbit_fit_bench_reads_sp3_in_single_pass_matching_oracle(self):
        orekit_cp = os.environ.get("OREKIT_CP")
        orekit_data = os.environ.get("OREKIT_DATA")
        if not orekit_cp or not orekit_data:
            self.skipTest("OREKIT_CP and OREKIT_DATA are required")

        repo_root = ROW_DIR.parents[2]
        oracle = repo_root / "crates/sidereon-core/fixtures-generators/orekit_orbit_parameter_oracle/OrbitParameterOracle.java"
        real_sp3 = repo_root / "crates/sidereon-core/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            classes = work / "classes"
            classes.mkdir()
            checker = work / "Sp3ReaderCheck.java"
            checker.write_text(
                "package org.orekit.frames;\n"
                "import java.io.File;\n"
                "import java.util.List;\n"
                "import java.util.Map;\n"
                "import org.orekit.data.DataContext;\n"
                "import org.orekit.data.DirectoryCrawler;\n"
                "import org.orekit.time.TimeScale;\n"
                "import org.orekit.time.TimeScalesFactory;\n"
                "public final class Sp3ReaderCheck {\n"
                "    public static void main(String[] args) throws Exception {\n"
                "        DataContext.getDefault().getDataProvidersManager()\n"
                "            .addProvider(new DirectoryCrawler(new File(args[0])));\n"
                "        TimeScale gps = TimeScalesFactory.getGPS();\n"
                "        Map<String, List<OrbitParameterOracle.Sample>> actual = OrbitFitBench.readGpsSp3(args[1], gps);\n"
                "        if (actual.size() != 31) {\n"
                "            throw new AssertionError(\"expected 31 GPS satellites, got \" + actual.size());\n"
                "        }\n"
                "        for (Map.Entry<String, List<OrbitParameterOracle.Sample>> e : actual.entrySet()) {\n"
                "            List<OrbitParameterOracle.Sample> expected = OrbitParameterOracle.readSp3(args[1], e.getKey(), gps);\n"
                "            List<OrbitParameterOracle.Sample> got = e.getValue();\n"
                "            if (expected.size() != got.size()) {\n"
                "                throw new AssertionError(e.getKey() + \" count mismatch\");\n"
                "            }\n"
                "            for (int i = 0; i < expected.size(); i++) {\n"
                "                OrbitParameterOracle.Sample a = expected.get(i);\n"
                "                OrbitParameterOracle.Sample b = got.get(i);\n"
                "                if (!a.date.equals(b.date)\n"
                "                        || Double.doubleToRawLongBits(a.itrf.getX()) != Double.doubleToRawLongBits(b.itrf.getX())\n"
                "                        || Double.doubleToRawLongBits(a.itrf.getY()) != Double.doubleToRawLongBits(b.itrf.getY())\n"
                "                        || Double.doubleToRawLongBits(a.itrf.getZ()) != Double.doubleToRawLongBits(b.itrf.getZ())) {\n"
                "                    throw new AssertionError(e.getKey() + \" sample \" + i + \" mismatch\");\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "}\n"
            )
            subprocess.run(
                [
                    "javac", "-nowarn", "-d", str(classes), "-cp", orekit_cp,
                    str(COMMON_DIR / "Harness.java"),
                    str(oracle),
                    str(ROW_DIR / "OrbitFitBench.java"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            classpath = f"{classes}:{orekit_cp}"

            # Feed a synthetic SP3 through a one-shot FIFO unlinked upon first open:
            # any second open of the SP3 path fails immediately with FileNotFoundException.
            fifo = work / "sp3.fifo"
            os.mkfifo(fifo)
            sp3_payload = (
                "*  2020  6 25  0  0  0.00000000\n"
                "PG03 -15000.000000  12000.000000  18000.000000      0.000000\n"
                "PG01  20000.000000  -5000.000000  16000.000000      0.000000\n"
                "*  2020  6 25  0  5  0.00000000\n"
                "PG03      0.000000      0.000000      0.000000      0.000000\n"
                "PG01  19500.000000  -5500.000000  16500.000000      0.000000\n"
            ).encode()
            inputs = work / "inputs.txt"
            proc = subprocess.Popen(
                [
                    "java", "-XX:ActiveProcessorCount=1", "-cp", classpath,
                    "org.orekit.frames.OrbitFitBench", "prepare",
                    orekit_data, str(fifo), str(inputs),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            writer_error = []

            def feed_once():
                try:
                    while proc.poll() is None:
                        try:
                            fd = os.open(str(fifo), os.O_WRONLY | os.O_NONBLOCK)
                        except OSError as exc:
                            if exc.errno == errno.ENXIO:
                                time.sleep(0.005)
                                continue
                            raise
                        try:
                            os.unlink(fifo)
                            os.set_blocking(fd, True)
                            os.write(fd, sp3_payload)
                        finally:
                            os.close(fd)
                        return
                except Exception as exc:  # pragma: no cover
                    writer_error.append(exc)

            writer = threading.Thread(target=feed_once)
            writer.start()
            _, stderr = proc.communicate(timeout=60)
            writer.join(timeout=5)
            self.assertEqual(writer_error, [])
            self.assertEqual(proc.returncode, 0, stderr)
            lines = inputs.read_text().splitlines()
            self.assertEqual(lines[0], "satellites G01 G03")
            self.assertTrue(any(line.startswith("eop ") for line in lines[1:]))

            # Verify bit-identical parsing against OrbitParameterOracle.readSp3 on the real SP3.
            subprocess.run(
                ["javac", "-nowarn", "-d", str(classes), "-cp", classpath, str(checker)],
                check=True,
                capture_output=True,
                text=True,
            )
            check_res = subprocess.run(
                [
                    "java", "-XX:ActiveProcessorCount=1", "-cp", classpath,
                    "org.orekit.frames.Sp3ReaderCheck", orekit_data, str(real_sp3),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(check_res.returncode, 0, check_res.stderr)


if __name__ == "__main__":
    unittest.main()
