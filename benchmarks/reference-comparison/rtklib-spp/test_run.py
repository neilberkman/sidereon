#!/usr/bin/env python3
"""Unit tests for the rtklib-spp benchmark driver."""

import importlib.util
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROW_DIR = Path(__file__).resolve().parent
ROOT = ROW_DIR.parent.parent.parent
COMMON = ROW_DIR.parent / "common"
sys.path.insert(0, str(COMMON))
import bench  # noqa: E402


def load_run_module():
    spec = importlib.util.spec_from_file_location("rtklib_spp_run", ROW_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_mod = load_run_module()


def hex_bits(value):
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def next_ulp(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0] + 1
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def make_stub_binary(path, dump_lines_by_mode, is_sidereon=False):
    script = f"""#!/usr/bin/env python3
import json, sys
lines = {dump_lines_by_mode!r}
mode = sys.argv[1]
if mode == "warm":
    kind = sys.argv[3] if {is_sidereon!r} else sys.argv[2]
    print(json.dumps({{"name": kind, "calls_per_sample": 1, "warmup": 1, "samples_ns": [100, 110, 120]}}))
elif mode == "cold":
    pass
elif mode == "dump":
    estimator = sys.argv[2] if {is_sidereon!r} else "ref"
    out_path = sys.argv[5] if {is_sidereon!r} else sys.argv[4]
    with open(out_path, "w", encoding="ascii") as handle:
        handle.write(lines[estimator])
else:
    sys.exit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class RtklibSppTest(unittest.TestCase):
    def test_compare_exact_and_failure_cases(self):
        x, y, z, clk = 3582105.25, 532589.5, 5232754.75, 1.25e-6
        row = (1, [struct.unpack("<Q", struct.pack("<d", v))[0] for v in (x, y, z, clk)], "G01,G02,G03,G04")
        ref = {"2020-06-25T00:00:00.0000000": row}

        exact = run_mod.compare(ref, dict(ref))
        self.assertTrue(exact["bit_exact"])
        self.assertEqual(exact["max_position_diff_3d_m"], 0.0)
        self.assertEqual(exact["max_abs_diff_clock_s"], 0.0)

        # 1 ULP in x fails bit_exact.
        bad_pos = {
            "2020-06-25T00:00:00.0000000": (
                1,
                [row[1][0] + 1, row[1][1], row[1][2], row[1][3]],
                row[2],
            )
        }
        diff_pos = run_mod.compare(ref, bad_pos)
        self.assertFalse(diff_pos["bit_exact"])
        self.assertEqual(diff_pos["bit_equal_position"], 0)
        self.assertEqual(diff_pos["bit_equal_clock"], 1)
        self.assertGreater(diff_pos["max_abs_diff_x_m"], 0.0)
        self.assertEqual(diff_pos["max_position_diff_3d_m"], diff_pos["max_abs_diff_x_m"])

        # 1 ULP in clock fails bit_exact.
        bad_clk = {
            "2020-06-25T00:00:00.0000000": (
                1,
                [row[1][0], row[1][1], row[1][2], row[1][3] + 1],
                row[2],
            )
        }
        diff_clk = run_mod.compare(ref, bad_clk)
        self.assertFalse(diff_clk["bit_exact"])
        self.assertEqual(diff_clk["bit_equal_position"], 1)
        self.assertEqual(diff_clk["bit_equal_clock"], 0)
        self.assertGreater(diff_clk["max_abs_diff_clock_s"], 0.0)

        # Satellite list mismatch fails bit_exact.
        bad_sats = {"2020-06-25T00:00:00.0000000": (1, list(row[1]), "G01,G02,G03,G05")}
        self.assertFalse(run_mod.compare(ref, bad_sats)["bit_exact"])

        # Solved by one only fails bit_exact.
        unsolved = {"2020-06-25T00:00:00.0000000": (0, [0, 0, 0, 0], "-")}
        self.assertFalse(run_mod.compare(ref, unsolved)["bit_exact"])

        # Missing epoch fails bit_exact.
        self.assertFalse(run_mod.compare(ref, {})["bit_exact"])

        # Empty dumps must not pass vacuously.
        self.assertFalse(run_mod.compare({}, {})["bit_exact"])

    def test_agreement_only_and_measure_preserve_all_keys(self):
        x, y, z, clk = 3582105.25, 532589.5, 5232754.75, 1.25e-6
        line_exact = (
            f"2020-06-25T00:00:00.0000000 1 "
            f"{hex_bits(x)} {hex_bits(y)} {hex_bits(z)} {hex_bits(clk)} G01,G02,G03,G04\n"
        )
        line_stock = (
            f"2020-06-25T00:00:00.0000000 1 "
            f"{hex_bits(next_ulp(x))} {hex_bits(y)} {hex_bits(z)} {hex_bits(clk)} G01,G02,G03,G04\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_bin = tmp_path / "ref"
            stock_bin = tmp_path / "stock"
            sid_bin = tmp_path / "sid"
            make_stub_binary(ref_bin, {"ref": line_exact}, is_sidereon=False)
            make_stub_binary(stock_bin, {"ref": line_stock}, is_sidereon=False)
            make_stub_binary(sid_bin, {"default": line_exact, "rtklib": line_exact}, is_sidereon=True)

            build_json = tmp_path / "build.json"
            build_json.write_text(
                json.dumps({"commit": "75a2e562", "url": "u", "compiler": "gcc", "builds": {}}),
                encoding="utf-8",
            )
            results_path = tmp_path / "results.json"
            base_argv = [
                "--rtklib-reference", str(ref_bin),
                "--rtklib-stock", str(stock_bin),
                "--sidereon", str(sid_bin),
                "--build", str(build_json),
                "--work", str(tmp_path / "work"),
                "--root", str(ROOT),
                "--sidereon-commit", "deadbeef1234",
                "--output", str(results_path),
            ]

            with mock.patch.object(bench, "pinned", side_effect=lambda cmd: [str(c) for c in cmd]):
                # Agreement-only produces complete results.json with empty timings.
                run_mod.main(["--mode", "agreement", *base_argv])
                doc = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(doc["row"], "rtklib-spp")
                self.assertEqual(doc["timings"], [])
                self.assertEqual(doc["agreement"]["status"], "pass")
                self.assertTrue(
                    doc["agreement"]["results"]["esbc"][
                        "sidereon-default-solve_vs_rtklib-demo5-reference-arithmetic"
                    ]["bit_exact"]
                )
                self.assertFalse(
                    doc["agreement"]["results"]["esbc"][
                        "rtklib-demo5-stock_vs_rtklib-demo5-reference-arithmetic"
                    ]["bit_exact"]
                )

                # Add a sentinel key to verify --mode measure drops nothing.
                doc["sentinel_key"] = "must-stay"
                bench.write_results(results_path, doc)
                keys_before = set(doc.keys())
                agreement_before = doc["agreement"]
                inputs_before = doc["inputs"]

                with (
                    mock.patch.object(bench, "loadavg", return_value=[0.1, 0.1, 0.1]),
                    mock.patch.object(run_mod, "COLD_REPETITIONS", 2),
                ):
                    run_mod.main(["--mode", "measure", *base_argv])

                measured = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertTrue(keys_before.issubset(measured.keys()))
                self.assertEqual(measured["sentinel_key"], "must-stay")
                self.assertEqual(measured["agreement"], agreement_before)
                self.assertEqual(measured["inputs"], inputs_before)
                # 2 stations * 4 implementations * (epoch + batch + cold) = 24 records
                self.assertEqual(len(measured["timings"]), 24)

                # Failing default solve causes exit 1 in agreement mode.
                make_stub_binary(
                    sid_bin,
                    {"default": line_stock, "rtklib": line_exact},
                    is_sidereon=True,
                )
                with self.assertRaises(SystemExit) as ctx:
                    run_mod.main(["--mode", "agreement", *base_argv])
                self.assertEqual(ctx.exception.code, 1)
                failed = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(failed["agreement"]["status"], "fail")

    def test_run_sh_cli_and_syntax(self):
        script = ROW_DIR / "run.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)], check=False).returncode, 0)
        self.assertEqual(
            subprocess.run(["bash", str(script), "--help"], capture_output=True, check=False).returncode,
            0,
        )
        self.assertEqual(
            subprocess.run(["bash", str(script), "--bad-flag"], capture_output=True, check=False).returncode,
            2,
        )
        self.assertEqual(
            subprocess.run(
                ["bash", str(script), "--measure", "--all"], capture_output=True, check=False
            ).returncode,
            2,
        )


if __name__ == "__main__":
    unittest.main()
