#!/usr/bin/env python3
"""Unit tests for the rtklib-rinex-read benchmark driver."""

import importlib.util
import json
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
    spec = importlib.util.spec_from_file_location("rtklib_rinex_read_run", ROW_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_mod = load_run_module()


def hex64(value):
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def hex32(value):
    return f"{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"


def make_stub_binary(path, obs_dump, nav_dump):
    script = f"""#!/usr/bin/env python3
import json, sys
mode = sys.argv[1]
if mode == "warm":
    what = sys.argv[2]
    print(json.dumps({{"name": what, "calls_per_sample": 1, "warmup": 1, "samples_ns": [200, 210, 220]}}))
elif mode == "cold":
    pass
elif mode == "dump":
    what, _in_path, out_path = sys.argv[2], sys.argv[3], sys.argv[4]
    text = {obs_dump!r} if what == "obs" else {nav_dump!r}
    with open(out_path, "w", encoding="ascii") as handle:
        handle.write(text)
else:
    sys.exit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class RtklibRinexReadTest(unittest.TestCase):
    def test_compare_obs_exact_and_edge_cases(self):
        p, l, d, s = 21234567.891, 111222333.456, -1234.5, 45.25
        epoch = "2020-06-25T00:00:00.0000000"
        rtklib_line = f"{epoch} G01 0 1C {hex64(p)} {hex64(l)} {hex32(d)} {hex32(s)} 1\n"
        sidereon_lines = (
            f"{epoch} G01 C1C {hex64(p)} - -\n"
            f"{epoch} G01 L1C {hex64(l)} 5 7\n"  # low 2 bits of 5 == 1
            f"{epoch} G01 D1C {hex64(d)} - -\n"
            f"{epoch} G01 S1C {hex64(s)} - -\n"
            f"{epoch} G01 C9X {hex64(1.0)} - -\n"  # unkept signal
            f"{epoch} G01 C1C {hex64(0.0)} - -\n"  # literal zero
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rtk_path = tmp_path / "rtk.txt"
            sid_path = tmp_path / "sid.txt"
            rtk_path.write_text(rtklib_line, encoding="ascii")
            sid_path.write_text(sidereon_lines, encoding="ascii")

            exact = run_mod.compare_obs(rtk_path, sid_path)
            self.assertTrue(exact["bit_exact_on_compared_values"])
            self.assertEqual(exact["values_compared"], 4)
            self.assertEqual(exact["values_bit_equal"], 4)
            self.assertEqual(exact["values_rtklib_does_not_keep"], {"G C9X": 1})
            self.assertEqual(exact["zero_values_rtklib_does_not_store"], {"G C1C": 1})
            self.assertEqual(exact["per_kind"]["loss_of_lock"]["equal"], 1)

            # 1-ULP pseudorange change fails.
            bad_p = f"{struct.unpack('<Q', struct.pack('<d', p))[0] + 1:016x}"
            sid_path.write_text(sidereon_lines.replace(hex64(p), bad_p), encoding="ascii")
            diff = run_mod.compare_obs(rtk_path, sid_path)
            self.assertFalse(diff["bit_exact_on_compared_values"])
            self.assertGreater(diff["per_kind"]["pseudorange"]["max_abs_diff"], 0.0)

            # LLI low-2-bit mismatch fails.
            sid_path.write_text(sidereon_lines.replace(" 5 7", " 2 7"), encoding="ascii")
            bad_lli = run_mod.compare_obs(rtk_path, sid_path)
            self.assertFalse(bad_lli["bit_exact_on_compared_values"])
            self.assertEqual(bad_lli["per_kind"]["loss_of_lock"]["equal"], 0)

            # RTKLIB-only value fails.
            sid_path.write_text(
                f"{epoch} G01 C1C {hex64(p)} - -\n"
                f"{epoch} G01 L1C {hex64(l)} 1 7\n"
                f"{epoch} G01 D1C {hex64(d)} - -\n",
                encoding="ascii",
            )
            missing_s = run_mod.compare_obs(rtk_path, sid_path)
            self.assertFalse(missing_s["bit_exact_on_compared_values"])
            self.assertEqual(missing_s["rtklib_values_without_sidereon_value"], 1)

            # Ambiguous RTKLIB slot (two codes in same slot) fails.
            rtk_path.write_text(
                rtklib_line
                + f"2020-06-25T00:00:30.0000000 G01 0 1W {hex64(p)} {hex64(l)} {hex32(d)} {hex32(s)} 1\n",
                encoding="ascii",
            )
            sid_path.write_text(sidereon_lines, encoding="ascii")
            ambiguous = run_mod.compare_obs(rtk_path, sid_path)
            self.assertFalse(ambiguous["bit_exact_on_compared_values"])
            self.assertEqual(len(ambiguous["rtklib_slots_with_more_than_one_code"]), 1)

            # Empty dumps must not pass vacuously.
            rtk_path.write_text("", encoding="ascii")
            sid_path.write_text("", encoding="ascii")
            self.assertFalse(run_mod.compare_obs(rtk_path, sid_path)["bit_exact_on_compared_values"])

    def test_agreement_only_and_measure_preserve_all_keys(self):
        p, l, d, s = 21234567.891, 111222333.456, -1234.5, 45.25
        epoch = "2020-06-25T00:00:00.0000000"
        rtk_obs = f"{epoch} G01 0 1C {hex64(p)} {hex64(l)} {hex32(d)} {hex32(s)} 0\n"
        sid_obs = (
            f"{epoch} G01 C1C {hex64(p)} - -\n"
            f"{epoch} G01 L1C {hex64(l)} 0 7\n"
            f"{epoch} G01 D1C {hex64(d)} - -\n"
            f"{epoch} G01 S1C {hex64(s)} - -\n"
        )
        nav_ok = "G 10\nR 5\n"
        nav_bad = "G 9\nR 5\n"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_bin = tmp_path / "ref"
            stock_bin = tmp_path / "stock"
            sid_bin = tmp_path / "sid"
            make_stub_binary(ref_bin, rtk_obs, nav_ok)
            make_stub_binary(stock_bin, rtk_obs, nav_ok)
            make_stub_binary(sid_bin, sid_obs, nav_ok)

            build_json = tmp_path / "build.json"
            build_json.write_text(
                json.dumps({"commit": "75a2e562", "url": "u", "compiler": "gcc", "builds": {}}),
                encoding="utf-8",
            )
            inputs_json = tmp_path / "inputs.json"
            inputs_json.write_text(
                json.dumps({"observation": {"path": "obs.rnx"}, "navigation": {"path": "nav.rnx"}}),
                encoding="utf-8",
            )
            obs_file = tmp_path / "obs.rnx"
            nav_file = tmp_path / "nav.rnx"
            obs_file.write_text("obs\n", encoding="ascii")
            nav_file.write_text("nav\n", encoding="ascii")
            results_path = tmp_path / "results.json"

            base_argv = [
                "--rtklib-reference", str(ref_bin),
                "--rtklib-stock", str(stock_bin),
                "--sidereon", str(sid_bin),
                "--build", str(build_json),
                "--inputs", str(inputs_json),
                "--obs", str(obs_file),
                "--nav", str(nav_file),
                "--work", str(tmp_path / "work"),
                "--root", str(ROOT),
                "--sidereon-commit", "deadbeef1234",
                "--output", str(results_path),
            ]

            with mock.patch.object(bench, "pinned", side_effect=lambda cmd: [str(c) for c in cmd]):
                run_mod.main(["--mode", "agreement", *base_argv])
                doc = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(doc["row"], "rtklib-rinex-read")
                self.assertEqual(doc["timings"], [])
                self.assertEqual(doc["agreement"]["status"], "pass")
                self.assertTrue(doc["agreement"]["nav_24h_counts_match"])

                doc["sentinel_key"] = 99
                bench.write_results(results_path, doc)
                keys_before = set(doc.keys())
                agreement_before = doc["agreement"]
                inputs_before = doc["inputs"]

                with (
                    mock.patch.object(bench, "loadavg", return_value=[0.1, 0.1, 0.1]),
                    mock.patch.dict(
                        run_mod.COLD_REPETITIONS,
                        {"obs_24h": 2, "obs_1h": 2, "nav_24h": 2, "nav_store_24h": 2},
                    ),
                ):
                    run_mod.main(["--mode", "measure", *base_argv])

                measured = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertTrue(keys_before.issubset(measured.keys()))
                self.assertEqual(measured["sentinel_key"], 99)
                self.assertEqual(measured["agreement"], agreement_before)
                self.assertEqual(measured["inputs"], inputs_before)
                # 4 measurements * 3 implementations * (warm + cold) = 24 records
                self.assertEqual(len(measured["timings"]), 24)

                # Nav count mismatch, undecoded blocks, or non-ephemeris entries fail
                # agreement mode and still write results.json.
                for bad_nav in (
                    nav_bad,
                    nav_ok + "undecoded 1\n",
                    nav_ok + "other 1\n",
                ):
                    make_stub_binary(sid_bin, sid_obs, bad_nav)
                    with self.assertRaises(SystemExit) as ctx:
                        run_mod.main(["--mode", "agreement", *base_argv])
                    self.assertEqual(ctx.exception.code, 1)
                    failed = json.loads(results_path.read_text(encoding="utf-8"))
                    self.assertEqual(failed["agreement"]["status"], "fail")
                    self.assertFalse(failed["agreement"]["nav_24h_counts_match"])

                # Even if both dumps report undecoded/other entries, nav_24h_counts_match fails.
                both_undecoded = nav_ok + "undecoded 1\n"
                make_stub_binary(ref_bin, rtk_obs, both_undecoded)
                make_stub_binary(sid_bin, sid_obs, both_undecoded)
                with self.assertRaises(SystemExit) as ctx:
                    run_mod.main(["--mode", "agreement", *base_argv])
                self.assertEqual(ctx.exception.code, 1)
                failed = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(failed["agreement"]["status"], "fail")
                self.assertFalse(failed["agreement"]["nav_24h_counts_match"])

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


if __name__ == "__main__":
    unittest.main()
