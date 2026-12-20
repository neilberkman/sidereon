#!/usr/bin/env python3
"""Unit tests for the rtklib-ephemeris benchmark driver."""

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
    spec = importlib.util.spec_from_file_location("rtklib_ephemeris_run", ROW_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_mod = load_run_module()


def hex64(value):
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def next_ulp(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0] + 1
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def make_stub_binary(path, dumps_by_product):
    script = f"""#!/usr/bin/env python3
import json, sys
mode = sys.argv[1]
if mode == "warm":
    kind = sys.argv[3]
    print(json.dumps({{"name": kind, "calls_per_sample": 1, "warmup": 1, "samples_ns": [300, 310, 320]}}))
elif mode == "cold":
    pass
elif mode == "dump":
    product, out_path = sys.argv[2], sys.argv[5]
    with open(out_path, "w", encoding="ascii") as handle:
        handle.write({dumps_by_product!r}[product])
else:
    sys.exit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class RtklibEphemerisTest(unittest.TestCase):
    def test_satellite_extractors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nav = tmp_path / "sample.rnx"
            nav.write_text(
                "header line\n"
                "G99 2020 06 25 should be ignored in header\n"
                "                                                            END OF HEADER\n"
                "G02 2020 06 25 00 00 00\n"
                "    continuation\n"
                "E01 2020 06 25 00 00 00\n"
                "G02 2020 06 25 02 00 00\n",
                encoding="ascii",
            )
            self.assertEqual(run_mod.satellites_in_nav(nav), ["E01", "G02"])

            sp3 = tmp_path / "sample.sp3"
            sp3.write_text(
                "*  2020  6 25  0  0  0.00000000\n"
                "PG03   1.0 2.0 3.0 4.0\n"
                "PR01   1.0 2.0 3.0 4.0\n"
                "VG03   1.0 2.0 3.0 4.0\n",
                encoding="ascii",
            )
            self.assertEqual(run_mod.satellites_in_sp3(sp3), ["G03", "R01"])

    def test_compare_broadcast_and_sp3(self):
        vals = [1.5e7, -2.0e7, 1.0e7, 1200.5, -2400.25, 3100.75, 1.2e-4, 3.4e-12]
        hex_vals = [hex64(v) for v in vals]
        zero_hex = hex64(0.0)
        ep = "2020-06-25T00:00:00"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_path = tmp_path / "ref.txt"
            cand_path = tmp_path / "cand.txt"

            # Broadcast: status 1 exact + status 2 (satexclude) matched with candidate status 0.
            ref_path.write_text(
                f"{ep} G01 1 {' '.join(hex_vals)}\n"
                f"{ep} G02 2 {' '.join(hex_vals)}\n",
                encoding="ascii",
            )
            cand_path.write_text(
                f"{ep} G01 1 {' '.join(hex_vals[:7])} -\n"
                f"{ep} G02 0 {' '.join([zero_hex] * 8)}\n",
                encoding="ascii",
            )
            bc = run_mod.compare("broadcast", ref_path, cand_path)
            self.assertTrue(bc["bit_exact"])
            self.assertTrue(bc["bit_exact_on_defined_fields"])
            self.assertEqual(bc["totals"]["placed_by_both"], 1)
            self.assertEqual(
                bc["totals"]["reference_state_rejected_by_rtklib_satexclude_and_not_placed_by_candidate"],
                1,
            )

            # SP3: status 3 (sentinel clock rate where t + 1 ms has no clock) allows
            # candidate `-` for clock_rate_s_s; status 1 with `- -` in both agrees no
            # clock at t; status 1 with genuine 0.0 clock rate matches 0.0.
            ref_path.write_text(
                f"{ep} G01 3 {' '.join(hex_vals)}\n"
                f"{ep} G02 1 {' '.join(hex_vals[:6])} - -\n"
                f"{ep} G03 1 {' '.join(hex_vals[:7])} {zero_hex}\n",
                encoding="ascii",
            )
            cand_path.write_text(
                f"{ep} G01 1 {' '.join(hex_vals[:7])} -\n"
                f"{ep} G02 1 {' '.join(hex_vals[:6])} - -\n"
                f"{ep} G03 1 {' '.join(hex_vals[:7])} {zero_hex}\n",
                encoding="ascii",
            )
            sp3 = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(sp3["bit_exact"])
            self.assertTrue(sp3["bit_exact_on_defined_fields"])
            self.assertEqual(
                sp3["totals"]["reference_sentinel_clock_rate_not_given_by_candidate"], 1
            )
            self.assertTrue(all(v == 0 for v in sp3["totals"]["value_only_in_reference"].values()))
            self.assertTrue(all(v == 0 for v in sp3["totals"]["value_only_in_candidate"].values()))
            self.assertEqual(sp3["examples"], [])

            # 1-ULP difference fails bit_exact_on_defined_fields.
            bad_x = hex64(next_ulp(vals[0]))
            cand_path.write_text(
                f"{ep} G01 1 {bad_x} {' '.join(hex_vals[1:7])} -\n"
                f"{ep} G02 1 {' '.join(hex_vals[:6])} - -\n"
                f"{ep} G03 1 {' '.join(hex_vals[:7])} {zero_hex}\n",
                encoding="ascii",
            )
            sp3_bad = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(sp3_bad["bit_exact_on_defined_fields"])
            self.assertEqual(sp3_bad["totals"]["bit_different"]["x_m"], 1)
            self.assertGreater(sp3_bad["per_system"]["G"]["max_abs_diff"]["x_m"], 0.0)

            # Reference-only placement fails (including status 3 in SP3).
            cand_path.write_text(
                f"{ep} G01 0 {' '.join([zero_hex] * 8)}\n"
                f"{ep} G02 1 {' '.join(hex_vals[:6])} - -\n"
                f"{ep} G03 1 {' '.join(hex_vals[:7])} {zero_hex}\n",
                encoding="ascii",
            )
            ref_only = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(ref_only["bit_exact_on_defined_fields"])
            self.assertEqual(ref_only["totals"]["placed_by_reference_only"], 1)

            # Empty dumps must not pass vacuously.
            ref_path.write_text("", encoding="ascii")
            cand_path.write_text("", encoding="ascii")
            self.assertFalse(
                run_mod.compare("sp3", ref_path, cand_path)["bit_exact_on_defined_fields"]
            )

    def test_compare_rejects_omitted_and_extra_fields(self):
        vals = [1.5e7, -2.0e7, 1.0e7, 1200.5, -2400.25, 3100.75, 1.2e-4, 3.4e-12]
        hex_vals = [hex64(v) for v in vals]
        zero_hex = hex64(0.0)
        ep = "2020-06-25T00:00:00"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_path = tmp_path / "ref.txt"
            cand_path = tmp_path / "cand.txt"

            # SP3 interior state (status 1): omitting clock_s, clock_rate_s_s, or any
            # coordinate/velocity must fail agreement.
            ref_path.write_text(f"{ep} G01 1 {' '.join(hex_vals)}\n", encoding="ascii")
            for idx, field in enumerate(run_mod.FIELDS):
                omitted = list(hex_vals)
                omitted[idx] = "-"
                cand_path.write_text(f"{ep} G01 1 {' '.join(omitted)}\n", encoding="ascii")
                res = run_mod.compare("sp3", ref_path, cand_path)
                self.assertFalse(res["bit_exact_on_defined_fields"], msg=f"sp3 omitted {field}")
                self.assertEqual(res["totals"]["value_only_in_reference"][field], 1)

            # SP3 status 1 with a genuine 0.0 clock rate: candidate `-` must fail.
            ref_path.write_text(
                f"{ep} G01 1 {' '.join(hex_vals[:7])} {zero_hex}\n", encoding="ascii"
            )
            cand_path.write_text(f"{ep} G01 1 {' '.join(hex_vals[:7])} -\n", encoding="ascii")
            zero_rate = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(zero_rate["bit_exact_on_defined_fields"])
            self.assertEqual(zero_rate["totals"]["value_only_in_reference"]["clock_rate_s_s"], 1)

            # SP3 status 3 (missing t + 1 ms clock): omitting clock_s still fails.
            ref_path.write_text(f"{ep} G01 3 {' '.join(hex_vals)}\n", encoding="ascii")
            cand_path.write_text(f"{ep} G01 1 {' '.join(hex_vals[:6])} - -\n", encoding="ascii")
            missing_clk = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(missing_clk["bit_exact_on_defined_fields"])
            self.assertEqual(missing_clk["totals"]["value_only_in_reference"]["clock_s"], 1)
            self.assertEqual(
                missing_clk["totals"]["reference_sentinel_clock_rate_not_given_by_candidate"], 1
            )

            # SP3 absent clock at t (`- -`): extra candidate clock value must fail.
            ref_path.write_text(f"{ep} G01 1 {' '.join(hex_vals[:6])} - -\n", encoding="ascii")
            cand_path.write_text(
                f"{ep} G01 1 {' '.join(hex_vals[:6])} {zero_hex} -\n", encoding="ascii"
            )
            extra_clk = run_mod.compare("sp3", ref_path, cand_path)
            self.assertFalse(extra_clk["bit_exact_on_defined_fields"])
            self.assertEqual(extra_clk["totals"]["value_only_in_candidate"]["clock_s"], 1)

            # Broadcast: omitting any compared field (including a 0.0 clock) must fail,
            # even if the reference status is 3 (SP3-only).
            bc_vals = hex_vals[:6] + [zero_hex, zero_hex]
            for status in (1, 3):
                ref_path.write_text(f"{ep} G01 {status} {' '.join(bc_vals)}\n", encoding="ascii")
                for idx, field in enumerate(run_mod.COMPARED["broadcast"]):
                    omitted = list(bc_vals)
                    omitted[idx] = "-"
                    cand_path.write_text(f"{ep} G01 1 {' '.join(omitted)}\n", encoding="ascii")
                    res = run_mod.compare("broadcast", ref_path, cand_path)
                    self.assertFalse(
                        res["bit_exact_on_defined_fields"],
                        msg=f"broadcast status {status} omitted {field}",
                    )
                    self.assertEqual(res["totals"]["value_only_in_reference"][field], 1)

    def test_agreement_fail_still_writes_and_measure_preserves_keys(self):
        vals = [1.5e7, -2.0e7, 1.0e7, 1200.5, -2400.25, 3100.75, 1.2e-4, 3.4e-12]
        hex_vals = [hex64(v) for v in vals]
        bad_vals = [hex64(next_ulp(vals[0]))] + hex_vals[1:]
        ep = "2020-06-25T00:00:00"
        ref_line = f"{ep} G01 1 {' '.join(hex_vals)}\n"
        bad_line = f"{ep} G01 1 {' '.join(bad_vals)}\n"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_bin = tmp_path / "ref"
            stock_bin = tmp_path / "stock"
            sid_bin = tmp_path / "sid"
            make_stub_binary(ref_bin, {"broadcast": ref_line, "sp3": ref_line})
            make_stub_binary(stock_bin, {"broadcast": ref_line, "sp3": ref_line})
            # Broadcast differs, SP3 matches: mirrors 4.6.0 failing row.
            make_stub_binary(sid_bin, {"broadcast": bad_line, "sp3": ref_line})

            build_json = tmp_path / "build.json"
            build_json.write_text(
                json.dumps({"commit": "75a2e562", "url": "u", "compiler": "gcc", "builds": {}}),
                encoding="utf-8",
            )
            inputs_json = tmp_path / "inputs.json"
            inputs_json.write_text(json.dumps({"navigation": {"path": "nav.rnx"}}), encoding="utf-8")
            nav_file = tmp_path / "nav.rnx"
            nav_file.write_text(
                "                                                            END OF HEADER\n"
                "G01 2020 06 25 00 00 00\n",
                encoding="ascii",
            )
            results_path = tmp_path / "results.json"
            base_argv = [
                "--rtklib-reference", str(ref_bin),
                "--rtklib-stock", str(stock_bin),
                "--sidereon", str(sid_bin),
                "--build", str(build_json),
                "--inputs", str(inputs_json),
                "--nav", str(nav_file),
                "--work", str(tmp_path / "work"),
                "--root", str(ROOT),
                "--sidereon-commit", "deadbeef1234",
                "--output", str(results_path),
            ]

            with mock.patch.object(bench, "pinned", side_effect=lambda cmd: [str(c) for c in cmd]):
                with self.assertRaises(SystemExit) as ctx:
                    run_mod.main(["--mode", "agreement", *base_argv])
                self.assertEqual(ctx.exception.code, 1)

                doc = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(doc["row"], "rtklib-ephemeris")
                self.assertEqual(doc["timings"], [])
                self.assertEqual(doc["agreement"]["status"], "fail")

                # Measure mode must succeed (exit 0) and preserve agreement + every key.
                doc["sentinel_key"] = "keep-me"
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
                self.assertEqual(measured["sentinel_key"], "keep-me")
                self.assertEqual(measured["agreement"], agreement_before)
                self.assertEqual(measured["inputs"], inputs_before)
                # 2 products * 3 implementations * (epoch + day + cold) = 18 records
                self.assertEqual(len(measured["timings"]), 18)

                # When both broadcast and SP3 agree, agreement mode exits 0.
                make_stub_binary(sid_bin, {"broadcast": ref_line, "sp3": ref_line})
                run_mod.main(["--mode", "agreement", *base_argv])
                passed = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(passed["agreement"]["status"], "pass")

                # When SP3 omits an interior clock_s or clock_rate_s_s, agreement mode exits 1.
                for omitted_line in (
                    f"{ep} G01 1 {' '.join(hex_vals[:6])} - {hex_vals[7]}\n",
                    f"{ep} G01 1 {' '.join(hex_vals[:7])} -\n",
                ):
                    make_stub_binary(sid_bin, {"broadcast": ref_line, "sp3": omitted_line})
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


if __name__ == "__main__":
    unittest.main()
