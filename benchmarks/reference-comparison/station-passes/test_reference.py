"""Status, provenance, empty-timings, and 30-minute reference cutoff tests
for the station-passes row driver.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TMP = tempfile.TemporaryDirectory()
ENV = {
    "ROW_WORK": TMP.name,
    "STOCK_PYTHON": sys.executable,
    "PINNED_PYTHON": sys.executable,
    "HARNESS_BIN": TMP.name,
    "PINNED_SGP4_SITE": TMP.name,
    "PORTABLE_MATH_SHIM": "unused",
    "SIDEREON_COMMIT": "test",
    "CATALOG_SNAPSHOT": "unused",
    "BENCH_TIMINGS": "0",
}
with mock.patch.dict(os.environ, ENV):
    import row  # noqa: E402
import driver  # noqa: E402
import python_side  # noqa: E402

VERIFIED = {"reference": {"flexiblas_backend": "NETLIB"}}
UNVERIFIED = {"reference_check_failed": "RuntimeError: NumPy must load Netlib"}
MASK_BITS = python_side.to_bits(10.0)


def sample_pass(st: int = 0, sat: int = 0, max_el: float = 45.0,
                aos_frac: float = 0.1) -> list:
    w = python_side.to_bits(2460684.0)
    return [
        st, sat,
        w, python_side.to_bits(aos_frac), False,
        w, python_side.to_bits(aos_frac + 0.003), False,
        w, python_side.to_bits(aos_frac + 0.006), False,
        python_side.to_bits(max_el),
        python_side.to_bits(10.0), python_side.to_bits(120.0), python_side.to_bits(1800.0),
        python_side.to_bits(max_el), python_side.to_bits(180.0), python_side.to_bits(700.0),
        python_side.to_bits(10.0), python_side.to_bits(240.0), python_side.to_bits(1800.0),
    ]


def fake_sides(ref_env: dict, *, stock_per_pair_s: float = 0.003,
               pinned_per_pair_s: float = 0.020,
               rust_max_el: float = 45.0, ref_max_el: float = 45.0,
               stock_max_el: float | None = None,
               timed_match: bool = True):
    actions = ("prepare-candidates", "outcomes", "select", "probe", "outputs")
    skyfield_el = ref_max_el if stock_max_el is None else stock_max_el

    def run(cmd, env=None, unset_env=()):
        at = next(i for i, part in enumerate(cmd) if part in actions)
        side, action, workdir = cmd[at - 1], cmd[at], Path(cmd[at + 1])
        inputs = workdir / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        if action == "prepare-candidates":
            stations = python_side.load_stations_spec()["stations"]
            (inputs / "candidates.json").write_text(json.dumps({
                "start_unix_us": python_side.START_UNIX_US,
                "end_unix_us": python_side.END_UNIX_US,
                "mask_deg_bits": MASK_BITS,
                "stations": stations, "offset": 0, "satellites": [],
            }))
            (inputs / "passes_meta.json").write_text(json.dumps({
                "snapshot": "test.tle", "retrieval": {}, "sha256": "0" * 64,
                "bytes": 100, "records": 1000, "leo_candidates": 1000,
                "stations_source": "test", "stations_retrieved_utc": "2026-12-20",
                "stations": stations,
                "start_utc": python_side.START_UTC_ISO, "end_utc": python_side.END_UTC_ISO,
                "start_unix_us": python_side.START_UNIX_US, "end_unix_us": python_side.END_UNIX_US,
                "mask_deg": 10.0, "mask_deg_bits": MASK_BITS,
                "rule": "test", "excluded": {},
                "error_outcomes": {
                    "sides": list(python_side.OUTCOME_SIDES),
                    "checked_satellites": 1000, "target_satellites": 1000,
                    "outcomes": python_side.OUTCOMES, "rule": "test",
                    "disagreeing_sets": 0, "disagreements": [],
                },
            }))
            for n in (100, 1000):
                case = f"passes_20x{n}"
                (inputs / f"{case}.json").write_text(json.dumps({
                    "case": case, "stations": stations,
                    "satellites": [[f"SAT-{i}", "1", "2"] for i in range(n)],
                    "pairs": 20 * n,
                    "start_unix_us": python_side.START_UNIX_US,
                    "end_unix_us": python_side.END_UNIX_US,
                    "mask_deg": 10.0, "mask_deg_bits": MASK_BITS,
                }))
            return ""
        if action == "probe":
            case = cmd[at + 2]
            n = int(case.split("x")[1])
            per = pinned_per_pair_s if side == row.REFERENCE else stock_per_pair_s
            return json.dumps({
                "case": case, "side": side, "stations": 20, "satellites": n,
                "total_pairs": 20 * n, "sample_pairs": 100,
                "elapsed_s": per * 100, "per_pair_s": per,
            }) + "\n"
        assert action == "outputs", cmd
        out = workdir / "outputs" / side
        out.mkdir(parents=True, exist_ok=True)
        if side in ("rust", "rust-parallel"):
            for n in (100, 1000):
                case = f"passes_20x{n}"
                (out / f"{case}.json").write_text(json.dumps({
                    "case": case, "stations": 20, "satellites": n, "pairs": 20 * n,
                    "pass_count": 1, "elapsed_s": 0.01, "per_pair_s": 0.01 / (20 * n),
                    "passes": [sample_pass(max_el=rust_max_el)],
                }))
            return ""
        case = cmd[at + 2]
        n = int(case.split("x")[1])
        pairs = 20 * n
        per = pinned_per_pair_s if side == row.REFERENCE else stock_per_pair_s
        pass_el = ref_max_el if side == row.REFERENCE else skyfield_el
        doc = {
            "case": case, "stations": 20, "satellites": n, "pairs": pairs,
            "pass_count": 1, "open_at_end_raw_events": 0,
            "elapsed_s": per * pairs, "collect_and_altaz_elapsed_s": per * pairs,
            "per_pair_s": per, "passes": [sample_pass(max_el=pass_el)],
        }
        if side == "skyfield":
            doc["timed_call_matches_collect"] = {
                "checked_pairs": 100, "bit_identical": timed_match,
            }
        (out / f"{case}.json").write_text(json.dumps(doc))
        (out / "environment.json").write_text(json.dumps(ref_env if side == row.REFERENCE else {}))
        return ""

    return run


def run_driver(ref_env: dict, **kwargs) -> dict:
    with tempfile.TemporaryDirectory() as work:
        with mock.patch.dict(os.environ, {**ENV, "ROW_WORK": work}), \
                mock.patch.object(row, "WORK", Path(work)), \
                mock.patch.object(driver, "run", fake_sides(ref_env, **kwargs)), \
                mock.patch.object(driver, "host_info", lambda: {}):
            try:
                row.main()
            except SystemExit:
                pass
        return json.loads((Path(work) / "results.json").read_text())


class RowStatusTests(unittest.TestCase):
    def test_verified_ok_and_empty_timings(self):
        doc = run_driver(VERIFIED)
        self.assertEqual(doc["status"], "ok")
        self.assertEqual(doc["timings"], {})
        self.assertEqual(doc["agreement"]["reference_sizes"]["passes_20x100"]["status"], "run")
        self.assertEqual(doc["agreement"]["reference_sizes"]["passes_20x1000"]["status"], "run")

    def test_cutoff_marks_slow_size_not_run(self):
        doc = run_driver(VERIFIED, stock_per_pair_s=0.1, pinned_per_pair_s=0.1)
        self.assertEqual(doc["status"], "ok")
        self.assertEqual(doc["agreement"]["reference_sizes"]["passes_20x100"]["status"], "run")
        large = doc["agreement"]["reference_sizes"]["passes_20x1000"]
        self.assertEqual(large["status"], "not_run")
        self.assertEqual(large["pairs"], 20000)
        self.assertAlmostEqual(large["measured_time_per_pair_s"], 0.1)

    def test_unverified_reference_is_not_ok(self):
        doc = run_driver(UNVERIFIED)
        self.assertEqual(doc["status"], "reference_unverified")
        self.assertFalse(doc["agreement"]["passed"])

    def test_bit_mismatch_fails_row(self):
        doc = run_driver(VERIFIED, rust_max_el=45.0, ref_max_el=45.0001)
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])

    def test_timed_call_mismatch_fails_row(self):
        doc = run_driver(VERIFIED, timed_match=False)
        self.assertEqual(doc["status"], "agreement_failed")

    def test_bit_check_passes_rejects_identical_nan_bits(self):
        nan_pass = sample_pass(max_el=float("nan"))
        res = row.bit_check_passes([nan_pass], [list(nan_pass)])
        self.assertFalse(res["bit_identical"])
        self.assertFalse(res["all_finite"])
        self.assertEqual(res["non_finite_passes_a"], [0])
        self.assertEqual(res["non_finite_passes_b"], [0])

        nan_time_pass = sample_pass()
        nan_time_pass[row.IDX_AOS_F] = python_side.to_bits(float("nan"))
        res_time = row.bit_check_passes([nan_time_pass], [list(nan_time_pass)])
        self.assertFalse(res_time["bit_identical"])
        self.assertFalse(res_time["all_finite"])
        self.assertEqual(res_time["time_bit_mismatches"], [0])

    def test_pass_differences_does_not_mask_nan_as_zero(self):
        finite_pass = sample_pass(max_el=45.0)
        nan_look_pass = sample_pass(max_el=float("nan"))
        nan_look_pass[row.IDX_AOS_AZ] = python_side.to_bits(float("nan"))
        diff = row.pass_differences([nan_look_pass], [finite_pass])
        self.assertIsNone(diff["max_abs_diff"]["max_elevation_deg"])
        self.assertIsNone(diff["max_abs_diff"]["elevation_deg"])
        self.assertIsNone(diff["max_abs_diff"]["azimuth_deg"])
        self.assertFalse(diff["all_finite"])
        json.dumps(diff, allow_nan=False)

        nan_culm_pass = sample_pass(max_el=45.0)
        nan_culm_pass[row.IDX_CULM_F] = python_side.to_bits(float("nan"))
        diff_time = row.pass_differences([nan_culm_pass], [finite_pass])
        self.assertFalse(diff_time["all_finite"])
        self.assertEqual(diff_time["matched_passes"], 0)
        self.assertEqual(diff_time["unmatched_reference_passes"], 1)

    def test_identical_nan_outputs_fail_row(self):
        doc = run_driver(VERIFIED, rust_max_el=float("nan"), ref_max_el=float("nan"))
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])
        json.dumps(doc, allow_nan=False)

    def test_stock_skyfield_nan_fails_row(self):
        doc = run_driver(VERIFIED, rust_max_el=45.0, ref_max_el=45.0, stock_max_el=float("nan"))
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])
        json.dumps(doc, allow_nan=False)

    def test_all_sizes_over_limit_writes_results_json_and_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as work:
            with mock.patch.dict(os.environ, {**ENV, "ROW_WORK": work}), \
                    mock.patch.object(row, "WORK", Path(work)), \
                    mock.patch.object(
                        driver,
                        "run",
                        fake_sides(VERIFIED, stock_per_pair_s=1.0, pinned_per_pair_s=1.0),
                    ), \
                    mock.patch.object(driver, "host_info", lambda: {}):
                with self.assertRaises(SystemExit) as exited:
                    row.main()
            self.assertNotEqual(exited.exception.code, 0)
            results_path = Path(work) / "results.json"
            self.assertTrue(results_path.is_file())
            doc = json.loads(results_path.read_text())
        self.assertNotEqual(doc["status"], "ok")
        self.assertFalse(doc["agreement"]["passed"])
        self.assertFalse(doc["agreement"]["reference_verified"])
        for case, pairs in (("passes_20x100", 2000), ("passes_20x1000", 20000)):
            entry = doc["agreement"]["reference_sizes"][case]
            self.assertEqual(entry["status"], "not_run")
            self.assertEqual(entry["pairs"], pairs)
            self.assertAlmostEqual(entry["measured_time_per_pair_s"], 1.0)

    def test_timings_mode_populates_serial_and_parallel(self):
        def fake_warm(side, cmd, workdir, case, env=None, call=""):
            return {"case": case, "side": side, "call": call,
                    "per_call_ns": {"median": 1e6}, "samples_ns": [1e6]}

        def fake_cold(side, cmd, workdir, case, env=None, call="", runs=7):
            return {"case": case, "side": side, "call": call,
                    "wall_ns": {"median": 2e6}, "samples_ns": [2e6]}

        def fake_warm_par(side, cmd, workdir, case, env=None, call=""):
            return {"case": case, "side": side, "call": call, "all_cores": True,
                    "comparable_to_single_thread": False, "per_call_ns": {"median": 5e5}}

        def fake_cold_par(side, cmd, workdir, case, env=None, call="", runs=7):
            return {"case": case, "side": side, "call": call, "all_cores": True,
                    "comparable_to_single_thread": False, "wall_ns": {"median": 1e6}}

        with tempfile.TemporaryDirectory() as work:
            with mock.patch.dict(os.environ, {**ENV, "ROW_WORK": work, "BENCH_TIMINGS": "1"}), \
                    mock.patch.object(row, "WORK", Path(work)), \
                    mock.patch.object(driver, "run", fake_sides(VERIFIED)), \
                    mock.patch.object(driver, "host_info", lambda: {}), \
                    mock.patch.object(driver, "loadavg", lambda: [0.5, 0.5, 0.5]), \
                    mock.patch.object(driver, "warm", fake_warm), \
                    mock.patch.object(driver, "cold", fake_cold), \
                    mock.patch.object(driver, "warm_all_cores", fake_warm_par), \
                    mock.patch.object(driver, "cold_all_cores", fake_cold_par):
                try:
                    row.main()
                except SystemExit:
                    pass
            doc = json.loads((Path(work) / "results.json").read_text())
        self.assertEqual(doc["status"], "ok")
        timings = doc["timings"]
        self.assertEqual(timings["unit"], "ns")
        warm_pairs = {(e["case"], e["side"]) for e in timings["warm"]}
        self.assertEqual(warm_pairs, {
            ("passes_20x100", "rust"), ("passes_20x1000", "rust"),
            ("passes_20x100", "skyfield"), ("passes_20x1000", "skyfield"),
        })
        self.assertEqual(timings["not_run"], [])
        par_cases = [e["case"] for e in timings["parallel_all_cores"]["warm"]]
        self.assertEqual(par_cases, ["passes_20x100", "passes_20x1000"])
        self.assertTrue(all(not e["comparable_to_single_thread"]
                            for e in timings["parallel_all_cores"]["warm"]))


if __name__ == "__main__":
    unittest.main()
