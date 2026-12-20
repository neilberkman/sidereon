"""Status, provenance, empty-timings, and 30-minute reference cutoff tests
for the catalog-screening row driver.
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
START = [python_side.to_bits(2460684.5), python_side.to_bits(0.0)]
END = [python_side.to_bits(2460685.5), python_side.to_bits(0.0)]
THRESH = python_side.to_bits(10.0)


def sample_hit(i: int = 0, j: int = 1, km: float = 5.0) -> dict:
    zero = python_side.to_bits(0.0)
    return {
        "primary_index": i,
        "primary_name": f"SAT-{i}",
        "secondary_index": j,
        "secondary_name": f"SAT-{j}",
        "jd": [python_side.to_bits(2460684.5), python_side.to_bits(0.5)],
        "seconds": python_side.to_bits(43200.0),
        "km": python_side.to_bits(km),
        "position": [python_side.to_bits(km), zero, zero],
        "velocity": [zero, python_side.to_bits(10.0), zero],
    }


def fake_sides(ref_env: dict, *, per_pair_s: float = 0.0025,
               rust_hit_km: float = 5.0, ref_hit_km: float = 5.0,
               stock_hit_km: float | None = None,
               timed_match: bool = True):
    actions = ("prepare-candidates", "outcomes", "select", "probe", "outputs")
    skyfield_km = ref_hit_km if stock_hit_km is None else stock_hit_km

    def run(cmd, env=None, unset_env=()):
        at = next(i for i, part in enumerate(cmd) if part in actions)
        side, action, workdir = cmd[at - 1], cmd[at], Path(cmd[at + 1])
        inputs = workdir / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        if action == "prepare-candidates":
            (inputs / "candidates.json").write_text(json.dumps({
                "start": START, "end": END, "threshold_km_bits": THRESH,
                "offset": 0, "satellites": [],
            }))
            (inputs / "catalog_meta.json").write_text(json.dumps({
                "snapshot": "test.tle", "retrieval": {}, "sha256": "0" * 64,
                "bytes": 100, "records": 1000, "leo_candidates": 1000,
                "start_utc": "2025-01-09T00:00:00Z", "end_utc": "2025-01-10T00:00:00Z",
                "start": START, "end": END, "threshold_km": 10.0,
                "threshold_km_bits": THRESH, "rule": "test", "excluded": {},
                "error_outcomes": {
                    "sides": list(python_side.OUTCOME_SIDES),
                    "checked_satellites": 1000, "target_satellites": 1000,
                    "outcomes": python_side.OUTCOMES, "rule": "test",
                    "disagreeing_sets": 0, "disagreements": [],
                },
            }))
            for n in (100, 300, 1000):
                (inputs / f"catalog_{n}.json").write_text(json.dumps({
                    "case": f"catalog_{n}", "objects": n, "pairs": n * (n - 1) // 2,
                    "start": START, "end": END, "threshold_km": 10.0,
                    "threshold_km_bits": THRESH,
                    "satellites": [[f"SAT-{i}", "1", "2"] for i in range(n)],
                }))
            return ""
        if action == "probe":
            case = cmd[at + 2]
            n = int(case.split("_")[1])
            return json.dumps({
                "case": case, "objects": n, "total_pairs": n * (n - 1) // 2,
                "sample_pairs": 100, "elapsed_s": per_pair_s * 100,
                "per_pair_s": per_pair_s,
            }) + "\n"
        assert action == "outputs", cmd
        out = workdir / "outputs" / side
        out.mkdir(parents=True, exist_ok=True)
        if side in ("rust", "rust-parallel"):
            doc = {}
            for n in (100, 300, 1000):
                case = f"catalog_{n}"
                doc[case] = {
                    "objects": n, "pairs": n * (n - 1) // 2,
                    "hits": [sample_hit(km=rust_hit_km)], "errors": [],
                    "stats": {
                        "pairs_total": n * (n - 1) // 2, "discarded_radial": 0,
                        "discarded_orbit_geometry": 0, "discarded_time_window": 0,
                        "discarded_grid": 0, "searched_pairs": 1,
                        "unbounded_satellites": 0, "time_tiles": 1,
                    },
                    "elapsed_s": 0.01,
                }
            (out / "results.json").write_text(json.dumps(doc))
            return ""
        case = cmd[at + 2]
        n = int(case.split("_")[1])
        pairs = n * (n - 1) // 2
        hit_km = ref_hit_km if side == row.REFERENCE else skyfield_km
        doc = {
            "case": case, "objects": n, "pairs": pairs,
            "hits": [sample_hit(km=hit_km)],
            "elapsed_s": per_pair_s * pairs, "per_pair_s": per_pair_s,
        }
        if side == "skyfield":
            doc["timed_call_matches_search"] = {
                "checked_pairs": 50, "checked_hits": 1, "bit_identical": timed_match,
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
    def test_verified_ok_empty_timings_and_1000_cutoff(self):
        doc = run_driver(VERIFIED, per_pair_s=0.0025)
        self.assertEqual(doc["status"], "ok")
        self.assertEqual(doc["timings"], {})
        self.assertEqual(doc["agreement"]["reference_sizes"]["catalog_100"]["status"], "run")
        self.assertEqual(doc["agreement"]["reference_sizes"]["catalog_300"]["status"], "run")
        c1000 = doc["agreement"]["reference_sizes"]["catalog_1000"]
        self.assertEqual(c1000["status"], "not_run")
        self.assertEqual(c1000["pairs"], 499500)
        self.assertAlmostEqual(c1000["measured_time_per_pair_s"], 0.0025)
        self.assertTrue(
            doc["agreement"]["bit_exact_checks"]["rust-parallel vs rust"]["catalog_1000"]["bit_identical"]
        )

    def test_unverified_reference_is_not_ok(self):
        doc = run_driver(UNVERIFIED)
        self.assertEqual(doc["status"], "reference_unverified")
        self.assertFalse(doc["agreement"]["passed"])

    def test_bit_mismatch_fails_row(self):
        doc = run_driver(VERIFIED, rust_hit_km=5.0, ref_hit_km=5.0000001)
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])

    def test_timed_call_mismatch_fails_row(self):
        doc = run_driver(VERIFIED, timed_match=False)
        self.assertEqual(doc["status"], "agreement_failed")

    def test_bit_check_hits_rejects_identical_nan_bits(self):
        nan_hit = sample_hit(km=float("nan"))
        res = row.bit_check_hits([nan_hit], [dict(nan_hit)])
        self.assertFalse(res["bit_identical"])
        self.assertFalse(res["all_finite"])
        self.assertEqual(res["non_finite_hits_a"], [0])
        self.assertEqual(res["non_finite_hits_b"], [0])

    def test_hit_differences_does_not_mask_nan_as_zero(self):
        finite_hit = sample_hit(km=5.0)
        nan_hit = sample_hit(km=float("nan"))
        nan_hit["velocity"][1] = python_side.to_bits(float("nan"))
        diff = row.hit_differences([nan_hit], [finite_hit])
        self.assertIsNone(diff["max_abs_diff"]["km"])
        self.assertIsNone(diff["max_abs_diff"]["position_km"])
        self.assertIsNone(diff["max_abs_diff"]["velocity_km_s"])
        self.assertFalse(diff["all_finite"])
        json.dumps(diff, allow_nan=False)

        nan_sec_hit = sample_hit(km=5.0)
        nan_sec_hit["seconds"] = python_side.to_bits(float("nan"))
        diff_sec = row.hit_differences([nan_sec_hit], [finite_hit])
        self.assertFalse(diff_sec["all_finite"])
        self.assertEqual(diff_sec["matched"], 0)
        self.assertEqual(diff_sec["unmatched_reference_hits"], 1)

    def test_identical_nan_hits_fail_row(self):
        doc = run_driver(VERIFIED, rust_hit_km=float("nan"), ref_hit_km=float("nan"))
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])
        json.dumps(doc, allow_nan=False)

    def test_stock_skyfield_nan_hit_fails_row(self):
        doc = run_driver(VERIFIED, rust_hit_km=5.0, ref_hit_km=5.0, stock_hit_km=float("nan"))
        self.assertEqual(doc["status"], "agreement_failed")
        self.assertFalse(doc["agreement"]["passed"])
        json.dumps(doc, allow_nan=False)

    def test_all_sizes_over_limit_writes_results_json_and_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as work:
            with mock.patch.dict(os.environ, {**ENV, "ROW_WORK": work}), \
                    mock.patch.object(row, "WORK", Path(work)), \
                    mock.patch.object(driver, "run", fake_sides(VERIFIED, per_pair_s=1.0)), \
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
        for case, pairs in (("catalog_100", 4950), ("catalog_300", 44850), ("catalog_1000", 499500)):
            entry = doc["agreement"]["reference_sizes"][case]
            self.assertEqual(entry["status"], "not_run")
            self.assertEqual(entry["pairs"], pairs)
            self.assertAlmostEqual(entry["measured_time_per_pair_s"], 1.0)

    def test_timings_mode_populates_serial_parallel_and_not_run(self):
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
                    mock.patch.object(driver, "run", fake_sides(VERIFIED, per_pair_s=0.0025)), \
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
            ("catalog_100", "rust"), ("catalog_300", "rust"), ("catalog_1000", "rust"),
            ("catalog_100", "skyfield"), ("catalog_300", "skyfield"),
        })
        self.assertEqual([e["case"] for e in timings["not_run"]], ["catalog_1000"])
        par_cases = [e["case"] for e in timings["parallel_all_cores"]["warm"]]
        self.assertEqual(par_cases, ["catalog_100", "catalog_300", "catalog_1000"])
        self.assertTrue(all(not e["comparable_to_single_thread"]
                            for e in timings["parallel_all_cores"]["warm"]))


if __name__ == "__main__":
    unittest.main()
