"""Status of the scipy-trf row: an unverified netlib reference is its own
non-ok status, whatever the bit comparison gives.

Runs row.main() with the side processes replaced by a function that writes
their output files. Run with the row's venv:
python -m unittest discover -s <this directory>.
"""

from __future__ import annotations

import contextlib
import io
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
ENV = {"ROW_WORK": TMP.name, "STOCK_PYTHON": sys.executable, "HARNESS_BIN": TMP.name,
       "PORTABLE_MATH_SHIM": "unused", "SIDEREON_COMMIT": "test", "BENCH_AGREEMENT_ONLY": "1"}
with mock.patch.dict(os.environ, ENV):
    import row  # noqa: E402
import driver  # noqa: E402
import problems  # noqa: E402

VERIFIED = {"reference": {"blas": "netlib"}}
UNVERIFIED = {"reference_check_failed": "RuntimeError: FLEXIBLAS=netlib is required"}


def record(cost: str) -> dict:
    zero = "0" * 16
    return {"x": [zero], "fun": [zero], "grad": [zero], "cost": cost, "optimality": zero,
            "nfev": 1, "njev": 1, "status": 1}


def fake_sides(reference_environment: dict, reference_cost: str = "0" * 16):
    """A stand-in for driver.run: writes outputs/<side>/results.json, with the
    same record for every side and case except the reference's cost."""

    def run(cmd, env=None):
        side, action, workdir = cmd[-3:]
        assert action == "outputs", cmd
        out = Path(workdir) / "outputs" / side
        out.mkdir(parents=True, exist_ok=True)
        reference = side == "scipy-netlib"
        environment = reference_environment if reference else {}
        cost = reference_cost if reference else "0" * 16
        out.joinpath("results.json").write_text(json.dumps({
            "environment": environment,
            "cases": {c["name"]: record(cost) for c in problems.cases()}}))
        return ""

    return run


def status(reference_environment: dict, reference_cost: str = "0" * 16,
           measure: bool = False) -> dict:
    env = dict(ENV)
    if measure:
        env.pop("BENCH_AGREEMENT_ONLY", None)
    with mock.patch.dict(os.environ, env, clear=False), \
            mock.patch.object(driver, "run", fake_sides(reference_environment, reference_cost)), \
            mock.patch.object(driver, "host_info", lambda: {"load_limit_1min": 4.0}), \
            mock.patch.object(driver, "loadavg", lambda: [0.5, 0.5, 0.5]), \
            mock.patch.object(driver, "warm",
                              lambda side, cmd, workdir, case, env=None, call="": {
                                  "case": case, "side": side, "call": call,
                                  "per_call_ns": {"median": 1000.0}}), \
            mock.patch.object(driver, "cold",
                              lambda side, cmd, workdir, case, env=None, call="": {
                                  "case": case, "side": side, "call": call,
                                  "wall_ns": {"median": 2000.0}}):
        if measure:
            os.environ.pop("BENCH_AGREEMENT_ONLY", None)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                row.main()
            except SystemExit:
                pass
    return json.loads((Path(TMP.name) / "results.json").read_text())


class Status(unittest.TestCase):
    def test_unverified_reference_is_not_ok_when_the_bits_match(self):
        document = status(UNVERIFIED)
        self.assertTrue(all(c["all_bit_identical"]
                            for c in document["agreement"]["bit_exact_checks"].values()))
        self.assertEqual(document["status"], "reference_unverified")
        self.assertFalse(document["agreement"]["passed"])
        self.assertFalse(document["agreement"]["reference_verified"])

    def test_unverified_reference_is_not_blamed_on_sidereon(self):
        document = status(UNVERIFIED, reference_cost="3ff0000000000000")
        self.assertEqual(document["status"], "reference_unverified")

    def test_verified_reference(self):
        self.assertEqual(status(VERIFIED)["status"], "ok")
        document = status(VERIFIED, reference_cost="3ff0000000000000")
        self.assertEqual(document["status"], "agreement_failed")
        self.assertTrue(document["agreement"]["reference_verified"])

    def test_timing_run_preserves_every_key(self):
        agreement_only = status(VERIFIED, measure=False)
        self.assertNotIn("timings", agreement_only)
        with_timings = status(VERIFIED, measure=True)
        self.assertTrue(set(agreement_only).issubset(with_timings))
        self.assertIn("timings", with_timings)
        self.assertGreater(len(with_timings["timings"]["warm"]), 0)
        self.assertGreater(len(with_timings["timings"]["cold"]), 0)


if __name__ == "__main__":
    unittest.main()
