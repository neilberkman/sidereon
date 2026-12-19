"""The skyfield-tca row's bit-exact reference: the skyfield-pinned side checks
its environment as the fixture generator does, an unverified reference is its
own non-ok status, and common/env.sh reuses a pinned-NumPy venv only when it
passes the same check.

Run with the row's venv: python -m unittest discover -s <this directory>.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TMP = tempfile.TemporaryDirectory()
ENV = {"ROW_WORK": TMP.name, "STOCK_PYTHON": sys.executable, "PINNED_PYTHON": sys.executable,
       "HARNESS_BIN": TMP.name, "PINNED_SGP4_SITE": TMP.name, "PORTABLE_MATH_SHIM": "unused",
       "SIDEREON_COMMIT": "test", "CATALOG_SNAPSHOT": "unused", "BENCH_AGREEMENT_ONLY": "1"}
with mock.patch.dict(os.environ, ENV):
    import row  # noqa: E402
import driver  # noqa: E402
import python_side  # noqa: E402

VERIFIED = {"reference": {"flexiblas_backend": "NETLIB"}}
UNVERIFIED = {"reference_check_failed": "RuntimeError: NumPy must load Netlib as its FlexiBLAS "
                                        "backend"}
START = [python_side.to_bits(2461000.5), python_side.to_bits(0.25)]
END = [python_side.to_bits(2461000.5), python_side.to_bits(1.25)]


def fake_sides(reference_environment: dict, minima_match: bool = True,
               sidereon_events: list | None = None):
    """A stand-in for driver.run: writes the inputs and every side's outputs,
    with no events for any pair unless `sidereon_events` is given."""
    actions = ("prepare-candidates", "outcomes", "select", "outputs")

    def run(cmd, env=None):
        at = next(i for i, part in enumerate(cmd) if part in actions)
        side, action, workdir = cmd[at - 1], cmd[at], Path(cmd[at + 1])
        inputs = workdir / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        if action == "prepare-candidates":
            (inputs / "pair.json").write_text(json.dumps({
                "names": ["p", "s"], "source": "test", "start": START, "end": END,
                "rule": "test"}))
            (inputs / "candidates.json").write_text(json.dumps({
                "primary": ["1", "2"], "start": START, "end": END, "offset": 0,
                "secondaries": []}))
            (inputs / "screen.json").write_text(json.dumps({
                "snapshot": "test", "retrieval": {}, "sha256": "", "bytes": 0, "records": 0,
                "primary_name": "p", "start": START, "end": END, "rule": "test", "excluded": {},
                "kept": 1000,
                "error_outcomes": {
                    "sides": list(python_side.OUTCOME_SIDES),
                    "checked_secondaries": 1000,
                    "target_secondaries": 1000,
                    "outcomes": python_side.OUTCOMES,
                    "rule": "test",
                    "disagreeing_sets": 0,
                    "disagreements": [],
                },
                "secondaries": [["s", "1", "2"]] * 1000}))
            return ""
        assert action == "outputs", cmd
        out = workdir / "outputs" / side
        out.mkdir(parents=True, exist_ok=True)
        pair_events = [sidereon_events] if (side == "sidereon-python" and sidereon_events) else [[]]
        document = {"environment": reference_environment if side == row.REFERENCE else {},
                    "pair_1day": pair_events, "screen_1000": [[]] * 1000}
        if side == "skyfield":
            document["minima_matches_search"] = {
                case: {"pairs": 1, "events": 0, "bit_identical": minima_match}
                for case in row.CASES}
        out.joinpath("results.json").write_text(json.dumps(document))
        return ""

    return run


def status(reference_environment: dict, minima_match: bool = True,
           sidereon_events: list | None = None) -> dict:
    with mock.patch.dict(os.environ, ENV), \
            mock.patch.object(row, "WORK", Path(TMP.name)), \
            mock.patch.object(driver, "run",
                              fake_sides(reference_environment, minima_match, sidereon_events)), \
            mock.patch.object(driver, "host_info", lambda: {}):
        try:
            row.main()
        except SystemExit:
            pass
    return json.loads((Path(TMP.name) / "results.json").read_text())


class Status(unittest.TestCase):
    def test_unverified_reference_is_not_ok_when_the_bits_match(self):
        document = status(UNVERIFIED)
        self.assertTrue(all(c["bit_identical"]
                            for checks in document["agreement"]["bit_exact_checks"].values()
                            for c in checks.values()))
        self.assertEqual(document["status"], "reference_unverified")
        self.assertFalse(document["agreement"]["passed"])

    def test_verified_reference(self):
        self.assertEqual(status(VERIFIED)["status"], "ok")

    def test_timed_call_must_match_the_search(self):
        self.assertEqual(status(VERIFIED, minima_match=False)["status"], "agreement_failed")

    def test_sidereon_python_bit_mismatch_fails_the_row(self):
        zero = python_side.to_bits(0.0)
        extra = [{"jd": [zero, zero], "seconds": zero, "km": zero,
                  "position": [zero] * 3, "velocity": [zero] * 3}]
        document = status(VERIFIED, sidereon_events=extra)
        self.assertEqual(document["status"], "agreement_failed")
        self.assertFalse(
            document["agreement"]["bit_exact_checks"]["sidereon-python vs skyfield-pinned"]
            ["pair_1day"]["bit_identical"]
        )


class PinnedSide(unittest.TestCase):
    """In this venv (NumPy from its PyPI wheel, no portable libm) the
    skyfield-pinned side's environment check fails, and its outputs say so."""

    def test_outputs_record_the_failed_check(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(python_side, "call",
                                  lambda side, case, workdir, reference=False: lambda: [[]]):
            python_side.outputs("skyfield-pinned", Path(tmp))
            document = json.loads((Path(tmp) / "outputs/skyfield-pinned/results.json")
                                  .read_text())
        environment = document["environment"]
        self.assertNotIn("reference", environment)
        self.assertIn("FlexiBLAS", environment["reference_check_failed"])

    def test_stock_numpy_fails_the_generator_check(self):
        with self.assertRaisesRegex(RuntimeError, "FlexiBLAS"):
            python_side.reference_provenance()


class PinnedNumpyVenv(unittest.TestCase):
    """pinned_numpy_venv builds the venv again when the existing one runs a
    NumPy other than the pinned build."""

    def test_stale_venv_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "pinned-numpy-venv"
            (stale / "bin").mkdir(parents=True)
            # A venv whose Python imports NumPy, here this venv's wheel build.
            (stale / "bin/python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            (stale / "bin/pip").write_text("#!/bin/sh\nexit 0\n")
            for name in ("python", "pip"):
                (stale / "bin" / name).chmod(0o755)
            marker = Path(tmp) / "rebuilt"
            script = f'''
source "{HERE.parent / 'common/env.sh'}"
build_pinned_numpy() {{ touch "{marker}"; }}
pinned_numpy_venv "{stale}" "{HERE / 'requirements-pinned.txt'}" "{Path(tmp) / 'sgp4'}"
'''
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env.update({"BENCH_WORK": str(Path(tmp) / "work"), "SIDEREON_COMMIT": "test"})
            result = subprocess.run(["bash", "-c", script], env=env, capture_output=True,
                                    text=True, check=False)
            self.assertTrue(marker.exists(), result.stderr)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not hold the pinned NumPy build", result.stderr)


if __name__ == "__main__":
    unittest.main()
