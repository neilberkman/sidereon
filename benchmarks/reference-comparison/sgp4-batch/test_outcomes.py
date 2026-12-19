"""Catalog selection of the sgp4-batch row: every side's error outcomes are
compared per element set and epoch, a set is excluded only when every side
returns the same error at the same epochs, and any other difference fails the
row.

The Python sides run against stand-ins for python-sgp4 and Sidereon's Python
package; the Rust side's outcomes are written as `prepare` writes them. Run
with the row's venv: python -m unittest discover -s <this directory>.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import python_side  # noqa: E402

TMP = tempfile.TemporaryDirectory()
ENV = {"ROW_WORK": TMP.name, "STOCK_PYTHON": sys.executable, "HARNESS_BIN": TMP.name,
       "PINNED_SGP4_SITE": TMP.name, "PORTABLE_MATH_SHIM": "unused",
       "CATALOG_SNAPSHOT": "unused", "SIDEREON_COMMIT": "test", "BENCH_AGREEMENT_ONLY": "1"}
with mock.patch.dict(os.environ, ENV):
    import row  # noqa: E402
import driver  # noqa: E402

EPOCHS = 4
FIRST_US = 1_796_624_760_000_000
STEP_US = 60_000_000

# Per element set, what each side returns at each epoch: "ok", "code N",
# "nan" (no error code, non-finite state), "nan-ok" (Sidereon returns a
# non-finite state without an error), "refuse" (the set is not read). The
# Rust column holds the outcome names its `prepare` writes.
OK4 = ["ok"] * EPOCHS
DECAY = ["ok", "ok", "code 6", "code 6"]
PLAN = {
    # name: (sgp4-pinned, sgp4, sidereon-python, rust)
    "A": (OK4, OK4, OK4, "ok"),
    "B": (OK4, OK4, "refuse", "ok"),
    "C": (DECAY, DECAY, OK4, "ok"),
    "D": (DECAY, DECAY, DECAY, DECAY),
    "E": (OK4, OK4, OK4, ["refused"] * EPOCHS),
    "F": (["ok", "nan", "ok", "ok"], ["ok", "nan", "ok", "ok"], ["ok", "nan", "ok", "ok"],
          ["ok", "non-finite", "ok", "ok"]),
    "G": (["code 1", "ok", "ok", "ok"], OK4, ["code 1", "ok", "ok", "ok"],
          ["code 1", "ok", "ok", "ok"]),
    "H": (["ok", "nan", "ok", "ok"], ["ok", "nan", "ok", "ok"], ["ok", "nan-ok", "ok", "ok"],
          ["ok", "non-finite", "ok", "ok"]),
}
AGREEING = ("A", "D", "F")
SIDE_COLUMN = {"sgp4-pinned": 0, "sgp4": 1, "sidereon-python": 2}


def name_of(line1: str) -> str:
    return line1.split()[1]


def fake_sgp4(plan: dict, column: int) -> dict:
    class Satrec:
        @classmethod
        def twoline2rv(cls, line1, line2):
            satrec = cls()
            satrec.name, satrec.error = name_of(line1), 0
            return satrec

        def sgp4_array(self, jd, fr):
            outcomes = plan[self.name][column]
            errors = np.array([int(t.split()[1]) if t.startswith("code") else 0
                               for t in outcomes], dtype=np.uint8)
            r, v = np.ones((len(jd), 3)), np.ones((len(jd), 3))
            for j, token in enumerate(outcomes):
                if token != "ok":
                    r[j] = v[j] = np.nan
            return errors, r, v

    api = types.ModuleType("sgp4.api")
    api.Satrec = Satrec
    package = types.ModuleType("sgp4")
    package.api = api
    return {"sgp4": package, "sgp4.api": api}


def fake_sidereon(plan: dict) -> dict:
    class SolveError(Exception):
        pass

    class Tle:
        def __init__(self, line1, line2, opsmode):
            self.outcomes = plan[name_of(line1)][2]
            if self.outcomes == "refuse":
                raise ValueError("TLE line 1 checksum digit 0 does not match the computed "
                                 "checksum 6")

        def propagate(self, us):
            epochs = ((np.asarray(us) - FIRST_US) // STEP_US).tolist()
            position = np.ones((len(epochs), 3))
            for row_index, j in enumerate(epochs):
                token = self.outcomes[j]
                if token.startswith("code"):
                    raise SolveError(f"SGP4 error code {token.split()[1]}")
                if token == "nan":
                    raise SolveError("SGP4 returned non-finite position")
                if token == "nan-ok":
                    position[row_index] = np.nan
            return types.SimpleNamespace(position_km=position,
                                         velocity_km_s=np.ones_like(position))

    module = types.ModuleType("sidereon")
    module.Tle, module.SolveError = Tle, SolveError
    module.OpsMode = types.SimpleNamespace(IMPROVED="improved")
    return {"sidereon": module}


def write_candidates(workdir: Path, plan: dict) -> None:
    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    tles = [[name, f"1 {name}", f"2 {name}"] for name in plan]
    (inputs / "candidates.json").write_text(json.dumps({
        "snapshot": "test", "retrieval": {}, "sha256": "", "bytes": 0, "records": len(tles),
        "first_epoch_unix_us": FIRST_US, "epochs": EPOCHS, "step_s": 60, "rule": "test",
        "tles": tles}))
    us = FIRST_US + STEP_US * np.arange(EPOCHS, dtype=np.int64)
    us.astype("<i8").tofile(inputs / "catalog_unix_us.i64")
    np.full(EPOCHS, 2461000.5).astype("<f8").tofile(inputs / "catalog_jd_whole.f64")
    np.linspace(0, 0.01, EPOCHS).astype("<f8").tofile(inputs / "catalog_jd_fraction.f64")


def write_rust_outcomes(workdir: Path, plan: dict) -> None:
    path = workdir / "inputs" / "outcomes" / "rust.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"side": "rust", "outcomes": [plan[name][3] for name in plan],
                                "details": {}}))


def python_outcomes(workdir: Path, plan: dict, side: str) -> None:
    fakes = fake_sidereon(plan) if side == "sidereon-python" else fake_sgp4(plan,
                                                                             SIDE_COLUMN[side])
    with mock.patch.dict(sys.modules, fakes):
        python_side.outcomes(side, workdir)


class Selection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self.tmp.name)
        write_candidates(self.workdir, PLAN)
        write_rust_outcomes(self.workdir, PLAN)

    def tearDown(self):
        self.tmp.cleanup()

    def select(self) -> dict:
        for side in SIDE_COLUMN:
            python_outcomes(self.workdir, PLAN, side)
        python_side.select(self.workdir)
        return json.loads((self.workdir / "inputs" / "catalog.json").read_text())

    def test_only_sets_every_side_propagates_are_kept(self):
        catalog = self.select()
        self.assertEqual(catalog["kept"], 1)
        self.assertEqual(catalog["tles"], [["A", "1 A", "2 A"]])

    def test_sets_every_side_fails_alike_are_excluded(self):
        catalog = self.select()
        self.assertEqual(catalog["excluded"], {python_side.EVERY_SIDE_ERRORS: 2})

    def test_differing_outcomes_are_disagreements(self):
        outcomes = self.select()["error_outcomes"]
        self.assertEqual(outcomes["disagreeing_sets"], 5)
        found = {d["name"]: d for d in outcomes["disagreements"]}
        self.assertEqual(sorted(found), ["B", "C", "E", "G", "H"])
        # Only Sidereon refuses the set.
        self.assertEqual(found["B"]["outcomes_there"],
                         {"sgp4-pinned": "ok", "sgp4": "ok", "sidereon-python": "refused",
                          "rust": "ok"})
        self.assertIn("checksum", found["B"]["details"]["sidereon-python"])
        # Only python-sgp4 errors (decay at the last two epochs).
        self.assertEqual(found["C"]["first_differing_epoch_index"], 2)
        self.assertEqual(found["C"]["epochs_differing"], 2)
        self.assertEqual(found["C"]["outcomes_there"],
                         {"sgp4-pinned": "code 6", "sgp4": "code 6", "sidereon-python": "ok",
                          "rust": "ok"})
        # Only the Rust side refuses the set.
        self.assertEqual(found["E"]["outcomes_there"]["rust"], "refused")
        # The timed python-sgp4 build differs from the pinned one.
        self.assertEqual(found["G"]["outcomes_there"]["sgp4"], "ok")
        self.assertEqual(found["G"]["outcomes_there"]["sgp4-pinned"], "code 1")
        # A non-finite state returned without an error is never an agreed error.
        self.assertEqual(found["H"]["outcomes_there"]["sidereon-python"],
                         python_side.NON_FINITE_RESULT)

    def test_outcomes_must_cover_every_set_and_epoch(self):
        path = self.workdir / "inputs" / "outcomes" / "rust.json"
        path.write_text(json.dumps({"side": "rust", "outcomes": ["ok"], "details": {}}))
        with self.assertRaises(ValueError):
            self.select()


class SidereonErrors(unittest.TestCase):
    def test_outcome_names(self):
        token = python_side.sidereon_token
        self.assertEqual(token(RuntimeError("SGP4 error code 6")), "code 6")
        self.assertEqual(token(RuntimeError("satellite 3: SGP4 error code 1")), "code 1")
        self.assertEqual(token(RuntimeError("SGP4 returned non-finite velocity")),
                         python_side.NON_FINITE)
        self.assertEqual(token(ValueError("TLE line 2 checksum digit 1 does not match")),
                         python_side.REFUSED)


def fake_sides(plan: dict, reference_check_failed: str | None = None):
    """A stand-in for driver.run: the Python sides' outcomes against the
    stand-in libraries, the Rust side's as `prepare` writes them, the real
    `select`, and the same state for every side at every kept epoch. The
    sgp4-pinned environment passes its check unless `reference_check_failed`."""
    actions = ("prepare-epochs", "prepare", "outcomes", "select", "outputs", "elements")

    def run(cmd, env=None):
        at = next(i for i, part in enumerate(cmd) if part in actions)
        side, action, workdir = cmd[at - 1], cmd[at], Path(cmd[at + 1])
        out = workdir / "outputs" / side
        if action == "prepare-epochs":
            write_candidates(workdir, plan)
            (workdir / "inputs" / "single.json").write_text(json.dumps(
                {"name": "A", "source": "test", "first_epoch_unix_us": FIRST_US, "epochs": 1,
                 "step_s": 60}))
        elif action == "prepare":
            write_rust_outcomes(workdir, plan)
        elif action == "outcomes":
            python_outcomes(workdir, plan, side)
        elif action == "select":
            python_side.select(workdir)
        elif action == "outputs":
            kept = json.loads((workdir / "inputs" / "catalog.json").read_text())["kept"]
            out.mkdir(parents=True, exist_ok=True)
            for name, count in (("single_r", 3), ("single_v", 3), ("catalog_r", kept * EPOCHS * 3),
                                ("catalog_v", kept * EPOCHS * 3)):
                np.ones(count).astype("<f8").tofile(out / f"{name}.f64")
            environment = {"nonzero_error_codes": {"single": 0, "catalog": 0}}
            if side == row.REFERENCE and reference_check_failed:
                environment["reference_check_failed"] = reference_check_failed
            elif side == row.REFERENCE:
                environment["reference"] = {"sgp4_version": "2.22"}
            (out / "environment.json").write_text(json.dumps(environment))
        elif action == "elements":
            out.mkdir(parents=True, exist_ok=True)
            (out / "bstar_differs.json").write_text("[]")
            (out / "elements.json").write_text("{}")
        return ""

    return run


class RowStatus(unittest.TestCase):
    """row.main() with every side replaced as in fake_sides."""

    def status(self, plan: dict, reference_check_failed: str | None = None,
               measure: bool = False) -> dict:
        sides = fake_sides(plan, reference_check_failed)
        env = dict(ENV)
        if measure:
            env.pop("BENCH_AGREEMENT_ONLY", None)
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(driver, "run", sides), \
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

    def test_disagreeing_outcomes_fail_the_row(self):
        document = self.status(PLAN)
        self.assertTrue(all(c["bit_identical"]
                            for c in document["agreement"]["bit_exact_checks"].values()))
        self.assertEqual(document["status"], "agreement_failed")
        self.assertFalse(document["agreement"]["error_outcomes_agree"])
        self.assertEqual(document["agreement"]["error_outcomes"]["disagreeing_sets"], 5)

    def test_agreeing_outcomes(self):
        document = self.status({name: PLAN[name] for name in AGREEING})
        self.assertEqual(document["status"], "ok")
        self.assertEqual(document["inputs"]["catalog"]["kept"], 1)
        self.assertEqual(document["inputs"]["catalog"]["excluded"],
                         {python_side.EVERY_SIDE_ERRORS: 2})

    def test_unverified_reference(self):
        agreeing = {name: PLAN[name] for name in AGREEING}
        document = self.status(agreeing, "RuntimeError: sgp4's extension is not the pinned build")
        self.assertEqual(document["status"], "reference_unverified")
        self.assertFalse(document["agreement"]["reference_verified"])

    def test_timing_run_preserves_every_key(self):
        agreeing = {name: PLAN[name] for name in AGREEING}
        agreement_only = self.status(agreeing, measure=False)
        self.assertNotIn("timings", agreement_only)
        with_timings = self.status(agreeing, measure=True)
        self.assertTrue(set(agreement_only).issubset(with_timings))
        self.assertIn("timings", with_timings)
        self.assertGreater(len(with_timings["timings"]["warm"]), 0)
        self.assertGreater(len(with_timings["timings"]["cold"]), 0)


if __name__ == "__main__":
    unittest.main()
