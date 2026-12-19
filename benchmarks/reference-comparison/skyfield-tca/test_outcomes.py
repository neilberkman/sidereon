"""Secondary selection of the skyfield-tca row: every side's outcome is recorded
per secondary, a secondary is excluded only when every side returns the same
error, and any other difference fails the row.

Selection and status tests run against stand-ins for Skyfield and Sidereon's
Python package (using Skyfield 1.54's list-of-messages SGP4 error payload);
`RealPropagationErrors` also exercises the real Skyfield and Sidereon packages
on mid-window and far-epoch SGP4 failures. Run with the row's venv:
python -m unittest discover -s <this directory>.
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
from sgp4.api import SGP4_ERRORS  # noqa: E402

import python_side  # noqa: E402

TMP = tempfile.TemporaryDirectory()
ENV = {"ROW_WORK": TMP.name, "STOCK_PYTHON": sys.executable, "PINNED_PYTHON": sys.executable,
       "HARNESS_BIN": TMP.name, "PINNED_SGP4_SITE": TMP.name, "PORTABLE_MATH_SHIM": "unused",
       "CATALOG_SNAPSHOT": "unused", "SIDEREON_COMMIT": "test", "BENCH_AGREEMENT_ONLY": "1"}
with mock.patch.dict(os.environ, ENV):
    import row  # noqa: E402
import driver  # noqa: E402

START = [python_side.to_bits(2461000.5), python_side.to_bits(0.25)]
END = [python_side.to_bits(2461000.5), python_side.to_bits(1.25)]

# Per secondary, what each side returns: "ok", "code N", "init N" (twoline2rv
# sets satrec.error = N), "nan" (Skyfield returns a non-finite output, or
# Sidereon raises a non-finite error), "nan-ok" (Sidereon returns a non-finite
# candidate without raising), "refuse" (element set rejected). The Rust column
# holds the outcome token its `outcomes` action writes. "A" is last so a
# target of 1 walks every preceding secondary through refill batches.
PLAN = {
    # name: (skyfield-pinned, skyfield, sidereon-python, rust)
    "B": ("ok", "ok", "refuse", "ok"),
    "C": ("code 6", "code 6", "ok", "ok"),
    "D": ("code 6", "code 6", "code 6", "code 6"),
    "E": ("ok", "ok", "ok", "refused"),
    "F": ("nan", "nan", "nan", "non-finite"),
    "G": ("code 6", "ok", "ok", "ok"),
    "H": ("nan", "nan", "nan-ok", "non-finite"),
    "I": ("init 1", "init 1", "refuse", "refused"),
    "A": ("ok", "ok", "ok", "ok"),
}
AGREEING = ("D", "F", "A")
SIDE_COLUMN = {"skyfield-pinned": 0, "skyfield": 1, "sidereon-python": 2}


def name_of(line1: str) -> str:
    return line1.split()[1]


def fake_skyfield(plan: dict, column: int):
    """Stand-ins for skyfield.api, python_side.timescale, python_side.minima
    and python_side.skyfield_search."""

    class EarthSatellite:
        def __init__(self, line1, line2, name, ts):
            self.tag = name_of(line1)
            outcome = "ok" if name == "p" else plan[self.tag][column]
            if outcome == "refuse":
                raise ValueError("malformed TLE line")
            error = int(outcome.split()[1]) if outcome.startswith("init ") else 0
            self.model = types.SimpleNamespace(error=error)

    api = types.ModuleType("skyfield.api")
    api.EarthSatellite = EarthSatellite
    package = types.ModuleType("skyfield")
    package.api = api
    modules = {"skyfield": package, "skyfield.api": api}

    def run_minima(ts, primary_sat, secondary_sat, start, end):
        outcome = plan[secondary_sat.tag][column]
        if outcome.startswith("code "):
            code = int(outcome.split()[1])
            raise ValueError([None, SGP4_ERRORS[code], SGP4_ERRORS[code]])
        if outcome == "nan":
            return {"jd_whole": np.array([2461000.5]), "jd_fraction": np.array([0.5]),
                    "seconds": np.array([10.0]), "km": np.array([np.nan]),
                    "position": np.zeros((3, 1)), "velocity": np.zeros((3, 1))}
        empty = np.empty(0)
        return {"jd_whole": empty, "jd_fraction": empty, "seconds": empty, "km": empty,
                "position": np.empty((3, 0)), "velocity": np.empty((3, 0))}

    def run_search(ts, sats, name, first, second, start, end):
        outcome = plan[sats[second].tag][column]
        if outcome.startswith("code "):
            code = int(outcome.split()[1])
            raise ValueError([None, SGP4_ERRORS[code], SGP4_ERRORS[code]])
        if outcome == "nan":
            zero = python_side.to_bits(0.0)
            return {"events": [{"jd": [zero, zero], "seconds": zero,
                                "km": python_side.to_bits(float("nan")),
                                "position": [zero] * 3, "velocity": [zero] * 3}]}
        return {"events": []}

    return modules, run_minima, run_search


def fake_sidereon(plan: dict) -> dict:
    class SolveError(Exception):
        pass

    def find_tca_candidates(p1, p2, s1, s2, start, end):
        outcome = plan[name_of(s1)][2]
        if outcome == "refuse":
            raise SolveError("Secondary satellite initialization failed: invalid TLE: "
                             "TLE line 1 checksum digit 0 does not match the computed checksum 6")
        if outcome.startswith("code "):
            raise SolveError(f"Secondary satellite propagation failed: SGP4 error code "
                             f"{outcome.split()[1]}")
        if outcome == "nan":
            raise SolveError("Secondary satellite propagation failed: SGP4 returned non-finite "
                             "position")
        if outcome == "nan-ok":
            return [types.SimpleNamespace(
                tca_time_jd_whole=2461000.5, tca_time_jd_fraction=0.5,
                tca_seconds_since_window_start=10.0, miss_distance_km=float("nan"),
                relative_position_km=(0.0, 0.0, 0.0), relative_velocity_km_s=(0.0, 0.0, 0.0))]
        return []

    module = types.ModuleType("sidereon")
    module.find_tca_candidates = find_tca_candidates
    module.SolveError = SolveError
    return {"sidereon": module}


def write_snapshot(workdir: Path, plan: dict, target: int, batch_size: int) -> None:
    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    candidates = [[name, f"1 {name}", f"2 {name}"] for name in plan]
    (inputs / "pair.json").write_text(json.dumps({
        "names": ["P", "S"], "source": "test", "primary": ["1 P", "2 P"],
        "secondary": ["1 S", "2 S"], "start": START, "end": END, "rule": "test"}))
    (inputs / "snapshot.json").write_text(json.dumps({
        "snapshot": "test", "retrieval": {}, "sha256": "", "bytes": 0, "records": len(candidates),
        "primary": ["1 P", "2 P"], "primary_name": "P", "start": START, "end": END,
        "rule": "test", "candidates": candidates}))
    (inputs / "selection.json").write_text(json.dumps({
        "target": target, "offset": 0, "checked": 0,
        "kept": [], "excluded": {}, "disagreements": []}))
    (inputs / "candidates.json").write_text(json.dumps({
        "primary": ["1 P", "2 P"], "start": START, "end": END, "offset": 0,
        "secondaries": candidates[:batch_size]}))


def write_rust_outcomes(workdir: Path, plan: dict) -> None:
    batch = json.loads((workdir / "inputs" / "candidates.json").read_text())["secondaries"]
    path = workdir / "inputs" / "outcomes" / "rust.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens = [plan[name][3] for name, _, _ in batch]
    path.write_text(json.dumps({"side": "rust", "outcomes": tokens, "details": {}}))


def python_outcomes(workdir: Path, plan: dict, side: str) -> None:
    if side == "sidereon-python":
        with mock.patch.dict(sys.modules, fake_sidereon(plan)):
            python_side.outcomes(side, workdir)
        return
    modules, run_minima, run_search = fake_skyfield(plan, SIDE_COLUMN[side])
    with mock.patch.dict(sys.modules, modules), \
            mock.patch.object(python_side, "timescale", lambda: object()), \
            mock.patch.object(python_side, "minima", run_minima), \
            mock.patch.object(python_side, "skyfield_search", lambda: run_search):
        python_side.outcomes(side, workdir)


class Selection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workdir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_all_in_one_batch(self) -> dict:
        write_snapshot(self.workdir, PLAN, target=len(PLAN), batch_size=len(PLAN))
        write_rust_outcomes(self.workdir, PLAN)
        for side in SIDE_COLUMN:
            python_outcomes(self.workdir, PLAN, side)
        python_side.select(self.workdir)
        return json.loads((self.workdir / "inputs" / "screen.json").read_text())

    def test_only_secondaries_every_side_searches_are_kept(self):
        screen = self.run_all_in_one_batch()
        self.assertEqual(screen["kept"], 1)
        self.assertEqual(screen["secondaries"], [["A", "1 A", "2 A"]])

    def test_secondaries_every_side_fails_alike_are_excluded(self):
        screen = self.run_all_in_one_batch()
        self.assertEqual(screen["excluded"], {python_side.EVERY_SIDE_ERRORS: 2})

    def test_differing_outcomes_are_disagreements(self):
        outcomes = self.run_all_in_one_batch()["error_outcomes"]
        self.assertEqual(outcomes["disagreeing_sets"], 6)
        found = {d["name"]: d for d in outcomes["disagreements"]}
        self.assertEqual(sorted(found), ["B", "C", "E", "G", "H", "I"])
        # Only Sidereon Python refuses.
        self.assertEqual(found["B"]["outcomes"],
                         {"skyfield-pinned": "ok", "skyfield": "ok",
                          "sidereon-python": "refused", "rust": "ok"})
        self.assertIn("checksum", found["B"]["details"]["sidereon-python"])
        # Only Skyfield errors on decay while Sidereon returns candidates.
        self.assertEqual(found["C"]["outcomes"],
                         {"skyfield-pinned": "code 6", "skyfield": "code 6",
                          "sidereon-python": "ok", "rust": "ok"})
        # Only Rust refuses.
        self.assertEqual(found["E"]["outcomes"]["rust"], "refused")
        # Stock and pinned Skyfield differ.
        self.assertEqual(found["G"]["outcomes"]["skyfield-pinned"], "code 6")
        self.assertEqual(found["G"]["outcomes"]["skyfield"], "ok")
        # Sidereon returns a non-finite candidate without raising.
        self.assertEqual(found["H"]["outcomes"]["sidereon-python"],
                         python_side.NON_FINITE_RESULT)
        # twoline2rv sets error code 1 while Sidereon refuses on validation.
        self.assertEqual(found["I"]["outcomes"],
                         {"skyfield-pinned": "code 1", "skyfield": "code 1",
                          "sidereon-python": "refused", "rust": "refused"})

    def test_refill_batches_until_target_secondaries_kept(self):
        write_snapshot(self.workdir, PLAN, target=1, batch_size=1)
        batches = 0
        while True:
            batch = json.loads((self.workdir / "inputs" / "candidates.json").read_text())
            if not batch["secondaries"]:
                break
            batches += 1
            write_rust_outcomes(self.workdir, PLAN)
            for side in SIDE_COLUMN:
                python_outcomes(self.workdir, PLAN, side)
            python_side.select(self.workdir)
        self.assertEqual(batches, len(PLAN))
        screen = json.loads((self.workdir / "inputs" / "screen.json").read_text())
        self.assertEqual(screen["kept"], 1)
        self.assertEqual(screen["secondaries"], [["A", "1 A", "2 A"]])
        self.assertEqual(screen["excluded"], {python_side.EVERY_SIDE_ERRORS: 2})
        self.assertEqual(screen["error_outcomes"]["checked_secondaries"], len(PLAN))
        self.assertEqual(screen["error_outcomes"]["disagreeing_sets"], 6)

    def test_outcomes_must_cover_every_secondary(self):
        write_snapshot(self.workdir, PLAN, target=len(PLAN), batch_size=len(PLAN))
        for side in SIDE_COLUMN:
            python_outcomes(self.workdir, PLAN, side)
        path = self.workdir / "inputs" / "outcomes" / "rust.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"side": "rust", "outcomes": ["ok"], "details": {}}))
        with self.assertRaises(ValueError):
            python_side.select(self.workdir)


class ErrorTokens(unittest.TestCase):
    def test_sidereon_error_tokens(self):
        token = python_side.sidereon_token
        self.assertEqual(
            token(RuntimeError("Secondary satellite propagation failed: SGP4 error code 6")),
            "code 6",
        )
        self.assertEqual(
            token(RuntimeError("Secondary satellite propagation failed: SGP4 returned non-finite "
                               "velocity")),
            python_side.NON_FINITE,
        )
        self.assertEqual(
            token(RuntimeError("Secondary satellite initialization failed: invalid TLE")),
            python_side.REFUSED,
        )

    def test_skyfield_error_tokens(self):
        for code, message in SGP4_ERRORS.items():
            token, detail = python_side.skyfield_error_token(
                ValueError([None, None, message, message])
            )
            self.assertEqual(token, f"code {code}")
            self.assertEqual(detail, f"SGP4 error code {code}: {message}")
        token, detail = python_side.skyfield_error_token(
            ValueError((None, SGP4_ERRORS[1]))
        )
        self.assertEqual(token, "code 1")
        self.assertEqual(detail, f"SGP4 error code 1: {SGP4_ERRORS[1]}")
        token, detail = python_side.skyfield_error_token(ValueError(SGP4_ERRORS[6]))
        self.assertEqual(token, "code 6")
        self.assertEqual(detail, f"SGP4 error code 6: {SGP4_ERRORS[6]}")
        token, _ = python_side.skyfield_error_token(ValueError("malformed TLE line"))
        self.assertEqual(token, python_side.REFUSED)
        token, _ = python_side.skyfield_error_token(
            ValueError("SGP4 returned non-finite position")
        )
        self.assertEqual(token, python_side.NON_FINITE)


# NORAD 28872 (Vallado verification-set fast-decaying orbit) with its epoch
# aligned to the stations fixture's ISS epoch so it initializes cleanly,
# propagates at window start, and decays with SGP4 error code 6 mid-window.
DECAYING_SECONDARY = (
    "1 28872U 05037B   26095.55331950  .25992681  00000-0  24476-3 0  1535",
    "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
)


class RealPropagationErrors(unittest.TestCase):
    """Real Skyfield 1.54 (`generate_skyfield_tca.teme`, `python_side.minima`,
    `generate_skyfield_tca.search`) and Sidereon 4.6.0
    (`sidereon.find_tca_candidates`) on SGP4 propagation failures."""

    def test_mid_window_decay_agrees_across_skyfield_and_sidereon(self):
        import generate_skyfield_tca
        import sidereon
        from sgp4.api import Satrec
        from skyfield.api import EarthSatellite

        stations = {name: (l1, l2) for name, l1, l2 in
                    python_side.read_tle_file(python_side.STATIONS)}
        primary = stations[python_side.PAIR[0]]
        clean = stations[python_side.PAIR[1]]
        primary_rec = Satrec.twoline2rv(*primary)
        start = (primary_rec.jdsatepoch, primary_rec.jdsatepochF)
        end = (primary_rec.jdsatepoch, primary_rec.jdsatepochF + 1.0)

        # Initializes cleanly and succeeds at window start, failing mid-window.
        decay_rec = Satrec.twoline2rv(*DECAYING_SECONDARY)
        self.assertEqual(decay_rec.error, 0)
        self.assertEqual(decay_rec.sgp4(*start)[0], 0)
        self.assertEqual(decay_rec.sgp4(*end)[0], 6)

        ts = python_side.timescale()
        primary_sat = EarthSatellite(primary[0], primary[1], "p", ts)
        decay_sat = EarthSatellite(DECAYING_SECONDARY[0], DECAYING_SECONDARY[1], "s", ts)

        # Real generate_skyfield_tca.teme raises ValueError([None, ..., SGP4_ERRORS[6], ...]).
        grid = ts._utc_jd(
            np.full(5, start[0]),
            np.linspace(start[1], end[1], 5),
        )
        with self.assertRaises(ValueError) as teme_ctx:
            generate_skyfield_tca.teme(decay_sat, grid)
        payload = teme_ctx.exception.args[0]
        self.assertIsInstance(payload, list)
        self.assertIn(None, payload)
        self.assertIn(SGP4_ERRORS[6], payload)
        self.assertEqual(
            python_side.skyfield_error_token(teme_ctx.exception),
            ("code 6", f"SGP4 error code 6: {SGP4_ERRORS[6]}"),
        )

        # Real python_side.minima raises the same list payload and decodes to code 6.
        with self.assertRaises(ValueError) as minima_ctx:
            python_side.minima(ts, primary_sat, decay_sat, start, end)
        self.assertIsInstance(minima_ctx.exception.args[0], list)
        token, detail = python_side.skyfield_error_token(minima_ctx.exception)
        self.assertEqual(token, "code 6")
        self.assertEqual(detail, f"SGP4 error code 6: {SGP4_ERRORS[6]}")

        # Real sidereon.find_tca_candidates reports the same SGP4 error code.
        with self.assertRaises(sidereon.SolveError) as sidereon_ctx:
            sidereon.find_tca_candidates(
                primary[0], primary[1],
                DECAYING_SECONDARY[0], DECAYING_SECONDARY[1],
                start, end,
            )
        self.assertEqual(python_side.sidereon_token(sidereon_ctx.exception), "code 6")

        # End-to-end outcome comparison excludes the decaying secondary cleanly.
        batch = [["DECAY", *DECAYING_SECONDARY], ["CLEAN", *clean]]
        sf_tokens, sf_details = python_side.skyfield_outcomes(
            primary, batch, start, end, reference=False)
        ref_tokens, ref_details = python_side.skyfield_outcomes(
            primary, batch, start, end, reference=True)
        si_tokens, si_details = python_side.sidereon_outcomes(primary, batch, start, end)
        self.assertEqual(sf_tokens, ["code 6", python_side.OK])
        self.assertEqual(ref_tokens, ["code 6", python_side.OK])
        self.assertEqual(si_tokens, ["code 6", python_side.OK])
        expected_detail = f"SGP4 error code 6: {SGP4_ERRORS[6]}"
        self.assertEqual(sf_details, {"0": expected_detail})
        self.assertEqual(ref_details, {"0": expected_detail})
        by_side = {
            "skyfield-pinned": {"outcomes": ref_tokens, "details": ref_details},
            "skyfield": {"outcomes": sf_tokens, "details": sf_details},
            "sidereon-python": {"outcomes": si_tokens, "details": si_details},
            "rust": {"outcomes": ["code 6", python_side.OK], "details": {}},
        }
        kept, excluded, disagreements = python_side.compare_outcomes(["DECAY", "CLEAN"], by_side)
        self.assertEqual(kept, [1])
        self.assertEqual(excluded, {python_side.EVERY_SIDE_ERRORS: 1})
        self.assertEqual(disagreements, [])

    def test_real_teme_errors_for_vector_and_scalar_times(self):
        import generate_skyfield_tca
        from sgp4.api import Satrec
        from skyfield.api import EarthSatellite

        stations = {name: (l1, l2) for name, l1, l2 in
                    python_side.read_tle_file(python_side.STATIONS)}
        iss = stations[python_side.PAIR[0]]
        rec = Satrec.twoline2rv(*iss)
        ts = python_side.timescale()
        sat = EarthSatellite(iss[0], iss[1], "p", ts)

        for offset_days, expected_code in ((3650.0, 6), (22000.0, 1)):
            jd = rec.jdsatepoch + offset_days
            fr = rec.jdsatepochF
            # Vector Time -> ValueError([SGP4_ERRORS[code], ...])
            t_vec = ts._utc_jd(np.array([jd, jd]), np.array([fr, fr + 0.01]))
            with self.assertRaises(ValueError) as vec_ctx:
                generate_skyfield_tca.teme(sat, t_vec)
            self.assertIsInstance(vec_ctx.exception.args[0], list)
            self.assertEqual(
                python_side.skyfield_error_token(vec_ctx.exception),
                (f"code {expected_code}",
                 f"SGP4 error code {expected_code}: {SGP4_ERRORS[expected_code]}"),
            )
            # Scalar Time -> ValueError(SGP4_ERRORS[code])
            t_scalar = ts._utc_jd(jd, fr)
            with self.assertRaises(ValueError) as scalar_ctx:
                generate_skyfield_tca.teme(sat, t_scalar)
            self.assertIsInstance(scalar_ctx.exception.args[0], str)
            self.assertEqual(
                python_side.skyfield_error_token(scalar_ctx.exception),
                (f"code {expected_code}",
                 f"SGP4 error code {expected_code}: {SGP4_ERRORS[expected_code]}"),
            )


def fake_sides(plan: dict, target: int = 1, reference_check_failed: str | None = None):
    """A stand-in for driver.run: the Python sides' outcomes against the
    stand-in libraries, the Rust side's as `outcomes` writes them, the real
    `select`, and identical empty event lists for every side."""
    actions = ("prepare-candidates", "outcomes", "select", "outputs")

    def run(cmd, env=None):
        at = next(i for i, part in enumerate(cmd) if part in actions)
        side, action, workdir = cmd[at - 1], cmd[at], Path(cmd[at + 1])
        if action == "prepare-candidates":
            write_snapshot(workdir, plan, target=target, batch_size=target)
        elif action == "outcomes":
            if side == "rust":
                write_rust_outcomes(workdir, plan)
            else:
                python_outcomes(workdir, plan, side)
        elif action == "select":
            python_side.select(workdir)
        elif action == "outputs":
            kept = json.loads((workdir / "inputs" / "screen.json").read_text())["kept"]
            out = workdir / "outputs" / side
            out.mkdir(parents=True, exist_ok=True)
            environment = {}
            if side == row.REFERENCE and reference_check_failed:
                environment["reference_check_failed"] = reference_check_failed
            elif side == row.REFERENCE:
                environment["reference"] = {"flexiblas_backend": "NETLIB"}
            document = {"environment": environment, "pair_1day": [[]],
                        "screen_1000": [[]] * kept}
            if side == "skyfield":
                document["minima_matches_search"] = {
                    case: {"pairs": 1 if case == "pair_1day" else kept,
                           "events": 0, "bit_identical": True}
                    for case in row.CASES}
            (out / "results.json").write_text(json.dumps(document))
        return ""

    return run


class RowStatus(unittest.TestCase):
    """row.main() with every side replaced as in fake_sides."""

    def run_row(self, plan: dict, reference_check_failed: str | None = None,
                measure: bool = False) -> dict:
        sides = fake_sides(plan, target=1, reference_check_failed=reference_check_failed)
        env = dict(ENV)
        if measure:
            env.pop("BENCH_AGREEMENT_ONLY", None)
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(row, "WORK", Path(TMP.name)), \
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
        document = self.run_row(PLAN)
        self.assertTrue(all(c["bit_identical"]
                            for checks in document["agreement"]["bit_exact_checks"].values()
                            for c in checks.values()))
        self.assertEqual(document["status"], "agreement_failed")
        self.assertFalse(document["agreement"]["error_outcomes_agree"])
        self.assertEqual(document["agreement"]["error_outcomes"]["disagreeing_sets"], 6)
        self.assertEqual(len(document["agreement"]["error_outcomes"]["disagreements"]), 6)

    def test_agreeing_outcomes(self):
        document = self.run_row({name: PLAN[name] for name in AGREEING})
        self.assertEqual(document["status"], "ok")
        self.assertTrue(document["agreement"]["error_outcomes_agree"])
        self.assertEqual(document["inputs"]["screen_1000"]["secondaries"], 1)
        self.assertEqual(document["inputs"]["screen_1000"]["excluded"],
                         {python_side.EVERY_SIDE_ERRORS: 2})

    def test_unverified_reference(self):
        agreeing = {name: PLAN[name] for name in AGREEING}
        document = self.run_row(agreeing, "RuntimeError: NumPy must load Netlib")
        self.assertEqual(document["status"], "reference_unverified")
        self.assertFalse(document["agreement"]["reference_verified"])

    def test_timing_run_preserves_every_key(self):
        agreeing = {name: PLAN[name] for name in AGREEING}
        agreement_only = self.run_row(agreeing, measure=False)
        self.assertNotIn("timings", agreement_only)
        with_timings = self.run_row(agreeing, measure=True)
        self.assertTrue(set(agreement_only).issubset(with_timings))
        self.assertIn("timings", with_timings)
        self.assertEqual(len(with_timings["timings"]["warm"]),
                         len(row.CASES) * len(row.SIDES))
        self.assertEqual(len(with_timings["timings"]["cold"]),
                         len(row.CASES) * len(row.SIDES))


if __name__ == "__main__":
    unittest.main()
