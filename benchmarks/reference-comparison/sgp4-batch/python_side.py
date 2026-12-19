"""Python sides of the sgp4-batch row.

usage: python_side.py <side> <action> <workdir> [case]

Sides:
  sgp4                       python-sgp4 from its PyPI wheel (C++ accelerated):
                             Satrec.sgp4_array for one satellite, SatrecArray.sgp4
                             for the catalog.
  sidereon-python            Sidereon's Python package from PyPI: Tle.propagate
                             for one satellite, propagate_batch (which reads the
                             TLE text on every call) for the catalog.
  sidereon-python-preparsed  the catalog through Tle objects read once, one
                             Tle.propagate call per satellite.
  sgp4-pinned                the reference Sidereon reproduces bit for bit:
                             python-sgp4 2.22's C++ built as the fixture
                             generators build it (no contraction, portable
                             libm preloaded), on PYTHONPATH ahead of the wheel.
                             Its outputs record whether the process runs that
                             build (common/pinned.py). Not timed.

Every side propagates at the same instants. Python-sgp4 takes them as split
Julian dates (`inputs/*_jd_*.f64`, written by the Rust side from the
unix-microsecond epochs); Sidereon's Python package takes the
unix-microsecond epochs (`inputs/*_unix_us.i64`) and converts them itself.
All sides use WGS72 and the improved operation mode, python-sgp4's
`twoline2rv` default.

Cases: single_1440 (one satellite, 1440 one-minute epochs), catalog_1 and
catalog_60 (the kept catalog at the first or all 60 one-minute epochs), and
catalog_init (reading and initialising every element set of the catalog).

Catalog selection: the `outcomes` action of every side (sgp4, sgp4-pinned,
sidereon-python and the Rust side's `prepare`) writes, for each element set of
the snapshot and each catalog epoch, what that side returned there (see
OUTCOMES). `select` keeps the sets every side propagates at every epoch,
excludes the sets where every side returns the same error at the same epochs,
and lists every other set as a disagreement, which fails the row.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import numpy as np  # noqa: E402

ROOT = HERE.parents[2]
STATIONS = ROOT / "crates/sidereon-core/tests/fixtures/celestrak/stations.tle"
SINGLE_NAME = "ISS (ZARYA)"
SINGLE_EPOCHS = 1440
CATALOG_EPOCHS = 60
UNIX_JD = 2440587.5

# What a side returned for one element set at one epoch.
OK = "ok"  # a finite state, no error
NON_FINITE = "non-finite"  # no SGP4 error code but a non-finite state, or an error saying so
NON_FINITE_RESULT = "non-finite state returned as a result"  # Sidereon returned it without error
REFUSED = "refused"  # the element set was not read, or the call was refused for another reason
OUTCOMES = {
    OK: "a finite state, no error",
    "code N": "SGP4 error code N (1 to 6)",
    NON_FINITE: "no SGP4 error code but a non-finite state (python-sgp4), or Sidereon's "
                "non-finite-output error",
    NON_FINITE_RESULT: "Sidereon returned a non-finite state without an error",
    REFUSED: "the element set was not read, or the call failed for another reason",
}
OUTCOME_SIDES = ("sgp4-pinned", "sgp4", "sidereon-python", "rust")
EVERY_SIDE_ERRORS = "every side returns the same error at the same epochs"


def read_tle_file(path: Path) -> list[tuple[str, str, str]]:
    lines = [line.rstrip() for line in path.read_text().splitlines() if line.strip()]
    out = []
    i = 0
    while i + 2 < len(lines):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith("1 ") and l2.startswith("2 "):
            out.append((name.strip(), l1, l2))
            i += 3
        else:
            i += 1
    return out


def epoch_unix_s(satrec) -> float:
    return (satrec.jdsatepoch - UNIX_JD) * 86400.0 + satrec.jdsatepochF * 86400.0


def minute_grid(start_unix_s: float, count: int) -> np.ndarray:
    start = math.floor(start_unix_s / 60.0) * 60
    return (start + 60 * np.arange(count, dtype=np.int64)) * 1_000_000


def prepare_epochs(workdir: Path, snapshot: Path) -> None:
    """Pick the single satellite, the epoch grids and the catalog candidates."""
    from driver import snapshot_source
    from sgp4.api import Satrec

    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    stations = {name: (l1, l2) for name, l1, l2 in read_tle_file(STATIONS)}
    l1, l2 = stations[SINGLE_NAME]
    single = minute_grid(epoch_unix_s(Satrec.twoline2rv(l1, l2)), SINGLE_EPOCHS)
    single.astype("<i8").tofile(inputs / "single_unix_us.i64")

    records = read_tle_file(snapshot)
    latest = max(epoch_unix_s(Satrec.twoline2rv(a, b)) for _, a, b in records)
    catalog = minute_grid(latest, CATALOG_EPOCHS)
    catalog.astype("<i8").tofile(inputs / "catalog_unix_us.i64")
    data = snapshot.read_bytes()
    (inputs / "single.json").write_text(json.dumps({
        "name": SINGLE_NAME, "line1": l1, "line2": l2,
        "source": str(STATIONS.relative_to(ROOT)),
        "first_epoch_unix_us": int(single[0]), "epochs": SINGLE_EPOCHS, "step_s": 60}, indent=1))
    (inputs / "candidates.json").write_text(json.dumps({
        "snapshot": snapshot.name, "sha256": hashlib.sha256(data).hexdigest(),
        "retrieval": snapshot_source(snapshot),
        "bytes": len(data), "records": len(records),
        "first_epoch_unix_us": int(catalog[0]), "epochs": CATALOG_EPOCHS, "step_s": 60,
        "rule": "first epoch: the latest element-set epoch in the snapshot, floored to the "
                "whole UTC minute",
        "tles": records}, indent=1))


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def sgp4_outcomes(tles, jd, fr) -> tuple[list, dict]:
    """Per element set and epoch: python-sgp4's error code, or OK or
    NON_FINITE for code 0 (see OUTCOMES)."""
    from sgp4.api import Satrec

    rows, details = [], {}
    for index, (l1, l2) in enumerate(tles):
        try:
            satrec = Satrec.twoline2rv(l1, l2)
        except Exception as error:  # noqa: BLE001 - recorded as the set's outcome
            rows.append([REFUSED] * len(jd))
            details[str(index)] = describe(error)
            continue
        if satrec.error:
            details[str(index)] = f"twoline2rv error code {satrec.error}"
        errors, r, v = satrec.sgp4_array(jd, fr)
        finite = np.isfinite(r).all(axis=1) & np.isfinite(v).all(axis=1)
        rows.append([f"code {int(e)}" if e else (OK if f else NON_FINITE)
                     for e, f in zip(errors.tolist(), finite.tolist())])
    return rows, details


def sidereon_token(error: Exception) -> str:
    """The outcome of a Sidereon error: its SGP4 code, NON_FINITE for its
    non-finite-output error, REFUSED otherwise."""
    text = str(error)
    match = re.search(r"SGP4 error code (-?\d+)", text)
    if match:
        return f"code {int(match.group(1))}"
    return NON_FINITE if "non-finite" in text else REFUSED


def sidereon_outcomes(tles, us) -> tuple[list, dict]:
    """Per element set and epoch, Sidereon's Python package (see OUTCOMES). A
    call raises for every epoch when one fails, so a set that raises is
    propagated again one epoch at a time."""
    import sidereon

    improved = sidereon.OpsMode.IMPROVED
    rows, details = [], {}
    for index, (l1, l2) in enumerate(tles):
        try:
            tle = sidereon.Tle(l1, l2, improved)
        except Exception as error:  # noqa: BLE001 - recorded as the set's outcome
            rows.append([REFUSED] * len(us))
            details[str(index)] = describe(error)
            continue
        try:
            states = [tle.propagate(us)]
        except Exception:  # noqa: BLE001 - propagated again epoch by epoch below
            states = []
            for j in range(len(us)):
                try:
                    states.append(tle.propagate(us[j:j + 1]))
                except Exception as error:  # noqa: BLE001 - recorded as the epoch's outcome
                    states.append(sidereon_token(error))
                    details.setdefault(str(index), describe(error))
        row = []
        for state in states:
            if isinstance(state, str):
                row.append(state)
                continue
            finite = (np.isfinite(state.position_km).all(axis=-1)
                      & np.isfinite(state.velocity_km_s).all(axis=-1))
            row.extend(OK if f else NON_FINITE_RESULT for f in np.atleast_1d(finite).tolist())
        rows.append(row)
    return rows, details


def write_outcomes(path: Path, side: str, rows: list, details: dict) -> None:
    """One side's outcomes; a set with OK at every epoch is written as OK."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "side": side, "outcomes": [OK if all(t == OK for t in row) else row for row in rows],
        "details": details}))


def read_outcomes(path: Path, sets: int, epochs: int) -> dict:
    document = json.loads(path.read_text())
    rows = [[OK] * epochs if row == OK else row for row in document["outcomes"]]
    if len(rows) != sets or any(len(row) != epochs for row in rows):
        raise ValueError(f"{path}: outcomes for {len(rows)} sets, expected {sets} sets "
                         f"of {epochs} epochs")
    return {"outcomes": rows, "details": document.get("details", {})}


def outcomes(side: str, workdir: Path) -> None:
    """Write inputs/outcomes/<side>.json for every candidate element set."""
    inputs = workdir / "inputs"
    tles = [(l1, l2) for _, l1, l2 in json.loads((inputs / "candidates.json").read_text())["tles"]]
    if side in ("sgp4", "sgp4-pinned"):
        rows, details = sgp4_outcomes(tles, *catalog_jd(workdir))
    elif side == "sidereon-python":
        rows, details = sidereon_outcomes(tles, np.fromfile(inputs / "catalog_unix_us.i64",
                                                            dtype="<i8"))
    else:
        raise ValueError(side)
    write_outcomes(inputs / "outcomes" / f"{side}.json", side, rows, details)


def compare_outcomes(names: list[str], by_side: dict) -> tuple[list, dict, list]:
    """Kept set indices, excluded counts by reason, and the disagreements.

    A set is kept when every side returns OK at every epoch, and excluded only
    when every side returns the same outcome at every epoch and some of them
    are errors. Every other set is a disagreement."""
    sides = list(by_side)
    kept, excluded, disagreements = [], {}, []
    for index, name in enumerate(names):
        rows = {side: by_side[side]["outcomes"][index] for side in sides}
        first = rows[sides[0]]
        if all(row == first for row in rows.values()):
            if all(token == OK for token in first):
                kept.append(index)
            else:
                excluded[EVERY_SIDE_ERRORS] = excluded.get(EVERY_SIDE_ERRORS, 0) + 1
            continue
        differing = [j for j in range(len(first)) if len({rows[s][j] for s in sides}) > 1]
        disagreements.append({
            "index": index,
            "name": name,
            "epochs_differing": len(differing),
            "first_differing_epoch_index": differing[0],
            "outcomes_there": {side: rows[side][differing[0]] for side in sides},
            "details": {side: by_side[side]["details"][str(index)] for side in sides
                        if str(index) in by_side[side]["details"]},
        })
    return kept, excluded, disagreements


def select(workdir: Path) -> None:
    """Compare every side's outcomes and write inputs/catalog.json: the kept
    element sets, the excluded counts and the disagreements."""
    inputs = workdir / "inputs"
    candidates = json.loads((inputs / "candidates.json").read_text())
    epochs = len(np.fromfile(inputs / "catalog_unix_us.i64", dtype="<i8"))
    by_side = {side: read_outcomes(inputs / "outcomes" / f"{side}.json",
                                   len(candidates["tles"]), epochs)
               for side in OUTCOME_SIDES}
    kept, excluded, disagreements = compare_outcomes(
        [name for name, _, _ in candidates["tles"]], by_side)
    document = {k: v for k, v in candidates.items() if k != "tles"}
    document.update({
        "kept": len(kept),
        "excluded": excluded,
        "error_outcomes": {
            "sides": list(OUTCOME_SIDES),
            "element_sets": len(candidates["tles"]),
            "epochs": epochs,
            "outcomes": OUTCOMES,
            "rule": "kept: every side returns a finite state at every epoch; excluded: every "
                    "side returns the same outcome at every epoch, some of them errors; "
                    "otherwise a disagreement, which fails the row",
            "disagreeing_sets": len(disagreements),
            "disagreements": disagreements[:50],
        },
        "tles": [candidates["tles"][i] for i in kept],
    })
    (inputs / "catalog.json").write_text(json.dumps(document, indent=1))


def single_inputs(workdir: Path):
    inputs = workdir / "inputs"
    single = json.loads((inputs / "single.json").read_text())
    jd = np.fromfile(inputs / "single_jd_whole.f64", dtype="<f8")
    fr = np.fromfile(inputs / "single_jd_fraction.f64", dtype="<f8")
    us = np.fromfile(inputs / "single_unix_us.i64", dtype="<i8")
    return single["line1"], single["line2"], jd, fr, us


def catalog_jd(workdir: Path):
    inputs = workdir / "inputs"
    return (np.fromfile(inputs / "catalog_jd_whole.f64", dtype="<f8"),
            np.fromfile(inputs / "catalog_jd_fraction.f64", dtype="<f8"))


def catalog_inputs(workdir: Path):
    inputs = workdir / "inputs"
    tles = [(l1, l2) for _, l1, l2 in json.loads((inputs / "catalog.json").read_text())["tles"]]
    jd, fr = catalog_jd(workdir)
    us = np.fromfile(inputs / "catalog_unix_us.i64", dtype="<i8")
    return tles, jd, fr, us


def call(side: str, case: str, workdir: Path):
    """A zero-argument callable making the case's call once, with every input
    read and every satellite initialised beforehand (except catalog_init)."""
    if side in ("sgp4", "sgp4-pinned"):
        from sgp4.api import Satrec, SatrecArray

        if case == "single_1440":
            l1, l2, jd, fr, _ = single_inputs(workdir)
            satrec = Satrec.twoline2rv(l1, l2)
            return lambda: satrec.sgp4_array(jd, fr)
        tles, jd, fr, _ = catalog_inputs(workdir)
        if case == "catalog_init":
            return lambda: SatrecArray([Satrec.twoline2rv(l1, l2) for l1, l2 in tles])
        array = SatrecArray([Satrec.twoline2rv(l1, l2) for l1, l2 in tles])
        count = {"catalog_1": 1, "catalog_60": CATALOG_EPOCHS}[case]
        jd, fr = jd[:count].copy(), fr[:count].copy()
        return lambda: array.sgp4(jd, fr)

    import sidereon

    improved = sidereon.OpsMode.IMPROVED
    if case == "single_1440":
        if side != "sidereon-python":
            raise ValueError(f"{side} has no {case}")
        l1, l2, _, _, us = single_inputs(workdir)
        tle = sidereon.Tle(l1, l2, improved)
        return lambda: tle.propagate(us)
    tles, _, _, us = catalog_inputs(workdir)
    if case == "catalog_init":
        if side != "sidereon-python":
            raise ValueError(f"{side} has no {case}")
        return lambda: [sidereon.Tle(l1, l2, improved) for l1, l2 in tles]
    count = {"catalog_1": 1, "catalog_60": CATALOG_EPOCHS}[case]
    us = us[:count].copy()
    if side == "sidereon-python":
        return lambda: sidereon.propagate_batch(tles, us, opsmode=improved, parallel=False)
    if side == "sidereon-python-preparsed":
        objects = [sidereon.Tle(l1, l2, improved) for l1, l2 in tles]
        return lambda: [tle.propagate(us) for tle in objects]
    raise ValueError(side)


def outputs(side: str, workdir: Path) -> None:
    out = workdir / "outputs" / side
    out.mkdir(parents=True, exist_ok=True)
    if side in ("sgp4", "sgp4-pinned"):
        errors, r, v = call(side, "single_1440", workdir)()
        single_errors = int(np.count_nonzero(errors))
        errors, rc, vc = call(side, "catalog_60", workdir)()
        info = {"nonzero_error_codes": {"single": single_errors,
                                        "catalog": int(np.count_nonzero(errors))}}
    else:
        info = {}
        single = call("sidereon-python", "single_1440", workdir)()
        r, v = single.position_km, single.velocity_km_s
        batch = call(side, "catalog_60", workdir)()
        if side == "sidereon-python-preparsed":
            rc = np.stack([item.position_km for item in batch])
            vc = np.stack([item.velocity_km_s for item in batch])
        else:
            rc, vc = batch.position_km, batch.velocity_km_s
    for name, array in (("single_r", r), ("single_v", v), ("catalog_r", rc), ("catalog_v", vc)):
        np.ascontiguousarray(array, dtype="<f8").tofile(out / f"{name}.f64")
    # After the propagation, so the portable libm's counts include it.
    info = {**environment(side), **info}
    (out / "environment.json").write_text(json.dumps(info, indent=1))


def elements(side: str, workdir: Path) -> None:
    """Element sets whose B* Sidereon reads differently from this side's
    python-sgp4 `twoline2rv` (which forms `0.<mantissa> * pow(10.0, exponent)`)."""
    import sidereon
    from sgp4.api import Satrec

    tles = json.loads((workdir / "inputs" / "catalog.json").read_text())["tles"]
    differs, by_exponent, examples, indices = 0, {}, [], []
    for index, (name, l1, l2) in enumerate(tles):
        ours = sidereon.Tle(l1, l2, sidereon.OpsMode.IMPROVED).elements.bstar
        theirs = Satrec.twoline2rv(l1, l2).bstar
        if ours != theirs:
            differs += 1
            indices.append(index)
            by_exponent[l1[59:61]] = by_exponent.get(l1[59:61], 0) + 1
            if len(examples) < 5:
                examples.append({"name": name, "bstar_field": l1[53:61],
                                 "sidereon": ours.hex(), "python_sgp4": theirs.hex()})
    out = workdir / "outputs" / side
    out.mkdir(parents=True, exist_ok=True)
    (out / "bstar_differs.json").write_text(json.dumps(indices))
    (out / "elements.json").write_text(json.dumps({
        "element_sets": len(tles), "bstar_differs": differs,
        "bstar_differs_by_exponent_field": by_exponent, "examples": examples}, indent=1))


def environment(side: str) -> dict:
    import importlib.metadata as md
    import platform

    import sgp4
    from sgp4.api import accelerated

    info = {"python": platform.python_version(),
            "packages": {d.metadata["Name"].lower(): d.version for d in md.distributions()},
            "sgp4_module": sgp4.__file__, "sgp4_version": sgp4.__version__,
            "sgp4_accelerated": bool(accelerated)}
    if side == "sgp4-pinned":
        import driver
        import pinned

        info.update(driver.checked(lambda: {**pinned.pinned_sgp4(), **pinned.portable_math()}))
    return info


def main() -> None:
    side, action, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if action == "prepare-epochs":
        prepare_epochs(workdir, Path(sys.argv[4]))
    elif action == "outcomes":
        outcomes(side, workdir)
    elif action == "select":
        select(workdir)
    elif action == "outputs":
        outputs(side, workdir)
    elif action == "elements":
        elements(side, workdir)
    elif action == "warm":
        from timing import measure, print_timing

        print_timing(sys.argv[4], measure(call(side, sys.argv[4], workdir)))
    elif action == "cold":
        call(side, sys.argv[4], workdir)()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
