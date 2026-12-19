"""Python sides of the skyfield-tca row.

usage: python_side.py <side> <action> <workdir> [case]

Sides:
  skyfield         Skyfield 1.54's minimum search on the TEME range of two
                   EarthSatellites, from the PyPI wheels (NumPy, C++-accelerated
                   sgp4). The timed call is `minima`: the search of `search` in
                   crates/sidereon-core/fixtures-generators/generate_skyfield_tca.py,
                   the function that records the fixture Sidereon's
                   find_tca_candidates reproduces (searchlib.find_minima with
                   EarthSatellite.find_events' step for the faster satellite),
                   returning arrays. `search` also writes every value as
                   hexadecimal text for the fixture; the outputs check that
                   `minima` gives the same bits as `search`.
  sidereon-python  Sidereon's Python find_tca_candidates and screen_tca_candidates
                   (PyPI 4.6.0) with their default options, the Skyfield 1.54
                   minimum search.
  skyfield-pinned  The same search in the environment that recorded the fixture:
                   NumPy 2.5.5 built from source with scalar kernels and
                   -ffp-contract=off on FlexiBLAS, python-sgp4 2.22's C++ built
                   without contraction, the portable libm preloaded. Its outputs
                   come from `search`, and it checks that environment as the
                   fixture generator does (`numerical_kernels`). Not timed.

Cases: pair_1day (ISS and Tianhe from the stations fixture, one day from the ISS
element-set epoch) and screen_1000 (the ISS against 1,000 secondaries from a
CelesTrak snapshot, one day).

Secondary selection: the `outcomes` action of every side (skyfield,
skyfield-pinned, sidereon-python and rust) writes what that side returned for
each secondary in `inputs/candidates.json` (see OUTCOMES). `select` keeps the
secondaries every side searches without error, excludes a secondary only when
every side returns the same error, and lists every other difference as a
disagreement, which fails the row.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GENERATORS = ROOT / "crates/sidereon-core/fixtures-generators"
STATIONS = ROOT / "crates/sidereon-core/tests/fixtures/celestrak/stations.tle"
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(GENERATORS))

DAY_S = 86400.0
UNIX_JD = 2440587.5
PAIR = ("ISS (ZARYA)", "CSS (TIANHE)")
PRIMARY_NORAD = "25544"
SECONDARIES = 1000
FLOAT_MAX = sys.float_info.max

# What a side returned for one secondary over the screening window.
OK = "ok"
NON_FINITE = "non-finite"
NON_FINITE_RESULT = "non-finite state returned as a result"
REFUSED = "refused"
OUTCOMES = {
    OK: "finite candidates, no error",
    "code N": "SGP4 error code N (1 to 6)",
    NON_FINITE: "non-finite output (Skyfield), or Sidereon's non-finite-output error",
    NON_FINITE_RESULT: "Sidereon returned a non-finite candidate without an error",
    REFUSED: "the element set was not read, or the search failed for another reason",
}
OUTCOME_SIDES = ("skyfield-pinned", "skyfield", "sidereon-python", "rust")
EVERY_SIDE_ERRORS = "every side returns the same error"


def to_bits(value: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def from_bits(text: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(text, 16)))[0]


def read_tle_file(path: Path) -> list[tuple[str, str, str]]:
    lines = [line.rstrip() for line in path.read_text().splitlines() if line.strip()]
    out, i = [], 0
    while i + 2 < len(lines):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if l1.startswith("1 ") and l2.startswith("2 "):
            out.append((name.strip(), l1, l2))
            i += 3
        else:
            i += 1
    return out


def timescale():
    from skyfield.api import load

    return load.timescale(builtin=True)


def skyfield_search():
    from generate_skyfield_tca import search

    return search


def minima(ts, a, b, start, end) -> dict:
    """The search of generate_skyfield_tca.search for satellites `a` and `b`,
    returning arrays: for each range minimum, the split UTC Julian date, the
    seconds from the window start, the range and the TEME relative position
    and velocity (3 x n), each computed as `search` computes it."""
    import numpy as np
    from generate_skyfield_tca import teme
    from skyfield import searchlib
    from skyfield.constants import DAY_S, tau
    from skyfield.functions import length_of

    def distance(t):
        return length_of(teme(a, t)[0] - teme(b, t)[0])

    rates = [1440 * (sat.model.no_kozai / tau) for sat in (a, b)]
    distance.step_days = 0.05 / max(1.0, *rates)
    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    times, _ = searchlib.find_minima(t0, t1, distance)
    if not len(times):
        empty = np.empty(0)
        return {"jd_whole": empty, "jd_fraction": empty, "seconds": empty, "km": empty,
                "position": np.empty((3, 0)), "velocity": np.empty((3, 0))}
    pa, va = teme(a, times)
    pb, vb = teme(b, times)
    return {"jd_whole": times.whole,
            "jd_fraction": times.tai_fraction - times._leap_seconds() / DAY_S,
            "seconds": (times - t0) * DAY_S, "km": length_of(pa - pb),
            "position": pa - pb, "velocity": va - vb}


def minima_events(arrays: dict) -> list[dict]:
    """`minima`'s arrays as events in the row's format."""
    return [{"jd": [to_bits(arrays["jd_whole"][i]), to_bits(arrays["jd_fraction"][i])],
             "seconds": to_bits(arrays["seconds"][i]), "km": to_bits(arrays["km"][i]),
             "position": [to_bits(v) for v in arrays["position"][:, i]],
             "velocity": [to_bits(v) for v in arrays["velocity"][:, i]]}
            for i in range(len(arrays["km"]))]


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def sgp4_error_codes() -> dict[str, int]:
    """Invert sgp4.api.SGP4_ERRORS: Skyfield message text -> SGP4 error code."""
    from sgp4.api import SGP4_ERRORS

    return {message: int(code) for code, message in SGP4_ERRORS.items()}


def skyfield_error_token(error: Exception) -> tuple[str, str]:
    """The outcome of a Skyfield search error: SGP4 code when `teme` raises
    `ValueError(messages)` with `sgp4.api.SGP4_ERRORS` strings (or a single
    such string), NON_FINITE for a non-finite error, REFUSED otherwise."""
    if isinstance(error, ValueError) and len(error.args) == 1:
        arg = error.args[0]
        by_message = sgp4_error_codes()
        if isinstance(arg, str):
            code = by_message.get(arg)
            if code:
                return f"code {code}", f"SGP4 error code {code}: {arg}"
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                if item is None:
                    continue
                if isinstance(item, str):
                    code = by_message.get(item)
                    if code:
                        return f"code {code}", f"SGP4 error code {code}: {item}"
    text = str(error)
    match = re.search(r"SGP4 error code (-?\d+)", text)
    if match:
        return f"code {int(match.group(1))}", describe(error)
    if "non-finite" in text.lower():
        return NON_FINITE, describe(error)
    return REFUSED, describe(error)


def sidereon_token(error: Exception) -> str:
    """The outcome of a Sidereon error: its SGP4 code, NON_FINITE for its
    non-finite-output error, REFUSED otherwise."""
    text = str(error)
    match = re.search(r"SGP4 error code (-?\d+)", text)
    if match:
        return f"code {int(match.group(1))}"
    return NON_FINITE if "non-finite" in text.lower() else REFUSED


def skyfield_arrays_finite(arrays: dict) -> bool:
    import numpy as np

    return all(bool(np.isfinite(value).all()) for value in arrays.values())


def skyfield_events_finite(events: list[dict]) -> bool:
    for event in events:
        values = [*event["jd"], event["seconds"], event["km"],
                  *event["position"], *event["velocity"]]
        if not all(math.isfinite(from_bits(v)) for v in values):
            return False
    return True


def sidereon_candidates_finite(candidates) -> bool:
    for c in candidates:
        values = (c.tca_time_jd_whole, c.tca_time_jd_fraction,
                  c.tca_seconds_since_window_start, c.miss_distance_km,
                  *c.relative_position_km, *c.relative_velocity_km_s)
        if not all(math.isfinite(v) for v in values):
            return False
    return True


def prepare_candidates(workdir: Path, snapshot: Path) -> None:
    """Write inputs/pair.json, inputs/snapshot.json (ordered non-primary
    candidates), inputs/selection.json and the first batch in
    inputs/candidates.json."""
    import hashlib

    from driver import snapshot_source
    from sgp4.api import Satrec

    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    stations = {name: (l1, l2) for name, l1, l2 in read_tle_file(STATIONS)}
    primary = Satrec.twoline2rv(*stations[PAIR[0]])
    start = (primary.jdsatepoch, primary.jdsatepochF)
    end = (primary.jdsatepoch, primary.jdsatepochF + DAY_S / DAY_S)
    (inputs / "pair.json").write_text(json.dumps({
        "names": list(PAIR), "source": str(STATIONS.relative_to(ROOT)),
        "primary": list(stations[PAIR[0]]), "secondary": list(stations[PAIR[1]]),
        "start": [to_bits(v) for v in start], "end": [to_bits(v) for v in end],
        "rule": "one day from the primary's element-set epoch"}, indent=1))

    records = read_tle_file(snapshot)
    by_norad = sorted(records, key=lambda r: int(r[1][2:7]))
    primary_tle = next(r for r in records if r[1][2:7].strip() == PRIMARY_NORAD)
    epochs = [Satrec.twoline2rv(l1, l2) for _, l1, l2 in records]
    latest = max((s.jdsatepoch - UNIX_JD) * DAY_S + s.jdsatepochF * DAY_S for s in epochs)
    t0 = math.floor(latest / 60.0) * 60
    days, seconds = divmod(t0, 86400)
    start = (UNIX_JD + days, seconds / DAY_S)
    end = (UNIX_JD + days, seconds / DAY_S + 1.0)
    candidates = [[name, l1, l2] for name, l1, l2 in by_norad
                  if l1[2:7].strip() != PRIMARY_NORAD]
    start_bits = [to_bits(v) for v in start]
    end_bits = [to_bits(v) for v in end]
    data = snapshot.read_bytes()
    (inputs / "snapshot.json").write_text(json.dumps({
        "snapshot": snapshot.name, "sha256": hashlib.sha256(data).hexdigest(),
        "retrieval": snapshot_source(snapshot),
        "bytes": len(data), "records": len(records),
        "primary": [primary_tle[1], primary_tle[2]], "primary_name": primary_tle[0],
        "start": start_bits, "end": end_bits,
        "rule": "window: one day from the latest element-set epoch in the snapshot, floored to "
                "the whole UTC minute; secondaries: ascending catalog number, skipping the "
                "primary; kept when every side returns finite candidates, excluded only when "
                "every side returns the same error, otherwise a disagreement which fails the row",
        "candidates": candidates}, indent=1))
    (inputs / "selection.json").write_text(json.dumps({
        "target": SECONDARIES, "offset": 0, "checked": 0,
        "kept": [], "excluded": {}, "disagreements": []}))
    (inputs / "candidates.json").write_text(json.dumps({
        "primary": [primary_tle[1], primary_tle[2]],
        "start": start_bits, "end": end_bits, "offset": 0,
        "secondaries": candidates[:SECONDARIES]}, indent=1))


def skyfield_outcomes(primary, secondaries, start, end, *, reference: bool) -> tuple[list, dict]:
    """Per secondary: OK, SGP4 code, NON_FINITE or REFUSED (see OUTCOMES)."""
    from skyfield.api import EarthSatellite

    ts = timescale()
    try:
        primary_sat = EarthSatellite(primary[0], primary[1], "p", ts)
    except Exception as error:  # noqa: BLE001 - recorded as the batch's outcome
        detail = describe(error)
        return [REFUSED] * len(secondaries), {str(i): detail for i in range(len(secondaries))}
    if primary_sat.model.error:
        code = int(primary_sat.model.error)
        detail = f"twoline2rv error code {code}"
        return [f"code {code}"] * len(secondaries), {str(i): detail for i in range(len(secondaries))}
    search = skyfield_search() if reference else None
    tokens, details = [], {}
    for index, (_, l1, l2) in enumerate(secondaries):
        try:
            sat = EarthSatellite(l1, l2, "s", ts)
        except Exception as error:  # noqa: BLE001 - recorded as the secondary's outcome
            tokens.append(REFUSED)
            details[str(index)] = describe(error)
            continue
        if sat.model.error:
            code = int(sat.model.error)
            tokens.append(f"code {code}")
            details[str(index)] = f"twoline2rv error code {code}"
            continue
        try:
            if reference:
                events = search(ts, {"p": primary_sat, "s": sat}, "s", "p", "s",
                                start, end)["events"]
                finite = skyfield_events_finite(events)
            else:
                arrays = minima(ts, primary_sat, sat, start, end)
                finite = skyfield_arrays_finite(arrays)
        except Exception as error:  # noqa: BLE001 - recorded as the secondary's outcome
            token, detail = skyfield_error_token(error)
            tokens.append(token)
            details[str(index)] = detail
            continue
        if finite:
            tokens.append(OK)
        else:
            tokens.append(NON_FINITE)
            details[str(index)] = "non-finite output returned by Skyfield search"
    return tokens, details


def sidereon_outcomes(primary, secondaries, start, end) -> tuple[list, dict]:
    """Per secondary, Sidereon's Python find_tca_candidates (see OUTCOMES)."""
    import sidereon

    tokens, details = [], {}
    for index, (_, l1, l2) in enumerate(secondaries):
        try:
            candidates = sidereon.find_tca_candidates(primary[0], primary[1], l1, l2, start, end)
        except Exception as error:  # noqa: BLE001 - recorded as the secondary's outcome
            tokens.append(sidereon_token(error))
            details[str(index)] = describe(error)
            continue
        if sidereon_candidates_finite(candidates):
            tokens.append(OK)
        else:
            tokens.append(NON_FINITE_RESULT)
            details[str(index)] = "Sidereon returned a non-finite candidate without an error"
    return tokens, details


def write_outcomes(path: Path, side: str, tokens: list, details: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"side": side, "outcomes": tokens, "details": details}))


def read_outcomes(path: Path, count: int) -> dict:
    document = json.loads(path.read_text())
    tokens = document["outcomes"]
    if len(tokens) != count:
        raise ValueError(f"{path}: outcomes for {len(tokens)} secondaries, expected {count}")
    return {"outcomes": tokens, "details": document.get("details", {})}


def outcomes(side: str, workdir: Path) -> None:
    """Write inputs/outcomes/<side>.json for the current batch in
    inputs/candidates.json."""
    inputs = workdir / "inputs"
    batch = json.loads((inputs / "candidates.json").read_text())
    start = tuple(from_bits(v) for v in batch["start"])
    end = tuple(from_bits(v) for v in batch["end"])
    primary, secondaries = batch["primary"], batch["secondaries"]
    if side in ("skyfield", "skyfield-pinned"):
        tokens, details = skyfield_outcomes(primary, secondaries, start, end,
                                            reference=side == "skyfield-pinned")
    elif side == "sidereon-python":
        tokens, details = sidereon_outcomes(primary, secondaries, start, end)
    else:
        raise ValueError(side)
    write_outcomes(inputs / "outcomes" / f"{side}.json", side, tokens, details)


def compare_outcomes(names: list[str], by_side: dict, offset: int = 0) -> tuple[list, dict, list]:
    """Kept batch indices, excluded counts by reason, and the disagreements.

    A secondary is kept when every side returns OK, and excluded only when
    every side returns the same error token (never OK and never
    NON_FINITE_RESULT). Every other secondary is a disagreement."""
    sides = list(by_side)
    kept, excluded, disagreements = [], {}, []
    for index, name in enumerate(names):
        tokens = {side: by_side[side]["outcomes"][index] for side in sides}
        first = tokens[sides[0]]
        if all(token == first for token in tokens.values()):
            if first == OK:
                kept.append(index)
                continue
            if first != NON_FINITE_RESULT:
                excluded[EVERY_SIDE_ERRORS] = excluded.get(EVERY_SIDE_ERRORS, 0) + 1
                continue
        disagreements.append({
            "index": offset + index,
            "name": name,
            "outcomes": tokens,
            "details": {side: by_side[side]["details"][str(index)] for side in sides
                        if str(index) in by_side[side]["details"]},
        })
    return kept, excluded, disagreements


def select(workdir: Path) -> None:
    """Compare every side's outcomes for the current batch, advance to the next
    batch when fewer than `target` secondaries are kept, and write
    inputs/screen.json once selection finishes."""
    inputs = workdir / "inputs"
    snapshot = json.loads((inputs / "snapshot.json").read_text())
    selection = json.loads((inputs / "selection.json").read_text())
    batch = json.loads((inputs / "candidates.json").read_text())
    secondaries = batch["secondaries"]
    by_side = {side: read_outcomes(inputs / "outcomes" / f"{side}.json", len(secondaries))
               for side in OUTCOME_SIDES}
    kept_indices, excluded, disagreements = compare_outcomes(
        [name for name, _, _ in secondaries], by_side, offset=batch["offset"])
    selection["kept"].extend(secondaries[i] for i in kept_indices)
    for reason, count in excluded.items():
        selection["excluded"][reason] = selection["excluded"].get(reason, 0) + count
    selection["disagreements"].extend(disagreements)
    selection["offset"] = batch["offset"] + len(secondaries)
    selection["checked"] += len(secondaries)
    (inputs / "selection.json").write_text(json.dumps(selection))

    remaining = selection["target"] - len(selection["kept"])
    all_candidates = snapshot["candidates"]
    next_batch = (all_candidates[selection["offset"]:selection["offset"] + remaining]
                  if remaining > 0 else [])
    (inputs / "candidates.json").write_text(json.dumps({
        "primary": snapshot["primary"], "start": snapshot["start"], "end": snapshot["end"],
        "offset": selection["offset"], "secondaries": next_batch}, indent=1))
    if next_batch:
        return

    document = {k: v for k, v in snapshot.items() if k != "candidates"}
    document.update({
        "kept": len(selection["kept"]),
        "excluded": selection["excluded"],
        "error_outcomes": {
            "sides": list(OUTCOME_SIDES),
            "checked_secondaries": selection["checked"],
            "target_secondaries": selection["target"],
            "outcomes": OUTCOMES,
            "rule": "kept: every side returns finite candidates; excluded: every side returns "
                    "the same error; otherwise a disagreement, which fails the row",
            "disagreeing_sets": len(selection["disagreements"]),
            "disagreements": selection["disagreements"][:50],
        },
        "secondaries": selection["kept"],
    })
    (inputs / "screen.json").write_text(json.dumps(document, indent=1))


def load_case(workdir: Path, case: str) -> dict:
    doc = json.loads((workdir / "inputs" / ("pair.json" if case == "pair_1day" else
                                            "screen.json")).read_text())
    doc["start"] = tuple(from_bits(v) for v in doc["start"])
    doc["end"] = tuple(from_bits(v) for v in doc["end"])
    if case == "pair_1day":
        doc["secondaries"] = [[doc["names"][1], *doc["secondary"]]]
    return doc


def skyfield_event(event: dict) -> dict:
    return {key: event[key] for key in ("jd", "seconds", "km", "position", "velocity")}


def sidereon_event(candidate) -> dict:
    return {
        "jd": [to_bits(candidate.tca_time_jd_whole), to_bits(candidate.tca_time_jd_fraction)],
        "seconds": to_bits(candidate.tca_seconds_since_window_start),
        "km": to_bits(candidate.miss_distance_km),
        "position": [to_bits(v) for v in candidate.relative_position_km],
        "velocity": [to_bits(v) for v in candidate.relative_velocity_km_s],
    }


def call(side: str, case: str, workdir: Path, reference: bool = False):
    """A zero-argument callable making the case's call once; it returns the
    result for every pair, in secondary order. The Skyfield sides return
    `minima`'s arrays, or with `reference` the events of `search`."""
    doc = load_case(workdir, case)
    start, end = doc["start"], doc["end"]
    primary = doc["primary"]
    secondaries = doc["secondaries"]
    if side in ("skyfield", "skyfield-pinned"):
        from skyfield.api import EarthSatellite

        ts = timescale()
        sats = {"p": EarthSatellite(primary[0], primary[1], "p", ts)}
        names = []
        for i, (_, l1, l2) in enumerate(secondaries):
            sats[f"s{i}"] = EarthSatellite(l1, l2, f"s{i}", ts)
            names.append(f"s{i}")
        if reference:
            search = skyfield_search()
            return lambda: [[skyfield_event(e) for e in
                             search(ts, sats, name, "p", name, start, end)["events"]]
                            for name in names]
        primary_sat = sats["p"]
        secondary_sats = [sats[name] for name in names]
        return lambda: [minima(ts, primary_sat, sat, start, end) for sat in secondary_sats]
    if side == "sidereon-python":
        import sidereon

        if case == "pair_1day":
            l1, l2 = secondaries[0][1], secondaries[0][2]
            return lambda: [sidereon.find_tca_candidates(primary[0], primary[1], l1, l2,
                                                         start, end)]
        pairs = [(l1, l2) for _, l1, l2 in secondaries]

        def screen():
            hits = sidereon.screen_tca_candidates(primary[0], primary[1], pairs, start, end,
                                                  FLOAT_MAX)
            out = [[] for _ in pairs]
            for hit in hits:
                out[hit.secondary_index].append(hit.candidate)
            return out

        return screen
    raise ValueError(side)


def reference_provenance() -> dict:
    """The checks generate_skyfield_tca.py makes of the environment it records
    the fixture in, and that python-sgp4 and the portable libm are the pinned
    builds. Raises otherwise."""
    import numpy
    import skyfield
    from generate_skyfield_events import numerical_kernels

    import pinned

    if skyfield.__version__ != "1.54" or numpy.__version__ != "2.5.5":
        raise RuntimeError(f"Skyfield {skyfield.__version__} on NumPy {numpy.__version__}, "
                           "not Skyfield 1.54 on NumPy 2.5.5")
    return {**numerical_kernels(), **pinned.pinned_sgp4(), **pinned.portable_math()}


def environment(side: str) -> dict:
    import importlib.metadata as md
    import platform

    import numpy
    import sgp4
    from sgp4.api import accelerated

    config = numpy.__config__.CONFIG
    from numpy._core import _multiarray_umath as umath

    info = {
        "python": platform.python_version(),
        "packages": {d.metadata["Name"].lower(): d.version for d in md.distributions()},
        "sgp4_module": sgp4.__file__, "sgp4_accelerated": bool(accelerated),
        "numpy_blas": config["Build Dependencies"]["blas"]["name"],
        "numpy_c_args": config["Compilers"]["c"].get("args"),
        "numpy_cpu_baseline": list(umath.__cpu_baseline__),
        "numpy_cpu_dispatch": list(umath.__cpu_dispatch__),
    }
    if side == "skyfield-pinned":
        import driver

        # A failure leaves the row's status reference_unverified (row.py).
        info.update(driver.checked(reference_provenance))
    return info


def outputs(side: str, workdir: Path) -> None:
    """Every case's events. The skyfield side's come from the timed call and
    are checked against `search` (`minima_matches_search`); the
    skyfield-pinned side's come from `search`."""
    out = workdir / "outputs" / side
    out.mkdir(parents=True, exist_ok=True)
    document, matches = {}, {}
    for case in ("pair_1day", "screen_1000"):
        if side == "sidereon-python":
            pairs = [[sidereon_event(c) for c in events] for events in call(side, case, workdir)()]
        elif side == "skyfield":
            pairs = [minima_events(arrays) for arrays in call(side, case, workdir)()]
            reference = call(side, case, workdir, reference=True)()
            matches[case] = {"pairs": len(pairs), "events": sum(map(len, pairs)),
                             "bit_identical": pairs == reference}
        else:
            pairs = call(side, case, workdir, reference=True)()
        document[case] = pairs
    if side == "skyfield":
        document["minima_matches_search"] = matches
    # After the search, so the portable libm's counts include it.
    document["environment"] = environment(side)
    (out / "results.json").write_text(json.dumps(document))


def main() -> None:
    side, action, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if action == "prepare-candidates":
        prepare_candidates(workdir, Path(sys.argv[4]))
    elif action == "outcomes":
        outcomes(side, workdir)
    elif action == "select":
        select(workdir)
    elif action == "outputs":
        outputs(side, workdir)
    elif action == "warm":
        from timing import measure, print_timing

        print_timing(sys.argv[4], measure(call(side, sys.argv[4], workdir)))
    elif action == "cold":
        call(side, sys.argv[4], workdir)()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
