"""Python sides of the catalog-screening row.

usage: python_side.py <side> <action> <workdir> [case]

Sides:
  skyfield         Skyfield 1.54 + python-sgp4 2.22 from the PyPI wheels,
                   looping over every unordered pair (i, j) (i < j) with the
                   minimum search of `generate_skyfield_tca.search` and keeping
                   approaches at or below the threshold (10 km).
  skyfield-pinned  The same all-pairs search in the environment that recorded
                   the Skyfield TCA fixtures: NumPy 2.5.5 built from source
                   (FlexiBLAS netlib, scalar kernels, -ffp-contract=off),
                   python-sgp4 2.22 C++ built without contraction, and the
                   portable libm preloaded. Not timed.

Cases: catalog_100 (100 LEO objects, 4,950 pairs), catalog_300 (300 LEO
objects, 44,850 pairs), and catalog_1000 (1,000 LEO objects, 499,500 pairs),
one day from 2025-01-09T00:00:00Z, threshold 10 km.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GENERATORS = ROOT / "crates/sidereon-core/fixtures-generators"
STATIONS = ROOT / "crates/sidereon-core/tests/fixtures/celestrak/stations.tle"
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(GENERATORS))

DAY_S = 86400.0
START_UTC = "2025-01-09T00:00:00Z"
END_UTC = "2025-01-10T00:00:00Z"
START_JD = (2460684.5, 0.0)
END_JD = (2460685.5, 0.0)
THRESHOLD_KM = 10.0
LEO_MIN_MEAN_MOTION = 11.25
LEO_MAX_ECCENTRICITY = 0.25
SGP4_EPHEMERIS_TYPES = ("0", "2", " ")
SIZES = (100, 300, 1000)
CASE_SIZES = {f"catalog_{n}": n for n in SIZES}
TARGET_OBJECTS = max(SIZES)
PROBE_PAIRS = 100

OK = "ok"
NON_FINITE = "non-finite"
NON_FINITE_RESULT = "non-finite state returned as a result"
REFUSED = "refused"
OUTCOMES = {
    OK: "finite propagation across the 1-day window, no error",
    "code N": "SGP4 error code N (1 to 6)",
    NON_FINITE: "non-finite output (Skyfield), or Sidereon's non-finite-output error",
    NON_FINITE_RESULT: "Sidereon returned a non-finite candidate without an error",
    REFUSED: "the element set was not read, or failed for another reason",
}
OUTCOME_SIDES = ("skyfield-pinned", "skyfield", "rust")
EVERY_SIDE_ERRORS = "every side returns the same error"


def to_bits(value: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def from_bits(text: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(text, 16)))[0]


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return (s, e)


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


def select_leo_candidates(records: list[tuple[str, str, str]]) -> list[list[str]]:
    """Active LEO objects (mean motion >= 11.25 rev/day, eccentricity < 0.25,
    SGP4 ephemeris type 0/2/blank), ordered by ascending NORAD catalog number."""
    selected = []
    for name, l1, l2 in records:
        if len(l1) < 63 or len(l2) < 63:
            continue
        if l1[62:63] not in SGP4_EPHEMERIS_TYPES:
            continue
        try:
            norad = int(l1[2:7])
            mean_motion = float(l2[52:63])
            eccentricity = float("0." + l2[26:33].strip())
        except ValueError:
            continue
        if mean_motion >= LEO_MIN_MEAN_MOTION and eccentricity < LEO_MAX_ECCENTRICITY:
            selected.append((norad, name, l1, l2))
    selected.sort(key=lambda item: item[0])
    return [[name, l1, l2] for _, name, l1, l2 in selected]


def timescale():
    from skyfield.api import load

    return load.timescale(builtin=True)


def skyfield_search():
    from generate_skyfield_tca import search

    return search


def pair_hits_numeric(ts, a, b, rate_a: float, rate_b: float, t0, t1,
                      lo_sum: tuple[float, float], hi_sum: tuple[float, float],
                      threshold_km: float) -> list[tuple]:
    """Skyfield minimum search for one pair (a, b), returning numeric tuples
    for every in-window minimum with miss distance <= threshold_km."""
    import numpy as np
    from generate_skyfield_tca import teme
    from skyfield import searchlib
    from skyfield.constants import DAY_S
    from skyfield.functions import length_of

    def distance(t):
        return length_of(teme(a, t)[0] - teme(b, t)[0])

    distance.step_days = 0.05 / max(1.0, rate_a, rate_b)
    times, _ = searchlib.find_minima(t0, t1, distance)
    if not len(times):
        return []
    pa, va = teme(a, times)
    pb, vb = teme(b, times)
    diff_p = pa - pb
    ranges = length_of(diff_p)
    if not bool(np.any(ranges <= threshold_km)):
        return []
    diff_v = va - vb
    fractions = times.tai_fraction - times._leap_seconds() / DAY_S
    elapsed = (times - t0) * DAY_S
    hits = []
    for k in range(len(ranges)):
        km = float(ranges[k])
        if not (km <= threshold_km):
            continue
        whole = float(times.whole[k])
        frac = float(fractions[k])
        jd_sum = two_sum(whole, frac)
        if jd_sum < lo_sum or jd_sum > hi_sum:
            continue
        hits.append((
            whole,
            frac,
            float(elapsed[k]),
            km,
            (float(diff_p[0, k]), float(diff_p[1, k]), float(diff_p[2, k])),
            (float(diff_v[0, k]), float(diff_v[1, k]), float(diff_v[2, k])),
        ))
    return hits


def screen_catalog(ts, satellites: list, start: tuple[float, float],
                   end: tuple[float, float], threshold_km: float) -> list[tuple]:
    """Screen every unordered pair (i, j) (i < j) in `satellites` over
    [start, end] for minima with miss distance <= threshold_km."""
    from skyfield.constants import tau

    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    lo_sum = two_sum(*start)
    hi_sum = two_sum(*end)
    rates = [1440 * (sat.model.no_kozai / tau) for sat in satellites]
    n = len(satellites)
    out = []
    for i in range(n):
        sat_i = satellites[i]
        rate_i = rates[i]
        for j in range(i + 1, n):
            for hit in pair_hits_numeric(
                ts, sat_i, satellites[j], rate_i, rates[j],
                t0, t1, lo_sum, hi_sum, threshold_km,
            ):
                out.append((i, j, *hit))
    return out


def format_hits(raw_hits: list[tuple], names: list[str]) -> list[dict]:
    """Convert `screen_catalog` numeric hits into the row's hex-bit format."""
    out = []
    for i, j, whole, frac, seconds, km, pos, vel in raw_hits:
        out.append({
            "primary_index": i,
            "primary_name": names[i],
            "secondary_index": j,
            "secondary_name": names[j],
            "jd": [to_bits(whole), to_bits(frac)],
            "seconds": to_bits(seconds),
            "km": to_bits(km),
            "position": [to_bits(v) for v in pos],
            "velocity": [to_bits(v) for v in vel],
        })
    return out


def search_pair_hits(ts, sat_a, sat_b, i: int, j: int, names: list[str],
                     start: tuple[float, float], end: tuple[float, float],
                     threshold_km: float) -> list[dict]:
    """Reference hits for one pair via `generate_skyfield_tca.search`, with the
    same split-JD window check and <= threshold_km filter."""
    search = skyfield_search()
    lo_sum = two_sum(*start)
    hi_sum = two_sum(*end)
    events = search(ts, {"a": sat_a, "b": sat_b}, "pair", "a", "b", start, end)["events"]
    out = []
    for event in events:
        whole = from_bits(event["jd"][0])
        frac = from_bits(event["jd"][1])
        jd_sum = two_sum(whole, frac)
        if jd_sum < lo_sum or jd_sum > hi_sum:
            continue
        if from_bits(event["km"]) <= threshold_km:
            out.append({
                "primary_index": i,
                "primary_name": names[i],
                "secondary_index": j,
                "secondary_name": names[j],
                "jd": event["jd"],
                "seconds": event["seconds"],
                "km": event["km"],
                "position": event["position"],
                "velocity": event["velocity"],
            })
    return out


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def sgp4_error_codes() -> dict[str, int]:
    from sgp4.api import SGP4_ERRORS

    return {message: int(code) for code, message in SGP4_ERRORS.items()}


def skyfield_error_token(error: Exception) -> tuple[str, str]:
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


def prepare_candidates(workdir: Path, snapshot: Path) -> None:
    """Write inputs/snapshot.json, inputs/selection.json, and the first batch
    in inputs/candidates.json."""
    from driver import snapshot_source

    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    records = read_tle_file(snapshot)
    candidates = select_leo_candidates(records)
    start_bits = [to_bits(v) for v in START_JD]
    end_bits = [to_bits(v) for v in END_JD]
    threshold_bits = to_bits(THRESHOLD_KM)
    data = snapshot.read_bytes()
    (inputs / "snapshot.json").write_text(json.dumps({
        "snapshot": snapshot.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "retrieval": snapshot_source(snapshot),
        "bytes": len(data),
        "records": len(records),
        "leo_candidates": len(candidates),
        "start_utc": START_UTC,
        "end_utc": END_UTC,
        "start": start_bits,
        "end": end_bits,
        "threshold_km": THRESHOLD_KM,
        "threshold_km_bits": threshold_bits,
        "rule": (
            f"window: one day from fixed epoch {START_UTC} to {END_UTC}; "
            f"threshold: {THRESHOLD_KM} km (miss distance <= threshold); "
            f"catalogs of {', '.join(str(n) for n in SIZES)} objects: first N valid objects "
            f"in ascending NORAD catalog number order among active LEO element sets "
            f"(mean motion >= {LEO_MIN_MEAN_MOTION} rev/day, eccentricity < {LEO_MAX_ECCENTRICITY}, "
            f"SGP4 ephemeris type 0, 2 or blank); kept when every side propagates finitely over "
            f"the window, excluded only when every side returns the same error, otherwise a "
            f"disagreement which fails the row"
        ),
        "candidates": candidates,
    }, indent=1))
    (inputs / "selection.json").write_text(json.dumps({
        "target": TARGET_OBJECTS, "offset": 0, "checked": 0,
        "kept": [], "excluded": {}, "disagreements": [],
    }))
    (inputs / "candidates.json").write_text(json.dumps({
        "start": start_bits, "end": end_bits, "threshold_km_bits": threshold_bits,
        "offset": 0, "satellites": candidates[:TARGET_OBJECTS],
    }, indent=1))


def skyfield_outcomes(satellites: list[list[str]], start: tuple[float, float],
                      end: tuple[float, float]) -> tuple[list[str], dict[str, str]]:
    """Check each candidate satellite on Skyfield over the 1-day window."""
    import numpy as np
    from generate_skyfield_tca import teme
    from skyfield.api import EarthSatellite
    from skyfield.constants import tau

    ts = timescale()
    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    tokens, details = [], {}
    for index, (_, l1, l2) in enumerate(satellites):
        try:
            sat = EarthSatellite(l1, l2, f"s{index}", ts)
        except Exception as error:  # noqa: BLE001 - recorded as candidate outcome
            tokens.append(REFUSED)
            details[str(index)] = describe(error)
            continue
        if sat.model.error:
            code = int(sat.model.error)
            tokens.append(f"code {code}")
            details[str(index)] = f"twoline2rv error code {code}"
            continue
        rate = 1440 * (sat.model.no_kozai / tau)
        step_days = 0.05 / max(1.0, rate)
        steps = int((t1.tt - t0.tt) / step_days) + 3
        grid = ts.tt_jd(np.linspace(t0.tt, t1.tt, max(steps, 10)))
        try:
            pos, vel = teme(sat, grid)
        except Exception as error:  # noqa: BLE001 - recorded as candidate outcome
            token, detail = skyfield_error_token(error)
            tokens.append(token)
            details[str(index)] = detail
            continue
        if bool(np.isfinite(pos).all()) and bool(np.isfinite(vel).all()):
            tokens.append(OK)
        else:
            tokens.append(NON_FINITE)
            details[str(index)] = "non-finite TEME state returned by Skyfield"
    return tokens, details


def write_outcomes(path: Path, side: str, tokens: list[str], details: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"side": side, "outcomes": tokens, "details": details}))


def read_outcomes(path: Path, count: int) -> dict:
    document = json.loads(path.read_text())
    tokens = document["outcomes"]
    if len(tokens) != count:
        raise ValueError(f"{path}: outcomes for {len(tokens)} satellites, expected {count}")
    return {"outcomes": tokens, "details": document.get("details", {})}


def outcomes(side: str, workdir: Path) -> None:
    inputs = workdir / "inputs"
    batch = json.loads((inputs / "candidates.json").read_text())
    start = tuple(from_bits(v) for v in batch["start"])
    end = tuple(from_bits(v) for v in batch["end"])
    if side in ("skyfield", "skyfield-pinned"):
        tokens, details = skyfield_outcomes(batch["satellites"], start, end)
    else:
        raise ValueError(side)
    write_outcomes(inputs / "outcomes" / f"{side}.json", side, tokens, details)


def compare_outcomes(names: list[str], by_side: dict, offset: int = 0) -> tuple[list, dict, list]:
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
    inputs = workdir / "inputs"
    snapshot = json.loads((inputs / "snapshot.json").read_text())
    selection = json.loads((inputs / "selection.json").read_text())
    batch = json.loads((inputs / "candidates.json").read_text())
    satellites = batch["satellites"]
    by_side = {side: read_outcomes(inputs / "outcomes" / f"{side}.json", len(satellites))
               for side in OUTCOME_SIDES}
    kept_indices, excluded, disagreements = compare_outcomes(
        [name for name, _, _ in satellites], by_side, offset=batch["offset"])
    selection["kept"].extend(satellites[i] for i in kept_indices)
    for reason, count in excluded.items():
        selection["excluded"][reason] = selection["excluded"].get(reason, 0) + count
    selection["disagreements"].extend(disagreements)
    selection["offset"] = batch["offset"] + len(satellites)
    selection["checked"] += len(satellites)
    (inputs / "selection.json").write_text(json.dumps(selection))

    remaining = selection["target"] - len(selection["kept"])
    all_candidates = snapshot["candidates"]
    next_batch = (all_candidates[selection["offset"]:selection["offset"] + remaining]
                  if remaining > 0 else [])
    (inputs / "candidates.json").write_text(json.dumps({
        "start": snapshot["start"], "end": snapshot["end"],
        "threshold_km_bits": snapshot["threshold_km_bits"],
        "offset": selection["offset"], "satellites": next_batch,
    }, indent=1))
    if next_batch:
        return

    meta = {k: v for k, v in snapshot.items() if k != "candidates"}
    error_outcomes = {
        "sides": list(OUTCOME_SIDES),
        "checked_satellites": selection["checked"],
        "target_satellites": selection["target"],
        "outcomes": OUTCOMES,
        "rule": "kept: every side propagates finitely over the window; excluded: every side "
                "returns the same error; otherwise a disagreement, which fails the row",
        "disagreeing_sets": len(selection["disagreements"]),
        "disagreements": selection["disagreements"][:50],
    }
    meta["excluded"] = selection["excluded"]
    meta["error_outcomes"] = error_outcomes
    (inputs / "catalog_meta.json").write_text(json.dumps(meta, indent=1))
    for size in SIZES:
        subset = selection["kept"][:size]
        (inputs / f"catalog_{size}.json").write_text(json.dumps({
            "case": f"catalog_{size}",
            "objects": len(subset),
            "pairs": len(subset) * (len(subset) - 1) // 2,
            "start_utc": snapshot["start_utc"],
            "end_utc": snapshot["end_utc"],
            "start": snapshot["start"],
            "end": snapshot["end"],
            "threshold_km": snapshot["threshold_km"],
            "threshold_km_bits": snapshot["threshold_km_bits"],
            "satellites": subset,
        }, indent=1))


def load_case(workdir: Path, case: str) -> dict:
    doc = json.loads((workdir / "inputs" / f"{case}.json").read_text())
    doc["start"] = tuple(from_bits(v) for v in doc["start"])
    doc["end"] = tuple(from_bits(v) for v in doc["end"])
    doc["threshold_km"] = from_bits(doc["threshold_km_bits"])
    return doc


def sample_pair_indices(n: int, count: int) -> list[tuple[int, int]]:
    """Deterministic evenly spaced unordered pairs (i, j) (i < j) from 0..n."""
    total = n * (n - 1) // 2
    if total == 0:
        return []
    take = min(total, count)
    pairs = []
    for k in range(take):
        rank = (k * total) // take
        # Map linear upper-triangle rank -> (i, j).
        # Number of pairs before row i is i*(2n - i - 1)/2.
        disc = (2 * n - 1) ** 2 - 8 * rank
        i = int((2 * n - 1 - math.isqrt(disc)) // 2)
        while i * (2 * n - i - 1) // 2 > rank:
            i -= 1
        while (i + 1) * (2 * n - i - 2) // 2 <= rank:
            i += 1
        j = i + 1 + (rank - i * (2 * n - i - 1) // 2)
        pairs.append((i, j))
    return pairs


def probe(workdir: Path, case: str) -> None:
    """Measure rough time per pair on a deterministic sample of PROBE_PAIRS pairs."""
    from skyfield.api import EarthSatellite
    from skyfield.constants import tau

    doc = load_case(workdir, case)
    ts = timescale()
    satellites = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in doc["satellites"]]
    rates = [1440 * (sat.model.no_kozai / tau) for sat in satellites]
    start, end = doc["start"], doc["end"]
    t0, t1 = ts._utc_jd(*start), ts._utc_jd(*end)
    lo_sum, hi_sum = two_sum(*start), two_sum(*end)
    threshold_km = doc["threshold_km"]
    pairs = sample_pair_indices(len(satellites), PROBE_PAIRS)
    t_start = time.perf_counter()
    for i, j in pairs:
        pair_hits_numeric(
            ts, satellites[i], satellites[j], rates[i], rates[j],
            t0, t1, lo_sum, hi_sum, threshold_km,
        )
    elapsed_s = time.perf_counter() - t_start
    total_pairs = len(satellites) * (len(satellites) - 1) // 2
    print(json.dumps({
        "case": case,
        "objects": len(satellites),
        "total_pairs": total_pairs,
        "sample_pairs": len(pairs),
        "elapsed_s": elapsed_s,
        "per_pair_s": elapsed_s / len(pairs) if pairs else 0.0,
    }))


def call(side: str, case: str, workdir: Path):
    """A zero-argument callable running the case's catalog screen once."""
    if side not in ("skyfield", "skyfield-pinned"):
        raise ValueError(side)
    from skyfield.api import EarthSatellite

    doc = load_case(workdir, case)
    ts = timescale()
    satellites = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in doc["satellites"]]
    start, end, threshold_km = doc["start"], doc["end"], doc["threshold_km"]
    return lambda: screen_catalog(ts, satellites, start, end, threshold_km)


def reference_provenance() -> dict:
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
        "sgp4_module": sgp4.__file__,
        "sgp4_accelerated": bool(accelerated),
        "numpy_blas": config["Build Dependencies"]["blas"]["name"],
        "numpy_c_args": config["Compilers"]["c"].get("args"),
        "numpy_cpu_baseline": list(umath.__cpu_baseline__),
        "numpy_cpu_dispatch": list(umath.__cpu_dispatch__),
    }
    if side == "skyfield-pinned":
        import driver

        info.update(driver.checked(reference_provenance))
    return info


def outputs(side: str, workdir: Path, case: str) -> None:
    """Run one case and write outputs/<side>/<case>.json plus environment.json."""
    from skyfield.api import EarthSatellite

    doc = load_case(workdir, case)
    ts = timescale()
    names = [name for name, _, _ in doc["satellites"]]
    satellites = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in doc["satellites"]]
    start, end, threshold_km = doc["start"], doc["end"], doc["threshold_km"]

    t_start = time.perf_counter()
    raw_hits = screen_catalog(ts, satellites, start, end, threshold_km)
    elapsed_s = time.perf_counter() - t_start
    hits = format_hits(raw_hits, names)

    result = {
        "case": case,
        "objects": len(satellites),
        "pairs": len(satellites) * (len(satellites) - 1) // 2,
        "hits": hits,
        "elapsed_s": elapsed_s,
        "per_pair_s": elapsed_s / (len(satellites) * (len(satellites) - 1) // 2),
    }
    if side == "skyfield":
        # Verify in-process that the timed call gives the same bits as
        # generate_skyfield_tca.search on every hit pair plus a deterministic
        # sample of pairs across the catalog.
        checked_pairs = sorted({(h["primary_index"], h["secondary_index"]) for h in hits}
                               | set(sample_pair_indices(len(satellites), 50)))
        by_pair: dict[tuple[int, int], list[dict]] = {}
        for h in hits:
            by_pair.setdefault((h["primary_index"], h["secondary_index"]), []).append(h)
        ref_matches = True
        checked_hits = 0
        for i, j in checked_pairs:
            ref_pair = search_pair_hits(ts, satellites[i], satellites[j], i, j, names,
                                        start, end, threshold_km)
            checked_hits += len(ref_pair)
            if by_pair.get((i, j), []) != ref_pair:
                ref_matches = False
                break
        result["timed_call_matches_search"] = {
            "checked_pairs": len(checked_pairs),
            "checked_hits": checked_hits,
            "bit_identical": ref_matches,
        }

    out = workdir / "outputs" / side
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(result))
    # Written after the search so portable libm call counts include it.
    (out / "environment.json").write_text(json.dumps(environment(side)))


def main() -> None:
    side, action, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if action == "prepare-candidates":
        prepare_candidates(workdir, Path(sys.argv[4]))
    elif action == "outcomes":
        outcomes(side, workdir)
    elif action == "select":
        select(workdir)
    elif action == "probe":
        probe(workdir, sys.argv[4])
    elif action == "outputs":
        outputs(side, workdir, sys.argv[4])
    elif action == "warm":
        from timing import measure, print_timing

        print_timing(sys.argv[4], measure(call(side, sys.argv[4], workdir)))
    elif action == "cold":
        call(side, sys.argv[4], workdir)()
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
