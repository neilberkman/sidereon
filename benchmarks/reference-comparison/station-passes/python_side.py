"""Python sides of the station-passes row.

usage: python_side.py <side> <action> <workdir> [case]

Sides:
  skyfield         Skyfield 1.54 EarthSatellite.find_events for every
                   (station, satellite) pair from the PyPI wheels (NumPy,
                   C++-accelerated python-sgp4). The timed call invokes
                   `sat.find_events(station, t0, t1, altitude_degrees=10.0)`
                   directly for every pair, as a user writes it.
  skyfield-pinned  The same pass search in the environment that recorded the
                   Skyfield exact-pass fixture: NumPy 2.5.5 built from source
                   (FlexiBLAS netlib, scalar kernels, -ffp-contract=off),
                   python-sgp4 2.22 C++ built without contraction, portable
                   libm 0.2.16 preloaded, and `configure_skyfield()` routing
                   Skyfield transcendentals through portable libm and
                   `np.einsum(..., optimize=False)`. Not timed.

Cases: passes_20x100 (20 IGS stations x 100 LEO satellites = 2,000 pairs) and
passes_20x1000 (20 IGS stations x 1,000 LEO satellites = 20,000 pairs), one
day from 2025-01-09T00:00:00Z to 2025-01-10T00:00:00Z, minimum elevation
10 degrees.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GENERATORS = ROOT / "crates/sidereon-core/fixtures-generators"
STATIONS_FILE = HERE / "stations.json"
FIXTURE_STATIONS_TLE = ROOT / "crates/sidereon-core/tests/fixtures/celestrak/stations.tle"
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(GENERATORS))

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
START_UTC = (2025, 1, 9, 0, 0, 0)
END_UTC = (2025, 1, 10, 0, 0, 0)
START_UTC_ISO = "2025-01-09T00:00:00Z"
END_UTC_ISO = "2025-01-10T00:00:00Z"
START_UNIX_US = int((datetime(*START_UTC, tzinfo=timezone.utc) - EPOCH).total_seconds()) * 1_000_000
END_UNIX_US = int((datetime(*END_UTC, tzinfo=timezone.utc) - EPOCH).total_seconds()) * 1_000_000
MASK_DEG = 10.0
LEO_MIN_MEAN_MOTION = 11.25
LEO_MAX_ECCENTRICITY = 0.25
SGP4_EPHEMERIS_TYPES = ("0", "2", " ")
SIZES = (100, 1000)
TARGET_SATELLITES = max(SIZES)
PROBE_PAIRS = 100

OK = "ok"
NON_FINITE = "non-finite"
NON_FINITE_RESULT = "non-finite state returned as a result"
REFUSED = "refused"
OUTCOMES = {
    OK: "finite propagation across the 1-day window, no error",
    "code N": "SGP4 error code N (1 to 6)",
    NON_FINITE: "non-finite output (Skyfield), or Sidereon's non-finite-output error",
    NON_FINITE_RESULT: "Sidereon returned a non-finite state or pass without an error",
    REFUSED: "the element set was not read, or failed for another reason",
}
OUTCOME_SIDES = ("skyfield-pinned", "skyfield", "rust")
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


def load_stations_spec() -> dict:
    spec = json.loads(STATIONS_FILE.read_text())
    stations = []
    for row in spec["stations"]:
        lat = float(row["latitude_deg"])
        lon = float(row["longitude_deg"])
        alt = float(row["altitude_m"])
        stations.append({
            **row,
            "latitude_deg": lat,
            "longitude_deg": lon,
            "altitude_m": alt,
            "latitude_deg_bits": to_bits(lat),
            "longitude_deg_bits": to_bits(lon),
            "altitude_m_bits": to_bits(alt),
        })
    return {**spec, "stations": stations}


def configure_if_pinned(side: str) -> None:
    if side == "skyfield-pinned":
        from generate_skyfield_events import configure_skyfield

        configure_skyfield()


def timescale():
    from skyfield.api import load

    return load.timescale(builtin=True)


def find_events_all(stations: list, satellites: list, t0, t1, mask_deg: float) -> list:
    """Timed Skyfield call: EarthSatellite.find_events for every station and
    satellite, returning (times, events) per pair, as a user writes it."""
    results = []
    for station in stations:
        for sat in satellites:
            results.append(sat.find_events(station, t0, t1, altitude_degrees=mask_deg))
    return results


def collect_passes_pair(ts, satellite, station, start, end, mask_deg: float) -> tuple[list, int, tuple]:
    """Run Skyfield find_events and group complete passes (matching
    `generate_skyfield_exact_passes.collect_passes`), returning:
      (passes, open_at_end_events, raw_times_codes).

    Each pass is (rise_t, rise_clipped, culm_t, culm_clipped, set_t, set_clipped, max_el).
    `open_at_end_events` counts raw find_events entries belonging to an unclosed
    pass still above the mask at window close.
    """
    import numpy as np
    from skyfield import sgp4lib

    orig_search = sgp4lib.find_maxima
    peaks: dict[float, float] = {}
    opening = None
    closing = None

    def capture_maxima(t0, t1, altitude, epsilon, num):
        nonlocal opening, closing
        times, values = orig_search(t0, t1, altitude, epsilon, num)
        for tt_v, val in zip(times.tt, values):
            peaks[float(tt_v)] = float(val)
        opening = altitude(ts.tt_jd(np.array([start.tt, np.nextafter(start.tt, end.tt)])))
        closing = altitude(ts.tt_jd(np.array([np.nextafter(end.tt, start.tt), end.tt])))
        return times, values

    sgp4lib.find_maxima = capture_maxima
    try:
        times, codes = satellite.find_events(station, start, end, altitude_degrees=mask_deg)
    finally:
        sgp4lib.find_maxima = orig_search

    open_el = float(opening[0])
    after_open_el = float(opening[1])
    up_at_opening = (after_open_el > mask_deg) if open_el == mask_deg else (open_el > mask_deg)
    before_close_el = float(closing[0])
    close_el = float(closing[1])
    down_at_closing = (close_el == mask_deg) and (before_close_el > mask_deg)

    raw_events = [(t, int(code)) for t, code in zip(times, codes)]
    groups = []
    current = []
    for item in raw_events:
        current.append(item)
        if item[1] == 2:
            groups.append(current)
            current = []
    groups.append(current)

    passes = []
    open_at_end_events = 0
    for idx, rows in enumerate(groups):
        if rows and rows[-1][1] == 2:
            set_t = rows[-1][0]
            set_clipped = False
        elif down_at_closing:
            set_t = end
            set_clipped = True
        else:
            open_at_end_events += len(rows)
            continue

        rise_item = next((item for item in rows if item[1] == 0), None)
        clamped = (idx == 0) and (rise_item is None) and up_at_opening
        if clamped:
            rise_t = start
            rise_clipped = True
        elif rise_item is not None:
            rise_t = rise_item[0]
            rise_clipped = False
        else:
            continue

        candidates = []
        if clamped:
            candidates.append((start, True, open_el))
        for t, code in rows:
            if code == 1 and float(t.tt) >= float(rise_t.tt):
                candidates.append((t, False, peaks[float(t.tt)]))
        if not candidates:
            continue

        peak_t, peak_clipped, max_el = candidates[0]
        for t, is_clipped, height in candidates[1:]:
            if height > max_el:
                peak_t, peak_clipped, max_el = t, is_clipped, height

        passes.append((rise_t, rise_clipped, peak_t, peak_clipped, set_t, set_clipped, max_el))

    return passes, open_at_end_events, (times, codes)


def pass_row_with_looks(st_idx: int, sat_idx: int, satellite, station, pass_tuple: tuple) -> list:
    """Evaluate look angles at AOS, culmination, and LOS and encode one compact pass row."""
    rise_t, rise_c, culm_t, culm_c, set_t, set_c, max_el = pass_tuple
    looks = []
    for t_ev in (rise_t, culm_t, set_t):
        alt, az, dist = (satellite - station).at(t_ev).altaz()
        looks.extend([
            to_bits(float(alt.degrees)),
            to_bits(float(az.degrees)),
            to_bits(float(dist.km)),
        ])
    return [
        st_idx,
        sat_idx,
        to_bits(float(rise_t.whole)),
        to_bits(float(rise_t.tt_fraction)),
        bool(rise_c),
        to_bits(float(culm_t.whole)),
        to_bits(float(culm_t.tt_fraction)),
        bool(culm_c),
        to_bits(float(set_t.whole)),
        to_bits(float(set_t.tt_fraction)),
        bool(set_c),
        to_bits(float(max_el)),
        *looks,
    ]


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
    from driver import snapshot_source

    inputs = workdir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    records = read_tle_file(snapshot)
    candidates = select_leo_candidates(records)
    stations_spec = load_stations_spec()
    mask_bits = to_bits(MASK_DEG)
    data = snapshot.read_bytes()
    (inputs / "snapshot.json").write_text(json.dumps({
        "snapshot": snapshot.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "retrieval": snapshot_source(snapshot),
        "bytes": len(data),
        "records": len(records),
        "leo_candidates": len(candidates),
        "start_utc": START_UTC_ISO,
        "end_utc": END_UTC_ISO,
        "start_unix_us": START_UNIX_US,
        "end_unix_us": END_UNIX_US,
        "mask_deg": MASK_DEG,
        "mask_deg_bits": mask_bits,
        "stations_source": stations_spec["source"],
        "stations_retrieved_utc": stations_spec["retrieved_utc"],
        "stations_selection_rule": stations_spec["selection_rule"],
        "stations": stations_spec["stations"],
        "rule": (
            f"window: one day from {START_UTC_ISO} to {END_UTC_ISO}; "
            f"minimum elevation: {MASK_DEG} degrees; "
            f"20 IGS stations from IGSNetwork.json; "
            f"satellites ({', '.join(str(n) for n in SIZES)}): first N valid objects "
            f"in ascending NORAD catalog number order among active LEO element sets "
            f"(mean motion >= {LEO_MIN_MEAN_MOTION} rev/day, eccentricity < {LEO_MAX_ECCENTRICITY}, "
            f"SGP4 ephemeris type 0, 2 or blank); kept when every side propagates finitely over "
            f"the window, excluded only when every side returns the same error, otherwise a "
            f"disagreement which fails the row"
        ),
        "candidates": candidates,
    }, indent=1))
    (inputs / "selection.json").write_text(json.dumps({
        "target": TARGET_SATELLITES, "offset": 0, "checked": 0,
        "kept": [], "excluded": {}, "disagreements": [],
    }))
    (inputs / "candidates.json").write_text(json.dumps({
        "start_unix_us": START_UNIX_US,
        "end_unix_us": END_UNIX_US,
        "mask_deg_bits": mask_bits,
        "stations": stations_spec["stations"],
        "offset": 0,
        "satellites": candidates[:TARGET_SATELLITES],
    }, indent=1))


def skyfield_outcomes(side: str, satellites: list[list[str]]) -> tuple[list[str], dict[str, str]]:
    import numpy as np
    from generate_skyfield_tca import teme
    from skyfield.api import EarthSatellite
    from skyfield.constants import tau

    configure_if_pinned(side)
    ts = timescale()
    t0, t1 = ts.utc(*START_UTC), ts.utc(*END_UTC)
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
    if side in ("skyfield", "skyfield-pinned"):
        tokens, details = skyfield_outcomes(side, batch["satellites"])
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
        "start_unix_us": snapshot["start_unix_us"],
        "end_unix_us": snapshot["end_unix_us"],
        "mask_deg_bits": snapshot["mask_deg_bits"],
        "stations": snapshot["stations"],
        "offset": selection["offset"],
        "satellites": next_batch,
    }, indent=1))
    if next_batch:
        return

    meta = {k: v for k, v in snapshot.items() if k != "candidates"}
    meta["excluded"] = selection["excluded"]
    meta["error_outcomes"] = {
        "sides": list(OUTCOME_SIDES),
        "checked_satellites": selection["checked"],
        "target_satellites": selection["target"],
        "outcomes": OUTCOMES,
        "rule": "kept: every side propagates finitely over the window; excluded: every side "
                "returns the same error; otherwise a disagreement, which fails the row",
        "disagreeing_sets": len(selection["disagreements"]),
        "disagreements": selection["disagreements"][:50],
    }
    (inputs / "passes_meta.json").write_text(json.dumps(meta, indent=1))
    n_stations = len(snapshot["stations"])
    for size in SIZES:
        subset = selection["kept"][:size]
        case = f"passes_{n_stations}x{size}"
        (inputs / f"{case}.json").write_text(json.dumps({
            "case": case,
            "stations": snapshot["stations"],
            "satellites": subset,
            "pairs": n_stations * len(subset),
            "start_utc": snapshot["start_utc"],
            "end_utc": snapshot["end_utc"],
            "start_unix_us": snapshot["start_unix_us"],
            "end_unix_us": snapshot["end_unix_us"],
            "mask_deg": snapshot["mask_deg"],
            "mask_deg_bits": snapshot["mask_deg_bits"],
        }, indent=1))


def load_case(workdir: Path, case: str) -> dict:
    doc = json.loads((workdir / "inputs" / f"{case}.json").read_text())
    doc["mask_deg"] = from_bits(doc["mask_deg_bits"])
    return doc


def build_skyfield_objects(doc: dict):
    from skyfield.api import EarthSatellite, wgs84

    ts = timescale()
    t0, t1 = ts.utc(*START_UTC), ts.utc(*END_UTC)
    stations = [
        wgs84.latlon(
            from_bits(st["latitude_deg_bits"]),
            from_bits(st["longitude_deg_bits"]),
            elevation_m=from_bits(st["altitude_m_bits"]),
        )
        for st in doc["stations"]
    ]
    satellites = [EarthSatellite(l1, l2, name, ts) for name, l1, l2 in doc["satellites"]]
    return ts, stations, satellites, t0, t1


def sample_pair_indices(n_stations: int, n_sats: int, count: int) -> list[tuple[int, int]]:
    total = n_stations * n_sats
    if total == 0:
        return []
    take = min(total, count)
    out = []
    for k in range(take):
        rank = (k * total) // take
        out.append(divmod(rank, n_sats))
    return out


def probe(side: str, workdir: Path, case: str) -> None:
    """Measure rough time per (station, satellite) pair on a deterministic sample."""
    configure_if_pinned(side)
    doc = load_case(workdir, case)
    ts, stations, satellites, t0, t1 = build_skyfield_objects(doc)
    mask_deg = doc["mask_deg"]
    pairs = sample_pair_indices(len(stations), len(satellites), PROBE_PAIRS)
    t_start = time.perf_counter()
    for st_idx, sat_idx in pairs:
        satellites[sat_idx].find_events(stations[st_idx], t0, t1, altitude_degrees=mask_deg)
    elapsed_s = time.perf_counter() - t_start
    total_pairs = len(stations) * len(satellites)
    print(json.dumps({
        "case": case,
        "side": side,
        "stations": len(stations),
        "satellites": len(satellites),
        "total_pairs": total_pairs,
        "sample_pairs": len(pairs),
        "elapsed_s": elapsed_s,
        "per_pair_s": elapsed_s / len(pairs) if pairs else 0.0,
    }))


def call(side: str, case: str, workdir: Path):
    """A zero-argument callable running EarthSatellite.find_events across all
    (station, satellite) pairs once."""
    if side != "skyfield":
        raise ValueError(side)
    doc = load_case(workdir, case)
    _, stations, satellites, t0, t1 = build_skyfield_objects(doc)
    mask_deg = doc["mask_deg"]
    return lambda: find_events_all(stations, satellites, t0, t1, mask_deg)


def reference_provenance() -> dict:
    import numpy
    import skyfield
    from generate_skyfield_events import numerical_kernels

    import pinned

    if skyfield.__version__ != "1.54" or numpy.__version__ != "2.5.5":
        raise RuntimeError(f"Skyfield {skyfield.__version__} on NumPy {numpy.__version__}, "
                           "not Skyfield 1.54 on NumPy 2.5.5")
    math_prov = pinned.portable_math()
    intercepted = math_prov.get("portable_math_shim", {}).get("intercepted_functions", {})
    for fn_name in ("sin", "cos", "atan2", "hypot"):
        if intercepted.get(fn_name, 0) <= 0:
            raise RuntimeError(
                f"portable math shim did not intercept {fn_name} during pass search "
                f"(counts={intercepted!r})"
            )
    return {**numerical_kernels(), **pinned.pinned_sgp4(), **math_prov}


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
    configure_if_pinned(side)
    doc = load_case(workdir, case)
    ts, stations, satellites, t0, t1 = build_skyfield_objects(doc)
    mask_deg = doc["mask_deg"]
    total_pairs = len(stations) * len(satellites)

    # On the stock skyfield side, measure raw find_events wall time separately
    # (no find_maxima wrapper or altaz calls) for the untimed per-pair guide
    # and verify in-process bit equality with collect_passes_pair's raw events.
    raw_timed_elapsed_s = None
    sample_check_set = set(sample_pair_indices(len(stations), len(satellites), 100))
    raw_sample: dict[tuple[int, int], tuple] = {}
    if side == "skyfield":
        t_raw = time.perf_counter()
        for st_idx, station in enumerate(stations):
            for sat_idx, sat in enumerate(satellites):
                ev = sat.find_events(station, t0, t1, altitude_degrees=mask_deg)
                if (st_idx, sat_idx) in sample_check_set:
                    raw_sample[(st_idx, sat_idx)] = (
                        [to_bits(float(v)) for v in ev[0].whole],
                        [to_bits(float(v)) for v in ev[0].tt_fraction],
                        [int(c) for c in ev[1]],
                    )
        raw_timed_elapsed_s = time.perf_counter() - t_raw

    t_start = time.perf_counter()
    rows = []
    open_at_end_events = 0
    timed_matches_collect = True
    for st_idx, station in enumerate(stations):
        for sat_idx, sat in enumerate(satellites):
            passes, open_ev, (ev_t, ev_c) = collect_passes_pair(
                ts, sat, station, t0, t1, mask_deg
            )
            open_at_end_events += open_ev
            if side == "skyfield" and (st_idx, sat_idx) in raw_sample:
                wrapped = (
                    [to_bits(float(v)) for v in ev_t.whole],
                    [to_bits(float(v)) for v in ev_t.tt_fraction],
                    [int(c) for c in ev_c],
                )
                if wrapped != raw_sample[(st_idx, sat_idx)]:
                    timed_matches_collect = False
            for p in passes:
                rows.append(pass_row_with_looks(st_idx, sat_idx, sat, station, p))
    collect_elapsed_s = time.perf_counter() - t_start

    result = {
        "case": case,
        "stations": len(stations),
        "satellites": len(satellites),
        "pairs": total_pairs,
        "pass_count": len(rows),
        "open_at_end_raw_events": open_at_end_events,
        "elapsed_s": raw_timed_elapsed_s if raw_timed_elapsed_s is not None else collect_elapsed_s,
        "collect_and_altaz_elapsed_s": collect_elapsed_s,
        "per_pair_s": (
            (raw_timed_elapsed_s if raw_timed_elapsed_s is not None else collect_elapsed_s)
            / total_pairs
        ),
        "passes": rows,
    }
    if side == "skyfield":
        result["timed_call_matches_collect"] = {
            "checked_pairs": len(raw_sample),
            "bit_identical": timed_matches_collect,
        }

    out = workdir / "outputs" / side
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case}.json").write_text(json.dumps(result))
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
        probe(side, workdir, sys.argv[4])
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
