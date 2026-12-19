"""The scipy-trf cases, shared by every Python side and the row driver.

Three groups, all unbounded TRF with a 2-point Jacobian:

* `bench/<name>`: the seven problems of
  crates/trust-region-least-squares/benches/bench_problems.json with the
  residual of benches/solve.rs and fixtures-generators/bench_scipy.py,
  `A x - b + sin(0.25 x[i mod n])`, and bench_scipy.py's options
  (gtol=1e-10, the problem's loss and f_scale, SciPy defaults otherwise).
* `spp/...`: one single-point-positioning epoch at the size Sidereon's
  trust-region SPP stage solves, eight GPS pseudoranges and four unknowns
  (receiver position and clock bias in metres), with that stage's options
  (ftol=1e-15, xtol=1e-14, gtol=1e-14, max_nfev=400, tr_solver='exact').
  The epoch is the first iterate of
  crates/sidereon-core/tests/fixtures/spp_trace_L0_minimal.json: satellite
  positions after the Sagnac rotation, satellite clocks and elevation
  weights frozen there, so the residual is
  `sqrt(w) * ((P + c dt_sat) - (|s - x| + b))`. `spp/epoch` is one solve;
  `spp/day_30s` is 2880 solves of it back to back, one day at 30 s.
* `linear/<name>`: the bench problems' matrices with the residual `A x - b`,
  the only form of them Sidereon's Python `least_squares` built-in models
  accept.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH_PROBLEMS = ROOT / "crates/trust-region-least-squares/benches/bench_problems.json"
SPP_TRACE = ROOT / "crates/sidereon-core/tests/fixtures/spp_trace_L0_minimal.json"
SPP_BATCH = 2880
DEFAULT_OPTIONS = {"ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-10, "max_nfev": None}
SPP_OPTIONS = {"ftol": 1e-15, "xtol": 1e-14, "gtol": 1e-14, "max_nfev": 400}


def from_bits(text: str) -> float:
    raw = text.removeprefix("0x")
    return struct.unpack("<d", struct.pack("<Q", int(raw, 16)))[0]


def to_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def _spp_case() -> dict:
    trace = json.loads(SPP_TRACE.read_text())
    fixture = trace["fixture"]
    c = from_bits(fixture["frozen"]["constants"]["c"])
    observed = {row["sat_id"]: from_bits(row["p_meas_m"])
                for row in fixture["inputs"]["observations"]}
    sat, pc, sqrt_w = [], [], []
    for row in trace["fixture"]["trace_states"][0]["per_sat"]:
        sat.append([from_bits(v) for v in row["sat_rot_ecef_m"]])
        pc.append(observed[row["prn"]] + c * from_bits(row["dt_sat_s"]))
        sqrt_w.append(from_bits(row["sqrt_w"]))
    x0 = [from_bits(v) for v in fixture["frozen"]["initial_guess_x0"]]
    return {"m": len(pc), "n": 4, "sat": sat, "pc": pc, "sqrt_w": sqrt_w, "x0": x0,
            "loss": "linear", "f_scale": 1.0, "source": str(SPP_TRACE.relative_to(ROOT)),
            "sats": [row["prn"] for row in trace["fixture"]["trace_states"][0]["per_sat"]]}


def cases() -> list[dict]:
    """Every case with float values (binary64)."""
    out = []
    bench = json.loads(BENCH_PROBLEMS.read_text())["cases"]
    for model, group in (("sine", "bench"), ("linear", "linear")):
        for case in bench:
            out.append({
                "name": f"{group}/{case['name']}",
                "model": model,
                "m": case["m"],
                "n": case["n"],
                "matrix": [from_bits(v) for v in case["matrix"]],
                "target": [from_bits(v) for v in case["target"]],
                "x0": [from_bits(v) for v in case["x0"]],
                "loss": case["loss"],
                "f_scale": from_bits(case["f_scale"]),
                "batch": 1,
                **DEFAULT_OPTIONS,
            })
    spp = _spp_case()
    for name, batch in (("spp/epoch", 1), ("spp/day_30s", SPP_BATCH)):
        out.append({"name": name, "model": "range", "batch": batch, **spp, **SPP_OPTIONS})
    return out


def write_inputs(path: Path) -> None:
    """Write the cases with every binary64 as hexadecimal bits, for the Rust sides."""
    encoded = []
    for case in cases():
        item = {}
        for key, value in case.items():
            if isinstance(value, float):
                item[key] = to_bits(value)
            elif isinstance(value, list) and value and isinstance(value[0], float):
                item[key] = [to_bits(v) for v in value]
            elif isinstance(value, list) and value and isinstance(value[0], list):
                item[key] = [to_bits(v) for row in value for v in row]
            else:
                item[key] = value
        encoded.append(item)
    path.write_text(json.dumps({"cases": encoded}, indent=1))


def find(name: str) -> dict:
    for case in cases():
        if case["name"] == name:
            return case
    raise KeyError(name)
