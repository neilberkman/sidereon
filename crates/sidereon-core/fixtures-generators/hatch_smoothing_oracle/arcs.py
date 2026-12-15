"""Input arcs, run plans and fixture assembly for the Hatch smoothing reference.

usage:
  arcs.py rtklib > rtklib.in
  arcs.py orekit rtklib.out > orekit.in
  arcs.py assemble rtklib.out orekit.out provenance.json > fixture.json

The arcs are synthetic GPS L1 C/A and L2 P(Y) observations on the 2^-10
cycle and metre grids, so every input is exactly representable. Only the
inputs and run plans are made here. RTKLIB demo5 `corr_meas` forms every
ionosphere-free code and phase, and Orekit's `SingleFrequencyHatchFilter`
computes every smoothed value.
"""
import json
import struct
import sys

C = 299792458.0
F1 = 1575420000.0
F2 = 1227600000.0
STEP_S = 30.0
THRESHOLD_M = 100.0

MAIN_SAMPLES = 121
SLIP_AT_CAP = 104
GAP = 108
GAP_EXTRA_S = 600.0
L2_MISSING = 111
L1_PHASE_MISSING = 114
L2_SLIP = 118
CAPS = (1, 2, 100)

# Unflagged phase or code step on the short step arcs.
PHASE_STEP = 3
PHASE_STEP_SAMPLES = 6


def bits(value):
    if value is None:
        return None
    return struct.pack(">d", value).hex()


def unbits(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def grid(value):
    return round(value * 1024.0) / 1024.0


def noise(seed):
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        yield (state >> 11) / 2.0**53 - 0.5


def sample(t, p1, phi1, p2=None, phi2=None, lli1=0, lli2=None, f1=F1, f2=None):
    return {"t": t, "p1": p1, "phi1": phi1, "p2": p2, "phi2": phi2,
            "lli1": lli1, "lli2": lli2, "f1": f1, "f2": f2}


def main_arc():
    """121 dual-frequency samples, 30 s apart.

    Samples 0-103 are consecutive and usable on both bands. Sample 104 sets
    L1 LLI bit 0 at the cap, sample 108 follows a 630 s gap, sample 111 lacks
    L2, sample 114 lacks the L1 phase and sample 118 sets L2 LLI bit 0.
    """
    draw = noise(20201770)
    lam1, lam2 = C / F1, C / F2
    gamma = (F1 / F2) * (F1 / F2)
    samples, t = [], 0.0
    for i in range(MAIN_SAMPLES):
        if i == GAP:
            t += GAP_EXTRA_S
        rho = 21234567.0 + 523.4 * t - 0.061 * t * t
        iono = 3.2 + 2.0e-5 * t
        p1 = grid(rho + iono + next(draw))
        p2 = grid(rho + gamma * iono + next(draw))
        phi1 = grid((rho - iono) / lam1 + 1234567.0 + 0.004 * next(draw))
        phi2 = grid((rho - gamma * iono) / lam2 + 987654.0 + 0.004 * next(draw))
        s = sample(t, p1, phi1, p2, phi2, 0, 0, F1, F2)
        if i == SLIP_AT_CAP:
            s["lli1"] = 1
        if i == L2_MISSING:
            s["p2"] = s["phi2"] = None
        if i == L1_PHASE_MISSING:
            s["phi1"] = None
        if i == L2_SLIP:
            s["lli2"] = 1
        samples.append(s)
        t += STEP_S
    return samples


def main_plans():
    """Documented Hatch window policy of the two smoothers on the main arc.

    `start` opens a window at the first sample or after an unusable one,
    `slip` restarts a running window, `absent` gives no output. Band-1
    smoothing restarts on either band's LLI and on the gap, and continues
    through the missing L2. Ionosphere-free smoothing needs both bands.
    """
    l1, iono_free = [], []
    for i in range(MAIN_SAMPLES):
        l1.append("start" if i in (0, L1_PHASE_MISSING + 1) else
                  "absent" if i == L1_PHASE_MISSING else
                  "slip" if i in (SLIP_AT_CAP, GAP, L2_SLIP) else "update")
        iono_free.append("start" if i in (0, L2_MISSING + 1, L1_PHASE_MISSING + 1) else
                         "absent" if i in (L2_MISSING, L1_PHASE_MISSING) else
                         "slip" if i in (SLIP_AT_CAP, GAP, L2_SLIP) else "update")
    return {"l1": l1, "if": iono_free}


ARCS = {
    "main": {"samples": main_arc(), "plans": main_plans()},
    # Single-frequency arc with a one-metre wavelength.
    "short_l1": {
        "samples": [sample(0.0, 10.0, 100.0, f1=C), sample(30.0, 12.0, 101.0, f1=C),
                    sample(60.0, 15.0, 103.0, f1=C)],
        "plans": {"l1": ["start", "update", "update"]},
    },
    # Constant nonzero L1 phase with codes 5, 5 and 2 m.
    "constant_phase_l1": {
        "samples": [sample(0.0, 5.0, 1000.25), sample(30.0, 5.0, 1000.25),
                    sample(60.0, 2.0, 1000.25)],
        "plans": {"l1": ["start", "update", "update"]},
    },
    # Constant nonzero phases on both bands with codes 5, 5 and 2 m on both.
    "constant_phase_if": {
        "samples": [sample(t, p, 1000.25, p, 900.75, 0, 0, F1, F2)
                    for t, p in ((0.0, 5.0), (30.0, 5.0), (60.0, 2.0))],
        "plans": {"if": ["start", "update", "update"]},
    },
    # Band 1 only with a one-metre wavelength: a constant 10 m code and an
    # unflagged 200 m phase step. Orekit's filter restarts at the step because
    # its update departs from the code by more than THRESHOLD_M.
    "phase_step_l1": {
        "samples": [sample(STEP_S * i, 10.0, 100.0 if i < PHASE_STEP else 300.0, f1=C)
                    for i in range(PHASE_STEP_SAMPLES)],
        "plans": {"l1": ["threshold" if i == PHASE_STEP else "start" if i == 0 else "update"
                         for i in range(PHASE_STEP_SAMPLES)]},
    },
    # Both bands with constant 20 m codes and an unflagged step of 1540 L1 and
    # 1200 L2 cycles, the same distance in metres since 1540 / 1200 = F1 / F2.
    # The geometry-free phase keeps its value and the Melbourne-Wubbena
    # combination steps, so both smoothers restart there.
    "phase_step_dual": {
        "samples": [sample(STEP_S * i, 20.0, 1000.25 + (1540.0 if i >= PHASE_STEP else 0.0),
                           20.0, 900.75 + (1200.0 if i >= PHASE_STEP else 0.0), 0, 0, F1, F2)
                    for i in range(PHASE_STEP_SAMPLES)],
        "plans": {band: ["slip" if i == PHASE_STEP else "start" if i == 0 else "update"
                         for i in range(PHASE_STEP_SAMPLES)] for band in ("l1", "if")},
    },
    # Both bands with constant phases and an unflagged code step from 100 to
    # 160 m on L1 and from 100 to 23 m on L2. Since 154 * 60 = 120 * 77, the
    # narrow-lane code and so the Melbourne-Wubbena combination keep their
    # values; the geometry-free phase is constant. The ionosphere-free code
    # steps by about 272 m, so Orekit's filter restarts there on its
    # threshold. The 60 m L1 step stays within it.
    "code_step_dual": {
        "samples": [sample(STEP_S * i, 100.0 if i < PHASE_STEP else 160.0, 1000.25,
                           100.0 if i < PHASE_STEP else 23.0, 900.75, 0, 0, F1, F2)
                    for i in range(PHASE_STEP_SAMPLES)],
        "plans": {
            "l1": ["start" if i == 0 else "update" for i in range(PHASE_STEP_SAMPLES)],
            "if": ["threshold" if i == PHASE_STEP else "start" if i == 0 else "update"
                   for i in range(PHASE_STEP_SAMPLES)],
        },
    },
}


def series():
    """Orekit runs: (name, arc, band, mode, N, samples or None for all)."""
    runs = []
    for cap in CAPS:
        runs.append((f"main/l1/aligned/{cap}", "main", "l1", "aligned", cap, None))
        runs.append((f"main/if/aligned/{cap}", "main", "if", "aligned", cap, None))
        runs.append((f"main/l1/smoother/{cap}", "main", "l1", "smoother", cap,
                     None if cap == 100 else 8))
    runs.append(("main/l1/smoother-repeated-first/100", "main", "l1",
                 "smoother-repeated-first", 100, None))
    for arc in ("short_l1", "constant_phase_l1"):
        runs.append((f"{arc}/l1/aligned/100", arc, "l1", "aligned", 100, None))
        runs.append((f"{arc}/l1/native/100", arc, "l1", "native", 100, None))
    runs.append(("constant_phase_if/if/aligned/100", "constant_phase_if", "if", "aligned",
                 100, None))
    runs.append(("constant_phase_if/if/native/100", "constant_phase_if", "if", "native",
                 100, None))
    for arc, band in (("phase_step_l1", "l1"), ("phase_step_dual", "l1"), ("phase_step_dual", "if")):
        for mode in ("aligned", "native"):
            runs.append((f"{arc}/{band}/{mode}/100", arc, band, mode, 100, None))
    runs.append(("code_step_dual/l1/aligned/100", "code_step_dual", "l1", "aligned", 100, None))
    for mode in ("aligned", "native"):
        runs.append((f"code_step_dual/if/{mode}/100", "code_step_dual", "if", mode, 100, None))
    return runs


def rtklib_input():
    for name, arc in ARCS.items():
        for i, s in enumerate(arc["samples"]):
            values = (s["phi1"], s["phi2"], s["p1"], s["p2"], s["f1"], s["f2"])
            if all(v is not None for v in values):
                print(name, i, *(bits(v) for v in values[:4]))


def read_rtklib(path):
    combined, frequencies = {}, None
    for line in open(path):
        fields = line.split()
        if fields[0] == "frequencies":
            frequencies = fields[1:]
            continue
        combined[(fields[0], int(fields[1]))] = {"code": fields[2], "phase": fields[3]}
    if frequencies != [bits(F1), bits(F2)]:
        sys.exit(f"RTKLIB frequencies {frequencies} differ from the arc frequencies")
    return combined


def orekit_input(rtklib_path):
    combined = read_rtklib(rtklib_path)
    print("threshold", bits(THRESHOLD_M))
    for name, arc_name, band, mode, cap, count in series():
        arc = ARCS[arc_name]
        plan = arc["plans"][band]
        rows = []
        for i, s in enumerate(arc["samples"][:count]):
            if band == "l1":
                code, phase = s["p1"], s["phi1"]
                lli = s["lli1"]
            else:
                pair = combined.get((arc_name, i))
                code = unbits(pair["code"]) if pair else None
                phase = unbits(pair["phase"]) if pair else None
                lli = 0
            if code is None and not (mode == "aligned" and plan[i] == "absent"):
                sys.exit(f"{name}: sample {i} has no code")
            rows.append((i, s["t"], code, phase, lli, plan[i]))
        if mode == "smoother-repeated-first":
            rows.insert(0, rows[0])
        # Orekit's carrier wavelength: the L1 signal's or one metre for
        # ionosphere-free metres. The Java side forms c / f itself.
        frequency = arc["samples"][0]["f1"] if band == "l1" else C
        print("series", name, mode, cap, bits(frequency), len(rows))
        for i, t, code, phase, lli, action in rows:
            print(i, bits(t), bits(code) if code is not None else "absent",
                  bits(phase) if phase is not None else "absent", lli, action)


def assemble(rtklib_path, orekit_path, provenance_path):
    combined = read_rtklib(rtklib_path)
    runs = json.load(open(orekit_path))
    document = json.load(open(provenance_path))
    document["threshold_m"] = bits(THRESHOLD_M)
    document["arcs"] = {}
    for name, arc in ARCS.items():
        document["arcs"][name] = {
            "samples": [{key: (bits(value) if isinstance(value, float) else value)
                         for key, value in s.items()} for s in arc["samples"]],
            "rtklib_if": [combined.get((name, i)) for i in range(len(arc["samples"]))],
            "plans": arc["plans"],
        }
    document["record_fields"] = ["sample", "k_before", "k_after", "phase_m", "smoothed_m",
                                 "reset", "reset_next"]
    document["series"] = {name: runs[name] for name, *_ in series()}
    print(dump(document))


def dump(value, indent=0):
    """JSON with one sample or record per line."""
    pad = " " * indent
    if isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
        items = [f"{pad} {json.dumps(k)}: {dump(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        items = [f"{pad} {json.dumps(v, separators=(',', ':'))}" for v in value]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(value, separators=(",", ":"))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "rtklib":
        rtklib_input()
    elif command == "orekit":
        orekit_input(sys.argv[2])
    elif command == "assemble":
        assemble(*sys.argv[2:5])
    else:
        sys.exit(__doc__)
