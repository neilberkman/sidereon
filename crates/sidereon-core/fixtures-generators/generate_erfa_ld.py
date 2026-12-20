#!/usr/bin/env python3
"""Evaluate ERFA 2.0.1 light-deflection vectors (eraLdsun and eraLd).

Compiles erfa_ld.c against ERFA 2.0.1's ldsun.c, ld.c, pdp.c, and pxp.c
with `-O2 -ffp-contract=off -fno-fast-math` (pure IEEE 754 binary64
arithmetic, no libm calls) and prints
tests/fixtures/bodies/erfa_ld_deflection.json:

    python3 generate_erfa_ld.py --erfa-source <ERFA 2.0.1>/src \\
        > ../tests/fixtures/bodies/erfa_ld_deflection.json

Every floating-point value in the fixture is stored as 16 lowercase hex
digits representing its IEEE 754 binary64 bit pattern.
"""

import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math"]
ERFA_ROUTINES = ["ldsun", "ld", "pdp", "pxp"]
CALLS = [
    "eraLdsun(p, e, em, p1)",
    "eraLd(bm, p, q, e, em, dlim, p1)",
]

ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)


def bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def unit(v):
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [v[0] / norm, v[1] / norm, v[2] / norm]


def erfa_ldsun_dlim(em: float) -> float:
    em2 = em * em
    if em2 < 1.0:
        em2 = 1.0
    return 1.0e-6 / (em2 if em2 > 1.0 else 1.0)


def build_cases():
    ldsun_cases = [
        {
            "label": "erfa_t_ldsun",
            "p": [-0.763276255, -0.608633767, -0.216735543],
            "e": [-0.973644023, -0.20925523, -0.0907169552],
            "em": 0.999809214,
        },
    ]

    # Distant stars swept from Sun center through and past the limiter cone.
    for em in (1.0, 0.5, 5.2):
        for arcsec in (0.0, 0.5, 0.9224, 0.9225, 1.0, 2.0, 10.0, 100.0, 291.7, 500.0, 960.0):
            theta = arcsec * ARCSEC_TO_RAD
            p = [-math.cos(theta), math.sin(theta), 0.0]
            e = [1.0, 0.0, 0.0]
            ldsun_cases.append({
                "label": f"star_em{em}_sep{arcsec}as",
                "p": p,
                "e": e,
                "em": em,
            })

    # Oblique 3D distant-star directions inside the solar limiter cone.
    e_oblique = unit([0.6, -0.5, 0.6244997998398398])
    ortho = unit([0.5, 0.6, 0.0])
    # Gram-Schmidt orthogonalization against e_oblique
    dot_eo = sum(a * b for a, b in zip(e_oblique, ortho))
    ortho = unit([o - dot_eo * e_i for o, e_i in zip(ortho, e_oblique)])
    for arcsec in (0.5, 0.9224, 1.0, 50.0, 200.0):
        theta = arcsec * ARCSEC_TO_RAD
        p = unit([
            -math.cos(theta) * e_i + math.sin(theta) * o_i
            for e_i, o_i in zip(e_oblique, ortho)
        ])
        ldsun_cases.append({
            "label": f"oblique_star_sep{arcsec}as",
            "p": p,
            "e": e_oblique,
            "em": 0.9833,
        })

    ld_cases = [
        {
            "label": "erfa_t_ld",
            "bm": 0.00028574,
            "p": [-0.763276255, -0.608633767, -0.216735543],
            "q": [-0.763276255, -0.608633767, -0.216735543],
            "e": [0.76700421, 0.605629598, 0.211937094],
            "em": 8.91276983,
            "dlim": 3.0e-10,
        },
    ]

    # Finite-distance target 1 AU behind the Sun (p = 2 AU, e = 1 AU).
    for arcsec in (0.0, 0.5, 0.9224, 0.9225, 1.0, 2.0, 10.0, 100.0, 145.0, 200.0):
        theta = arcsec * ARCSEC_TO_RAD
        pos = [-2.0 * math.cos(theta), 2.0 * math.sin(theta), 0.0]
        obs = [1.0, 0.0, 0.0]
        q_vec = [pos[i] + obs[i] for i in range(3)]
        ld_cases.append({
            "label": f"sun_finite_1au_behind_sep{arcsec}as",
            "bm": 1.0,
            "p": unit(pos),
            "q": unit(q_vec),
            "e": [1.0, 0.0, 0.0],
            "em": 1.0,
            "dlim": erfa_ldsun_dlim(1.0),
        })

    # Jupiter (ERFA eraLdn Note 4 dlim = 3e-9, Skyfield reciprocal mass 1047.3486).
    for arcsec in (0.0, 0.5, 0.9224, 0.9225, 1.0, 5.0, 10.0, 15.0):
        theta = arcsec * ARCSEC_TO_RAD
        em = 5.2
        pos = [-10.0 * math.cos(theta), 10.0 * math.sin(theta), 0.0]
        obs = [em, 0.0, 0.0]
        q_vec = [pos[i] + obs[i] for i in range(3)]
        ld_cases.append({
            "label": f"jupiter_finite_sep{arcsec}as",
            "bm": 1.0 / 1047.3486,
            "p": unit(pos),
            "q": unit(q_vec),
            "e": [1.0, 0.0, 0.0],
            "em": em,
            "dlim": 3.0e-9,
        })

    # Saturn (ERFA eraLdn Note 4 dlim = 3e-10, Skyfield reciprocal mass 3497.898).
    for arcsec in (0.0, 0.5, 0.9224, 0.9225, 1.0, 3.0, 5.0, 8.0):
        theta = arcsec * ARCSEC_TO_RAD
        em = 9.5
        pos = [-15.0 * math.cos(theta), 15.0 * math.sin(theta), 0.0]
        obs = [em, 0.0, 0.0]
        q_vec = [pos[i] + obs[i] for i in range(3)]
        ld_cases.append({
            "label": f"saturn_finite_sep{arcsec}as",
            "bm": 1.0 / 3497.898,
            "p": unit(pos),
            "q": unit(q_vec),
            "e": [1.0, 0.0, 0.0],
            "em": em,
            "dlim": 3.0e-10,
        })

    return ldsun_cases, ld_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--erfa-source", type=Path, required=True)
    args = parser.parse_args()

    ldsun_cases, ld_cases = build_cases()
    lines = []
    for c in ldsun_cases:
        vals = [*c["p"], *c["e"], c["em"]]
        lines.append("ldsun " + " ".join(v.hex() for v in vals))
    for c in ld_cases:
        vals = [c["bm"], *c["p"], *c["q"], *c["e"], c["em"], c["dlim"]]
        lines.append("ld " + " ".join(v.hex() for v in vals))

    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "erfa_ld"
        subprocess.run(
            [
                "cc",
                *FLAGS,
                "-I",
                args.erfa_source,
                "-o",
                executable,
                HERE / "erfa_ld.c",
                *(args.erfa_source / f"{name}.c" for name in ERFA_ROUTINES),
            ],
            check=True,
        )
        rows = subprocess.check_output(
            [executable], input="\n".join(lines) + "\n", text=True
        ).splitlines()
        compiler = subprocess.check_output(
            ["cc", "--version"], text=True
        ).splitlines()[0]

    assert len(rows) == len(ldsun_cases) + len(ld_cases)

    ldsun_out = []
    for c, row in zip(ldsun_cases, rows[: len(ldsun_cases)]):
        p1 = [float.fromhex(tok) for tok in row.split()]
        ldsun_out.append({
            "label": c["label"],
            "p": [bits(v) for v in c["p"]],
            "e": [bits(v) for v in c["e"]],
            "em": bits(c["em"]),
            "p1": [bits(v) for v in p1],
        })

    ld_out = []
    for c, row in zip(ld_cases, rows[len(ldsun_cases) :]):
        p1 = [float.fromhex(tok) for tok in row.split()]
        ld_out.append({
            "label": c["label"],
            "bm": bits(c["bm"]),
            "p": [bits(v) for v in c["p"]],
            "q": [bits(v) for v in c["q"]],
            "e": [bits(v) for v in c["e"]],
            "em": bits(c["em"]),
            "dlim": bits(c["dlim"]),
            "p1": [bits(v) for v in p1],
        })

    result = {
        "provenance": {
            "erfa": "2.0.1",
            "routines": ERFA_ROUTINES,
            "calls": CALLS,
            "compiler": compiler,
            "compiler_flags": FLAGS,
        },
        "ldsun": ldsun_out,
        "ld": ld_out,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
