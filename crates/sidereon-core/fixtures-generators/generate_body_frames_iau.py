#!/usr/bin/env python3
"""Generate IAU WGCCRE 2015 orientation data, CSPICE reference fixture, and text PCK excerpt.

Evaluates NAIF's ``pck00011.tpc`` (Archinal et al. 2018 + 2019 correction, plus
2009 report constants for Earth and Moon) through CSPICE N0067 built with
``-O2 -ffp-contract=off -fno-fast-math`` and the portable ``libm 0.2.16`` shim.

Run via ``generate_body_frames_cspice.sh`` so the pinned CSPICE N0067 shared
library is built from a checksum-verified archive and verified before use:

    ./generate_body_frames_cspice.sh \\
        --cspice-archive /path/to/cspice.tar.Z \\
        iau \\
        --pck /path/to/pck00011.tpc \\
        --emit-rust-data ../src/astro/body_frames/iau_data.rs \\
        --emit-fixture ../tests/fixtures/body_frames/iau_pck00011_cspice.json \\
        --emit-excerpt ../tests/fixtures/body_frames/pck00011_excerpt.tpc
"""

import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys
import spiceypy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cspice_portable import verify_cspice_portable

EPOCHS_ET = [
    0.0,
    -123_456_789.25,
    755_000_000.5,
    3_155_760_000.0,
]

EXCERPT_BARYCENTERS = [1, 3, 4, 5]
EXCERPT_BODIES = [10, 199, 301, 401, 402, 499, 501, 599]


def hx(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"0x{bits:016x}"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def parse_raw_tokens(pck_text: str) -> dict[str, list[str]]:
    in_data = False
    data_lines = []
    for line in pck_text.splitlines():
        s = line.strip()
        if s == "\\begindata":
            in_data = True
            continue
        if s == "\\begintext":
            in_data = False
            continue
        if in_data:
            data_lines.append(line)
    data = "\n".join(data_lines)
    raw: dict[str, list[str]] = {}
    for m in re.finditer(r"(BODY\d+_[A-Z0-9_]+)\s*=\s*(\([^)]*\)|[^\s]+)", data):
        key = m.group(1)
        toks = [t for t in re.split(r"[\s,]+", m.group(2).strip("()").strip()) if t]
        raw[key] = toks
    return raw


def fmt_f64(val: float) -> str:
    b = struct.unpack(">Q", struct.pack(">d", val))[0]
    s = repr(val)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    assert struct.unpack(">Q", struct.pack(">d", float(s)))[0] == b
    return s


def fmt_const(raw_tokens: dict[str, list[str]], key: str, idx: int, val: float) -> str:
    b = struct.unpack(">Q", struct.pack(">d", val))[0]
    toks = raw_tokens.get(key)
    if toks is not None and idx < len(toks):
        tok = toks[idx]
        pb = struct.unpack(">Q", struct.pack(">d", float(tok.replace("D", "E").replace("d", "e"))))[0]
        if pb != b:
            return f"f64::from_bits(0x{b:016x}) /* NPARSD({tok}) */"
    return fmt_f64(val)


def emit_rust_data(out_path: pathlib.Path, bodies: list[int], raw_tokens: dict[str, list[str]], pck_sha256: str) -> None:
    lines: list[str] = [
        "// Generated from NAIF pck00011.tpc (2022-12-27),",
        f"// SHA-256 {pck_sha256}.",
        "// Source constants: Archinal et al. (2018), Report of the IAU WGCCRE: 2015",
        "// (CMDA 130:22) and its 2019 correction (CMDA 131:61), plus IAU 2009",
        "// constants for Earth and Moon retained in pck00011.tpc.",
        "",
        "#[derive(Debug, Clone, Copy)]",
        "pub(crate) struct PhaseAngleTable {",
        "    pub(crate) max_degree: usize,",
        "    pub(crate) coeffs: &'static [f64],",
        "}",
        "",
        "#[derive(Debug, Clone, Copy)]",
        "pub(crate) struct IauBodyModel {",
        "    pub(crate) naif_id: i32,",
        "    pub(crate) name: &'static str,",
        "    pub(crate) iau_frame_name: &'static str,",
        "    pub(crate) radii_km: [f64; 3],",
        "    pub(crate) pole_ra: [f64; 3],",
        "    pub(crate) pole_dec: [f64; 3],",
        "    pub(crate) pm: [f64; 3],",
        "    pub(crate) phase_table: Option<&'static PhaseAngleTable>,",
        "    pub(crate) nut_prec_ra: &'static [f64],",
        "    pub(crate) nut_prec_dec: &'static [f64],",
        "    pub(crate) nut_prec_pm: &'static [f64],",
        "}",
        "",
    ]

    with sp.no_found_check():
        for bary in range(1, 10):
            key = f"BODY{bary}_NUT_PREC_ANGLES"
            fnd, _, _ = sp.dtpool(key)
            if fnd:
                vals, _ = sp.gdpool(key, 0, 800)
                fdeg, _, _ = sp.dtpool(f"BODY{bary}_MAX_PHASE_DEGREE")
                deg = int(sp.gipool(f"BODY{bary}_MAX_PHASE_DEGREE", 0, 1)[0][0]) if fdeg else 1
                lines.append(f"static BARY_{bary}_PHASES: PhaseAngleTable = PhaseAngleTable {{")
                lines.append(f"    max_degree: {deg},")
                lines.append("    coeffs: &[")
                stride = deg + 1
                for i in range(0, len(vals), stride):
                    chunk = ", ".join(fmt_const(raw_tokens, key, i + j, float(vals[i + j])) for j in range(stride))
                    lines.append(f"        {chunk},")
                lines.append("    ],")
                lines.append("};")
                lines.append("")

        lines.append("pub(crate) const IAU_BODY_MODELS: &[IauBodyModel] = &[")
        for b in bodies:
            name, _ = sp.bodc2n(b)
            title = name.capitalize()
            frame_name = f"IAU_{name}"
            radii_n, radii_arr = sp.bodvcd(b, "RADII", 3)
            radii = [float(x) for x in radii_arr[:radii_n]]

            def read3(item: str) -> list[str]:
                n, raw_arr = sp.bodvcd(b, item, 3)
                arr = [float(x) for x in raw_arr[:n]]
                while len(arr) < 3:
                    arr.append(0.0)
                key = f"BODY{b}_{item}"
                return [fmt_const(raw_tokens, key, idx, arr[idx]) for idx in range(3)]

            def read_np(item: str) -> list[str]:
                if not sp.bodfnd(b, item):
                    return []
                n, raw_arr = sp.bodvcd(b, item, 200)
                arr = [float(x) for x in raw_arr[:n]]
                key = f"BODY{b}_{item}"
                return [fmt_const(raw_tokens, key, idx, arr[idx]) for idx in range(len(arr))]

            ra3 = read3("POLE_RA")
            dec3 = read3("POLE_DEC")
            pm3 = read3("PM")
            np_ra = read_np("NUT_PREC_RA")
            np_dec = read_np("NUT_PREC_DEC")
            np_pm = read_np("NUT_PREC_PM")
            bary = b // 100 if b >= 100 else b
            pt = f"Some(&BARY_{bary}_PHASES)" if (np_ra or np_dec or np_pm) else "None"
            r_str = ", ".join(fmt_const(raw_tokens, f"BODY{b}_RADII", idx, radii[idx]) for idx in range(3))
            lines.append("    IauBodyModel {")
            lines.append(f"        naif_id: {b},")
            lines.append(f'        name: "{title}",')
            lines.append(f'        iau_frame_name: "{frame_name}",')
            lines.append(f"        radii_km: [{r_str}],")
            lines.append(f"        pole_ra: [{', '.join(ra3)}],")
            lines.append(f"        pole_dec: [{', '.join(dec3)}],")
            lines.append(f"        pm: [{', '.join(pm3)}],")
            lines.append(f"        phase_table: {pt},")
            lines.append(f"        nut_prec_ra: &[{', '.join(np_ra)}],")
            lines.append(f"        nut_prec_dec: &[{', '.join(np_dec)}],")
            lines.append(f"        nut_prec_pm: &[{', '.join(np_pm)}],")
            lines.append("    },")
        lines.append("];")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def emit_fixture(
    out_path: pathlib.Path,
    bodies: list[int],
    pck_sha256: str,
    cspice_meta: dict[str, str],
) -> None:
    cases = []
    for b in bodies:
        name = sp.bodc2n(b)
        for et in EPOCHS_ET:
            ts = sp.tisbod("J2000", b, et)
            rot, av = sp.xf2rav(ts)
            ra, dec, w, _lam = sp.bodeul(b, et)
            cases.append(
                {
                    "naif_id": b,
                    "name": name,
                    "et": et,
                    "et_bits": hx(et),
                    "rot_bits": [[hx(ts[i][j]) for j in range(3)] for i in range(3)],
                    "drdt_bits": [[hx(ts[i + 3][j]) for j in range(3)] for i in range(3)],
                    "av_bits": [hx(av[i]) for i in range(3)],
                    "bodeul_bits": [hx(ra), hx(dec), hx(w)],
                }
            )
    payload = {
        "source": "CSPICE N0067 tisbod/xf2rav/bodeul on NAIF pck00011.tpc (2022-12-27)",
        "toolkit": cspice_meta["toolkit"],
        "build_flags": cspice_meta["build_flags"],
        "kernel_name": "pck00011.tpc",
        "kernel_date": "2022-12-27",
        "kernel_sha256": pck_sha256,
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = {k: v for k, v in payload.items() if k != "cases"}
    lines = ["{"]
    for k, v in header.items():
        lines.append(f"  {json.dumps(k)}: {json.dumps(v)},")
    lines.append('  "cases": [')
    for idx, case in enumerate(cases):
        comma = "," if idx + 1 < len(cases) else ""
        lines.append(f"    {json.dumps(case, separators=(',', ':'))}{comma}")
    lines.append("  ]")
    lines.append("}")
    out_path.write_text("\n".join(lines) + "\n")


def emit_excerpt(out_path: pathlib.Path, raw_tokens: dict[str, list[str]], pck_sha256: str) -> None:
    lines = [
        "KPL/PCK",
        "",
        "Excerpt text PCK for Sidereon test verification (pck00011_excerpt.tpc)",
        "========================================================================",
        "",
        "Modified by: Sidereon project test fixture generator",
        "Derived from: NAIF generic kernel pck00011.tpc (2022-12-27),",
        f"              SHA-256 {pck_sha256}",
        "Source URL:   https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc",
        "",
        "This file is a small subset of pck00011.tpc containing orientation and",
        "radii assignments for Sun (10), Mercury (199), Moon (301), Mars (499),",
        "Phobos (401), Deimos (402), Jupiter (599), and Io (501), together with",
        "the barycenter nutation/precession phase angle tables for systems 1, 3,",
        "4, and 5. In accordance with NAIF kernel redistribution rules, the file",
        "name and producer attribution have been changed from the unmodified",
        "NAIF kernel.",
        "",
        "\\begindata",
        "",
    ]

    def emit_key(key: str) -> None:
        toks = raw_tokens.get(key)
        if not toks:
            return
        if len(toks) == 1:
            lines.append(f"        {key} = {toks[0]}")
        else:
            lines.append(f"        {key} = (")
            for i in range(0, len(toks), 3):
                chunk = "  ".join(toks[i : i + 3])
                lines.append(f"            {chunk}")
            lines.append("        )")
        lines.append("")

    for bary in EXCERPT_BARYCENTERS:
        emit_key(f"BODY{bary}_MAX_PHASE_DEGREE")
        emit_key(f"BODY{bary}_NUT_PREC_ANGLES")

    for body in EXCERPT_BODIES:
        for suffix in (
            "POLE_RA",
            "POLE_DEC",
            "PM",
            "LONG_AXIS",
            "NUT_PREC_RA",
            "NUT_PREC_DEC",
            "NUT_PREC_PM",
            "RADII",
        ):
            emit_key(f"BODY{body}_{suffix}")

    lines.append("\\begintext")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pck", required=True, type=pathlib.Path)
    parser.add_argument("--emit-rust-data", type=pathlib.Path)
    parser.add_argument("--emit-fixture", type=pathlib.Path)
    parser.add_argument("--emit-excerpt", type=pathlib.Path)
    args = parser.parse_args()

    cspice_meta = verify_cspice_portable(sp)

    pck_text = args.pck.read_text()
    pck_sha256 = sha256_file(args.pck)
    raw_tokens = parse_raw_tokens(pck_text)

    sp.kclear()
    sp.furnsh(str(args.pck))
    bodies = sorted(
        set(int(m.group(1)) for m in re.finditer(r"\bBODY(\d+)_POLE_RA\s*=", pck_text) if int(m.group(1)) < 1000)
    )
    assert len(bodies) == 61, f"expected 61 bodies < 1000, found {len(bodies)}"

    if args.emit_rust_data:
        emit_rust_data(args.emit_rust_data, bodies, raw_tokens, pck_sha256)
    if args.emit_fixture:
        emit_fixture(args.emit_fixture, bodies, pck_sha256, cspice_meta)
    if args.emit_excerpt:
        emit_excerpt(args.emit_excerpt, raw_tokens, pck_sha256)


if __name__ == "__main__":
    main()
