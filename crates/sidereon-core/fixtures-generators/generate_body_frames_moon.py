#!/usr/bin/env python3
"""Generate Moon PA/ME DE421 and DE440 test excerpt and CSPICE reference fixture.

Extracts a compact Type 2 excerpt from NAIF's ``moon_pa_de421_1900-2050.bpc``
(distinct filename and Sidereon internal DAF name per NAIF redistribution rules)
and records hex-float ``to_bits`` reference outputs from CSPICE N0067 built
with ``-O2 -ffp-contract=off -fno-fast-math`` and the portable ``libm 0.2.16``
shim (via ``CSPICE_SHARED_LIB``) on the full DE421 and DE440 lunar binary PCK
and frame kernels.

Usage:
    ./generate_body_frames_cspice.sh \\
        --cspice-archive /path/to/cspice.tar.Z \\
        moon \\
        --de421-bpc /path/to/moon_pa_de421_1900-2050.bpc \\
        --de421-tf /path/to/moon_080317.tf \\
        --de440-bpc /path/to/moon_pa_de440_200625.bpc \\
        --de440-tf /path/to/moon_de440_250416.tf \\
        --out-dir ../tests/fixtures/body_frames
"""

import argparse
import hashlib
import json
import pathlib
import struct
import sys
import spiceypy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cspice_portable import verify_cspice_portable
from generate_body_frames_pck import extract_type2_segment_window, write_daf_pck_type2


def hx(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"0x{bits:016x}"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mat3_bits(m) -> list[list[str]]:
    return [[hx(m[i][j]) for j in range(3)] for i in range(3)]


def sxform_case(from_frame: str, to_frame: str, et: float) -> dict:
    sx = sp.sxform(from_frame, to_frame, et)
    _, av = sp.xf2rav(sx)
    return {
        "from_frame": from_frame,
        "to_frame": to_frame,
        "et": et,
        "et_bits": hx(et),
        "rot_bits": [[hx(sx[i][j]) for j in range(3)] for i in range(3)],
        "drdt_bits": [[hx(sx[i + 3][j]) for j in range(3)] for i in range(3)],
        "av_bits": [hx(av[i]) for i in range(3)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--de421-bpc", required=True, type=pathlib.Path)
    parser.add_argument("--de421-tf", required=True, type=pathlib.Path)
    parser.add_argument("--de440-bpc", required=True, type=pathlib.Path)
    parser.add_argument("--de440-tf", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()
    cspice_meta = verify_cspice_portable(sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    de421_excerpt = args.out_dir / "moon_pa_de421_excerpt.bpc"

    # Extract two short Type 2 windows from moon_pa_de421_1900-2050.bpc covering
    # ET 717768000.0 (2022-09-30) and ET 755000000.5 (2023-12-05).
    h = sp.dafopr(str(args.de421_bpc))
    seg1 = extract_type2_segment_window(h, 0, 717_500_000.0, 718_000_000.0)
    seg1["name"] = "SIDEREON EXCERPT DE421 2022"
    seg2 = extract_type2_segment_window(h, 0, 754_800_000.0, 755_200_000.0)
    seg2["name"] = "SIDEREON EXCERPT DE421 2023"
    sp.dafcls(h)
    write_daf_pck_type2(
        de421_excerpt,
        "SIDEREON EXCERPT OF MOON_PA_DE421_1900-2050.BPC",
        [seg1, seg2],
    )

    epochs = [717_768_000.0, 755_000_000.5]

    # DE421 on full kernel
    sp.kclear()
    sp.furnsh(str(args.de421_tf))
    sp.furnsh(str(args.de421_bpc))
    de421_pa_to_me = mat3_bits(sp.pxform("MOON_PA_DE421", "MOON_ME_DE421", 0.0))
    de421_me_to_pa = mat3_bits(sp.pxform("MOON_ME_DE421", "MOON_PA_DE421", 0.0))
    de421_pa_cases = [sxform_case("J2000", "MOON_PA_DE421", et) for et in epochs]
    de421_me_cases = [sxform_case("J2000", "MOON_ME_DE421", et) for et in epochs]

    # Verify DE421 excerpt reproduces full DE421 kernel bit-for-bit
    sp.kclear()
    sp.furnsh(str(args.de421_tf))
    sp.furnsh(str(de421_excerpt))
    for c in de421_pa_cases:
        assert sxform_case("J2000", "MOON_PA_DE421", c["et"]) == c
    for c in de421_me_cases:
        assert sxform_case("J2000", "MOON_ME_DE421", c["et"]) == c

    # DE440 on full kernel
    sp.kclear()
    sp.furnsh(str(args.de440_tf))
    sp.furnsh(str(args.de440_bpc))
    de440_pa_to_me = mat3_bits(sp.pxform("MOON_PA_DE440", "MOON_ME_DE440_ME421", 0.0))
    de440_me_to_pa = mat3_bits(sp.pxform("MOON_ME_DE440_ME421", "MOON_PA_DE440", 0.0))
    de440_pa_cases = [sxform_case("J2000", "MOON_PA_DE440", et) for et in epochs]
    de440_me_cases = [sxform_case("J2000", "MOON_ME_DE440_ME421", et) for et in epochs]

    payload = {
        "source": "CSPICE N0067 pxform/sxform/xf2rav on full DE421 and DE440 lunar PCK and FK kernels",
        "toolkit": cspice_meta["toolkit"],
        "build_flags": cspice_meta["build_flags"],
        "upstream_kernels": {
            "moon_pa_de421_1900-2050.bpc": {
                "date": "2008-03-17",
                "sha256": sha256_file(args.de421_bpc),
            },
            "moon_080317.tf": {
                "date": "2008-03-21",
                "sha256": sha256_file(args.de421_tf),
            },
            "moon_pa_de440_200625.bpc": {
                "date": "2021-06-25",
                "sha256": sha256_file(args.de440_bpc),
            },
            "moon_de440_250416.tf": {
                "date": "2025-04-16",
                "sha256": sha256_file(args.de440_tf),
            },
        },
        "excerpts": {
            "moon_pa_de421_excerpt.bpc": sha256_file(de421_excerpt),
        },
        "de421": {
            "pa_to_me_bits": de421_pa_to_me,
            "me_to_pa_bits": de421_me_to_pa,
            "pa_cases": de421_pa_cases,
            "me_cases": de421_me_cases,
        },
        "de440": {
            "pa_to_me_bits": de440_pa_to_me,
            "me_to_pa_bits": de440_me_to_pa,
            "pa_cases": de440_pa_cases,
            "me_cases": de440_me_cases,
        },
    }
    out_json = args.out_dir / "moon_pa_me_cspice.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"moon_pa_de421_excerpt.bpc: {de421_excerpt.stat().st_size} bytes, sha256={payload['excerpts']['moon_pa_de421_excerpt.bpc']}")
    print(f"moon_pa_me_cspice.json:    {out_json.stat().st_size} bytes, sha256={sha256_file(out_json)}")


if __name__ == "__main__":
    main()
