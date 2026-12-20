#!/usr/bin/env python3
"""Generate binary PCK test excerpts and CSPICE N0067 bit-exact reference vectors.

Extracts small verbatim Type 2 record windows from NAIF's
``moon_pa_de440_200625.bpc`` and ``earth_latest_high_prec.bpc`` into compact
DAF/PCK test excerpts with distinct filenames and Sidereon internal names
(per NAIF kernel redistribution rules), builds small synthetic Type 3 and
Type 20 PCK test kernels using CSPICE's own writers (``pck03b/a/e`` and
``pckw20``), and records hex-float ``to_bits`` reference outputs from CSPICE
N0067 built with ``-O2 -ffp-contract=off -fno-fast-math`` and the portable
``libm 0.2.16`` shim (via ``CSPICE_SHARED_LIB``).

Usage:
    ./generate_body_frames_cspice.sh \\
        --cspice-archive /path/to/cspice.tar.Z \\
        pck \\
        --moon-bpc /path/to/moon_pa_de440_200625.bpc \\
        --moon-tf /path/to/moon_de440_250416.tf \\
        --earth-bpc /path/to/earth_latest_high_prec.bpc \\
        --out-dir ../tests/fixtures/body_frames
"""

import argparse
import ctypes
import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import spiceypy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cspice_portable import verify_cspice_portable


def hx(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"0x{bits:016x}"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_type2_segment_window(
    src_handle: int,
    seg_index: int,
    t_start: float,
    t_stop: float,
) -> dict:
    """Read verbatim Type 2 records overlapping [t_start, t_stop] from segment `seg_index`."""
    sp.dafbfs(src_handle)
    idx = 0
    while sp.daffna():
        dc, ic = sp.dafus(sp.dafgs(5), 2, 5)
        name = sp.dafgn()
        if idx == seg_index:
            begin, end = int(ic[3]), int(ic[4])
            tail = sp.dafgda(src_handle, end - 3, end)
            init = float(tail[0])
            intlen = float(tail[1])
            rsize = int(tail[2])
            nrec = int(tail[3])
            first_rec = max(0, int((t_start - init) // intlen))
            last_rec = min(nrec - 1, int((t_stop - init) // intlen))
            count = last_rec - first_rec + 1
            rec_begin = begin + first_rec * rsize
            rec_end = rec_begin + count * rsize - 1
            words = [float(x) for x in sp.dafgda(src_handle, rec_begin, rec_end)]
            new_init = init + first_rec * intlen
            new_stop = new_init + count * intlen
            # Clamp descriptor bounds to original descriptor bounds
            desc_start = max(float(dc[0]), new_init)
            desc_stop = min(float(dc[1]), new_stop)
            return {
                "name": name.strip(),
                "frame_id": int(ic[0]),
                "base_frame_id": int(ic[1]),
                "start_et": desc_start,
                "stop_et": desc_stop,
                "init": new_init,
                "intlen": intlen,
                "rsize": rsize,
                "nrec": count,
                "words": words,
            }
        idx += 1
    raise ValueError(f"segment {seg_index} not found")


def write_daf_pck_type2(out_path: pathlib.Path, internal_name: str, segments: list[dict]) -> None:
    """Write a minimal valid little-endian DAF/PCK file with Type 2 segments."""
    record_bytes = 1024
    # Record 1: file record; Record 2: summary record; Record 3: name record;
    # Data starts at record 4 => 1-based DAF address 385.
    assert len(segments) <= 25, "fits in one summary record"
    data_start_addr = 3 * 128 + 1  # record 4 word 1

    all_data_words: list[float] = []
    descs = []
    cursor = data_start_addr
    for seg in segments:
        seg_words = list(seg["words"]) + [
            seg["init"],
            seg["intlen"],
            float(seg["rsize"]),
            float(seg["nrec"]),
        ]
        s_addr = cursor
        e_addr = cursor + len(seg_words) - 1
        cursor = e_addr + 1
        all_data_words.extend(seg_words)
        descs.append((seg, s_addr, e_addr))

    total_words = (data_start_addr - 1) + len(all_data_words)
    total_records = (total_words + 127) // 128
    buf = bytearray(total_records * record_bytes)

    def put_ascii(offset: int, width: int, text: str) -> None:
        raw = text.encode("ascii")[:width]
        buf[offset : offset + width] = raw + b" " * (width - len(raw))

    # File record (record 1)
    put_ascii(0, 8, "DAF/PCK ")
    struct.pack_into("<ii", buf, 8, 2, 5)  # ND=2, NI=5
    put_ascii(16, 60, internal_name)
    struct.pack_into("<iii", buf, 76, 2, 2, cursor)  # FWARD=2, BWARD=2, FREE=cursor
    put_ascii(88, 8, "LTL-IEEE")

    # Summary record (record 2, offset 1024)
    sum_off = record_bytes
    struct.pack_into("<ddd", buf, sum_off, 0.0, 0.0, float(len(descs)))
    name_off = 2 * record_bytes
    for i, (seg, s_addr, e_addr) in enumerate(descs):
        # Summary is 5 words = 40 bytes: 2 f64 + 5 i32 + 4 pad bytes
        entry = sum_off + 24 + i * 40
        struct.pack_into("<dd", buf, entry, seg["start_et"], seg["stop_et"])
        struct.pack_into(
            "<iiiii",
            buf,
            entry + 16,
            seg["frame_id"],
            seg["base_frame_id"],
            2,
            s_addr,
            e_addr,
        )
        put_ascii(name_off + i * 40, 40, seg["name"])

    # Segment data words
    for idx, word in enumerate(all_data_words):
        addr = data_start_addr + idx
        off = (addr - 1) * 8
        struct.pack_into("<d", buf, off, word)

    out_path.write_bytes(bytes(buf))


def build_synthetic_type3(out_path: pathlib.Path) -> None:
    """Create a small valid Type 3 binary PCK via CSPICE pck03b_/pck03a_/pck03e_."""
    if out_path.exists():
        out_path.unlink()
    lib = sp.utils.libspicehelper.libspice
    handle = sp.pckopn(str(out_path), "SIDEREON SYNTHETIC TYPE 3 TEST PCK", 0)
    # Two records of degree 3 (4 coeffs per component, 6 components => 26 doubles/rec)
    # Record layout for Type 3: [mid, radius, ra(4), dec(4), w(4), avx(4), avy(4), avz(4)]
    # All values in degrees and deg/s as specified by PCK Type 3.
    rec1 = [
        500.0, 500.0,
        270.0, 0.05, -0.002, 0.0001,     # ra (deg)
        66.5, -0.02, 0.001, -0.00005,    # dec (deg)
        45.0, 18.0, 0.03, -0.001,        # w (deg)
        0.0001, 0.00002, -0.000003, 0.0, # avx (deg/s)
        -0.0002, 0.00001, 0.000002, 0.0, # avy (deg/s)
        0.036, 0.00005, -0.000001, 0.0,  # avz (deg/s)
    ]
    rec2 = [
        1500.0, 500.0,
        270.08, 0.04, -0.001, 0.0002,
        66.47, -0.015, 0.0008, -0.00003,
        81.0, 18.05, 0.025, -0.0008,
        0.00012, 0.00001, -0.000002, 0.0,
        -0.00018, 0.000015, 0.000001, 0.0,
        0.0361, 0.00004, -0.000001, 0.0,
    ]
    segid = b"SYNTHETIC TYPE 3 SEG"
    frame = b"J2000"
    c_handle = ctypes.c_int(handle)
    c_body = ctypes.c_int(31099)
    c_first = ctypes.c_double(0.0)
    c_last = ctypes.c_double(2000.0)
    c_chbdeg = ctypes.c_int(3)
    lib.pck03b_(
        ctypes.byref(c_handle),
        ctypes.c_char_p(segid),
        ctypes.byref(c_body),
        ctypes.c_char_p(frame),
        ctypes.byref(c_first),
        ctypes.byref(c_last),
        ctypes.byref(c_chbdeg),
        ctypes.c_long(len(segid)),
        ctypes.c_long(len(frame)),
    )
    assert not sp.failed(), "pck03b_ failed"

    flat = rec1 + rec2
    c_ncsets = ctypes.c_int(2)
    c_coeffs = (ctypes.c_double * len(flat))(*flat)
    c_epochs = (ctypes.c_double * 2)(0.0, 1000.0)
    lib.pck03a_(
        ctypes.byref(c_handle),
        ctypes.byref(c_ncsets),
        c_coeffs,
        c_epochs,
    )
    assert not sp.failed(), "pck03a_ failed"

    lib.pck03e_(ctypes.byref(c_handle))
    assert not sp.failed(), "pck03e_ failed"
    sp.pckcls(handle)


def build_synthetic_type20(out_path: pathlib.Path) -> None:
    """Create a small valid Type 20 binary PCK via CSPICE pckw20_."""
    if out_path.exists():
        out_path.unlink()
    lib = sp.utils.libspicehelper.libspice
    handle = sp.pckopn(str(out_path), "SIDEREON SYNTHETIC TYPE 20 TEST PCK", 0)
    # 2 records, polydeg = 3 (4 rate coeffs + 1 midpoint angle = 5 values/component, 15/rec)
    # initjd = 2451545.0 (J2000), initfr = 0.0, intlen = 1.0 day, ascale = 1.0 rad, tscale = 86400.0 s
    rec1 = [
        # phi rate coeffs (4) + midpoint phi (rad)
        1.2e-4, -3.0e-6, 4.0e-7, -5.0e-8, 4.712,
        # delta rate coeffs (4) + midpoint delta (rad)
        -8.0e-5, 2.0e-6, -1.5e-7, 2.0e-8, 0.410,
        # w rate coeffs (4) + midpoint w (rad)
        0.230, 1.5e-4, -2.0e-5, 3.0e-6, 1.150,
    ]
    rec2 = [
        1.15e-4, -2.5e-6, 3.5e-7, -4.0e-8, 4.7122,
        -7.8e-5, 1.8e-6, -1.2e-7, 1.5e-8, 0.4099,
        0.2302, 1.2e-4, -1.8e-5, 2.5e-6, 1.380,
    ]
    cdata = rec1 + rec2
    frame = b"J2000"
    segid = b"SYNTHETIC TYPE 20 SEG"
    c_handle = ctypes.c_int(handle)
    c_clssid = ctypes.c_int(31098)
    c_first = ctypes.c_double(0.0)
    c_last = ctypes.c_double(172800.0)
    c_intlen = ctypes.c_double(1.0)
    c_n = ctypes.c_int(2)
    c_polydg = ctypes.c_int(3)
    c_cdata = (ctypes.c_double * len(cdata))(*cdata)
    c_ascale = ctypes.c_double(1.0)
    c_tscale = ctypes.c_double(86400.0)
    c_initjd = ctypes.c_double(2451545.0)
    c_initfr = ctypes.c_double(0.0)
    lib.pckw20_(
        ctypes.byref(c_handle),
        ctypes.byref(c_clssid),
        ctypes.c_char_p(frame),
        ctypes.byref(c_first),
        ctypes.byref(c_last),
        ctypes.c_char_p(segid),
        ctypes.byref(c_intlen),
        ctypes.byref(c_n),
        ctypes.byref(c_polydg),
        c_cdata,
        ctypes.byref(c_ascale),
        ctypes.byref(c_tscale),
        ctypes.byref(c_initjd),
        ctypes.byref(c_initfr),
        ctypes.c_long(len(frame)),
        ctypes.c_long(len(segid)),
    )
    assert not sp.failed(), "pckw20_ failed"
    sp.pckcls(handle)


def eval_pckmat_bits(frame_id: int, et: float) -> dict:
    lib = sp.utils.libspicehelper.libspice
    body = ctypes.c_int(frame_id)
    c_et = ctypes.c_double(et)
    ref = ctypes.c_int(0)
    tsipm = (ctypes.c_double * 36)()
    found = ctypes.c_int(0)
    lib.pckmat_(
        ctypes.byref(body),
        ctypes.byref(c_et),
        ctypes.byref(ref),
        tsipm,
        ctypes.byref(found),
    )
    assert found.value != 0 and not sp.failed(), f"pckmat_ failed for {frame_id} at {et}"
    sx = [[float(tsipm[i + j * 6]) for j in range(6)] for i in range(6)]
    rot, av = sp.xf2rav(sx)
    return {
        "frame_id": frame_id,
        "base_frame_id": int(ref.value),
        "et": et,
        "et_bits": hx(et),
        "rot_bits": [[hx(sx[i][j]) for j in range(3)] for i in range(3)],
        "drdt_bits": [[hx(sx[i + 3][j]) for j in range(3)] for i in range(3)],
        "av_bits": [hx(av[i]) for i in range(3)],
    }
def eval_pck_sxform_bits(from_frame: str, to_frame: str, et: float) -> dict:
    sx = sp.sxform(from_frame, to_frame, et)
    rot, av = sp.xf2rav(sx)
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
    parser.add_argument("--moon-bpc", required=True, type=pathlib.Path)
    parser.add_argument("--moon-tf", required=True, type=pathlib.Path)
    parser.add_argument("--earth-bpc", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()
    cspice_meta = verify_cspice_portable(sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    moon_excerpt = args.out_dir / "moon_pa_de440_excerpt.bpc"
    earth_excerpt = args.out_dir / "earth_itrf93_excerpt.bpc"
    synth_t3 = args.out_dir / "synthetic_type3.bpc"
    synth_t20 = args.out_dir / "synthetic_type20.bpc"

    # 1. Build Moon PA DE440 excerpt (3 verbatim windows from moon_pa_de440_200625.bpc):
    #    - 2022-09-30 window around 717768000.0 (moon_de440_250416.tf example)
    #    - 2023-10..2024-02 window covering observe_de.bsp [750600000.0, 760017600.0]
    #    - 2426 segment-0/segment-1 boundary around 13447252800.0
    h = sp.dafopr(str(args.moon_bpc))
    seg_2022 = extract_type2_segment_window(h, 0, 717_000_000.0, 718_500_000.0)
    seg_2022["name"] = "SIDEREON EXCERPT DE440 2022"
    seg_2024 = extract_type2_segment_window(h, 0, 750_500_000.0, 760_100_000.0)
    seg_2024["name"] = "SIDEREON EXCERPT DE440 2023-2024"
    seg_seam_a = extract_type2_segment_window(h, 0, 13_446_561_600.0, 13_447_252_800.0)
    seg_seam_a["name"] = "SIDEREON EXCERPT DE440 SEAM A"
    seg_seam_b = extract_type2_segment_window(h, 1, 13_447_252_800.0, 13_447_944_000.0)
    seg_seam_b["name"] = "SIDEREON EXCERPT DE440 SEAM B"
    sp.dafcls(h)
    write_daf_pck_type2(
        moon_excerpt,
        "SIDEREON EXCERPT OF MOON_PA_DE440_200625.BPC",
        [seg_2022, seg_2024, seg_seam_a, seg_seam_b],
    )

    # 2. Build Earth ITRF93 excerpt (ECLIPJ2000 base frame = 17, 4 records around 755000000.5)
    he = sp.dafopr(str(args.earth_bpc))
    seg_earth = extract_type2_segment_window(he, 8, 754_900_000.0, 755_200_000.0)
    seg_earth["name"] = "SIDEREON EXCERPT ITRF93 2023"
    sp.dafcls(he)
    write_daf_pck_type2(
        earth_excerpt,
        "SIDEREON EXCERPT OF EARTH_LATEST_HIGH_PREC.BPC",
        [seg_earth],
    )

    # 3. Build synthetic Type 3 and Type 20 test kernels
    build_synthetic_type3(synth_t3)
    build_synthetic_type20(synth_t20)

    # 4. Evaluate CSPICE N0067 on the FULL NAIF kernels for Moon PA and Earth ITRF93
    moon_epochs = [
        717_768_000.0,     # 2022-09-30 example epoch from moon_de440_250416.tf
        750_600_000.0,     # observe_de.bsp start
        751_291_200.0,     # observe_de.bsp record grid
        755_000_000.5,     # observe_de.bsp interior
        760_017_600.0,     # observe_de.bsp stop
        13_447_252_800.0,  # exact segment-0 / segment-1 boundary in moon_pa_de440_200625.bpc
        13_447_252_800.5,  # segment-1 interior
        13_447_252_799.5,  # segment-0 interior
    ]
    sp.kclear()
    sp.furnsh(str(args.moon_tf))
    sp.furnsh(str(args.moon_bpc))
    moon_cases = [eval_pck_sxform_bits("J2000", "MOON_PA_DE440", et) for et in moon_epochs]
    # Also verify excerpt produces identical bits in CSPICE!
    sp.kclear()
    sp.furnsh(str(args.moon_tf))
    sp.furnsh(str(moon_excerpt))
    for case in moon_cases:
        check = eval_pck_sxform_bits("J2000", "MOON_PA_DE440", case["et"])
        assert check == case, f"moon excerpt differs from full kernel at {case['et']}"

    earth_epochs = [755_000_000.5, 755_100_000.0]
    sp.kclear()
    sp.furnsh(str(args.earth_bpc))
    earth_cases = []
    earth_pckmat_cases = []
    for et in earth_epochs:
        earth_cases.append(eval_pck_sxform_bits("J2000", "ITRF93", et))
        earth_pckmat_cases.append(eval_pckmat_bits(3000, et))
    sp.kclear()
    sp.furnsh(str(earth_excerpt))
    for case in earth_cases:
        check = eval_pck_sxform_bits(case["from_frame"], case["to_frame"], case["et"])
        assert check == case, f"earth excerpt differs from full kernel at {case['et']}"
    for case in earth_pckmat_cases:
        check = eval_pckmat_bits(case["frame_id"], case["et"])
        assert check == case, f"earth excerpt pckmat differs from full kernel at {case['et']}"

    # 5. Evaluate CSPICE N0067 on synthetic Type 3 and Type 20 via a temporary FK
    with tempfile.NamedTemporaryFile("w", suffix=".tf", delete=False) as tf_file:
        tf_file.write(
            "KPL/FK\n\\begindata\n"
            "FRAME_SYNTH_T3 = 31099\n"
            "FRAME_31099_NAME = 'SYNTH_T3'\n"
            "FRAME_31099_CLASS = 2\n"
            "FRAME_31099_CLASS_ID = 31099\n"
            "FRAME_31099_CENTER = 301\n"
            "FRAME_SYNTH_T20 = 31098\n"
            "FRAME_31098_NAME = 'SYNTH_T20'\n"
            "FRAME_31098_CLASS = 2\n"
            "FRAME_31098_CLASS_ID = 31098\n"
            "FRAME_31098_CENTER = 301\n"
            "\\begintext\n"
        )
        synth_tf = pathlib.Path(tf_file.name)
    try:
        sp.kclear()
        sp.furnsh(str(synth_tf))
        sp.furnsh(str(synth_t3))
        sp.furnsh(str(synth_t20))
        type3_cases = [
            eval_pck_sxform_bits("J2000", "SYNTH_T3", et)
            for et in [0.0, 250.25, 1000.0, 1750.75, 2000.0]
        ]
        type20_cases = [
            eval_pck_sxform_bits("J2000", "SYNTH_T20", et)
            for et in [0.0, 21600.5, 86400.0, 129600.25, 172800.0]
        ]
    finally:
        synth_tf.unlink(missing_ok=True)

    payload = {
        "source": "CSPICE N0067 sxform/xf2rav on full NAIF binary PCKs and synthetic Type 3/20 PCKs",
        "toolkit": cspice_meta["toolkit"],
        "build_flags": cspice_meta["build_flags"],
        "upstream_kernels": {
            "moon_pa_de440_200625.bpc": {
                "date": "2021-06-25",
                "sha256": sha256_file(args.moon_bpc),
            },
            "moon_de440_250416.tf": {
                "date": "2025-04-16",
                "sha256": sha256_file(args.moon_tf),
            },
            "earth_latest_high_prec.bpc": {
                "date": "2026-12-18",
                "sha256": sha256_file(args.earth_bpc),
            },
        },
        "excerpts": {
            "moon_pa_de440_excerpt.bpc": sha256_file(moon_excerpt),
            "earth_itrf93_excerpt.bpc": sha256_file(earth_excerpt),
            "synthetic_type3.bpc": sha256_file(synth_t3),
            "synthetic_type20.bpc": sha256_file(synth_t20),
        },
        "moon_pa_de440_cases": moon_cases,
        "earth_itrf93_cases": earth_cases,
        "earth_itrf93_pckmat_cases": earth_pckmat_cases,
        "type3_cases": type3_cases,
        "type20_cases": type20_cases,
    }
    (args.out_dir / "pck_binary_cspice.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("Generated excerpts and pck_binary_cspice.json successfully.")
    for name, digest in payload["excerpts"].items():
        sz = (args.out_dir / name).stat().st_size
        print(f"  {name:30s} {sz:7d} bytes  sha256={digest}")


if __name__ == "__main__":
    main()
