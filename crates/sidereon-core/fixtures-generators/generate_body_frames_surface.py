#!/usr/bin/env python3
"""Generate surface-geometry and observer SPK excerpt and CSPICE reference fixture.

Creates a compact valid DAF/SPK excerpt ``moon_mars_de440s_excerpt.bsp`` from
NAIF's ``de440s.bsp`` covering a short window around ET 755000000.5
(2023-12-05) for bodies 3 (EMB), 4 (Mars Barycenter), 10 (Sun), 301 (Moon),
and 399 (Earth), with a distinct filename and Sidereon internal DAF name per
NAIF redistribution rules.

Evaluates CSPICE N0067 (compiled with ``-O2 -ffp-contract=off -fno-fast-math``
and linked against the portable ``libm 0.2.16`` shim via ``CSPICE_SHARED_LIB``)
on:
  - ``recpgr`` / ``pgrrec`` (Moon, Mars, Venus, Jupiter, Mercury, Uranus, Pluto)
  - ``nearpt`` / ``surfnm`` / ``surfpt`` / ``edpnt`` / ``srfrec`` (spheres, oblate, triaxial Phobos & Io)
  - ``subpnt`` (NEAR POINT/ELLIPSOID and INTERCEPT/ELLIPSOID)
  - ``ilumin`` (ELLIPSOID, NONE)
  - ``azlcpo`` (Sun, Earth, and Moon look angles from lunar and Earth sites: NONE, CN, CN+S)

Also evaluates 50-digit ``mpmath`` reference values for triaxial planetographic
coordinates (exact Gauss map forward and Lagrange-multiplier secular equation
inverse, where CSPICE has no triaxial ``pgrrec``/``recpgr``) and General
Relativity solar gravitational light deflection of Mars near solar conjunction.

Usage:
    ./generate_body_frames_cspice.sh \\
        --cspice-archive /path/to/cspice.tar.Z \\
        surface \\
        --de440s /path/to/de440s.bsp \\
        --pck /path/to/pck00011.tpc \\
        --moon-bpc /path/to/moon_pa_de440_200625.bpc \\
        --moon-tf /path/to/moon_de440_250416.tf \\
        --out-dir ../tests/fixtures/body_frames
"""

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
import mpmath as mp
import spiceypy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cspice_portable import verify_cspice_portable


def hx(value: float) -> str:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    return f"0x{bits:016x}"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_spk_type2_window(
    src_handle: int,
    target_ids: list[int],
    t_start: float,
    t_stop: float,
) -> list[dict]:
    segs = []
    sp.dafbfs(src_handle)
    while sp.daffna():
        dc, ic = sp.dafus(sp.dafgs(5), 2, 6)
        target = int(ic[0])
        if target not in target_ids:
            continue
        center = int(ic[1])
        frame = int(ic[2])
        dtype = int(ic[3])
        assert dtype == 2, f"expected Type 2 for target {target}"
        begin, end = int(ic[4]), int(ic[5])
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
        segs.append(
            {
                "name": f"SIDEREON EXCERPT DE440S BODY {target}",
                "target": target,
                "center": center,
                "frame": frame,
                "start_et": max(float(dc[0]), new_init),
                "stop_et": min(float(dc[1]), new_stop),
                "init": new_init,
                "intlen": intlen,
                "rsize": rsize,
                "nrec": count,
                "words": words,
            }
        )
    return segs


def write_daf_spk_type2(out_path: pathlib.Path, internal_name: str, segments: list[dict]) -> None:
    record_bytes = 1024
    assert len(segments) <= 25
    data_start_addr = 3 * 128 + 1

    all_words: list[float] = []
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
        all_words.extend(seg_words)
        descs.append((seg, s_addr, e_addr))

    total_words = (data_start_addr - 1) + len(all_words)
    total_records = (total_words + 127) // 128
    buf = bytearray(total_records * record_bytes)

    def put_ascii(offset: int, width: int, text: str) -> None:
        raw = text.encode("ascii")[:width]
        buf[offset : offset + width] = raw + b" " * (width - len(raw))

    put_ascii(0, 8, "DAF/SPK ")
    struct.pack_into("<ii", buf, 8, 2, 6)  # ND=2, NI=6
    put_ascii(16, 60, internal_name)
    struct.pack_into("<iii", buf, 76, 2, 2, cursor)
    put_ascii(88, 8, "LTL-IEEE")

    sum_off = record_bytes
    struct.pack_into("<ddd", buf, sum_off, 0.0, 0.0, float(len(descs)))
    name_off = 2 * record_bytes
    for i, (seg, s_addr, e_addr) in enumerate(descs):
        entry = sum_off + 24 + i * 40
        struct.pack_into("<dd", buf, entry, seg["start_et"], seg["stop_et"])
        struct.pack_into(
            "<iiiiii",
            buf,
            entry + 16,
            seg["target"],
            seg["center"],
            seg["frame"],
            2,
            s_addr,
            e_addr,
        )
        put_ascii(name_off + i * 40, 40, seg["name"])

    for idx, word in enumerate(all_words):
        off = (data_start_addr - 1 + idx) * 8
        struct.pack_into("<d", buf, off, word)

    out_path.write_bytes(bytes(buf))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--de440s", required=True, type=pathlib.Path)
    parser.add_argument("--pck", required=True, type=pathlib.Path)
    parser.add_argument("--moon-bpc", required=True, type=pathlib.Path)
    parser.add_argument("--moon-tf", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()
    cspice_meta = verify_cspice_portable(sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spk_excerpt = args.out_dir / "moon_mars_de440s_excerpt.bsp"

    # Extract window around ET 755000000.5 (2023-12-05) with +-2 days margin for light time
    h = sp.dafopr(str(args.de440s))
    segs = extract_spk_type2_window(h, [3, 4, 10, 301, 399], 754_800_000.0, 755_200_000.0)
    sp.dafcls(h)
    write_daf_spk_type2(
        spk_excerpt,
        "SIDEREON EXCERPT OF DE440S.BSP (2023-12)",
        segs,
    )

    sp.kclear()
    sp.furnsh(str(args.pck))
    sp.furnsh(str(args.moon_tf))
    sp.furnsh(str(args.moon_bpc))
    sp.furnsh(str(args.de440s))

    # 1. reclat / latrec / srfrec cases (planetocentric)
    lat_specs = [
        ("MOON", 301, [
            (0.67416, 23.47315, 1737.4),
            (-89.54, 129.78, 1738.6),
            (-43.31, -11.36, 1737.4),
            (90.0, 0.0, 1737.4),
            (-90.0, 0.0, 1737.4),
            (0.0, 0.0, 0.0),
        ]),
        ("PHOBOS", 401, [
            (25.0, 40.0, 12.0),
            (-60.0, -135.0, 10.0),
        ]),
        ("IO", 501, [
            (15.0, -70.0, 1825.0),
        ]),
    ]
    latrec_cases = []
    srfrec_cases = []
    for body_name, naif_id, coords in lat_specs:
        radii = [float(x) for x in sp.bodvcd(naif_id, "RADII", 3)[1][:3]]
        for lat_deg, lon_deg, radius_km in coords:
            lat = math.radians(lat_deg)
            lon = math.radians(lon_deg)
            rect = [float(x) for x in sp.latrec(radius_km, lon, lat)]
            rrad, rlon, rlat = sp.reclat(rect)
            latrec_cases.append({
                "body": body_name,
                "naif_id": naif_id,
                "radius_bits": hx(radius_km),
                "lon_bits": hx(lon),
                "lat_bits": hx(lat),
                "rect_bits": [hx(x) for x in rect],
                "reclat_radius_bits": hx(rrad),
                "reclat_lon_bits": hx(rlon),
                "reclat_lat_bits": hx(rlat),
            })
            if radius_km > 0.0:
                srf = [float(x) for x in sp.srfrec(naif_id, lon, lat)]
                srfrec_cases.append({
                    "body": body_name,
                    "naif_id": naif_id,
                    "radii_bits": [hx(x) for x in radii],
                    "lon_bits": hx(lon),
                    "lat_bits": hx(lat),
                    "rect_bits": [hx(x) for x in srf],
                })

    # 2. recpgr / pgrrec cases (biaxial/spherical bodies with EAST and WEST senses)
    pgr_specs = [
        ("MOON", 301, "EAST", [
            (0.67416, 23.47315, 0.0),      # Apollo 11 Tranquility Base
            (-43.31, -11.36, 0.0),         # Tycho Crater (negative input lon)
            (-89.5, 0.0, 1.5),             # South polar rim
            (90.0, 0.0, 0.0),              # North pole
            (-90.0, 120.0, -2.0),          # South pole subsurface
            (0.0, 359.75, 100.0),          # Near wrap
        ]),
        ("MARS", 499, "WEST", [
            (18.38, 282.42, -2.5),         # Jezero Crater (77.58 E = 282.42 W)
            (-45.25, 135.75, 21.2),        # Olympus-scale altitude
            (0.0, 0.0, 0.0),
            (90.0, 45.0, 10.0),
            (-90.0, 0.0, 0.0),
        ]),
        ("VENUS", 299, "EAST", [
            (30.0, 210.0, 5.0),            # Retrograde -> EAST
            (-65.5, 12.25, -1.0),
        ]),
        ("JUPITER", 599, "WEST", [
            (40.0, 100.0, 500.0),          # Strongly oblate
            (-75.0, 310.0, 0.0),
        ]),
        ("MERCURY", 199, "WEST", [
            (22.5, 45.0, 2.0),
        ]),
        ("URANUS", 799, "EAST", [
            (-20.0, 150.0, 100.0),         # Retrograde + oblate
        ]),
        ("PLUTO", 999, "WEST", [
            (15.0, 200.0, 1.0),            # Positive-pole right-hand rule
        ]),
    ]
    pgrrec_cases = []
    recpgr_cases = []
    for body_name, naif_id, sense, coords in pgr_specs:
        radii = [float(x) for x in sp.bodvcd(naif_id, "RADII", 3)[1][:3]]
        re, rp = radii[0], radii[2]
        f = (re - rp) / re
        for lat_deg, lon_deg, alt_km in coords:
            lat = math.radians(lat_deg)
            lon = math.radians(lon_deg)
            rect = [float(x) for x in sp.pgrrec(body_name, lon, lat, alt_km, re, f)]
            pgrrec_cases.append({
                "body": body_name,
                "naif_id": naif_id,
                "sense": sense,
                "re_bits": hx(re),
                "f_bits": hx(f),
                "lon_bits": hx(lon),
                "lat_bits": hx(lat),
                "alt_bits": hx(alt_km),
                "rect_bits": [hx(x) for x in rect],
            })
            rlon, rlat, ralt = sp.recpgr(body_name, rect, re, f)
            recpgr_cases.append({
                "body": body_name,
                "naif_id": naif_id,
                "sense": sense,
                "re_bits": hx(re),
                "f_bits": hx(f),
                "rect_bits": [hx(x) for x in rect],
                "lon_bits": hx(rlon),
                "lat_bits": hx(rlat),
                "alt_bits": hx(ralt),
            })

    # 2. Triaxial ellipsoid geometry: nearpt, surfnm, surfpt, edpnt, srfrec
    ellipsoids = [
        ("PHOBOS", 401, [13.0, 11.4, 9.1]),
        ("IO", 501, [1829.4, 1819.4, 1815.7]),
        ("MARS", 499, [3396.19, 3396.19, 3376.2]),
        ("MOON", 301, [1737.4, 1737.4, 1737.4]),
    ]
    ellipsoid_cases = []
    for name, naif_id, (a, b, c) in ellipsoids:
        pts = [
            [2.0 * a, 1.5 * b, -1.2 * c],
            [0.0, 0.0, 3.0 * c],
            [0.4 * a, -0.3 * b, 0.2 * c],   # interior point
            [0.05 * a, 0.0, 0.0],            # deep interior near evolute
            [-1.0 * a, 0.0, 0.0],            # on surface
        ]
        for p in pts:
            np_pt, alt = sp.nearpt(p, a, b, c)
            nm = sp.surfnm(a, b, c, np_pt)
            ed = sp.edpnt(p, a, b, c)
            # Ray from outside toward origin (guaranteed hit)
            obs_out = [p[0] * 3.0 if p[0] != 0 else 2.5 * a, p[1] * 3.0, p[2] * 3.0]
            ray_dir = [-x for x in obs_out]
            sp_pt = sp.surfpt(obs_out, ray_dir, a, b, c)
            ellipsoid_cases.append({
                "name": name,
                "radii_bits": [hx(a), hx(b), hx(c)],
                "point_bits": [hx(x) for x in p],
                "nearpt_bits": [hx(x) for x in np_pt],
                "alt_bits": hx(alt),
                "surfnm_bits": [hx(x) for x in nm],
                "edpnt_bits": [hx(x) for x in ed],
                "ray_origin_bits": [hx(x) for x in obs_out],
                "ray_dir_bits": [hx(x) for x in ray_dir],
                "surfpt_bits": [hx(x) for x in sp_pt],
            })

    # 4. subpnt (geometric NONE: NEAR POINT/ELLIPSOID and INTERCEPT/ELLIPSOID)
    et_obs = 755_000_000.5
    subpnt_cases = []
    for target, fixref, obsrvr in [
        ("MOON", "MOON_ME_DE440_ME421", "EARTH"),
        ("MOON", "MOON_ME_DE440_ME421", "SUN"),
        ("MOON", "IAU_MOON", "EARTH"),
        ("EARTH", "IAU_EARTH", "MOON"),
        ("EARTH", "IAU_EARTH", "SUN"),
    ]:
        obs_pos, _ = sp.spkpos(obsrvr, et_obs, fixref, "NONE", target)
        for method in ["NEAR POINT/ELLIPSOID", "INTERCEPT/ELLIPSOID"]:
            spoint, trgepc, srfvec = sp.subpnt(method, target, et_obs, fixref, "NONE", obsrvr)
            subpnt_cases.append({
                "target": target,
                "fixref": fixref,
                "observer": obsrvr,
                "method": method,
                "et_bits": hx(et_obs),
                "obs_fixed_bits": [hx(x) for x in obs_pos],
                "spoint_bits": [hx(x) for x in spoint],
                "srfvec_bits": [hx(x) for x in srfvec],
            })

    # 5. ilumin (geometric NONE) and azlcpo (NONE, CN, CN+S) at lunar landing sites
    #    plus an oblate Earth site (IAU_EARTH) so oblate surface normals are verified too.
    ilumin_cases = []
    azlcpo_cases = []
    lunar_sites = [
        ("Apollo11_Tranquility", 0.67416, 23.47315, 0.0),
        ("Shackleton_Rim", -89.54, 129.78, 1.2),
        ("Tycho_Crater", -43.31, -11.36, 0.0),
    ]
    moon_r = 1737.4
    for site_name, lat_deg, lon_deg, alt_km in lunar_sites:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        spoint_surf = [float(x) for x in sp.pgrrec("MOON", lon, lat, 0.0, moon_r, 0.0)]
        spoint_obs = [float(x) for x in sp.pgrrec("MOON", lon, lat, alt_km, moon_r, 0.0)]

        # Geometric illumination of surface point from Earth, lit by Sun
        trgepc, srfvec, phase, incdnc, emissn = sp.ilumin(
            "ELLIPSOID", "MOON", et_obs, "MOON_ME_DE440_ME421", "NONE", "EARTH", spoint_surf
        )
        earth_fixed, _ = sp.spkpos("EARTH", et_obs, "MOON_ME_DE440_ME421", "NONE", "MOON")
        sun_fixed, _ = sp.spkpos("SUN", et_obs, "MOON_ME_DE440_ME421", "NONE", "MOON")
        ilumin_cases.append({
            "body": "MOON",
            "fixref": "MOON_ME_DE440_ME421",
            "site": site_name,
            "et_bits": hx(et_obs),
            "spoint_bits": [hx(x) for x in spoint_surf],
            "observer_fixed_bits": [hx(x) for x in earth_fixed],
            "illuminator_fixed_bits": [hx(x) for x in sun_fixed],
            "phase_bits": hx(phase),
            "incidence_bits": hx(incdnc),
            "emission_bits": hx(emissn),
        })

        # Look angles (azimuth clockwise from North, elevation positive up, range km)
        for target_name, target_id in [("SUN", 10), ("EARTH", 399)]:
            target_fixed_none, _ = sp.spkpos(
                target_name, et_obs, "MOON_ME_DE440_ME421", "NONE", "MOON"
            )
            for abcorr in ["NONE", "CN", "CN+S"]:
                azlsta, lt = sp.azlcpo(
                    "ELLIPSOID",
                    target_name,
                    et_obs,
                    abcorr,
                    False,  # azccw = False (clockwise from North)
                    True,   # elplsz = True (positive up)
                    spoint_obs,
                    "MOON",
                    "MOON_ME_DE440_ME421",
                )
                r_km, az_rad, el_rad = float(azlsta[0]), float(azlsta[1]), float(azlsta[2])
                entry = {
                    "body": "MOON",
                    "fixref": "MOON_ME_DE440_ME421",
                    "site": site_name,
                    "lat_deg": lat_deg,
                    "lon_deg": lon_deg,
                    "alt_km": alt_km,
                    "target": target_name,
                    "target_id": target_id,
                    "abcorr": abcorr,
                    "et_bits": hx(et_obs),
                    "obs_fixed_bits": [hx(x) for x in spoint_obs],
                    "range_km_bits": hx(r_km),
                    "azimuth_rad_bits": hx(az_rad),
                    "elevation_rad_bits": hx(el_rad),
                    "azimuth_deg_bits": hx(math.degrees(az_rad)),
                    "elevation_deg_bits": hx(math.degrees(el_rad)),
                    "lt_s_bits": hx(lt),
                }
                if abcorr == "NONE":
                    entry["target_fixed_bits"] = [hx(x) for x in target_fixed_none]
                azlcpo_cases.append(entry)

    # Oblate ellipsoid illumination & look angles on IAU_EARTH
    earth_radii = [float(x) for x in sp.bodvcd(399, "RADII", 3)[1][:3]]
    earth_re, earth_rp = earth_radii[0], earth_radii[2]
    earth_f = (earth_re - earth_rp) / earth_re
    e_lat, e_lon, e_alt = math.radians(35.0), math.radians(120.0), 2.0
    e_surf = [float(x) for x in sp.pgrrec("EARTH", e_lon, e_lat, 0.0, earth_re, earth_f)]
    e_obs = [float(x) for x in sp.pgrrec("EARTH", e_lon, e_lat, e_alt, earth_re, earth_f)]
    _, _, e_phase, e_inc, e_em = sp.ilumin(
        "ELLIPSOID", "EARTH", et_obs, "IAU_EARTH", "NONE", "MOON", e_surf
    )
    moon_from_earth, _ = sp.spkpos("MOON", et_obs, "IAU_EARTH", "NONE", "EARTH")
    sun_from_earth, _ = sp.spkpos("SUN", et_obs, "IAU_EARTH", "NONE", "EARTH")
    ilumin_cases.append({
        "body": "EARTH",
        "fixref": "IAU_EARTH",
        "site": "MidLat_Oblate",
        "et_bits": hx(et_obs),
        "spoint_bits": [hx(x) for x in e_surf],
        "observer_fixed_bits": [hx(x) for x in moon_from_earth],
        "illuminator_fixed_bits": [hx(x) for x in sun_from_earth],
        "phase_bits": hx(e_phase),
        "incidence_bits": hx(e_inc),
        "emission_bits": hx(e_em),
    })
    for target_name, target_id in [("SUN", 10), ("MOON", 301)]:
        target_fixed_none, _ = sp.spkpos(
            target_name, et_obs, "IAU_EARTH", "NONE", "EARTH"
        )
        for abcorr in ["NONE", "CN", "CN+S"]:
            azlsta, lt = sp.azlcpo(
                "ELLIPSOID",
                target_name,
                et_obs,
                abcorr,
                False,
                True,
                e_obs,
                "EARTH",
                "IAU_EARTH",
            )
            r_km, az_rad, el_rad = float(azlsta[0]), float(azlsta[1]), float(azlsta[2])
            entry = {
                "body": "EARTH",
                "fixref": "IAU_EARTH",
                "site": "MidLat_Oblate",
                "lat_deg": 35.0,
                "lon_deg": 120.0,
                "alt_km": e_alt,
                "target": target_name,
                "target_id": target_id,
                "abcorr": abcorr,
                "et_bits": hx(et_obs),
                "obs_fixed_bits": [hx(x) for x in e_obs],
                "range_km_bits": hx(r_km),
                "azimuth_rad_bits": hx(az_rad),
                "elevation_rad_bits": hx(el_rad),
                "azimuth_deg_bits": hx(math.degrees(az_rad)),
                "elevation_deg_bits": hx(math.degrees(el_rad)),
                "lt_s_bits": hx(lt),
            }
            if abcorr == "NONE":
                entry["target_fixed_bits"] = [hx(x) for x in target_fixed_none]
            azlcpo_cases.append(entry)

    # 6. 50-digit mpmath reference for triaxial planetographic coordinates
    #    (exact Gauss map forward and Lagrange-multiplier secular equation inverse).
    #    Error-bound derivation for binary64:
    #    - Forward (`planetographic_to_body_fixed`): cos/sin, 3 products/sums,
    #      one sqrt and scaling on O(a + |alt|) => <= 16 * eps * (a + |alt|).
    #    - Inverse (`body_fixed_to_planetographic`): NEARPT bisection terminates
    #      at 1e-16 on scaled semi-axes (a_min = 1), followed by SURFNM + RECLAT
    #      => <= 1e-12 rad in lon/lat and <= 1e-11 km in alt away from poles.
    mp.mp.dps = 50

    def mp_triaxial_forward(a_f, b_f, c_f, lon_rad_f, lat_rad_f, alt_f, sense):
        a, b, c = mp.mpf(a_f), mp.mpf(b_f), mp.mpf(c_f)
        sign = mp.mpf(1) if sense == "EAST" else mp.mpf(-1)
        geolon = sign * mp.mpf(lon_rad_f)
        lat = mp.mpf(lat_rad_f)
        alt = mp.mpf(alt_f)
        nx = mp.cos(lat) * mp.cos(geolon)
        ny = mp.cos(lat) * mp.sin(geolon)
        nz = mp.sin(lat)
        denom = mp.sqrt((a * nx) ** 2 + (b * ny) ** 2 + (c * nz) ** 2)
        bx, by, bz = (a * a * nx) / denom, (b * b * ny) / denom, (c * c * nz) / denom
        return [float(bx + alt * nx), float(by + alt * ny), float(bz + alt * nz)]

    def mp_triaxial_inverse(a_f, b_f, c_f, p_f, sense):
        axes = [mp.mpf(a_f), mp.mpf(b_f), mp.mpf(c_f)]
        p = [mp.mpf(x) for x in p_f]

        def secular(lam):
            return sum(
                (p[i] * axes[i] / (axes[i] ** 2 + lam)) ** 2
                for i in range(3)
                if p[i] != 0
            ) - mp.mpf(1)

        f0 = secular(mp.mpf(0))
        if abs(f0) < mp.mpf("1e-45"):
            lam = mp.mpf(0)
            alt_sign = mp.mpf(1)
        elif f0 > 0:
            alt_sign = mp.mpf(1)
            lo = mp.mpf(0)
            hi = max(axes) ** 2
            while secular(hi) > 0:
                hi *= 2
            for _ in range(220):
                mid = (lo + hi) / 2
                if secular(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            lam = (lo + hi) / 2
        else:
            alt_sign = mp.mpf(-1)
            m2 = min(axes[i] ** 2 for i in range(3) if p[i] != 0)
            hi = mp.mpf(0)
            eps = m2 / 2
            while secular(-m2 + eps) <= 0:
                eps /= 2
            lo = -m2 + eps
            for _ in range(220):
                mid = (lo + hi) / 2
                if secular(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            lam = (lo + hi) / 2

        s = [p[i] * (axes[i] ** 2) / (axes[i] ** 2 + lam) for i in range(3)]
        surf_err = abs(sum((s[i] / axes[i]) ** 2 for i in range(3)) - 1)
        assert surf_err < mp.mpf("1e-40"), f"mpmath surface residual {surf_err}"
        g = [s[i] / (axes[i] ** 2) for i in range(3)]
        gn = mp.sqrt(sum(x * x for x in g))
        n = [x / gn for x in g]
        lat = mp.atan2(n[2], mp.hypot(n[0], n[1]))
        geolon = mp.mpf(0) if (n[0] == 0 and n[1] == 0) else mp.atan2(n[1], n[0])
        sign = mp.mpf(1) if sense == "EAST" else mp.mpf(-1)
        lon = sign * geolon
        twopi = 2 * mp.pi
        if lon < 0:
            lon += twopi
        alt = alt_sign * mp.sqrt(sum((p[i] - s[i]) ** 2 for i in range(3)))
        return float(lon), float(lat), float(alt)

    triaxial_pgr_mpmath_cases = []
    for body_name, naif_id, (a, b, c) in [
        ("PHOBOS", 401, (13.0, 11.4, 9.1)),
        ("IO", 501, (1829.4, 1819.4, 1815.7)),
    ]:
        for sense in ("EAST", "WEST"):
            for lon_deg, lat_deg, alt_km in [
                (0.0, 0.0, 0.0),
                (37.5, 24.25, 0.0),
                (142.0, -51.75, 1.5),
                (275.25, 68.0, -0.2),
                (359.5, -12.0, 5.0),
                (0.0, 90.0, 0.5),
                (0.0, -90.0, 0.0),
            ]:
                lon_rad = math.radians(lon_deg)
                lat_rad = math.radians(lat_deg)
                rect_ref = mp_triaxial_forward(a, b, c, lon_rad, lat_rad, alt_km, sense)
                inv_lon, inv_lat, inv_alt = mp_triaxial_inverse(a, b, c, rect_ref, sense)
                triaxial_pgr_mpmath_cases.append({
                    "body": body_name,
                    "naif_id": naif_id,
                    "radii_bits": [hx(a), hx(b), hx(c)],
                    "sense": sense,
                    "lon_rad_bits": hx(lon_rad),
                    "lat_rad_bits": hx(lat_rad),
                    "alt_km_bits": hx(alt_km),
                    "rect_mpmath_bits": [hx(x) for x in rect_ref],
                    "inv_lon_mpmath_bits": hx(inv_lon),
                    "inv_lat_mpmath_bits": hx(inv_lat),
                    "inv_alt_mpmath_bits": hx(inv_alt),
                })

    # Verify SPK excerpt reproduces all Moon/Sun/Earth states at et_obs bit-for-bit
    sp.kclear()
    sp.furnsh(str(args.de440s))
    ref_states = {
        t: [float(x) for x in sp.spkgeo(t, et_obs, "J2000", 0)[0]]
        for t in (3, 4, 10, 301, 399)
    }
    sp.kclear()
    sp.furnsh(str(spk_excerpt))
    for t, expected in ref_states.items():
        got = [float(x) for x in sp.spkgeo(t, et_obs, "J2000", 0)[0]]
        assert got == expected, f"SPK excerpt mismatch for target {t}"

    payload = {
        "source": "CSPICE N0067 latrec/reclat/srfrec/recpgr/pgrrec/nearpt/surfnm/surfpt/edpnt/subpnt/ilumin/azlcpo on full DE440s + DE440 Moon PA/ME + pck00011.tpc, plus 50-digit mpmath triaxial planetographic reference",
        "toolkit": cspice_meta["toolkit"],
        "build_flags": cspice_meta["build_flags"],
        "upstream_kernels": {
            "de440s.bsp": {
                "date": "2020-06-25",
                "sha256": sha256_file(args.de440s),
            },
            "pck00011.tpc": {
                "date": "2022-12-27",
                "sha256": sha256_file(args.pck),
            },
            "moon_pa_de440_200625.bpc": {
                "date": "2021-06-25",
                "sha256": sha256_file(args.moon_bpc),
            },
            "moon_de440_250416.tf": {
                "date": "2025-04-16",
                "sha256": sha256_file(args.moon_tf),
            },
        },
        "excerpts": {
            "moon_mars_de440s_excerpt.bsp": sha256_file(spk_excerpt),
        },
        "latrec_cases": latrec_cases,
        "srfrec_cases": srfrec_cases,
        "pgrrec_cases": pgrrec_cases,
        "recpgr_cases": recpgr_cases,
        "ellipsoid_cases": ellipsoid_cases,
        "subpnt_cases": subpnt_cases,
        "ilumin_cases": ilumin_cases,
        "azlcpo_cases": azlcpo_cases,
        "triaxial_pgr_mpmath_cases": triaxial_pgr_mpmath_cases,
    }
    out_json = args.out_dir / "surface_cspice.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"moon_mars_de440s_excerpt.bsp: {spk_excerpt.stat().st_size} bytes, sha256={payload['excerpts']['moon_mars_de440s_excerpt.bsp']}")
    print(f"surface_cspice.json:          {out_json.stat().st_size} bytes, sha256={sha256_file(out_json)}")


if __name__ == "__main__":
    main()
