#!/usr/bin/env python3
"""Generate specification-defined RTCM 10403.3 SSR and IGS SSR v1.00 frames.

Packs RTCM 3 CRC-24Q frames directly from the published bit-field tables:
  - RTCM Standard 10403.3 (SSR messages 1057-1068, 1240-1270, VTEC 1264)
  - IGS State Space Representation (SSR) Format Version 1.00 (2020-10-05),
    §8.2 Tables 19-21 pp. 40-41 (4076 subtype 126 SBAS phase bias) and
    §8.4.1 Tables 24-27 pp. 42-43 (4076 subtype 201 VTEC).

Outputs (when given --out-dir <dir>):
  - <dir>/families/spec_encoded_ssr.rtcm3
  - <dir>/families/spec_encoded_ssr.spec.json
  - <dir>/igs_ssr_im201_spec.rtcm3
  - <dir>/igs_ssr_sbas_pbias_126_spec.rtcm3
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any


class BitWriter:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def u(self, value: int, width: int) -> None:
        assert 0 <= value < (1 << width), f"unsigned {value} out of {width}-bit range"
        for shift in range(width - 1, -1, -1):
            self.bits.append((value >> shift) & 1)

    def i(self, value: int, width: int) -> None:
        lo = -(1 << (width - 1))
        hi = (1 << (width - 1)) - 1
        assert lo <= value <= hi, f"signed {value} out of {width}-bit range"
        raw = value & ((1 << width) - 1)
        self.u(raw, width)

    def to_bytes(self) -> bytes:
        pad = (-len(self.bits)) % 8
        bits = self.bits + [0] * pad
        out = bytearray()
        for idx in range(0, len(bits), 8):
            byte = 0
            for b in bits[idx : idx + 8]:
                byte = (byte << 1) | b
            out.append(byte)
        return bytes(out)


def crc24q(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
    return crc & 0xFFFFFF


def frame_rtcm(body: bytes) -> bytes:
    assert len(body) <= 1023
    header = bytes([0xD3, (len(body) >> 8) & 0x03, len(body) & 0xFF])
    payload = header + body
    crc = crc24q(payload)
    return payload + bytes([(crc >> 16) & 0xFF, (crc >> 8) & 0xFF, crc & 0xFF])


# RTCM 10403.3 native SSR message numbers:
# (message_number, system, kind, epoch_bits, sat_bits, iode_bits, has_iod_crc)
NATIVE_SSR_TABLE: list[tuple[int, str, str, int, int, int, bool]] = [
    # GPS
    (1057, "GPS", "Orbit", 20, 6, 8, False),
    (1058, "GPS", "Clock", 20, 6, 8, False),
    (1059, "GPS", "CodeBias", 20, 6, 8, False),
    (1060, "GPS", "CombinedOrbitClock", 20, 6, 8, False),
    (1061, "GPS", "Ura", 20, 6, 8, False),
    (1062, "GPS", "HighRateClock", 20, 6, 8, False),
    (1265, "GPS", "PhaseBias", 20, 6, 8, False),
    # GLONASS
    (1063, "GLONASS", "Orbit", 17, 5, 8, False),
    (1064, "GLONASS", "Clock", 17, 5, 8, False),
    (1065, "GLONASS", "CodeBias", 17, 5, 8, False),
    (1066, "GLONASS", "CombinedOrbitClock", 17, 5, 8, False),
    (1067, "GLONASS", "Ura", 17, 5, 8, False),
    (1068, "GLONASS", "HighRateClock", 17, 5, 8, False),
    (1266, "GLONASS", "PhaseBias", 17, 5, 8, False),
    # Galileo
    (1240, "Galileo", "Orbit", 20, 6, 10, False),
    (1241, "Galileo", "Clock", 20, 6, 10, False),
    (1242, "Galileo", "CodeBias", 20, 6, 10, False),
    (1243, "Galileo", "CombinedOrbitClock", 20, 6, 10, False),
    (1244, "Galileo", "Ura", 20, 6, 10, False),
    (1245, "Galileo", "HighRateClock", 20, 6, 10, False),
    (1267, "Galileo", "PhaseBias", 20, 6, 10, False),
    # QZSS (RTCM 10403.3: 6-bit DF387 satellite count, 4-bit DF430 satellite ID)
    (1246, "QZSS", "Orbit", 20, 4, 8, False),
    (1247, "QZSS", "Clock", 20, 4, 8, False),
    (1248, "QZSS", "CodeBias", 20, 4, 8, False),
    (1249, "QZSS", "CombinedOrbitClock", 20, 4, 8, False),
    (1250, "QZSS", "Ura", 20, 4, 8, False),
    (1251, "QZSS", "HighRateClock", 20, 4, 8, False),
    (1268, "QZSS", "PhaseBias", 20, 4, 8, False),
    # SBAS (DF468 9-bit t0 modulo + DF469 24-bit IOD CRC)
    (1252, "SBAS", "Orbit", 20, 6, 9, True),
    (1253, "SBAS", "Clock", 20, 6, 9, True),
    (1254, "SBAS", "CodeBias", 20, 6, 9, True),
    (1255, "SBAS", "CombinedOrbitClock", 20, 6, 9, True),
    (1256, "SBAS", "Ura", 20, 6, 9, True),
    (1257, "SBAS", "HighRateClock", 20, 6, 9, True),
    (1269, "SBAS", "PhaseBias", 20, 6, 9, True),
    # BeiDou (18-bit DF470/IOD)
    (1258, "BeiDou", "Orbit", 20, 6, 18, False),
    (1259, "BeiDou", "Clock", 20, 6, 18, False),
    (1260, "BeiDou", "CodeBias", 20, 6, 18, False),
    (1261, "BeiDou", "CombinedOrbitClock", 20, 6, 18, False),
    (1262, "BeiDou", "Ura", 20, 6, 18, False),
    (1263, "BeiDou", "HighRateClock", 20, 6, 18, False),
    (1270, "BeiDou", "PhaseBias", 20, 6, 18, False),
]

SYSTEM_SATS: dict[str, list[int]] = {
    "GPS": [1, 14, 32],
    "GLONASS": [1, 12, 24],
    "Galileo": [2, 19, 36],
    "QZSS": [1, 3, 7],
    "SBAS": [2, 13, 18],
    "BeiDou": [1, 19, 37],
}

# Valid RTCM SSR signal IDs per system (matching RTKLIB decode_ssr3).
SYSTEM_CODE_SIGNALS: dict[str, list[int]] = {
    "GPS": [0, 2, 11],
    "GLONASS": [0, 2],
    "Galileo": [0, 5, 8],
    "QZSS": [0, 3],
    "SBAS": [0, 1],
    "BeiDou": [0, 3],
}


def pack_native_ssr(
    msg_num: int,
    system: str,
    kind: str,
    epoch_bits: int,
    sat_bits: int,
    iode_bits: int,
    has_iod_crc: bool,
    idx: int,
) -> tuple[bytes, dict[str, Any]]:
    w = BitWriter()
    w.u(msg_num, 12)
    epoch = (223_638 + idx * 5) if epoch_bits == 20 else (61_200 + idx * 5)
    udi = (idx % 6) + 1
    mmi = (idx % 2) == 0
    datum = (idx % 3 == 0) if kind in ("Orbit", "CombinedOrbitClock") else None
    iod_ssr = (idx % 15) + 1
    prov_id = 0x0100 + idx
    sol_id = idx % 16
    disp_cons = (idx % 2 == 1) if kind == "PhaseBias" else None
    mw_cons = (idx % 2 == 0) if kind == "PhaseBias" else None
    sats = SYSTEM_SATS[system]

    w.u(epoch, epoch_bits)
    w.u(udi, 4)
    w.u(1 if mmi else 0, 1)
    if datum is not None:
        w.u(1 if datum else 0, 1)
    w.u(iod_ssr, 4)
    w.u(prov_id, 16)
    w.u(sol_id, 4)
    if kind == "PhaseBias":
        w.u(1 if disp_cons else 0, 1)
        w.u(1 if mw_cons else 0, 1)
    w.u(len(sats), 6)

    records: list[dict[str, Any]] = []
    for k, sat_id in enumerate(sats):
        sign = -1 if (k % 2 == 1) else 1
        if kind in ("Orbit", "CombinedOrbitClock"):
            iode = (42 + idx * 3 + k * 7) & ((1 << iode_bits) - 1)
            iod_crc = ((0x123456 + k * 0x1111) & 0xFFFFFF) if has_iod_crc else None
            dr = sign * (12_345 + k * 101 + idx * 17)
            da = -sign * (6_789 + k * 73 + idx * 11)
            dc = sign * (4_321 + k * 59 + idx * 7)
            ddr = -sign * (321 + k * 13)
            dda = sign * (210 + k * 9)
            ddc = -sign * (123 + k * 5)
            w.u(sat_id, sat_bits)
            w.u(iode, iode_bits)
            if iod_crc is not None:
                w.u(iod_crc, 24)
            w.i(dr, 22)
            w.i(da, 20)
            w.i(dc, 20)
            w.i(ddr, 21)
            w.i(dda, 19)
            w.i(ddc, 19)
            rec: dict[str, Any] = {
                "satellite_id": sat_id,
                "iode": iode,
                "iod_crc": iod_crc,
                "delta_radial": dr,
                "delta_along": da,
                "delta_cross": dc,
                "dot_delta_radial": ddr,
                "dot_delta_along": dda,
                "dot_delta_cross": ddc,
            }
            if kind == "CombinedOrbitClock":
                c0 = sign * (54_321 + k * 211 + idx * 19)
                c1 = -sign * (1_234 + k * 37)
                c2 = sign * (56 + k * 7)
                w.i(c0, 22)
                w.i(c1, 21)
                w.i(c2, 27)
                rec.update({"c0": c0, "c1": c1, "c2": c2})
            records.append(rec)
        elif kind == "Clock":
            c0 = sign * (65_432 + k * 193 + idx * 23)
            c1 = -sign * (2_345 + k * 41)
            c2 = sign * (89 + k * 11)
            w.u(sat_id, sat_bits)
            w.i(c0, 22)
            w.i(c1, 21)
            w.i(c2, 27)
            records.append({"satellite_id": sat_id, "c0": c0, "c1": c1, "c2": c2})
        elif kind == "HighRateClock":
            c0 = sign * (12_345 + k * 97 + idx * 13)
            w.u(sat_id, sat_bits)
            w.i(c0, 22)
            records.append({"satellite_id": sat_id, "c0": c0})
        elif kind == "Ura":
            ura = (idx + k * 7) & 0x3F
            w.u(sat_id, sat_bits)
            w.u(ura, 6)
            records.append({"satellite_id": sat_id, "ura": ura})
        elif kind == "CodeBias":
            sigs = SYSTEM_CODE_SIGNALS[system]
            w.u(sat_id, sat_bits)
            w.u(len(sigs), 5)
            biases = []
            for j, sid in enumerate(sigs):
                b = (1 if (j + k) % 2 == 0 else -1) * (150 + j * 45 + k * 21)
                w.u(sid, 5)
                w.i(b, 14)
                biases.append([sid, b])
            records.append({"satellite_id": sat_id, "biases": biases})
        elif kind == "PhaseBias":
            sigs = SYSTEM_CODE_SIGNALS[system]
            yaw = (90 + k * 47 + idx * 3) & 0x1FF
            yaw_rate = (-1 if k % 2 else 1) * (12 + k * 5)
            w.u(sat_id, sat_bits)
            w.u(len(sigs), 5)
            w.u(yaw, 9)
            w.i(yaw_rate, 8)
            biases = []
            for j, sid in enumerate(sigs):
                ii = (j + k) & 1
                wl = (j + k) & 3
                disc = (idx + j + k) & 0xF
                pb = (1 if (j + k) % 2 == 0 else -1) * (10_000 + j * 1_234 + k * 567)
                w.u(sid, 5)
                w.u(ii, 1)
                w.u(wl, 2)
                w.u(disc, 4)
                w.i(pb, 20)
                biases.append({
                    "signal_id": sid,
                    "integer_indicator": ii,
                    "wide_lane_integer_indicator": wl,
                    "discontinuity_counter": disc,
                    "bias": pb,
                })
            records.append({
                "satellite_id": sat_id,
                "yaw_angle": yaw,
                "yaw_rate": yaw_rate,
                "biases": biases,
            })

    meta = {
        "message_number": msg_num,
        "system": system,
        "kind": kind,
        "epoch_time_s": epoch,
        "update_interval": udi,
        "multiple_message": mmi,
        "satellite_reference_datum": datum,
        "iod_ssr": iod_ssr,
        "provider_id": prov_id,
        "solution_id": sol_id,
        "dispersive_bias_consistency": disp_cons,
        "mw_consistency": mw_cons,
        "records": records,
    }
    return frame_rtcm(w.to_bytes()), meta


def pack_vtec(
    msg_num: int,
    igs_version: int | None,
    epoch_time_s: int,
    udi: int,
    mmi: bool,
    iod_ssr: int,
    provider_id: int,
    solution_id: int,
    quality: int,
    layers: list[dict[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    w = BitWriter()
    w.u(msg_num, 12)
    if igs_version is not None:
        w.u(igs_version, 3)
        w.u(201, 8)
    w.u(epoch_time_s, 20)
    w.u(udi, 4)
    w.u(1 if mmi else 0, 1)
    w.u(iod_ssr, 4)
    w.u(provider_id, 16)
    w.u(solution_id, 4)
    w.u(quality, 9)
    w.u(len(layers) - 1, 2)
    for layer in layers:
        w.u(layer["height"], 8)
        w.u(layer["degree"] - 1, 4)
        w.u(layer["order"] - 1, 4)
        for c in layer["cosine"]:
            w.i(c, 16)
        for s in layer["sine"]:
            w.i(s, 16)
    meta = {
        "message_number": msg_num,
        "igs_ssr_version": igs_version,
        "epoch_time_s": epoch_time_s,
        "update_interval": udi,
        "multiple_message": mmi,
        "iod_ssr": iod_ssr,
        "provider_id": provider_id,
        "solution_id": solution_id,
        "quality_indicator": quality,
        "layers": layers,
    }
    return frame_rtcm(w.to_bytes()), meta


def pack_igs_sbas_pbias_126(
    igs_version: int,
    epoch_time_s: int,
    udi: int,
    mmi: bool,
    iod_ssr: int,
    provider_id: int,
    solution_id: int,
    disp_cons: bool,
    mw_cons: bool,
    records: list[dict[str, Any]],
) -> bytes:
    """Pack an IGS SSR 4076 subtype 126 (SBAS phase bias, IGM06) frame per
    IGS SSR Format Version 1.00 §8.2 Tables 19-21 (pp. 40-41) and §7.1 Table 7
    (pp. 24, 29).
    """
    w = BitWriter()
    w.u(4076, 12)
    w.u(igs_version, 3)
    w.u(126, 8)
    w.u(epoch_time_s, 20)
    w.u(udi, 4)
    w.u(1 if mmi else 0, 1)
    w.u(iod_ssr, 4)
    w.u(provider_id, 16)
    w.u(solution_id, 4)
    w.u(1 if disp_cons else 0, 1)
    w.u(1 if mw_cons else 0, 1)
    w.u(len(records), 6)
    for rec in records:
        w.u(rec["satellite_id"], 6)
        w.u(len(rec["biases"]), 5)
        w.u(rec["yaw_angle"], 9)
        w.i(rec["yaw_rate"], 8)
        for sig in rec["biases"]:
            w.u(sig["signal_id"], 5)
            w.u(sig["integer_indicator"], 1)
            w.u(sig["wide_lane_integer_indicator"], 2)
            w.u(sig["discontinuity_counter"], 4)
            w.i(sig["bias"], 20)
    return frame_rtcm(w.to_bytes())


def sample_vtec_layer(height: int, degree: int, order: int, seed: int) -> dict[str, Any]:
    cosine = []
    sine = []
    idx = 0
    for m in range(order + 1):
        for n in range(m, degree + 1):
            val = 4000 if (n == 0 and m == 0) else (((seed * 37 + n * 19 + m * 11 + idx * 7) % 1001) - 500)
            cosine.append(val)
            idx += 1
    for m in range(1, order + 1):
        for n in range(m, degree + 1):
            val = ((seed * 29 + n * 23 - m * 13 + idx * 5) % 801) - 400
            sine.append(val)
            idx += 1
    return {
        "height": height,
        "degree": degree,
        "order": order,
        "cosine": cosine,
        "sine": sine,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/rtcm",
    )
    args = parser.parse_args()
    out_dir: pathlib.Path = args.out_dir
    fam_dir = out_dir / "families"
    fam_dir.mkdir(parents=True, exist_ok=True)

    ssr_frames = bytearray()
    ssr_spec: list[dict[str, Any]] = []

    for idx, row in enumerate(NATIVE_SSR_TABLE):
        offset = len(ssr_frames)
        frame, meta = pack_native_ssr(*row, idx)
        meta["offset"] = offset
        ssr_frames.extend(frame)
        ssr_spec.append(meta)

    # Append RTCM 1264 VTEC frame to the native RTCM SSR stream as well.
    offset = len(ssr_frames)
    vtec_1264_layers = [
        sample_vtec_layer(45, 4, 3, 1),
        sample_vtec_layer(65, 2, 2, 2),
    ]
    frame_1264, meta_1264 = pack_vtec(
        1264, None, 223_800, 3, False, 5, 256, 2, 123, vtec_1264_layers
    )
    meta_1264["offset"] = offset
    meta_1264["kind"] = "Vtec"
    ssr_frames.extend(frame_1264)
    ssr_spec.append(meta_1264)

    (fam_dir / "spec_encoded_ssr.rtcm3").write_bytes(bytes(ssr_frames))
    (fam_dir / "spec_encoded_ssr.spec.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "specification": "RTCM Standard 10403.3 (SSR messages 1057-1068, 1240-1270, VTEC 1264)",
                    "generator": "fixtures-generators/generate_rtcm_ssr_spec_frames.py",
                },
                "frames": ssr_spec,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Also write IGS SSR 4076 subtype 201 VTEC frames (for Orekit 13.1.10 cross-check).
    im201_frames = bytearray()
    im201_cases = [
        (50_400, 0, False, 1, 100, 1, 0, [sample_vtec_layer(45, 1, 1, 10)]),
        (223_638, 2, True, 7, 256, 3, 45, [sample_vtec_layer(35, 4, 4, 11), sample_vtec_layer(55, 3, 2, 12)]),
        (
            604_799,
            15,
            False,
            15,
            65535,
            15,
            511,
            [
                sample_vtec_layer(20, 6, 4, 13),
                sample_vtec_layer(45, 8, 8, 14),
                sample_vtec_layer(70, 3, 1, 15),
                sample_vtec_layer(100, 2, 2, 16),
            ],
        ),
        (86_400, 5, False, 4, 1024, 2, 200, [sample_vtec_layer(45, 16, 16, 17)]),
    ]
    for epoch, udi, mmi, iod, prov, sol, qual, layers in im201_cases:
        frame, _ = pack_vtec(4076, 1, epoch, udi, mmi, iod, prov, sol, qual, layers)
        im201_frames.extend(frame)

    (out_dir / "igs_ssr_im201_spec.rtcm3").write_bytes(bytes(im201_frames))

    # Write populated IGS SSR 4076 subtype 126 (SBAS phase bias) frames
    # per IGS SSR v1.00 §8.2 Tables 19-21 (pp. 40-41) and §7.1 Table 7 (pp. 24, 29)
    # for bit-for-bit verification against Orekit 13.1.10.
    sbas126_frames = bytearray()
    sbas126_cases = [
        (
            223_638,
            3,
            True,
            9,
            0x0246,
            5,
            True,
            False,
            [
                {
                    "satellite_id": 1,  # SBAS PRN 120
                    "yaw_angle": 128,
                    "yaw_rate": 25,
                    "biases": [
                        {
                            "signal_id": 0,  # L1 C/A
                            "integer_indicator": 1,
                            "wide_lane_integer_indicator": 2,
                            "discontinuity_counter": 7,
                            "bias": 123_456,
                        },
                        {
                            "signal_id": 1,  # L5 I
                            "integer_indicator": 0,
                            "wide_lane_integer_indicator": 3,
                            "discontinuity_counter": 15,
                            "bias": -234_567,
                        },
                        {
                            "signal_id": 2,  # L5 Q
                            "integer_indicator": 1,
                            "wide_lane_integer_indicator": 1,
                            "discontinuity_counter": 0,
                            "bias": 0,
                        },
                    ],
                },
                {
                    "satellite_id": 13,  # SBAS PRN 132
                    "yaw_angle": 384,
                    "yaw_rate": -42,
                    "biases": [
                        {
                            "signal_id": 0,
                            "integer_indicator": 0,
                            "wide_lane_integer_indicator": 0,
                            "discontinuity_counter": 4,
                            "bias": -524_287,
                        },
                        {
                            "signal_id": 2,
                            "integer_indicator": 1,
                            "wide_lane_integer_indicator": 2,
                            "discontinuity_counter": 11,
                            "bias": 524_287,
                        },
                    ],
                },
            ],
        ),
        (
            604_799,
            15,
            False,
            15,
            65535,
            15,
            False,
            True,
            [
                {
                    "satellite_id": 2,  # SBAS PRN 121
                    "yaw_angle": 0,
                    "yaw_rate": -127,
                    "biases": [
                        {
                            "signal_id": 1,
                            "integer_indicator": 1,
                            "wide_lane_integer_indicator": 3,
                            "discontinuity_counter": 9,
                            "bias": -1,
                        },
                    ],
                },
                {
                    "satellite_id": 39,  # SBAS PRN 158
                    "yaw_angle": 511,
                    "yaw_rate": 127,
                    "biases": [
                        {
                            "signal_id": 0,
                            "integer_indicator": 0,
                            "wide_lane_integer_indicator": 1,
                            "discontinuity_counter": 14,
                            "bias": 42_000,
                        },
                    ],
                },
            ],
        ),
        (
            86_400,
            0,
            False,
            0,
            1,
            0,
            True,
            True,
            [],
        ),
    ]
    for epoch, udi, mmi, iod, prov, sol, dc, mw, recs in sbas126_cases:
        sbas126_frames.extend(
            pack_igs_sbas_pbias_126(1, epoch, udi, mmi, iod, prov, sol, dc, mw, recs)
        )
    (out_dir / "igs_ssr_sbas_pbias_126_spec.rtcm3").write_bytes(bytes(sbas126_frames))

    print(
        f"Wrote {len(ssr_spec)} native SSR frames ({len(ssr_frames)} B), "
        f"{len(im201_cases)} IGS SSR IM201 frames ({len(im201_frames)} B), and "
        f"{len(sbas126_cases)} IGS SSR SBAS 126 frames ({len(sbas126_frames)} B)"
    )


if __name__ == "__main__":
    main()
