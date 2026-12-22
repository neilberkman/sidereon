#!/usr/bin/env python3
"""Generate NeQuick-G Annex C tables, Annex E verification cases, and mpmath oracles.

Source specification:
  European Commission, "European GNSS (Galileo) Open Service: Ionospheric
  Correction Algorithm for Galileo Single Frequency Users", Issue 1.2,
  September 2016.
  URL: https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf
  SHA-256: 15d2270895ba3a770f96916845c9978ef3cdfca5b959221d018d036be334c9b2

Source acknowledgement:
  (c) EU 2011-2026, per European GNSS Service Centre Terms of Use
  (https://www.gsc-europa.eu/terms-of-use#copyright), authorising downloading,
  reproduction and use with source acknowledgement. Document copyright
  (c) European Commission, 2016, subject to Terms of Use and Disclaimers (p. i).

Usage (run on a host with pypdf and mpmath):
  python3 generate_nequick_g_galileo.py --pdf Galileo_Ionospheric_Model.pdf --mode data
  python3 generate_nequick_g_galileo.py --pdf Galileo_Ionospheric_Model.pdf --mode annex-e
  python3 generate_nequick_g_galileo.py --pdf Galileo_Ionospheric_Model.pdf --mode mpmath
  python3 generate_nequick_g_galileo.py --pdf Galileo_Ionospheric_Model.pdf --mode exact
  python3 generate_nequick_g_galileo.py --pdf Galileo_Ionospheric_Model.pdf --mode eval-tec --cases nequick_cases.txt
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import random
import re
import struct
import sys
from fractions import Fraction

EXPECTED_PDF_SHA256 = (
    "15d2270895ba3a770f96916845c9978ef3cdfca5b959221d018d036be334c9b2"
)
SPEC_URL = (
    "https://www.gsc-europa.eu/sites/default/files/sites/all/files/"
    "Galileo_Ionospheric_Model.pdf"
)
GSC_TERMS_URL = "https://www.gsc-europa.eu/terms-of-use#copyright"

# Gauss-Kronrod G7-K15 weights and abscissae (Annex F.2.6.1, p. 65).
GK_WI_STR = [
    "0.022935322010529224963732008058970",
    "0.063092092629978553290700663189204",
    "0.104790010322250183839876322541518",
    "0.140653259715525918745189590510238",
    "0.169004726639267902826583426598550",
    "0.190350578064785409913256402421014",
    "0.204432940075298892414161999234649",
    "0.209482141084727828012999174891714",
    "0.204432940075298892414161999234649",
    "0.190350578064785409913256402421014",
    "0.169004726639267902826583426598550",
    "0.140653259715525918745189590510238",
    "0.104790010322250183839876322541518",
    "0.063092092629978553290700663189204",
    "0.022935322010529224963732008058970",
]
GK_WIG_STR = [
    "0.129484966168869693270611432679082",
    "0.279705391489276667901467771423780",
    "0.381830050505118944950369775488975",
    "0.417959183673469387755102040816327",
    "0.381830050505118944950369775488975",
    "0.279705391489276667901467771423780",
    "0.129484966168869693270611432679082",
]
GK_XI_STR = [
    "-0.991455371120812639206854697526329",
    "-0.949107912342758524526189684047851",
    "-0.864864423359769072789712788640926",
    "-0.741531185599394439863864773280788",
    "-0.586087235467691130294144838258730",
    "-0.405845151377397166906606412076961",
    "-0.207784955007898467600689403773245",
    "0",
    "0.207784955007898467600689403773245",
    "0.405845151377397166906606412076961",
    "0.586087235467691130294144838258730",
    "0.741531185599394439863864773280788",
    "0.864864423359769072789712788640926",
    "0.949107912342758524526189684047851",
    "0.991455371120812639206854697526329",
]


class NoProfile(Exception):
    """The profile equations have no real solution at a point."""


def load_verified_pdf(pdf_path: str):
    from pypdf import PdfReader

    with open(pdf_path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != EXPECTED_PDF_SHA256:
        raise SystemExit(
            f"PDF SHA-256 mismatch: expected {EXPECTED_PDF_SHA256}, got {digest}"
        )
    return PdfReader(pdf_path)


def format_f64_lit(value: float) -> str:
    text = repr(value)
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def f64_hex(value: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def parse_annex_c(reader, number=float):
    """The Annex C tables; `number` reads one printed decimal."""
    modip_raw = reader.attachments["modipNeQG_wrapped.txt"][0]
    modip_sha = hashlib.sha256(modip_raw).hexdigest()
    modip_tokens = modip_raw.decode("ascii").split()
    if len(modip_tokens) != 39 * 39:
        raise ValueError(f"Expected 1521 MODIP values, got {len(modip_tokens)}")
    modip = [
        [number(modip_tokens[r * 39 + c]) for c in range(39)] for r in range(39)
    ]

    ccir_f2 = []
    ccir_fm3 = []
    ccir_shas = []
    for month in range(1, 13):
        name = f"ccir{month + 10}.txt"
        raw = reader.attachments[name][0]
        ccir_shas.append((name, hashlib.sha256(raw).hexdigest()))
        tokens = raw.decode("ascii").split()
        if len(tokens) != 2858:
            raise ValueError(f"{name}: expected 2858 values, got {len(tokens)}")
        idx = 0
        f2 = []
        for _solar in range(2):
            mat = []
            for _j in range(76):
                row = [number(tokens[idx + k]) for k in range(13)]
                idx += 13
                mat.append(row)
            f2.append(mat)
        fm3 = []
        for _solar in range(2):
            mat = []
            for _j in range(49):
                row = [number(tokens[idx + k]) for k in range(9)]
                idx += 9
                mat.append(row)
            fm3.append(mat)
        assert idx == 2858
        ccir_f2.append(f2)
        ccir_fm3.append(fm3)

    return modip, modip_sha, ccir_f2, ccir_fm3, ccir_shas


def emit_data_rs(reader, out) -> None:
    modip, modip_sha, ccir_f2, ccir_fm3, ccir_shas = parse_annex_c(reader)

    out.write(
        "//! Complementary MODIP and CCIR data tables for Galileo NeQuick-G.\n"
        "//!\n"
        "//! Converted from the Annex C embedded text files of:\n"
        "//! European Commission, *European GNSS (Galileo) Open Service: Ionospheric\n"
        "//! Correction Algorithm for Galileo Single Frequency Users*, Issue 1.2,\n"
        "//! September 2016 (Section 2.5.3, p. 8; Annex C, p. 41).\n"
        "//!\n"
        f"//! Document URL: <{SPEC_URL}>\n"
        f"//! Document SHA-256: `{EXPECTED_PDF_SHA256}`\n"
        "//!\n"
        "//! Source acknowledgement: (c) EU 2011-2026, per European GNSS Service\n"
        f"//! Centre Terms of Use (<{GSC_TERMS_URL}>), authorising downloading,\n"
        "//! reproduction and use of all materials and documents published on the\n"
        "//! Website with source acknowledgement. Document copyright\n"
        "//! (c) European Commission, 2016, subject to Terms of Use and Disclaimers\n"
        "//! (p. i). The tables below were converted from the document's text to\n"
        "//! Rust arrays.\n"
        "//!\n"
        "//! Embedded attachment SHA-256 digests:\n"
        f"//! - `modipNeQG_wrapped.txt`: `{modip_sha}`\n"
    )
    for name, sha in ccir_shas:
        out.write(f"//! - `{name}`: `{sha}`\n")
    out.write(
        "//!\n"
        "//! Regenerate with `crates/sidereon-core/fixtures-generators/generate_nequick_g_galileo.py`.\n\n"
        "/// Pre-wrapped modified dip latitude (MODIP) grid `stModip[row][col]` in degrees\n"
        "/// (Galileo Issue 1.2, Section 2.5.3.1 p. 8, Section 2.5.4.2 Eq. 5 p. 9,\n"
        "/// Annex C `modipNeQG_wrapped.txt`, Annex F.2.4.1 pp. 58–59).\n"
        "///\n"
        "/// Rows span -95 to +95 deg in 5-degree steps (row 1 = -90 deg, row 19 = 0 deg,\n"
        "/// row 37 = +90 deg; rows 0 and 38 wrap across the poles shifted by 180 deg in\n"
        "/// longitude). Columns span -190 to +190 deg in 10-degree steps (col 1 = -180 deg,\n"
        "/// col 19 = 0 deg, col 37 = +180 deg; cols 0 and 38 wrap across +-180 deg).\n"
        "#[rustfmt::skip]\n"
        "pub(crate) static MODIP_GRID: [[f64; 39]; 39] = [\n"
    )
    for row in modip:
        out.write("    [\n")
        for start in range(0, 39, 10):
            chunk = ", ".join(format_f64_lit(v) for v in row[start : start + 10])
            out.write(f"        {chunk},\n")
        out.write("    ],\n")
    out.write("];\n\n")

    out.write(
        "/// Monthly CCIR spherical-harmonic coefficients `F2[month-1][solar][j][k]`\n"
        "/// for `foF2` (Galileo Issue 1.2, Section 2.5.3.2 p. 8, Section 2.5.5.3.1\n"
        "/// Eq. 41 p. 12, Annex C `ccir11.txt`..`ccir22.txt`).\n"
        "///\n"
        "/// `solar = 0` is low solar activity (R12 = 0); `solar = 1` is high solar\n"
        "/// activity (R12 = 100).\n"
        "#[rustfmt::skip]\n"
        "pub(crate) static CCIR_F2: [[[[f64; 13]; 76]; 2]; 12] = [\n"
    )
    for m_idx, month_f2 in enumerate(ccir_f2, 1):
        out.write(f"    // Month {m_idx:02d} (ccir{m_idx + 10}.txt)\n    [\n")
        for solar in month_f2:
            out.write("        [\n")
            for row in solar:
                vals = ", ".join(format_f64_lit(v) for v in row)
                out.write(f"            [{vals}],\n")
            out.write("        ],\n")
        out.write("    ],\n")
    out.write("];\n\n")

    out.write(
        "/// Monthly CCIR spherical-harmonic coefficients `Fm3[month-1][solar][j][k]`\n"
        "/// for `M(3000)F2` (Galileo Issue 1.2, Section 2.5.3.2 p. 8, Section 2.5.5.3.1\n"
        "/// Eq. 42 p. 12, Annex C `ccir11.txt`..`ccir22.txt`).\n"
        "///\n"
        "/// `solar = 0` is low solar activity (R12 = 0); `solar = 1` is high solar\n"
        "/// activity (R12 = 100).\n"
        "#[rustfmt::skip]\n"
        "pub(crate) static CCIR_FM3: [[[[f64; 9]; 49]; 2]; 12] = [\n"
    )
    for m_idx, month_fm3 in enumerate(ccir_fm3, 1):
        out.write(f"    // Month {m_idx:02d} (ccir{m_idx + 10}.txt)\n    [\n")
        for solar in month_fm3:
            out.write("        [\n")
            for row in solar:
                vals = ", ".join(format_f64_lit(v) for v in row)
                out.write(f"            [{vals}],\n")
            out.write("        ],\n")
        out.write("    ],\n")
    out.write("];\n")


def emit_annex_e_tsv(reader, out) -> None:
    datasets = [
        ("high", 58, ("236.831641", "-0.39362878", "0.00402826613")),
        ("medium", 59, ("121.129893", "0.351254133", "0.0134635348")),
        ("low", 60, ("2.580271", "0.127628236", "0.0252748384")),
    ]
    out.write(
        "# Galileo Open Service Ionospheric Correction Algorithm, Issue 1.2 (September 2016)\n"
        "# Annex E: Input/Output Verification Data (Sections E.1, E.2, E.3, pp. 49-51)\n"
        f"# Source: {SPEC_URL}\n"
        f"# PDF SHA-256: {EXPECTED_PDF_SHA256}\n"
        f"# Source acknowledgement: (c) EU 2011-2026 (GSC Terms of Use, {GSC_TERMS_URL});\n"
        "# document copyright (c) European Commission, 2016, subject to Terms of Use and Disclaimers (p. i).\n"
        "# Columns: dataset case_index ai0 ai1 ai2 month utc_hours station_lon_deg station_lat_deg station_height_m sat_lon_deg sat_lat_deg sat_height_m stec_tecu\n"
    )
    case_idx = 0
    for label, page_index, coeffs in datasets:
        text = reader.pages[page_index].extract_text()
        count = 0
        for line in text.splitlines():
            fixed = re.sub(r"(\d\.\d)\s+(\d)\b", r"\1\2", line.strip())
            parts = fixed.split()
            if len(parts) == 9 and parts[0] == "4":
                case_idx += 1
                count += 1
                out.write(
                    "\t".join([label, str(case_idx), *coeffs, *parts]) + "\n"
                )
        if count != 36:
            raise ValueError(f"Annex E {label}: expected 36 rows, got {count}")
    if case_idx != 108:
        raise ValueError(f"Annex E: expected 108 rows total, got {case_idx}")


def build_mpmath_evaluator(reader, dps=60):
    """The equations of the specification at `dps` digits. Printed decimals are
    exact decimals, inputs are the doubles they are."""
    import mpmath as mp

    mp.mp.dps = dps
    modip_grid, _, ccir_f2, ccir_fm3, _ = parse_annex_c(reader, mp.mpf)

    DR = mp.pi / mp.mpf(180)
    RD = mp.mpf(180) / mp.pi
    RE = mp.mpf("6371.2")
    CHI0 = mp.mpf("86.23292796211615")
    WI = [mp.mpf(s) for s in GK_WI_STR]
    WIG = [mp.mpf(s) for s in GK_WIG_STR]
    XI = [mp.mpf(s) for s in GK_XI_STR]

    def normalize_lon(lon_deg):
        w = mp.fmod(lon_deg, 360)
        if w >= 180:
            w -= 360
        elif w < -180:
            w += 360
        return mp.mpf(0) if w == 0 else w

    def clip_exp(x):
        if x > 80:
            return mp.mpf("5.5406e34")
        if x < -80:
            return mp.mpf("1.8049e-35")
        return mp.exp(x)

    def join(f1, f2, alpha, x):
        ee = clip_exp(alpha * x)
        return (f1 * ee + f2) / (ee + 1)

    def epst(x, y, z, w):
        ee = clip_exp((w - y) / z)
        return x * ee / ((1 + ee) ** 2)

    def interp_zx(z1, z2, z3, z4, x):
        if abs(2 * x) < mp.mpf("1e-10"):
            return z2
        d = 2 * x - 1
        g1 = z3 + z2
        g2 = z3 - z2
        g3 = z4 + z1
        g4 = (z4 - z1) / 3
        a0 = 9 * g1 - g3
        a1 = 9 * g2 - g4
        a2 = g3 - g1
        a3 = g4 - g2
        return (((a3 * d + a2) * d + a1) * d + a0) / 16

    def compute_modip(lat_deg, lon_deg):
        if lat_deg <= -90:
            return mp.mpf(-90)
        if lat_deg >= 90:
            return mp.mpf(90)
        w = normalize_lon(lon_deg) + 180
        lng1 = w / 10
        j0 = int(mp.floor(lng1))
        if j0 >= 36:
            j0 = 0
            lng1 = mp.mpf(0)
        dj = lng1 - j0
        lat1 = (lat_deg + 90) / 5 + 1
        i0 = int(mp.floor(lat1 - mp.mpf("1e-6")))
        i0 = max(1, min(36, i0))
        di = lat1 - i0
        z = [
            interp_zx(
                modip_grid[i0 - 1][j0 + k],
                modip_grid[i0][j0 + k],
                modip_grid[i0 + 1][j0 + k],
                modip_grid[i0 + 2][j0 + k],
                di,
            )
            for k in range(4)
        ]
        return interp_zx(z[0], z[1], z[2], z[3], dj)

    def compute_az(ai0, ai1, ai2, mu):
        if ai0 == 0 and ai1 == 0 and ai2 == 0:
            return mp.mpf("63.7")
        az = ai0 + ai1 * mu + ai2 * mu * mu
        return max(mp.mpf(0), min(mp.mpf(400), az))

    def exact_az_f64(ai0: float, ai1: float, ai2: float, mu: float) -> float:
        if ai0 == 0.0 and ai1 == 0.0 and ai2 == 0.0:
            return 63.7
        val = (
            Fraction(ai0)
            + Fraction(ai1) * Fraction(mu)
            + Fraction(ai2) * (Fraction(mu) ** 2)
        )
        if val <= 0:
            return 0.0
        if val >= 400:
            return 400.0
        return float(val)

    def fourier_series(month, ut, azr):
        f2 = ccir_f2[month - 1]
        fm3 = ccir_fm3[month - 1]
        rr2 = azr / 100
        rr1 = 1 - rr2
        t = (15 * ut - 180) * DR
        sh = [mp.sin(k * t) for k in range(1, 7)]
        ch = [mp.cos(k * t) for k in range(1, 7)]
        cf2 = []
        for i in range(76):
            s = f2[0][i][0] * rr1 + f2[1][i][0] * rr2
            for k in range(1, 7):
                a_s = f2[0][i][2 * k - 1] * rr1 + f2[1][i][2 * k - 1] * rr2
                a_c = f2[0][i][2 * k] * rr1 + f2[1][i][2 * k] * rr2
                s += a_s * sh[k - 1] + a_c * ch[k - 1]
            cf2.append(s)
        cm3 = []
        for i in range(49):
            s = fm3[0][i][0] * rr1 + fm3[1][i][0] * rr2
            for k in range(1, 5):
                a_s = fm3[0][i][2 * k - 1] * rr1 + fm3[1][i][2 * k - 1] * rr2
                a_c = fm3[0][i][2 * k] * rr1 + fm3[1][i][2 * k] * rr2
                s += a_s * sh[k - 1] + a_c * ch[k - 1]
            cm3.append(s)
        return cf2, cm3

    def solar_decl(month, ut):
        dy = mp.mpf("30.5") * month - 15
        t = dy + (18 - ut) / 24
        am = (mp.mpf("0.9856") * t - mp.mpf("3.289")) * DR
        al = am + (
            mp.mpf("1.916") * mp.sin(am)
            + mp.mpf("0.020") * mp.sin(2 * am)
            + mp.mpf("282.634")
        ) * DR
        sin_d = mp.mpf("0.39782") * mp.sin(al)
        cos_d = mp.sqrt(1 - sin_d * sin_d)
        return sin_d, cos_d

    def ne_point(h_km, lat_deg, lon_deg, month, ut, az, azr, cf2, cm3, sin_d, cos_d):
        lon_deg = normalize_lon(lon_deg)
        modip = compute_modip(lat_deg, lon_deg)
        sm = mp.sin(modip * DR)
        m = [mp.mpf(1)] * 12
        for k in range(1, 12):
            v = m[k - 1] * sm
            m[k] = mp.mpf(0) if abs(v) <= mp.mpf("1e-30") else v
        cl = mp.cos(lat_deg * DR)
        pp = [cl**n for n in range(1, 9)]
        slon = [mp.sin(n * lon_deg * DR) for n in range(1, 9)]
        clon = [mp.cos(n * lon_deg * DR) for n in range(1, 9)]
        Q = [12, 12, 9, 5, 2, 1, 1, 1, 1]
        foF2 = mp.fsum(cf2[k] * m[k] for k in range(12))
        ix = 12
        for n in range(1, 9):
            term = mp.fsum(
                (cf2[ix + 2 * k] * clon[n - 1] + cf2[ix + 2 * k + 1] * slon[n - 1]) * m[k]
                for k in range(Q[n])
            )
            foF2 += term * pp[n - 1]
            ix += 2 * Q[n]
        R = [7, 8, 6, 3, 2, 1, 1]
        m3000 = mp.fsum(cm3[k] * m[k] for k in range(7))
        ix = 7
        for n in range(1, 7):
            term = mp.fsum(
                (cm3[ix + 2 * k] * clon[n - 1] + cm3[ix + 2 * k + 1] * slon[n - 1]) * m[k]
                for k in range(R[n])
            )
            m3000 += term * pp[n - 1]
            ix += 2 * R[n]
        lt = ut + lon_deg / 15
        if lt < 0:
            lt += 24
        elif lt >= 24:
            lt -= 24
        cc = mp.sin(lat_deg * DR) * sin_d + cl * cos_d * mp.cos(mp.pi * (12 - lt) / 12)
        sc = mp.sqrt(max(mp.mpf(0), 1 - cc * cc))
        chi = RD * mp.atan2(sc, cc)
        chi_eff = join(90 - mp.mpf("0.24") * clip_exp(20 - mp.mpf("0.2") * chi), chi, 12, chi - CHI0)
        seas = mp.mpf(-1) if month in (1, 2, 11, 12) else (mp.mpf(0) if month in (3, 4, 9, 10) else mp.mpf(1))
        ee = clip_exp(mp.mpf("0.3") * lat_deg)
        seasp = seas * (ee - 1) / (ee + 1)
        sfac = (mp.mpf("1.112") - mp.mpf("0.019") * seasp) * mp.sqrt(mp.sqrt(az))
        fa = sfac * clip_exp(mp.log(mp.cos(chi_eff * DR)) * mp.mpf("0.3"))
        foE = mp.sqrt(fa * fa + mp.mpf("0.49"))
        foF1 = join(mp.mpf("1.4") * foE, 0, 1000, foE - 2)
        foF1 = join(0, foF1, 1000, foE - foF1)
        foF1 = join(foF1, mp.mpf("0.85") * foF1, 60, mp.mpf("0.85") * foF2 - foF1)
        if foF1 < mp.mpf("1e-6"):
            foF1 = mp.mpf(0)
        NmE = mp.mpf("0.124") * foE * foE
        NmF1 = mp.mpf("0.124") * foF1 * foF1
        NmF2 = mp.mpf("0.124") * foF2 * foF2
        hmE = mp.mpf(120)
        if foE < mp.mpf("1e-30"):
            dM = mp.mpf("-0.012")
        else:
            ratio = foF2 / foE
            rho = join(ratio, mp.mpf("1.75"), 20, ratio - mp.mpf("1.75"))
            dM = mp.mpf("0.253") / (rho - mp.mpf("1.215")) - mp.mpf("0.012")
        if m3000 <= 0 or mp.mpf("1.2967") * m3000 * m3000 <= 1 or foF2 == 0:
            raise NoProfile
        mf = m3000 * mp.sqrt(
            (mp.mpf("0.0196") * m3000 * m3000 + 1)
            / (mp.mpf("1.2967") * m3000 * m3000 - 1)
        )
        hmF2 = 1490 * mf / (m3000 + dM) - 176
        hmF1 = (hmF2 + hmE) / 2
        ndhmx = mp.mpf("0.01") * mp.exp(
            mp.mpf("-3.467")
            + mp.mpf("0.857") * mp.log(foF2 * foF2)
            + mp.mpf("2.02") * mp.log(m3000)
        )
        B2bot = mp.mpf("0.385") * NmF2 / ndhmx
        B1top = mp.mpf("0.3") * (hmF2 - hmF1)
        B1bot = mp.mpf("0.5") * (hmF1 - hmE)
        BEtop = max(B1bot, mp.mpf(7))
        BEbot = mp.mpf(5)
        A1 = 4 * NmF2
        if foF1 < mp.mpf("0.5"):
            A2 = mp.mpf(0)
            A3a = 4 * (NmE - epst(A1, hmF2, B2bot, hmE))
        else:
            A3a = 4 * NmE
            for _ in range(5):
                A2a = 4 * (NmF1 - epst(A1, hmF2, B2bot, hmF1) - epst(A3a, hmE, BEtop, hmF1))
                A2a = join(A2a, mp.mpf("0.8") * NmF1, 1, A2a - mp.mpf("0.8") * NmF1)
                A3a = 4 * (NmE - epst(A2a, hmF1, B1bot, hmE) - epst(A1, hmF2, B2bot, hmE))
            A2 = A2a
        A3 = join(A3a, mp.mpf("0.05"), 60, A3a - mp.mpf("0.005"))
        if 4 <= month <= 9:
            ka = mp.mpf("6.705") - mp.mpf("0.014") * azr - mp.mpf("0.008") * hmF2
        else:
            ka = mp.mpf("-7.77") + mp.mpf("0.097") * (hmF2 / B2bot) ** 2 + mp.mpf("0.153") * NmF2
        kb = join(ka, 2, 1, ka - 2)
        k = join(8, kb, 1, kb - 8)
        Ha = k * B2bot
        xx = (Ha - 150) / 100
        v = (mp.mpf("0.041163") * xx - mp.mpf("0.183981")) * xx + mp.mpf("1.424472")
        H0 = Ha / v

        if h_km <= hmF2:
            BE = BEtop if h_km > hmE else BEbot
            BF1 = B1top if h_km > hmF1 else B1bot
            hh = mp.mpf(100) if h_km < 100 else h_km
            ff = clip_exp(10 / (1 + abs(hh - hmF2)))
            alphas = ((hh - hmF2) / B2bot, (hh - hmF1) / BF1 * ff, (hh - hmE) / BE * ff)
            amps = (A1, A2, A3)
            bs = (B2bot, BF1, BE)
            s_ = [mp.mpf(0)] * 3
            ds_ = [mp.mpf(0)] * 3
            for i in range(3):
                if abs(alphas[i]) <= 25:
                    e = mp.exp(alphas[i])
                    s_[i] = amps[i] * e / ((1 + e) ** 2)
                    ds_[i] = (1 - e) / (bs[i] * (1 + e))
            ss = s_[0] + s_[1] + s_[2]
            if h_km >= 100:
                return ss * mp.mpf("1e11")
            if ss == 0:
                return mp.mpf(0)
            bc = 1 - 10 * (s_[0] * ds_[0] + s_[1] * ds_[1] + s_[2] * ds_[2]) / ss
            z = (h_km - 100) / 10
            return ss * mp.mpf("1e11") * clip_exp(1 - bc * z - clip_exp(-z))
        dh = h_km - hmF2
        z = dh / (H0 * (1 + mp.mpf("12.5") * dh / (100 * H0 + mp.mpf("0.125") * dh)))
        ea = clip_exp(z)
        ep = (4 / ea) if ea > mp.mpf("1e11") else (4 * ea / ((1 + ea) ** 2))
        return NmF2 * mp.mpf("1e11") * ep

    def gk(fn, a, b, tol, lvl=0):
        h2 = (b - a) / 2
        hh = (b + a) / 2
        ik = mp.mpf(0)
        ig = mp.mpf(0)
        gi = 0
        for i in range(15):
            y = fn(h2 * XI[i] + hh)
            ik += y * WI[i]
            if i % 2 == 1:
                ig += y * WIG[gi]
                gi += 1
        ik *= h2
        ig *= h2
        if (ik != 0 and abs((ik - ig) / ik) <= tol) or abs(ik - ig) <= tol or lvl >= 50:
            return ik
        return gk(fn, a, a + h2, tol, lvl + 1) + gk(fn, a + h2, b, tol, lvl + 1)

    def stec_ray(ai0, ai1, ai2, month, ut, lon1, lat1, h1_m, lon2, lat2, h2_m, exact_tol=None):
        ai0, ai1, ai2 = mp.mpf(ai0), mp.mpf(ai1), mp.mpf(ai2)
        ut = mp.mpf(ut)
        lon1, lat1, h1 = normalize_lon(mp.mpf(lon1)), mp.mpf(lat1), mp.mpf(h1_m) / 1000
        lon2, lat2, h2 = normalize_lon(mp.mpf(lon2)), mp.mpf(lat2), mp.mpf(h2_m) / 1000
        mu_rx = compute_modip(lat1, lon1)
        az = compute_az(ai0, ai1, ai2, mu_rx)
        azr = mp.sqrt(mp.mpf(167273) + (az - mp.mpf("63.7")) * mp.mpf("1123.6")) - mp.mpf("408.99")
        cf2, cm3 = fourier_series(month, ut, azr)
        sin_d, cos_d = solar_decl(month, ut)
        r1 = RE + h1
        r2 = RE + h2
        u1 = (mp.cos(lat1 * DR) * mp.cos(lon1 * DR), mp.cos(lat1 * DR) * mp.sin(lon1 * DR), mp.sin(lat1 * DR))
        u2 = (mp.cos(lat2 * DR) * mp.cos(lon2 * DR), mp.cos(lat2 * DR) * mp.sin(lon2 * DR), mp.sin(lat2 * DR))
        p1 = tuple(r1 * c for c in u1)
        p2 = tuple(r2 * c for c in u2)
        dv = tuple(p2[i] - p1[i] for i in range(3))
        L = mp.sqrt(sum(c * c for c in dv))
        if L == 0:
            return mp.mpf(0)
        dhat = tuple(c / L for c in dv)
        s1 = sum(p1[i] * dhat[i] for i in range(3))
        s2 = sum(p2[i] * dhat[i] for i in range(3))
        pp = tuple(p1[i] - s1 * dhat[i] for i in range(3))
        rp = mp.sqrt(sum(c * c for c in pp))
        # A few rays touch the sphere or start horizontally exactly. Both sides agree
        # in all digits but the last ones there, and count as equal.
        close = mp.mpf(10) ** (10 - mp.mp.dps) * (r1 + r2)
        down = s1 < -close
        if (down and s2 > close and rp < RE - close) or (h1 < 0 and down):
            return None
        tol_lo = mp.mpf("0.001") if exact_tol is None else mp.mpf(exact_tol)
        tol_hi = mp.mpf("0.01") if exact_tol is None else mp.mpf(exact_tol)

        if rp < mp.mpf("0.1"):
            ha, hb = sorted((max(mp.mpf(0), h1), h2))
            pts = [ha] + [b for b in (mp.mpf(1000), mp.mpf(2000)) if ha < b < hb] + [hb]
            total = mp.mpf(0)
            for a, b in zip(pts[:-1], pts[1:]):
                mid = (a + b) / 2
                tol = tol_lo if mid < 1000 else tol_hi
                total += gk(lambda h: ne_point(h, lat1, lon1, month, ut, az, azr, cf2, cm3, sin_d, cos_d), a, b, tol)
            return total * mp.mpf("1e-13")

        up = tuple(c / rp for c in pp)
        if h1 < 0 and h2 == 0:
            return mp.mpf(0)
        s_start = mp.sqrt(RE * RE - rp * rp) if h1 < 0 else s1
        s_end = s2
        if s_start >= s_end:
            return mp.mpf(0)
        bps = [mp.mpf(0)]
        for h_bp in (mp.mpf(1000), mp.mpf(2000)):
            r_bp = RE + h_bp
            if rp < r_bp:
                sb = mp.sqrt((r_bp - rp) * (r_bp + rp))
                bps.extend([-sb, sb])
        pts = [s_start] + sorted(b for b in bps if s_start < b < s_end) + [s_end]

        def f_slant(s):
            rs = mp.hypot(rp, s)
            hs = rs - RE
            ux = (rp * up[0] + s * dhat[0]) / rs
            uy = (rp * up[1] + s * dhat[1]) / rs
            uz = (rp * up[2] + s * dhat[2]) / rs
            ls = mp.atan2(uz, mp.hypot(ux, uy)) * RD
            lons = mp.atan2(uy, ux) * RD
            return ne_point(hs, ls, lons, month, ut, az, azr, cf2, cm3, sin_d, cos_d)

        total = mp.mpf(0)
        for a, b in zip(pts[:-1], pts[1:]):
            mid_h = mp.hypot(rp, (a + b) / 2) - RE
            tol = tol_lo if mid_h < 1000 else tol_hi
            total += gk(f_slant, a, b, tol)
        return total * mp.mpf("1e-13")

    return mp, compute_modip, compute_az, exact_az_f64, fourier_series, solar_decl, ne_point, stec_ray


def emit_mpmath_tsv(reader, out) -> None:
    mp, compute_modip, compute_az, exact_az_f64, fourier_series, solar_decl, ne_point, stec_ray = (
        build_mpmath_evaluator(reader)
    )

    def exact_delay_f64_hex(stec_f64: float, freq_f64: float) -> str:
        # Exact rational 40.3e16 * stec / f^2 rounded once to nearest binary64.
        if stec_f64 == 0.0:
            return f64_hex(stec_f64)
        exact = Fraction(403_000_000_000_000_000) * Fraction(stec_f64) / (Fraction(freq_f64) ** 2)
        return f64_hex(float(exact))

    out.write(
        "# High-precision mpmath (60 decimal digits) and exact rational reference values\n"
        "# from Galileo Open Service Ionospheric Correction Algorithm, Issue 1.2 (September 2016)\n"
        f"# Source: {SPEC_URL}\n"
        f"# PDF SHA-256: {EXPECTED_PDF_SHA256}\n"
        "#\n"
        "# Record types:\n"
        "#   modip  name lat_deg lon_deg expected_deg\n"
        "#   az     name ai0_hex ai1_hex ai2_hex modip_hex expected_az_hex\n"
        "#   ne     name ai0 ai1 ai2 month ut lat_deg lon_deg h_km expected_ne_m3\n"
        "#   ray    name ai0 ai1 ai2 month ut lon1 lat1 h1_m lon2 lat2 h2_m gk_tecu exact_tecu\n"
        "#   delay  name stec_hex freq_hex expected_delay_hex\n"
    )

    modip_cases = [
        ("equator_prime", 0.0, 0.0),
        ("malindi", -3.0, 40.19),
        ("thule", 82.49, 297.66),
        ("kourou", 5.25, 307.19),
        ("perth", -31.80, 115.89),
        ("mizusawa", 39.14, 141.13),
        ("mauna_kea", 19.80, 204.54),
        ("antimeridian_neg", 12.5, -179.9),
        ("antimeridian_pos", 12.5, 179.9),
        ("near_south_pole", -89.999999, 45.0),
        ("near_north_pole", 89.999999, -120.0),
        ("south_pole", -90.0, 12.0),
        ("north_pole", 90.0, -34.0),
        ("multi_turn_lon", 35.0, 725.25),
        ("neg_multi_turn_lon", -22.5, -535.75),
        ("huge_exact_turn_lon", 45.0, 360.0 * (2.0**50)),
    ]
    for name, lat, lon in modip_cases:
        val = compute_modip(mp.mpf(lat), mp.mpf(lon))
        out.write(f"modip\t{name}\t{lat!r}\t{lon!r}\t{mp.nstr(val, 20)}\n")

    # Exact rational Az polynomial cases covering default, clamping, overflow
    # cancellation into (0, 400), subnormal residuals, and tiny-mu^2 products.
    az_cases = [
        ("zero_default", 0.0, 0.0, 0.0, 25.0),
        ("clamp_low", -10.0, -1.0, 0.0, 20.0),
        ("clamp_high", 500.0, 0.0, 0.0, 0.0),
        ("nominal", 121.129893, 0.351254133, 0.0134635348, -23.3250620233),
        ("overflow_cancel_150", 150.0, -math.ldexp(1.0, 1022), math.ldexp(1.0, 1019), 8.0),
        ("overflow_cancel_mid", 123.5, -90.0 * math.ldexp(1.0, 1016), math.ldexp(1.0, 1016), 90.0),
        ("cancel_subnormal_2pow20", -90.0 * math.ldexp(1.0, 20), math.ldexp(1.0, 20), 1.0e-310, 90.0),
        ("cancel_subnormal_2e6", -2.0e6, 2.0e6, 1.0e-310, 1.0),
        ("cancel_overflow_tiny_1e300", -90.0 * math.ldexp(1.0, 1016), math.ldexp(1.0, 1016), 1.0e-300, 90.0),
        ("cancel_overflow_min_subnormal", -90.0 * math.ldexp(1.0, 1016), math.ldexp(1.0, 1016), 5.0e-324, 90.0),
        ("tiny_mu_1e_158", 0.0, 0.0, 1.0e308, 1.0e-158),
        ("tiny_mu_1e_162", 0.0, 0.0, 1.0e308, 1.0e-162),
    ]
    for name, a0, a1, a2, mu in az_cases:
        val = exact_az_f64(a0, a1, a2, mu)
        out.write(
            f"az\t{name}\t{f64_hex(a0)}\t{f64_hex(a1)}\t{f64_hex(a2)}\t"
            f"{f64_hex(mu)}\t{f64_hex(val)}\n"
        )

    # Single-point electron density across all regimes (below 100 km, bottomside, topside, seasons)
    ne_cases = [
        ("april_chapman_80km", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 80.0),
        ("april_100km", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 100.0),
        ("april_120km_e", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 120.0),
        ("april_250km_f1", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 250.0),
        ("april_500km_top", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 500.0),
        ("april_5000km_top", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 10.0, 55.0, 5000.0),
        ("jan_winter_night", 80.0, 0.1, 0.002, 1, 2.5, 48.0, 11.5, 300.0),
        ("july_summer_noon", 150.0, -0.2, 0.005, 7, 13.0, -33.9, 151.2, 420.0),
        ("dec_south_top", 0.0, 0.0, 0.0, 12, 18.0, -65.0, -60.0, 1500.0),
    ]
    for name, a0, a1, a2, mth, ut, lat, lon, h_km in ne_cases:
        mu = compute_modip(mp.mpf(lat), mp.mpf(lon))
        az = compute_az(mp.mpf(a0), mp.mpf(a1), mp.mpf(a2), mu)
        azr = mp.sqrt(mp.mpf(167273) + (az - mp.mpf("63.7")) * mp.mpf("1123.6")) - mp.mpf("408.99")
        cf2, cm3 = fourier_series(mth, mp.mpf(ut), azr)
        sd, cd = solar_decl(mth, mp.mpf(ut))
        val = ne_point(mp.mpf(h_km), mp.mpf(lat), mp.mpf(lon), mth, mp.mpf(ut), az, azr, cf2, cm3, sd, cd)
        out.write(
            f"ne\t{name}\t{a0!r}\t{a1!r}\t{a2!r}\t{mth}\t{ut!r}\t{lat!r}\t{lon!r}\t{h_km!r}\t{mp.nstr(val, 20)}\n"
        )

    # Full ray STEC cases covering every geometric branch and season
    ray_cases = [
        ("annex_e_high_1", 236.831641, -0.39362878, 0.00402826613, 4, 0.0, 297.66, 82.49, 78.11, 8.23, 54.29, 20281546.18),
        ("annex_e_high_19_neg_h", 236.831641, -0.39362878, 0.00402826613, 4, 0.0, 307.19, 5.25, -25.76, -89.48, -29.05, 20081457.33),
        ("annex_e_med_48", 121.129893, 0.351254133, 0.0134635348, 4, 12.0, 40.19, -3.00, -23.32, 81.09, 35.20, 20278071.09),
        ("annex_e_low_73", 2.580271, 0.127628236, 0.0252748384, 4, 0.0, 141.13, 39.14, 117.0, 165.14, -13.93, 20181976.50),
        ("vertical_ascending", 90.0, 0.1, 0.005, 7, 14.0, 15.0, 45.0, 200.0, 15.0, 45.0, 20200000.0),
        ("vertical_descending", 90.0, 0.1, 0.005, 7, 14.0, 15.0, 45.0, 20200000.0, 15.0, 45.0, 200.0),
        ("vertical_north_pole_diff_lon", 90.0, 0.0, 0.0, 6, 12.0, 0.0, 90.0, 100.0, 137.0, 90.0, 20000000.0),
        ("polar_origin_slant", 90.0, 0.1, 0.005, 4, 12.0, 0.0, 90.0, 100.0, 45.0, 45.0, 20200000.0),
        ("slant_descending_cross_bands", 100.0, 0.0, 0.0, 10, 8.5, 25.3, 32.7, 23222000.0, 8.41, 55.64, 70.0),
        ("slant_ascending_same_ray", 100.0, 0.0, 0.0, 10, 8.5, 8.41, 55.64, 70.0, 25.3, 32.7, 23222000.0),
        ("two_leg_limb_leo", 110.0, 0.2, 0.003, 3, 15.0, -20.0, 10.0, 800000.0, 30.0, 10.0, 2000000.0),
        ("above_2000km_only", 120.0, 0.0, 0.0, 1, 6.0, 10.0, 20.0, 2500000.0, 40.0, 35.0, 20200000.0),
        ("below_1000km_only", 120.0, 0.0, 0.0, 11, 16.0, 10.0, 20.0, 100000.0, 15.0, 25.0, 700000.0),
        ("between_1000_and_2000km", 120.0, 0.0, 0.0, 5, 10.0, 10.0, 20.0, 1200000.0, 20.0, 28.0, 1800000.0),
        ("zero_coeffs_default", 0.0, 0.0, 0.0, 9, 18.25, -75.0, -12.0, 50.0, -60.0, 10.0, 20000000.0),
        ("rinex_july_gps", 28.25, 7.8125e-03, 1.0071e-02, 7, 10.25 / 3600.0, 8.41, 55.64, 70.0, 25.3, 32.7, 23222000.0),
        ("rinex_midnight_gps", 28.25, 7.8125e-03, 1.0071e-02, 6, 86390.25 / 3600.0, 8.41, 55.64, 70.0, 25.3, 32.7, 23222000.0),
        ("rinex_leap_gps", 28.25, 7.8125e-03, 1.0071e-02, 1, 0.5 / 3600.0, 8.41, 55.64, 70.0, 25.3, 32.7, 23222000.0),
        ("two_leg_high_alt_1e13", 90.0, 0.1, 0.005, 4, 12.0, 19.5, 17.3, 1.0e13, 199.49992352012487, -17.3, 1.0e13),
        ("two_leg_high_alt_1e15", 90.0, 0.1, 0.005, 4, 12.0, 19.5, 17.3, 1.0e15, 199.49999915985146, -17.3, 1.0e15),
        ("two_leg_high_alt_1e16", 90.0, 0.1, 0.005, 4, 12.0, 20.8, -36.0, 1.0e16, 200.79999942704222, 36.0, 1.0e16),
        ("two_leg_high_alt_1e18", 90.0, 0.1, 0.005, 4, 12.0, 13.7, 17.3, 1.0e18, -166.29999999, -17.3, 1.0e18),
    ]
    for (
        name,
        a0,
        a1,
        a2,
        mth,
        ut,
        lon1,
        lat1,
        h1,
        lon2,
        lat2,
        h2,
    ) in ray_cases:
        gk_val = stec_ray(a0, a1, a2, mth, ut, lon1, lat1, h1, lon2, lat2, h2, exact_tol=None)
        ex_val = stec_ray(a0, a1, a2, mth, ut, lon1, lat1, h1, lon2, lat2, h2, exact_tol="1e-4")
        out.write(
            f"ray\t{name}\t{a0!r}\t{a1!r}\t{a2!r}\t{mth}\t{ut!r}\t"
            f"{lon1!r}\t{lat1!r}\t{h1!r}\t{lon2!r}\t{lat2!r}\t{h2!r}\t"
            f"{mp.nstr(gk_val, 20)}\t{mp.nstr(ex_val, 20)}\n"
        )

    # Exact single-rounded dispersive delay test cases (40.3e16 * stec / f^2)
    delay_cases = [
        ("e1_nominal", 50.25, 1_575_420_000.0),
        ("e5a_nominal", 50.25, 1_176_450_000.0),
        ("e6_nominal", 50.25, 1_278_750_000.0),
        ("pos_zero_low_f", 0.0, 1.0e-200),
        ("neg_zero_low_f", -0.0, 1.0e-200),
        ("freq_sq_overflows", 1.0e300, 1.0e160),
        ("freq_sq_underflows", 1.0e-300, 1.0e-160),
        ("tiny_subnormal_result", 1.0, 1.0e170),
        ("near_max_result", 1.0, 1.0e-145),
        ("exact_half_tie", 1.0, 2.0),
    ]
    for name, stec_val, freq_val in delay_cases:
        out.write(
            f"delay\t{name}\t{f64_hex(stec_val)}\t{f64_hex(freq_val)}\t"
            f"{exact_delay_f64_hex(stec_val, freq_val)}\n"
        )


def nearest_double(x) -> float:
    """An mpmath number rounded once to the nearest double, ties to even."""
    sign, mantissa, exponent, _ = x._mpf_
    value = Fraction(int(mantissa)) * Fraction(2) ** exponent
    try:
        rounded = float(value)
    except OverflowError:
        rounded = math.inf
    return -rounded if sign and rounded != 0.0 else rounded


class ExactRays:
    """Slant TEC and delay of a ray, each the exact value rounded once.

    A ray is evaluated with two precisions, which have to give the same doubles.
    Large heights take as many digits more as their squares cost in the distance of
    the ray from the center.
    """

    def __init__(self, reader):
        self.reader = reader
        self.evaluators = {}

    def evaluate(self, case, dps):
        import mpmath

        if dps not in self.evaluators:
            self.evaluators[dps] = build_mpmath_evaluator(self.reader, dps)
        mp, *_, stec_ray = self.evaluators[dps]
        with mpmath.workdps(dps):
            try:
                stec = stec_ray(*case[:-1])
            except NoProfile:
                return None
            if stec is None:
                return None
            delay = mp.mpf(403) * mp.mpf(10) ** 15 * stec / mp.mpf(case[-1]) ** 2
            return nearest_double(stec), nearest_double(delay)

    def __call__(self, case):
        size = max(abs(case[7]), abs(case[10]), 1.0)
        digits = 60 + 5 * max(0, math.ceil(math.log10(size)) - 8)
        first, second = (self.evaluate(case, digits + extra) for extra in (0, 25))
        if first != second:
            raise ValueError(f"{digits} digits do not decide {case}")
        return first


_EXACT_RAYS = None


def _start_worker(pdf_path):
    global _EXACT_RAYS
    _EXACT_RAYS = ExactRays(load_verified_pdf(pdf_path))


def _exact_ray(case):
    return _EXACT_RAYS(case)


def evaluate_exact(pdf_path, cases, jobs):
    with multiprocessing.Pool(jobs, _start_worker, (pdf_path,)) as pool:
        yield from pool.imap(_exact_ray, cases, chunksize=4)


def exact_row(name, case, result) -> str:
    fields = [name, *map(f64_hex, case[:3]), str(case[3]), *map(f64_hex, case[4:])]
    fields += ["refused", "refused"] if result is None else map(f64_hex, result)
    return "\t".join(fields) + "\n"


def satellite_point(lat, lon, height, elevation, azimuth, satellite_height):
    """The point below a satellite seen from a station, angles in degrees."""
    r1, r2 = 6371200.0 + height, 6371200.0 + satellite_height
    el, az, phi = map(math.radians, (elevation, azimuth, lat))
    psi = math.pi / 2 - el - math.asin(r1 / r2 * math.cos(el))
    sine = math.sin(phi) * math.cos(psi) + math.cos(phi) * math.sin(psi) * math.cos(az)
    turn = math.atan2(
        math.sin(az) * math.sin(psi) * math.cos(phi), math.cos(psi) - math.sin(phi) * sine
    )
    return (
        math.degrees(math.asin(max(-1.0, min(1.0, sine)))),
        (lon + math.degrees(turn) + 180.0) % 360.0 - 180.0,
    )


BROADCAST = [
    (236.831641, -0.39362878, 0.00402826613),
    (121.129893, 0.351254133, 0.0134635348),
    (2.580271, 0.127628236, 0.0252748384),
]
CARRIERS = [1575420000.0, 1176450000.0, 1207140000.0, 1278750000.0]
E1 = CARRIERS[0]


def random_ray(rng):
    """A ground receiver and a navigation satellite above 5 degrees."""
    if rng.random() < 0.5:
        ai = rng.choice(BROADCAST)
    else:
        ai = (rng.uniform(20, 220), rng.uniform(-0.5, 0.5), rng.uniform(-0.005, 0.02))
    lat = math.degrees(math.asin(rng.uniform(-1, 1)))
    lon, height = rng.uniform(-180, 180), rng.uniform(0, 3000)
    altitude = rng.choice([20180e3, 23222e3, 21528e3, 19130e3]) + rng.uniform(-2e5, 2e5)
    lat2, lon2 = satellite_point(
        lat, lon, height, rng.uniform(5, 90), rng.uniform(0, 360), altitude
    )
    month, ut = rng.randint(1, 12), rng.uniform(0, 24)
    return (*ai, month, ut, lon, lat, height, lon2, lat2, altitude, rng.choice(CARRIERS))


def exact_cases(reader):
    """Names and rays: ai0 ai1 ai2 month ut lon1 lat1 h1 lon2 lat2 h2 frequency."""
    import io

    annex_e = io.StringIO()
    emit_annex_e_tsv(reader, annex_e)
    for line in annex_e.getvalue().splitlines():
        if not line.startswith("#"):
            label, index, *fields = line.split("\t")
            values = [float(v) for v in fields[:11]]
            values[3] = int(fields[3])
            yield f"annex_e_{label}_{index}", (*values, E1)

    rng = random.Random(20261221)
    for i in range(72):
        ray = list(random_ray(rng))
        ray[3] = i % 12 + 1
        yield f"ordinary_{i + 1}", tuple(ray)

    medium = BROADCAST[1]
    top = 23222e3

    def ray(name, start, end, ai=medium, month=4, ut=12.0, frequency=E1):
        return name, (*ai, month, ut, *start, *end, frequency)

    # Vertical rays. The middle of a panel is at 100 km for a satellite at 200 km or
    # 400 km, and at 120 km for one at 240 km, where the profile changes its form.
    for i, (low, high) in enumerate(
        [(0.0, 2e5), (0.0, 2.4e5), (0.0, 4e5), (0.0, 1e6), (0.0, 2e6), (0.0, top),
         (-50.0, top), (150.0, 90e3), (5e5, 7e5), (1.2e6, 1.8e6), (2.5e6, top),
         (top, 0.0), (4e5, 0.0), (0.0, 1e-300), (0.0, 1e9), (0.0, 1e16)]
    ):
        yield ray(f"vertical_{i + 1}", (15.0, 45.0, low), (15.0, 45.0, high), month=i % 12 + 1)
    yield ray("vertical_north_pole", (0.0, 90.0, 100.0), (137.0, 90.0, top), month=6)
    yield ray("vertical_south_pole", (0.0, -90.0, 100.0), (20.0, -90.0, top), month=12)
    yield ray("vertical_grid_corner", (-180.0, 0.0, 0.0), (180.0, 0.0, top), month=1)
    # The ray passes the center within 0.1 km, or just not.
    for i, angle in enumerate([1e-9, 1e-4, 1.2e-3, 1.3e-3, 1e-2]):
        yield ray(f"near_vertical_{i + 1}", (15.0, 45.0, 0.0), (15.0 + angle, 45.0, top))

    # Along meridians, a tenth of them on the lines of the MODIP grid, and over the
    # poles, where the longitude jumps by 180 degrees.
    for i in range(37):
        lon = -180.0 + 10.0 * i
        lat = -75.0 + 4.0 * i
        yield ray(f"meridian_{i + 1}", (lon, lat, 50.0), (lon, max(-88.0, lat - 35.0), top),
                  ut=0.5 * i, month=i % 12 + 1)
    for i, lon in enumerate([-180.0, -90.0, 0.0, 10.0, 25.0, 170.0]):
        north = 80.0 if i % 2 == 0 else -80.0
        far = lon + 180.0 if lon < 0.0 else lon - 180.0
        yield ray(f"over_pole_{i + 1}", (lon, north, 0.0), (far, north * 0.9, top), month=i + 1)
    yield ray("from_north_pole", (0.0, 90.0, 100.0), (45.0, 45.0, top))
    yield ray("from_south_pole", (-60.0, -90.0, 2800.0), (40.0, -50.0, top), month=7)
    yield ray("to_north_pole", (12.0, 60.0, 100.0), (99.0, 90.0, top), month=11)
    yield ray("along_equator", (-20.0, 0.0, 0.0), (20.0, 0.0, top), ut=17.0, month=9)
    yield ray("across_180", (179.5, -10.0, 0.0), (-150.0, 5.0, top), ut=3.0)
    yield ray("whole_turns", (725.25, 35.0, 0.0), (-1080.0, 20.0, top))
    # The ray passes a pole on one side or the other of it, or a meridian of the grid.
    yield ray("beside_pole", (180.0, 60.0, 0.0), (1e-200, 70.0, top))
    yield ray("beside_other_side", (180.0, 60.0, 0.0), (-1e-200, 70.0, top))
    yield ray("beside_meridian", (10.0, 20.0, 0.0), (10.0 - 2e-15, 40.0, top))
    yield ray("from_pole_along_180", (-180.0, 90.0, 0.0), (1e-300, 60.0, top))
    yield ray("beside_equator", (33.0, 2.4e-286, 8.5e5), (20.0, 0.0, top), ut=0.0, month=6)
    # A node of the integration is the pole, which has no longitude.
    yield ray("node_at_south_pole", (-147.0, -75.0, 3788081.0), (33.0, -75.0, 64743767.0))
    yield ray("node_at_north_pole", (-180.0, 75.0, 226252400.0), (0.0, 75.0, 71170000.0), month=12)
    # The largest double as a coefficient, which puts Az at 400 or 0.
    largest = sys.float_info.max
    for i, ai in enumerate([(0.0, 0.0, largest), (0.0, 0.0, -largest), (-largest, 0.0, largest),
                            (0.0, largest, -largest)]):
        yield ray(f"largest_coefficient_{i + 1}", (10.0, 45.0, 100.0), (25.0, 30.0, top), ai=ai)
    yield ray("huge_longitude", (3.6e18, 35.0, 0.0), (20.0, 20.0, top))
    for i, distance in enumerate([1e-9, 1e-6, 1e-3, 0.5]):
        sign = 1.0 if i % 2 == 0 else -1.0
        yield ray(f"near_pole_{i + 1}", (33.0, sign * (90.0 - distance), 10.0),
                  (120.0, sign * 60.0, top), month=3 * i + 1)

    # Descending rays, rays past the point closest to the center, and refused ones.
    yield ray("descending", (25.3, 32.7, top), (8.41, 55.64, 70.0), month=10, ut=8.5)
    yield ray("descending_to_ground", (25.3, 32.7, 8e5), (20.0, 35.0, 0.0), month=2, ut=8.5)
    yield ray("ascending_same_ray", (8.41, 55.64, 70.0), (25.3, 32.7, top), month=10, ut=8.5)
    for i, (lon2, h1, h2) in enumerate(
        [(30.0, 8e5, 2e6), (30.0, 8e5, 8e5), (60.0, 5e6, 5e6), (75.0, 4e6, top), (90.0, top, top),
         (100.0, 1e7, 2e7), (10.0, 2.3e6, 2.3e6), (140.0, top, top), (45.0, 1.1e6, 2.2e6)]
    ):
        yield ray(f"two_legs_{i + 1}", (-10.0, 10.0, h1), (lon2 - 10.0, 12.0, h2),
                  month=(5 * i) % 12 + 1, ut=2.0 * i)
    # The ray touches the sphere, starts horizontally on it or below it, and touches the
    # height of 1000 km: the angles are 120 and 60 degrees, whose cosines are rational.
    yield ray("tangent", (0.0, 0.0, 6371200.0), (120.0, 0.0, 6371200.0))
    yield ray("horizontal", (0.0, 0.0, 0.0), (60.0, 0.0, 6371200.0), month=7)
    yield ray("horizontal_below", (0.0, 0.0, -1200.0), (60.0, 0.0, 6368800.0), month=12)
    yield ray("tangent_1000_km", (20.0, 0.0, 8371200.0), (140.0, 0.0, 8371200.0), month=2)
    yield ray("obstructed", (0.0, 0.0, 0.0), (100.0, 0.0, top))
    yield ray("down_from_below", (0.0, 0.0, -20.0), (95.0, 0.0, top))
    yield ray("two_legs_1e13", (19.5, 17.3, 1e13), (199.49992352012487, -17.3, 1e13))
    yield ray("two_legs_1e18", (13.7, 17.3, 1e18), (-166.29999999, -17.3, 1e18))
    yield ray("from_below", (307.19, 5.25, -25.76), (270.52, -29.05, 20081457.33), ut=0.0)
    yield ray("far_below", (0.0, 10.0, -5000.0), (4.0, 30.0, top))
    # Below 1000 km, from there to 2000 km, above, and from one of these heights.
    yield ray("low", (10.0, 20.0, 1e5), (15.0, 25.0, 7e5), month=11, ut=16.0)
    yield ray("middle", (10.0, 20.0, 1.2e6), (20.0, 28.0, 1.8e6), month=5, ut=10.0)
    yield ray("high", (10.0, 20.0, 2.5e6), (40.0, 35.0, top), month=1, ut=6.0)
    yield ray("to_1000_km", (10.0, 20.0, 0.0), (12.0, 22.0, 1e6), month=8)
    yield ray("from_2000_km", (10.0, 20.0, 2e6), (30.0, 22.0, top), month=8)
    yield ray("short", (10.0, 20.0, 3e5), (10.0, 20.0 + 1e-9, 3e5), month=8)
    yield ray("far_satellite", (10.0, 45.0, 100.0), (25.0, 35.0, 1e12))

    # Grazing rays, and the ends of the ranges of time, activity and frequency.
    for i, elevation in enumerate([0.0, 1e-6, 0.01, 0.5, 2.0]):
        lat, lon = satellite_point(-5.0 + 20.0 * i, 40.0, 0.0, elevation + 1e-9, 77.0 * i, top)
        yield ray(f"grazing_{i + 1}", (40.0, -5.0 + 20.0 * i, 0.0), (lon, lat, top), month=2 * i + 2)
    station, satellite = (115.89, -31.8, 12.78), (90.0, -10.0, top)
    for i, ut in enumerate([0.0, 6.0, 12.0, 18.0, 24.0, 5e-324]):
        yield ray(f"hour_{i + 1}", station, satellite, ut=ut, month=2 * i + 1)
    for i, ai in enumerate(
        [(0.0, 0.0, 0.0), (400.0, 0.0, 0.0), (1000.0, 1.0, 0.0), (-10.0, 0.0, 0.0),
         (1e-3, 0.0, 0.0), (1e-300, 0.0, 0.0), (5e-324, 0.0, 0.0), (0.0, 1.0, 0.0),
         (0.0, -1.0, 0.0), (90.0, 1.0, 0.0), (1e300, -1e300, 1e300), (63.7, 0.0, 0.0),
         (399.999, 0.0, 0.0), (5.0, 0.0, 0.0)]
    ):
        yield ray(f"activity_{i + 1}", station, satellite, ai=ai, month=i % 12 + 1, ut=1.7 * i)
    # In May at 18 h and the highest activity M(3000)F2 is too small for hmF2 near
    # 20 degrees east, 7 degrees north.
    for i, (lon, lat, ut) in enumerate(
        [(19.759, 7.7396, 18.887), (17.12, 6.4941, 18.5169), (22.988, 6.1486, 17.8348),
         (19.0, 7.0, 18.4), (19.0, 5.0, 18.4), (12.0, 7.0, 18.4), (26.0, 9.0, 18.0)]
    ):
        lat2, lon2 = satellite_point(lat, lon, 0.0, 20.0 + 10.0 * i, 60.0 * i, top)
        end = (lon, lat, top) if i < 4 else (lon2, lat2, top)
        yield ray(f"high_activity_{i + 1}", (lon, lat, 0.0), end, ai=(400.0, 0.0, 0.0),
                  month=5, ut=ut)
    yield ray("activity_0_at_pole", (0.0, -90.0, 0.0), (0.0, -60.0, top), ai=(90.0, 1.0, 0.0))
    for i, frequency in enumerate(
        [1e8, 1e10, 1.0, 1e-3, 1e60, 1e160, 3e166, 1e167, 5e167, 1e170, 1e-140, 1e-148, 1e-160]
    ):
        yield ray(f"frequency_{i + 1}", station, satellite, frequency=frequency)

    # Any receiver height and direction, months with every season.
    for i in range(60):
        case = list(random_ray(rng))
        height = rng.choice([rng.uniform(4e5, 8e5), rng.uniform(1e6, 3e6), rng.uniform(-400, 0)])
        altitude = max(height, 0.0) + rng.choice([rng.uniform(1e5, 1.9e6), rng.uniform(2e6, 4e7)])
        horizon = -math.degrees(math.acos(min(1.0, 6371200.0 / (6371200.0 + height))))
        lat2, lon2 = satellite_point(
            case[6], case[5], height, rng.uniform(horizon, 60.0), rng.uniform(0, 360), altitude
        )
        case[7:11] = height, lon2, lat2, altitude
        case[0:3] = rng.choice([case[0:3], (rng.uniform(0, 400), 0.0, 0.0), (300.0, 2.0, 0.01)])
        yield f"any_{i + 1}", tuple(case)


def emit_exact_tsv(pdf_path, jobs, out) -> None:
    named = list(exact_cases(load_verified_pdf(pdf_path)))
    out.write(
        "# NeQuick-G slant TEC (TECU) and group delay (m): the exact values of the equations of\n"
        "# the Galileo Open Service Ionospheric Correction Algorithm, Issue 1.2 (September 2016),\n"
        "# with the G7-K15 rule of Annex F.2.6.1, each rounded once to the nearest double.\n"
        "# Evaluated with mpmath at 60 digits or more, and again with 25 more.\n"
        f"# Source: {SPEC_URL}\n"
        f"# PDF SHA-256: {EXPECTED_PDF_SHA256}\n"
        "# Numbers are the bits of doubles, except the month. A refused ray meets the reference\n"
        "# sphere, or its profile has no real solution.\n"
        "# Columns: name ai0 ai1 ai2 month utc_hours station_lon_deg station_lat_deg\n"
        "#   station_height_m satellite_lon_deg satellite_lat_deg satellite_height_m\n"
        "#   frequency_hz stec_tecu delay_m\n"
    )
    results = evaluate_exact(pdf_path, [case for _, case in named], jobs)
    for (name, case), result in zip(named, results):
        out.write(exact_row(name, case, result))


def emit_eval_tec(reader, cases_path: str, freq_hz: int, out) -> None:
    mp, _, _, _, _, _, _, stec_ray = build_mpmath_evaluator(reader)
    delays = []
    with open(cases_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 13 or parts[0] != "tec":
                raise ValueError(f"Expected 13-column 'tec' row, got: {line!r}")
            name = parts[1]
            ai0, ai1, ai2 = float(parts[2]), float(parts[3]), float(parts[4])
            month = int(parts[5])
            ut = float(parts[6])
            lon1, lat1, h1_m = float(parts[7]), float(parts[8]), float(parts[9])
            lon2, lat2, h2_m = float(parts[10]), float(parts[11]), float(parts[12])
            stec_val = stec_ray(ai0, ai1, ai2, month, ut, lon1, lat1, h1_m, lon2, lat2, h2_m)
            stec_str = mp.nstr(stec_val, 20)
            out.write(f"{line} {stec_str}\n")
            delay = (
                Fraction(403_000_000_000_000_000)
                * Fraction(stec_str)
                / (Fraction(freq_hz) ** 2)
            )
            delays.append(f"delay {name} {freq_hz} {float(delay):.17g}\n")
    for row in delays:
        out.write(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, help="Path to Galileo_Ionospheric_Model.pdf (Issue 1.2)")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["data", "annex-e", "mpmath", "exact", "eval-tec"],
        help="Output artifact to generate on stdout",
    )
    parser.add_argument(
        "--cases",
        help="Input file of 'tec' rows for --mode eval-tec",
    )
    parser.add_argument(
        "--freq-hz",
        type=int,
        default=1_575_420_000,
        help="Carrier frequency in Hz for --mode eval-tec delay rows (default: E1 1575420000)",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="Processes for --mode exact (default: 4)"
    )
    args = parser.parse_args()
    reader = load_verified_pdf(args.pdf)
    if args.mode == "data":
        emit_data_rs(reader, sys.stdout)
    elif args.mode == "annex-e":
        emit_annex_e_tsv(reader, sys.stdout)
    elif args.mode == "mpmath":
        emit_mpmath_tsv(reader, sys.stdout)
    elif args.mode == "exact":
        emit_exact_tsv(args.pdf, args.jobs, sys.stdout)
    elif args.mode == "eval-tec":
        if not args.cases:
            raise SystemExit("--cases is required with --mode eval-tec")
        emit_eval_tec(reader, args.cases, args.freq_hz, sys.stdout)


if __name__ == "__main__":
    main()
