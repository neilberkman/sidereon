#!/usr/bin/env python3
"""Generate TLE assumed-decimal exporter and decoder fixtures from python-sgp4.

Run through `generate_tle_assumed_decimal.sh`, which builds python-sgp4 2.22's
copy of Vallado's C++ (`extension/SGP4.cpp` + `extension/wrapper.cpp`) with
`-O2 -ffp-contract=off -fno-fast-math -include portable-math/math.h` and links
and preloads the portable libm shim (the libm crate 0.2.16).

Two fixtures are written under `tests/fixtures/tle/`:

1. `assumed_decimal_sgp4_exporter.json` pins the **encoding** direction
   (`f64 -> 8-char TLE field`): python-sgp4's `export_tle` / `_abbreviate_rate`
   formats `value * 10` with `'{: 4.4e}'` and rewrites the exponent (`'+0'` for
   B*, `'-0'` for the second mean-motion derivative) for exponents `-9..=9`,
   uses exact-decimal half-to-even rounding at exponent `-9` below `1e-10`
   (and signed zero when those digits are `00000`), and records `null` above
   exponent `9`. Every exporter B* spelling in `[1e-10, 1e9)` (and zero) is
   checked against `export_tle` and checked to re-export identically after a
   `Satrec.twoline2rv` decode.

2. `assumed_decimal_sgp4_decoder.json` pins the **decoding** direction
   (`8-char TLE field -> f64`): Vallado's `SGP4.cpp` (`twoline2rv`) evaluates
   `satrec.nddot = satrec.nddot * pow(10.0, nexp)` (then divides by
   `xpdotp * 1440.0 * 1440.0`) and `satrec.bstar = satrec.bstar * pow(10.0, ibexp)`
   through `portable_pow` (`libm::pow`). Before writing the fixture, this script
   exhaustively checks all 3,800,000 combinations of sign (`' '`, `'-'`),
   five-digit mantissa (`00000..=99999`), and exponent (`-9..=9`) against
   `Satrec.twoline2rv` for both B* and `nddot`. The fixture records exact bits
   across every exponent, sign, leading-zero form, blank-digit `nddot` form,
   catalog `-5` fields, and the STARLINK-6062 propagation state.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import random
import struct
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import sgp4
from sgp4 import vallado_cpp
from sgp4.api import WGS72, Satrec, accelerated
from sgp4.exporter import _abbreviate_rate, export_tle

HERE = Path(__file__).resolve().parent
FIXTURE_DIR = HERE.parent / "tests/fixtures/tle"
EXPORTER_OUT = FIXTURE_DIR / "assumed_decimal_sgp4_exporter.json"
DECODER_OUT = FIXTURE_DIR / "assumed_decimal_sgp4_decoder.json"
SHIM_SOURCE = HERE / "portable-math" / "math.rs"
SOURCE_SHA256 = {
    "extension/SGP4.cpp": "3374ec9c642aafea9f87764da19ea03afc4570288b85626d87813687223b2eab",
    "extension/SGP4.h": "2a5ec44e059a52b3173d78d9a28bda8142b4f6497c1eb16febc2cea4b5006b0c",
    "extension/wrapper.cpp": "aff502ac0be545a53a8a460cddd33ec1ac50af3e24e2c2198b72290a84daba21",
}
FIELDS = {"bstar": "+0", "mean_motion_double_dot": "-0"}

ISS_L1_TEMPLATE = "1 25544U 98067A   18184.80969102  .00001614 {nddot} {bstar} 0  9990"
ISS_L2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"

STARLINK_6062_L1 = "1 56104U 23046M   26339.31874403 -.00000048  00000+0  77850-5 0  9998"
STARLINK_6062_L2 = "2 56104  43.0030  72.9335 0001388 275.6692  84.4001 15.27577226203426"
# 2026-12-07T06:36:00Z (1796625360000000 unix microseconds) as split Julian date.
STARLINK_6062_UNIX_US = 1_796_625_360_000_000
STARLINK_6062_JD_WHOLE = 2_461_381.0
STARLINK_6062_JD_FRACTION = 0.775


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def f64_u64(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def require_preloaded_shim():
    lib = ctypes.CDLL(None)
    if getattr(lib, "portable_math_flush_counts", None) is None:
        raise SystemExit("the portable libm shim is not preloaded")
    portable_pow = lib.portable_pow
    portable_pow.argtypes = [ctypes.c_double, ctypes.c_double]
    portable_pow.restype = ctypes.c_double
    return portable_pow


def provenance() -> dict:
    if sgp4.__version__ != "2.22" or not accelerated:
        raise SystemExit("needs python-sgp4 2.22 with its compiled extension")
    extension = Path(os.environ["SGP4_EXTENSION"]).resolve()
    if Path(vallado_cpp.__file__).resolve() != extension:
        raise SystemExit(f"loaded {vallado_cpp.__file__}, not the build at {extension}")
    source_dir = Path(os.environ["SGP4_SOURCE_DIR"])
    sources = {}
    for name, expected in SOURCE_SHA256.items():
        actual = hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} SHA-256 {actual}, expected {expected}")
        sources[name] = actual
    return {
        "generator": "fixtures-generators/generate_tle_assumed_decimal.sh",
        "sgp4_version": sgp4.__version__,
        "sgp4_sdist": "sgp4-2.22.tar.gz from PyPI",
        "sgp4_sdist_sha256": os.environ["SGP4_SDIST_SHA256"],
        "source_sha256": sources,
        "compiler": os.environ["SGP4_CXX_VERSION"],
        "build_flags": os.environ["SGP4_CXX_FLAGS"],
        "extension_math_imports": os.environ["SGP4_EXTENSION_IMPORTS"].split(),
        "portable_math_shim": {
            "crate": "geometry-oracle-math",
            "libm_version": "0.2.16",
            "linked_and_preloaded": True,
            "source_sha256": hashlib.sha256(SHIM_SOURCE.read_bytes()).hexdigest(),
        },
        "platform": f"{platform.system()} {platform.machine()}, "
        f"{platform.python_implementation()} {platform.python_version()}",
    }


def spelling(value: float, zero_exponent: str) -> str | None:
    text = _abbreviate_rate(value * 10.0, zero_exponent)[:-1]
    formatted = "{0: 4.4e}".format(value * 10.0)
    exponent = int(formatted.split("e")[1])
    if exponent > 9:
        return None
    if exponent >= -9:
        assert len(text) == 8, (value, text)
        return text
    sign = "-" if math.copysign(1.0, value) < 0 else " "
    digits = Decimal(abs(value)).quantize(Decimal("1e-14"), rounding=ROUND_HALF_EVEN)
    digits = f"{digits:.14f}"[-5:]
    if digits == "00000":
        return f"{sign}00000{zero_exponent}"
    return f"{sign}{digits}-9"


def export_tle_bstar(value: float) -> str:
    sat = Satrec()
    sat.sgp4init(
        WGS72,
        "i",
        5,
        18441.785,
        value,
        0.0,
        0.0,
        0.1859667,
        5.7904160274885,
        0.5980929187319,
        0.3373093125574,
        0.0472294454407,
        6.0863854713832,
    )
    return export_tle(sat)[0][53:61]


def decode_fields(nddot_field: str, bstar_field: str) -> tuple[float, float]:
    l1 = ISS_L1_TEMPLATE.format(nddot=nddot_field, bstar=bstar_field)
    sat = Satrec.twoline2rv(l1, ISS_L2, WGS72)
    return sat.nddot, sat.bstar


def exact_ties(rng: random.Random) -> list[float]:
    """Values `v` with `v * 10` exactly halfway between two five-digit mantissas."""
    ties = []
    while len(ties) < 400:
        if rng.random() < 0.5:
            t = (rng.randrange(10000, 100000) + 0.5) * 10.0 ** rng.randrange(0, 5)
        else:
            k = rng.randrange(1, 24)
            t = rng.randrange(1, 2**20) * 2 + 1
            t = t / 2.0**k
        d = Decimal(t).normalize()
        if len(d.as_tuple().digits) != 6 or d.as_tuple().digits[-1] != 5:
            continue
        for v in (t / 10.0, -t / 10.0):
            if Decimal(v * 10.0) == Decimal(t) * (1 if v > 0 else -1):
                ties.append(v)
    return ties


def build_exporter_cases() -> list[dict]:
    rng = random.Random(0x7E1E)
    values = [
        0.0, -0.0, 3.21675e-9, 8233.15, 2.5e-14, -2.5e-14, 1.5e-14, 3.5e-14,
        1.0e-10, 9.999996e-11, 9.99995e-11, 0.99999e-9, 0.999996e-9,
        -2.3456789e-12, 4.0e-15, -4.0e-15, 5.0e-15, 6.0e-15, 5.0e-11,
        1.009e-5, 3.1745e-5, 1.7172e-4, 0.5, -0.5, 0.099999, 0.0999996,
        0.999994e9, 0.999995e9, 0.999996e9, 1.0e9, 1.0e12,
        2.2250738585072014e-308, -5e-324,
        7.785e-6, -8.2275e-6,
    ]
    values += exact_ties(rng)
    for _ in range(4000):
        v = 10.0 ** rng.uniform(-20.0, 12.0) * rng.choice((1.0, -1.0))
        if rng.random() < 0.4:
            v = float(f"{v:.{rng.randrange(0, 7)}e}")
        values.append(v)

    cases = []
    for v in values:
        case = {"value": f64_bits(v)}
        for field, zero in FIELDS.items():
            case[field] = spelling(v, zero)
        if v == 0.0 or (case["bstar"] is not None and 1e-10 <= abs(v) < 1e9):
            exported = export_tle_bstar(v)
            assert exported == case["bstar"], (v, exported, case["bstar"])
            # Decoding the exported B* through twoline2rv and re-exporting keeps
            # the exact same spelling.
            _, decoded_bstar = decode_fields(" 00000-0", exported)
            reexported = export_tle_bstar(decoded_bstar)
            assert reexported == exported, (v, exported, decoded_bstar, reexported)
        cases.append(case)
    return cases


def verify_exhaustive_decode(portable_pow) -> dict:
    """Check every (sign, 5-digit mantissa, exponent -9..=9) against twoline2rv."""
    xpdotp = 1440.0 / (2.0 * math.pi)
    nddot_denom = xpdotp * 1440.0 * 1440.0
    checked = 0
    for exp in range(-9, 10):
        exp_str = f"+{exp}" if exp >= 0 else f"-{abs(exp)}"
        scale = portable_pow(10.0, float(exp))
        for sign_ch, sign_val in ((" ", 1.0), ("-", -1.0)):
            for m in range(100_000):
                field = f"{sign_ch}{m:05d}{exp_str}"
                nddot, bstar = decode_fields(field, field)
                mant = float(f"0.{m:05d}")
                expected_bstar = sign_val * mant * scale
                expected_nddot = expected_bstar / nddot_denom
                if f64_u64(bstar) != f64_u64(expected_bstar):
                    raise AssertionError(
                        f"bstar mismatch for {field!r}: {bstar.hex()} != {expected_bstar.hex()}"
                    )
                if f64_u64(nddot) != f64_u64(expected_nddot):
                    raise AssertionError(
                        f"nddot mismatch for {field!r}: {nddot.hex()} != {expected_nddot.hex()}"
                    )
                checked += 1
    assert checked == 3_800_000
    return {
        "exponents": [-9, 9],
        "mantissas": 100_000,
        "signs": [" ", "-"],
        "fields_checked": checked,
        "bstar_mismatches": 0,
        "nddot_mismatches": 0,
    }


def build_decoder_cases() -> list[dict]:
    rng = random.Random(0xDEC0DE)
    boundary_mantissas = [
        "00000", "00001", "00005", "01009", "01234", "05000",
        "10000", "12345", "31745", "50000", "77850", "99999",
    ]
    exp_tokens = [f"-{e}" for e in range(9, 0, -1)] + ["-0", "+0"] + [f"+{e}" for e in range(1, 10)]
    seen: set[str] = set()
    fields: list[str] = []

    def add(field: str) -> None:
        if field not in seen:
            seen.add(field)
            fields.append(field)

    for exp_tok in exp_tokens:
        for mant in boundary_mantissas:
            for sign_ch in (" ", "-", "+"):
                add(f"{sign_ch}{mant}{exp_tok}")
        for _ in range(40):
            sign_ch = rng.choice((" ", "-", "+"))
            mant = f"{rng.randrange(100_000):05d}"
            add(f"{sign_ch}{mant}{exp_tok}")

    for catalog_field in (
        " 77850-5", " 26989-5", " 31586-5", " 49190-5",
        "-82275-5", " 35942-5", " 81888-5", " 76267-5",
    ):
        add(catalog_field)

    cases = []
    for field in fields:
        nddot, bstar = decode_fields(field, field)
        cases.append({
            "field": field,
            "bstar_bits": f64_bits(bstar),
            "satrec_nddot_bits": f64_bits(nddot),
        })

    # Blank mantissa/exponent digits are accepted for nddot only (Vallado twoline2rv).
    for nddot_only in ("        ", "- 1234- ", "  1234-5", "+00000- ", "-   50-5"):
        nddot, _ = decode_fields(nddot_only, " 00000+0")
        cases.append({
            "field": nddot_only,
            "bstar_bits": None,
            "satrec_nddot_bits": f64_bits(nddot),
        })
    return cases


def build_starlink_6062_case() -> dict:
    sat = Satrec.twoline2rv(STARLINK_6062_L1, STARLINK_6062_L2, WGS72)
    error, r, v = sat.sgp4(STARLINK_6062_JD_WHOLE, STARLINK_6062_JD_FRACTION)
    assert error == 0, error
    return {
        "name": "STARLINK-6062",
        "line1": STARLINK_6062_L1,
        "line2": STARLINK_6062_L2,
        "bstar_bits": f64_bits(sat.bstar),
        "satrec_nddot_bits": f64_bits(sat.nddot),
        "unix_us": STARLINK_6062_UNIX_US,
        "jd_whole_bits": f64_bits(STARLINK_6062_JD_WHOLE),
        "jd_fraction_bits": f64_bits(STARLINK_6062_JD_FRACTION),
        "position_km_bits": [f64_bits(c) for c in r],
        "velocity_km_s_bits": [f64_bits(c) for c in v],
    }


def main() -> None:
    portable_pow = require_preloaded_shim()
    header = provenance()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    exporter_cases = build_exporter_cases()
    exporter_lines = [json.dumps(case) for case in exporter_cases]
    exporter_body = (
        json.dumps(header)[:-1]
        + ', "cases": [\n'
        + ",\n".join(exporter_lines)
        + "\n]}\n"
    )
    EXPORTER_OUT.write_text(exporter_body, encoding="utf-8")

    exhaustive = verify_exhaustive_decode(portable_pow)
    decoder_cases = build_decoder_cases()
    starlink_6062 = build_starlink_6062_case()
    decoder_header = {
        **header,
        "exhaustive_check": exhaustive,
        "starlink_6062": starlink_6062,
    }
    decoder_lines = [json.dumps(case) for case in decoder_cases]
    decoder_body = (
        json.dumps(decoder_header)[:-1]
        + ', "cases": [\n'
        + ",\n".join(decoder_lines)
        + "\n]}\n"
    )
    DECODER_OUT.write_text(decoder_body, encoding="utf-8")


if __name__ == "__main__":
    main()
