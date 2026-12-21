#!/usr/bin/env python3
"""Generate Rust NRLMSISE-00 coefficient tables from the NRL Fortran source.

Reads ``BLOCK DATA GTD7BK`` from the official US Naval Research Laboratory
Fortran subroutine file ``nrlmsise00_sub.for`` (model stamp
``MSISE-00 01-FEB-02``; Picone, Hedin, Drob, and Aikin, "NRLMSISE-00 empirical
model of the atmosphere: Statistical comparisons and scientific issues,"
J. Geophys. Res., 2002), verifies its SHA-256 digest, and writes the Rust
source module ``crates/sidereon-core/src/astro/atmosphere/tables.rs``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import sys

FORTRAN_URL = (
    "https://spdf.gsfc.nasa.gov/pub/models/old_nonpublic/"
    "old_models_from_nssdc/atmospheric/msis/nrlmsise00/nrlmsise00_sub.for"
)
FORTRAN_SHA256 = "5fc43b10dbd88bdbfbb7c3cf49b9a10ce1016f6183fd3b7396205d43d4ae9f0e"


def verify_sha256(path: pathlib.Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FORTRAN_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch for {path}: got {digest}, expected {FORTRAN_SHA256}"
        )


def parse_block_data(path: pathlib.Path) -> dict[str, list[str]]:
    """Extract raw Fortran float tokens for each DATA array in BLOCK DATA GTD7BK."""
    lines = path.read_text(encoding="ascii").splitlines()
    try:
        start = next(
            i for i, line in enumerate(lines) if "BLOCK DATA GTD7BK" in line
        )
    except StopIteration as exc:
        raise SystemExit("BLOCK DATA GTD7BK not found") from exc

    statements: list[str] = []
    current: str | None = None
    for line in lines[start:]:
        if not line or line[0] in ("C", "c", "*", "!"):
            continue
        is_continuation = len(line) > 5 and line[5] not in (" ", "0")
        body = line[6:72]
        if is_continuation:
            if current is None:
                raise SystemExit(f"unexpected continuation line: {line!r}")
            current += " " + body
        else:
            if current is not None:
                statements.append(current)
            current = body
    if current is not None:
        statements.append(current)

    arrays: dict[str, list[str]] = {}
    for stmt in statements:
        match = re.match(r"^\s*DATA\s+([A-Z0-9]+)\s*/([^/]+)/\s*$", stmt)
        if not match:
            continue
        name, payload = match.group(1), match.group(2)
        if name in ("IMR", "ISDATE", "NAME"):
            continue
        tokens = [tok.strip() for tok in payload.split(",") if tok.strip()]
        # Validate every token is an explicit floating-point literal with no repeat count.
        for tok in tokens:
            if "*" in tok:
                raise SystemExit(f"unexpected repeat token in {name}: {tok!r}")
            float(tok)
        arrays[name] = tokens
    return arrays


def format_rust_float(token: str) -> str:
    """Format a Fortran scientific-notation literal as a canonical Rust f64 literal."""
    val = float(token)
    if val == 0.0:
        return "0.0"
    # Preserve the Fortran decimal spelling in lowercase 'e' while checking bit equality.
    m = re.fullmatch(r"([+-]?)(\d+\.\d+)[Ee]([+-]?\d+)", token)
    if not m:
        raise SystemExit(f"unexpected numeric literal format: {token!r}")
    sign, mantissa, exp_str = m.group(1), m.group(2), m.group(3)
    exp = int(exp_str)
    mantissa_trimmed = mantissa.rstrip("0")
    if mantissa_trimmed.endswith("."):
        mantissa_trimmed += "0"
    prefix = "-" if sign == "-" else ""
    if exp == 0:
        candidate = f"{prefix}{mantissa_trimmed}"
    else:
        candidate = f"{prefix}{mantissa_trimmed}e{exp}"
    if float(candidate) != val:
        raise SystemExit(f"float formatting mismatch: {token!r} -> {candidate!r}")
    return candidate


def format_1d(name: str, values: list[str], indent: str = "    ") -> list[str]:
    out = ["#[rustfmt::skip]", f"pub(super) static {name}: [f64; {len(values)}] = ["]
    for tok in values:
        out.append(f"{indent}{format_rust_float(tok)},")
    out.append("];")
    return out


def format_2d(
    name: str, rows: list[list[str]], indent: str = "    "
) -> list[str]:
    cols = len(rows[0])
    assert all(len(r) == cols for r in rows)
    out = ["#[rustfmt::skip]", f"pub(super) static {name}: [[f64; {cols}]; {len(rows)}] = ["]
    for row in rows:
        out.append(f"{indent}[")
        for tok in row:
            out.append(f"{indent}{indent}{format_rust_float(tok)},")
        out.append(f"{indent}],")
    out.append("];")
    return out


def build_tables_source(arrays: dict[str, list[str]]) -> str:
    def concat(names: list[str], expected: int) -> list[str]:
        out: list[str] = []
        for n in names:
            out.extend(arrays[n])
        if len(out) != expected:
            raise SystemExit(f"{names}: expected {expected} elements, got {len(out)}")
        return out

    pt = concat(["PT1", "PT2", "PT3"], 150)
    pd = [concat([f"P{c}1", f"P{c}2", f"P{c}3"], 150) for c in "ABCDEFGHI"]
    ps = concat(["PJ1", "PJ2", "PJ3"], 150)
    pk1 = concat(["PK1"], 50)
    pdl = [pk1[:25], pk1[25:]]
    ptm = concat(["PTM"], 10)
    pdm_flat = concat(["PDM"], 80)
    pdm = [pdm_flat[10 * i : 10 * (i + 1)] for i in range(8)]
    ptl = [concat([f"P{c}1", f"P{c}2"], 100) for c in "LMNO"]
    pma = [concat([f"P{c}1", f"P{c}2"], 100) for c in "PQRSUVWXYZ"]
    sam = concat(["PAA1", "PAA2"], 100)
    pavgm = concat(["PAVGM"], 10)

    lines: list[str] = [
        "//! NRLMSISE-00 empirical model coefficient tables.",
        "//!",
        "//! Generated directly from `BLOCK DATA GTD7BK` of the US Naval Research",
        "//! Laboratory Fortran source `nrlmsise00_sub.for` (model stamp",
        "//! `MSISE-00 01-FEB-02`; Picone, Hedin, Drob, and Aikin, J. Geophys. Res.,",
        "//! 2002) by",
        "//! `fixtures-generators/astrodynamics/generate_nrlmsise00_tables.py`.",
        "//!",
        "//! Two-dimensional arrays are stored in column-major order matching the",
        "//! Fortran `COMMON` layout: Fortran `PD(i, j)` corresponds to `PD[j - 1][i - 1]`.",
        "",
        "#[cfg(test)]",
        "mod tests;",
        "",
    ]

    sections = [
        format_1d("PT", pt),
        format_2d("PD", pd),
        format_1d("PS", ps),
        format_2d("PDL", pdl),
        format_1d("PTM", ptm),
        format_2d("PDM", pdm),
        format_2d("PTL", ptl),
        format_2d("PMA", pma),
        ["#[cfg_attr(not(test), allow(dead_code))]"] + format_1d("SAM", sam),
        format_1d("PAVGM", pavgm),
    ]
    for idx, section in enumerate(sections):
        if idx > 0:
            lines.append("")
        lines.extend(section)
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fortran",
        type=pathlib.Path,
        default=os.environ.get("NRLMSISE00_FORTRAN"),
        help="Path to nrlmsise00_sub.for (or set NRLMSISE00_FORTRAN)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="Output path for tables.rs (defaults to stdout)",
    )
    args = parser.parse_args()
    if args.fortran is None:
        raise SystemExit(
            f"Pass --fortran or set NRLMSISE00_FORTRAN to nrlmsise00_sub.for ({FORTRAN_URL})"
        )
    verify_sha256(args.fortran)
    arrays = parse_block_data(args.fortran)
    source = build_tables_source(arrays)
    if args.output is not None:
        args.output.write_text(source, encoding="utf-8")
    else:
        sys.stdout.write(source)


if __name__ == "__main__":
    main()
