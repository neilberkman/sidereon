#!/usr/bin/env python3
"""ECEF-to-geodetic reference values from pyproj 3.6.1 on PROJ 9.3.0.

``Transformer.from_crs(EPSG:4978, EPSG:4979, always_xy=True).transform`` is
applied to the committed ECEF inputs (``ecef_bits``). Case IDs and order are
kept; only ``lonlatalt_bits`` and the provenance are rewritten. Inputs in
``SIGNED_ZERO_INPUTS`` that the fixture lacks are appended with the next IDs.
Output order is (longitude_deg, latitude_deg, altitude_m).

Run through ``generate_geodetic_proj.sh``, which builds PROJ 9.3.0 with
``-ffp-contract=off -fno-fast-math``, builds pyproj from the pins in
``requirements-geodetic-proj.txt`` against it, and preloads the portable-math
shim (libm 0.2.16) with ``PORTABLE_MATH_COUNTS_FILE`` set.

Before any transformer exists or any file is written, the generator checks
the pyproj and PROJ versions, then the libproj the process loaded: its
SHA-256, its runtime version and the compiler switches recorded in it. It
also checks that ``hypot``, ``atan`` and ``atan2`` resolve to the shim. PROJ's
``geodetic()`` calls ``atan2`` once per point, so the shim must serve exactly
one ``atan2`` per case during the transforms; the counts are recorded.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import re
import struct
import tempfile
from pathlib import Path

PYPROJ_VERSION = "3.6.1"
PROJ_VERSION = "9.3.0"
# libproj.so.25.9.3.0 as generate_geodetic_proj.sh builds it with GCC 16.2.1
# on aarch64 Linux.
PROJ_LIBRARY_SHA256 = "a9d08b8b8fc7f728a55efdab2b605133b55dfa58536e33af440f3a2159651a47"
COMPILER_FLAGS = ("-ffp-contract=off", "-fno-fast-math")
UNSAFE_SWITCHES = (
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-freciprocal-math",
    "-ffp-contract=fast",
    "-ffp-contract=on",
)
LIBM_VERSION = "0.2.16"
# The conversion's transcendental calls; sqrt is correctly rounded.
SHIMMED = ("atan", "atan2", "hypot")
OPERATION = "EPSG:4978 to EPSG:4979, always_xy=True"
PIPELINE = (
    "proj=pipeline step inv proj=cart ellps=WGS84 "
    "step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m"
)
# y = -0.0 with x >= +0.0, where atan2 gives -0.0. PROJ's inverse step adds
# the prime meridian and central meridian, both 0.0, so the longitude is
# +0.0; with x < 0 it stays -180. A latitude of -0.0 is kept.
SIGNED_ZERO_INPUTS = (
    (6_378_137.0, -0.0, 0.0),
    (6_378_137.0, -0.0, -0.0),
    (0.0, -0.0, 6_356_752.314245179),
    (-6_378_137.0, -0.0, 0.0),
)
SCHEMA = "astrodynamics-geodetic-proj-v1"

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "tests" / "fixtures" / "geodetic" / "geodetic_proj.json"
SHIM = HERE / "portable-math"


class EnvironmentMismatch(RuntimeError):
    pass


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def f64_from_bits(text: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(text, 16)))[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_versions(pyproj) -> None:
    found = {"pyproj": pyproj.__version__, "PROJ": pyproj.proj_version_str}
    for name, expected in (("pyproj", PYPROJ_VERSION), ("PROJ", PROJ_VERSION)):
        if found[name] != expected:
            raise EnvironmentMismatch(
                f"{name} {expected} is required, found {name} {found[name]} "
                f"(pyproj {found['pyproj']}, PROJ {found['PROJ']})"
            )


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def symbol_owner(symbol) -> Path:
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = (ctypes.c_void_p, ctypes.POINTER(DlInfo))
    info = DlInfo()
    if not dladdr(ctypes.cast(symbol, ctypes.c_void_p), ctypes.byref(info)):
        raise EnvironmentMismatch(f"cannot identify the library providing {symbol.__name__}")
    return Path(os.fsdecode(info.filename)).resolve(strict=True)


class ProjInfo(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_int),
        ("minor", ctypes.c_int),
        ("patch", ctypes.c_int),
        ("release", ctypes.c_char_p),
        ("version", ctypes.c_char_p),
        ("searchpath", ctypes.c_char_p),
        ("paths", ctypes.c_void_p),
        ("path_count", ctypes.c_size_t),
    ]


def loaded_proj_library() -> Path:
    """The one libproj mapped into this process, as the file it was mapped from."""
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        raise EnvironmentMismatch("the loaded PROJ library is identified through /proc/self/maps")
    mapped = {}
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libproj"):
            mapped[fields[5]] = int(fields[4])
    if len(mapped) != 1:
        raise EnvironmentMismatch(
            f"expected one loaded PROJ library, found {sorted(mapped) or 'none'}"
        )
    (name, inode), = mapped.items()
    path = Path(name)
    if not path.is_file() or path.stat().st_ino != inode:
        raise EnvironmentMismatch(f"{name} on disk is not the loaded PROJ library")
    return path


def recorded_switches(path: Path) -> list[str]:
    """Strings of the ELF section that -frecord-gcc-switches writes."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise EnvironmentMismatch(f"{path} is not a 64-bit little-endian ELF file")
    (section_offset,) = struct.unpack_from("<Q", data, 0x28)
    entry_size, count, names_index = struct.unpack_from("<HHH", data, 0x3A)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)
        for index in range(count)
    ]
    names = sections[names_index][4]
    for name, _, _, _, offset, size, *_ in sections:
        start = names + name
        if data[start : data.index(b"\0", start)] == b".GCC.command.line":
            return [part.decode() for part in data[offset : offset + size].split(b"\0") if part]
    raise EnvironmentMismatch(f"{path} records no compiler switches")


def verify_proj_library() -> dict:
    path = loaded_proj_library()
    digest = sha256(path)
    if digest != PROJ_LIBRARY_SHA256:
        raise EnvironmentMismatch(
            f"{path.name} SHA-256 is {digest}, the pinned build is {PROJ_LIBRARY_SHA256}"
        )
    library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    library.proj_info.restype = ProjInfo
    runtime = library.proj_info().version.decode()
    if runtime != PROJ_VERSION:
        raise EnvironmentMismatch(f"loaded PROJ reports {runtime}, expected {PROJ_VERSION}")
    switches = recorded_switches(path)
    for line in switches:
        options = line.split()
        missing = [flag for flag in COMPILER_FLAGS if flag not in options]
        unsafe = [flag for flag in UNSAFE_SWITCHES if flag in options]
        if missing or unsafe:
            raise EnvironmentMismatch(
                f"{path.name} has an object compiled without {missing} or with {unsafe}: {line}"
            )
    return {
        "file": path.name,
        "sha256": digest,
        "runtime_version": runtime,
        "compiler_flags": " ".join(COMPILER_FLAGS),
        "recorded_switches": switches,
    }


def shim_libm_version() -> str:
    lock = (SHIM / "Cargo.lock").read_text()
    match = re.search(r'name = "libm"\nversion = "([^"]+)"', lock)
    return match.group(1) if match else "unknown"


class PreloadedShim:
    def __init__(self) -> None:
        self.counts = os.environ.get("PORTABLE_MATH_COUNTS_FILE", "")
        if not self.counts:
            raise EnvironmentMismatch("PORTABLE_MATH_COUNTS_FILE must name the shim's count file")
        process = ctypes.CDLL(None)
        try:
            self.flush = process.portable_math_flush_counts
        except AttributeError:
            raise EnvironmentMismatch("the portable-math shim is not preloaded") from None
        self.path = symbol_owner(self.flush)
        for name in SHIMMED:
            owner = symbol_owner(getattr(process, name))
            if owner != self.path:
                raise EnvironmentMismatch(f"{name} resolves to {owner}, not the shim {self.path}")
        version = shim_libm_version()
        if version != LIBM_VERSION:
            raise EnvironmentMismatch(f"the shim uses libm {version}, expected {LIBM_VERSION}")

    def read(self) -> dict[str, int]:
        self.flush()
        counts = {}
        for line in Path(self.counts).read_text().splitlines():
            name, count = line.split()
            counts[name] = int(count)
        return counts


def fixture_inputs(path: Path) -> list[tuple[int, list[str]]]:
    doc = json.loads(path.read_text())
    inputs = [(case["id"], case["ecef_bits"]) for case in doc["cases"]]
    present = [bits for _, bits in inputs]
    next_id = max(case_id for case_id, _ in inputs) + 1
    for xyz in SIGNED_ZERO_INPUTS:
        bits = [f64_bits(value) for value in xyz]
        if bits not in present:
            inputs.append((next_id, bits))
            next_id += 1
    return inputs


def write_atomically(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        handle.write(text)
    os.replace(handle.name, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    fixture = parser.parse_args().fixture

    import pyproj

    try:
        check_versions(pyproj)
        library = verify_proj_library()
        shim = PreloadedShim()
    except EnvironmentMismatch as error:
        raise SystemExit(f"{Path(__file__).name}: {error}") from None
    inputs = fixture_inputs(fixture)

    transformer = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4978), pyproj.CRS.from_epsg(4979), always_xy=True
    )
    if transformer.definition != PIPELINE:
        raise SystemExit(f"unexpected operation {transformer.definition!r}")
    before = shim.read()
    cases = []
    for case_id, ecef_bits in inputs:
        xyz = [f64_from_bits(value) for value in ecef_bits]
        if [f64_bits(value) for value in xyz] != ecef_bits:
            raise SystemExit(f"case {case_id}: ECEF bits do not round-trip")
        lonlatalt = [float(value) for value in transformer.transform(*xyz, errcheck=True)]
        if not all(math.isfinite(value) for value in lonlatalt):
            raise SystemExit(f"case {case_id}: PROJ returned {lonlatalt}")
        cases.append(
            {
                "id": case_id,
                "ecef_bits": ecef_bits,
                "lonlatalt_bits": [f64_bits(value) for value in lonlatalt],
            }
        )
    after = shim.read()
    intercepted = {name: after.get(name, 0) - before.get(name, 0) for name in sorted(after)}
    if any(intercepted.get(name, 0) <= 0 for name in SHIMMED) or intercepted["atan2"] != len(cases):
        raise SystemExit(
            f"the shim served {intercepted} during {len(cases)} transforms; "
            "every PROJ atan2, atan and hypot call must reach it"
        )

    payload = {
        "schema": SCHEMA,
        "pyproj_version": pyproj.__version__,
        "proj_version": pyproj.proj_version_str,
        "operation": OPERATION,
        "provenance": {
            "generator": "fixtures-generators/generate_geodetic_proj.sh",
            "pipeline": transformer.definition,
            "proj_library": library,
            "math": {
                "shim": "geometry-oracle-math, preloaded",
                "libm_version": LIBM_VERSION,
                "shim_source_sha256": sha256(SHIM / "math.rs"),
                "shim_library_sha256": sha256(shim.path),
                "intercepted_during_transform": {
                    name: count for name, count in intercepted.items() if count > 0
                },
            },
            "python": platform.python_version(),
            "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()),
        },
        "cases": cases,
    }
    write_atomically(fixture, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {fixture}")


if __name__ == "__main__":
    main()
