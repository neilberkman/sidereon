#!/usr/bin/env python3
"""Plate-motion reference coordinates from pyproj 3.8.0 on PROJ 9.8.1.

Evaluates PROJ's built-in ``ITRF2014:<PLATE>``, ``ITRF2020:<PLATE>``, and
``ITRF2020:<PLATE>_T`` Helmert rate definitions across all 11 ITRF2014 plates
and all 13 ITRF2020 plates (with and without the Table 2 origin-rate bias) at
representative ITRF2020 GNSS station coordinates and multiple epoch spans.

Run through ``generate_plate_motion_proj.sh``, which verifies the SHA-256 of
the PROJ 9.8.1, pyproj 3.8.0, and SQLite 3.55.0 source archives, builds PROJ
with ``-ffp-contract=off -fno-fast-math`` and compiler switch recording, and
builds pyproj from source in an isolated virtual environment pinned by
``requirements-plate-motion-proj.txt``.

Before constructing any transformer or writing the fixture, this script checks
the ``pyproj`` and ``PROJ`` versions and inspects the single loaded ``libproj``
shared library: its runtime ``proj_info`` version, that it is not a bundled
wheel copy, and that every recorded compiler command line in the binary
contains ``-ffp-contract=off`` and ``-fno-fast-math`` with no unsafe math
flags.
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

SCHEMA = "sidereon-plate-motion-proj-v1"
PYPROJ_VERSION = "3.8.0"
PROJ_VERSION = "9.8.1"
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
ARCHIVE_SHA256 = {
    "proj-9.8.1.tar.gz": "af5b731c145c1d13c4e3b4eeb7d167e94e845e440f71e3496b4ed8dae0291960",
    "pyproj-3.8.0.tar.gz": "efa59725bba68bf97fa808b61302df32934acdceb6a5c92a8dd0e71dc266a876",
    "sqlite-autoconf-3550000.tar.gz": "1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8",
}
LIBM_VERSION = "0.2.16"

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "tests" / "fixtures" / "frame_catalog" / "plate_motion_proj.json"
SHIM = HERE / "portable-math"

# Representative station coordinates (metres, ITRF2020 epoch 2015.0 from
# IERS ITRF2020_GNSS.SSC.txt), one per plate.
PLATE_STATIONS = {
    "AMUR": ("DAEJ", (-3120042.2393, 4084614.7813, 3764026.8149)),
    "ANTA": ("DAV1", (486854.5772, 2285099.1987, -5914955.7170)),
    "ARAB": ("BAHR", (3633908.4663, 4425275.6467, 2799861.7661)),
    "AUST": ("ALIC", (-4052052.5495, 4212836.0196, -2545104.8664)),
    "CARB": ("CN00", (2874042.9025, -5356829.4151, 1923453.5737)),
    "EURA": ("WTZR", (4075580.3962, 931853.9685, 4801568.2342)),
    "INDI": ("IISC", (1337936.0605, 6070317.1278, 1427877.1385)),
    "NAZC": ("ISPA", (-1881703.0235, -5359979.9224, -2890599.2938)),
    "NOAM": ("GODE", (1130773.5950, -4831253.5766, 3994200.4467)),
    "NUBI": ("MAS1", (5439192.1762, -1522055.3012, 2953454.9910)),
    "PCFC": ("MKEA", (-5464105.3348, -2495165.7631, 2148291.5131)),
    "SOAM": ("BRAZ", (4115014.0688, -4550641.6148, -1741443.8358)),
    "SOMA": ("SEY1", (3602870.3833, 5238174.5642, -516275.3083)),
}

ITRF2014_PLATES = (
    "ANTA",
    "ARAB",
    "AUST",
    "EURA",
    "INDI",
    "NAZC",
    "NOAM",
    "NUBI",
    "PCFC",
    "SOAM",
    "SOMA",
)

ITRF2020_PLATES = (
    "AMUR",
    "ANTA",
    "ARAB",
    "AUST",
    "CARB",
    "EURA",
    "INDI",
    "NAZC",
    "NOAM",
    "NUBI",
    "PCFC",
    "SOAM",
    "SOMA",
)

# Epoch transitions (from_epoch_year, to_epoch_year): forward, backward, fractional, zero.
EPOCH_TRANSITIONS = (
    (2010.0, 2025.0),
    (2015.0, 2000.5),
    (2015.0, 2026.75),
    (2020.0, 2020.0),
)


class EnvironmentMismatch(RuntimeError):
    pass


def f64_bits(value: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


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
    if maps.is_file():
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

    if platform.system() == "Darwin":
        process = ctypes.CDLL(None)
        process._dyld_image_count.restype = ctypes.c_uint32
        process._dyld_get_image_name.argtypes = (ctypes.c_uint32,)
        process._dyld_get_image_name.restype = ctypes.c_char_p
        loaded = []
        for idx in range(process._dyld_image_count()):
            raw = process._dyld_get_image_name(idx)
            if raw:
                candidate = os.fsdecode(raw)
                if Path(candidate).name.startswith("libproj"):
                    loaded.append(candidate)
        unique = sorted(set(loaded))
        if len(unique) != 1:
            raise EnvironmentMismatch(
                f"expected one loaded PROJ library, found {unique or 'none'}"
            )
        path = Path(unique[0])
        if not path.is_file():
            raise EnvironmentMismatch(f"{path} on disk is not the loaded PROJ library")
        return path

    raise EnvironmentMismatch(
        f"unsupported platform {platform.system()!r} for identifying the loaded PROJ library"
    )


def recorded_switches_elf(data: bytes, path: Path) -> list[str]:
    """Strings of the ELF section that -frecord-gcc-switches writes."""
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


def recorded_switches_macho(data: bytes, path: Path) -> list[str]:
    """Strings of the Mach-O section that -frecord-command-line writes."""
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IIIIIIII", data, 0)
    if magic != 0xFEEDFACF:
        raise EnvironmentMismatch(f"{path} is not a 64-bit little-endian Mach-O file")
    offset = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, offset)
        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack_from("<I", data, offset + 64)[0]
            sect_off = offset + 72
            for _ in range(nsects):
                sectname = data[sect_off : sect_off + 16].split(b"\0", 1)[0]
                segname = data[sect_off + 16 : sect_off + 32].split(b"\0", 1)[0]
                _, size, fileoff = struct.unpack_from("<QQI", data, sect_off + 32)
                if segname in (b"__TEXT", b"__LLVM") and sectname in (
                    b"__command_line",
                    b"__cmdline",
                ):
                    raw = data[fileoff : fileoff + size]
                    lines = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
                    if lines:
                        return lines
                sect_off += 80
        offset += cmdsize
    raise EnvironmentMismatch(f"{path} records no compiler switches")


def recorded_switches(path: Path) -> tuple[str, list[str]]:
    data = path.read_bytes()
    if data[:6] == b"\x7fELF\x02\x01":
        return "elf:.GCC.command.line", recorded_switches_elf(data, path)
    if data[:4] == b"\xcf\xfa\xed\xfe":
        return "macho:__TEXT,__command_line", recorded_switches_macho(data, path)
    raise EnvironmentMismatch(f"{path} is neither a 64-bit ELF nor 64-bit Mach-O binary")


def verify_proj_library() -> dict:
    path = loaded_proj_library()
    if any(part in (".dylibs", "pyproj.libs", "proj_dir") for part in path.parts):
        raise EnvironmentMismatch(
            f"refusing wheel-bundled PROJ library {path.name}; build PROJ {PROJ_VERSION} "
            "from source with generate_plate_motion_proj.sh"
        )
    digest = sha256(path)
    library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    library.proj_info.restype = ProjInfo
    runtime = library.proj_info().version.decode()
    if runtime != PROJ_VERSION:
        raise EnvironmentMismatch(f"loaded PROJ reports {runtime}, expected {PROJ_VERSION}")
    section, switches = recorded_switches(path)
    if not switches:
        raise EnvironmentMismatch(f"{path.name} records no compiler switches")
    for line in switches:
        options = line.split()
        missing = [flag for flag in COMPILER_FLAGS if flag not in options]
        unsafe = [flag for flag in UNSAFE_SWITCHES if flag in options]
        if missing or unsafe:
            raise EnvironmentMismatch(
                f"{path.name} has an object compiled without {missing} or with {unsafe}"
            )
    return {
        "file": path.name,
        "sha256": digest,
        "runtime_version": runtime,
        "compiler_flags": " ".join(COMPILER_FLAGS),
        "recorded_switch_section": section,
        "recorded_switch_objects_verified": len(switches),
    }


def shim_libm_version() -> str:
    lock = (SHIM / "Cargo.lock").read_text()
    match = re.search(r'name = "libm"\nversion = "([^"]+)"', lock)
    return match.group(1) if match else "unknown"


class OptionalPreloadedShim:
    def __init__(self) -> None:
        self.counts = os.environ.get("PORTABLE_MATH_COUNTS_FILE", "")
        if not self.counts:
            if platform.system() == "Linux":
                raise EnvironmentMismatch(
                    "PORTABLE_MATH_COUNTS_FILE must name the portable-math shim count file on Linux"
                )
            self.flush = None
            return
        process = ctypes.CDLL(None)
        try:
            self.flush = process.portable_math_flush_counts
        except AttributeError:
            raise EnvironmentMismatch("the portable-math shim is not preloaded") from None
        version = shim_libm_version()
        if version != LIBM_VERSION:
            raise EnvironmentMismatch(f"the shim uses libm {version}, expected {LIBM_VERSION}")

    def read(self) -> dict[str, int] | None:
        if self.flush is None:
            return None
        self.flush()
        counts = {}
        for line in Path(self.counts).read_text().splitlines():
            name, count = line.split()
            counts[name] = int(count)
        return counts


def write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        shim = OptionalPreloadedShim()
    except EnvironmentMismatch as error:
        raise SystemExit(f"{Path(__file__).name}: {error}") from None

    models = [
        ("ITRF2014-PMM", "ITRF2014", "", ITRF2014_PLATES),
        ("ITRF2020-PMM", "ITRF2020", "_T", ITRF2020_PLATES),
        ("ITRF2020-PMM-rotation-only", "ITRF2020", "", ITRF2020_PLATES),
    ]

    before = shim.read()
    cases = []
    pipelines = {}
    for model_name, init_file, suffix, plates in models:
        for plate in plates:
            station, xyz = PLATE_STATIONS[plate]
            proj_entry = f"{init_file}:{plate}{suffix}"
            for from_epoch, to_epoch in EPOCH_TRANSITIONS:
                tr = pyproj.Transformer.from_pipeline(
                    f"+init={proj_entry} +t_epoch={from_epoch!r}"
                )
                x2, y2, z2, t2 = tr.transform(xyz[0], xyz[1], xyz[2], to_epoch, errcheck=True)
                out = (float(x2), float(y2), float(z2))
                if not all(math.isfinite(v) for v in (*out, float(t2))):
                    raise SystemExit(f"{proj_entry} {from_epoch}->{to_epoch}: non-finite output")
                pipelines.setdefault(proj_entry, tr.definition)
                cases.append(
                    {
                        "model": model_name,
                        "proj_entry": proj_entry,
                        "plate": plate,
                        "station": station,
                        "from_epoch_year": from_epoch,
                        "to_epoch_year": to_epoch,
                        "input_bits": [f64_bits(v) for v in xyz],
                        "output_bits": [f64_bits(v) for v in out],
                    }
                )
    after = shim.read()

    provenance: dict = {
        "generator": "fixtures-generators/generate_plate_motion_proj.sh",
        "requirements": "fixtures-generators/requirements-plate-motion-proj.txt",
        "archives_sha256": ARCHIVE_SHA256,
        "proj_library": library,
        "arithmetic": "PROJ default small-angle position-vector Helmert (non-contracted IEEE-754 binary64; no transcendental calls in small-angle path)",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "pipelines": pipelines,
    }
    if before is not None and after is not None:
        intercepted = {
            name: after.get(name, 0) - before.get(name, 0)
            for name in sorted(after)
            if after.get(name, 0) - before.get(name, 0) > 0
        }
        provenance["math"] = {
            "shim": "geometry-oracle-math, preloaded",
            "libm_version": LIBM_VERSION,
            "intercepted_during_transform": intercepted,
        }

    payload = {
        "schema": SCHEMA,
        "pyproj_version": pyproj.__version__,
        "proj_version": pyproj.proj_version_str,
        "provenance": provenance,
        "cases": cases,
    }
    write_atomically(fixture, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(cases)} cases to {fixture}")


if __name__ == "__main__":
    main()
