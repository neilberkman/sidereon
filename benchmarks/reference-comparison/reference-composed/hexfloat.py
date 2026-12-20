"""Exact IEEE-754 binary64 bit helpers and pinned-environment verification."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import re
import struct
import subprocess
from pathlib import Path

LIBM_VERSION = "0.2.16"
PROJ_VERSION = "9.3.0"
PYPROJ_VERSION = "3.6.1"
PROJ_LIBRARY_SHA256 = "a9d08b8b8fc7f728a55efdab2b605133b55dfa58536e33af440f3a2159651a47"
GDAL_VERSION = "3.10.3"
SKYFIELD_VERSION = "1.54"
NUMPY_VERSION = "2.5.5"
SGP4_VERSION = "2.22"
OREKIT_VERSION = "13.1.10"
HIPPARCHUS_VERSION = "4.0.3"
OREKIT_JAR_SHA256 = {
    "orekit-13.1.10.jar": "fa1bce7ce87ee53764597b139cd7f4cef0e6be851fd0e81878b4432853832f53",
    "hipparchus-core-4.0.3.jar": "5af54dc3c21b8d85e1264157ee91d93fa67e68c825cfb38834dc2bbb9b0f6583",
    "hipparchus-geometry-4.0.3.jar": "19594d5106ec6a46951e859e2924bfcade02a834c06c56bd3d2130a74f0fbb7e",
    "hipparchus-ode-4.0.3.jar": "75f0f0b3fdcd99d13e9c394b7ae809cce5a9c22f1c14b1b90a5109ed951467fe",
    "hipparchus-optim-4.0.3.jar": "4bc0dbb5c6d5fefda5db9d92141c6cbb807174a1d491a85df46bcc57a67b8992",
    "hipparchus-stat-4.0.3.jar": "8b066e3060dc119efcce241fb0720a3b9e59c026d0f5fe9e70abfd5e22d3817b",
    "hipparchus-filtering-4.0.3.jar": "279eece43411f372bd8340355cb89101def0bf9b1b6824231b76181d1ec63a81",
    "hipparchus-fitting-4.0.3.jar": "3712c3b4f43d9c12bf7b7aad187764f4b3c09cc962504899d8951eb310b1e4be",
}
FORBIDDEN_PLATFORM_LIBM = (
    "sin",
    "cos",
    "sincos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "pow",
    "exp",
    "sqrt",
)
REQUIRED_PORTABLE_RTKLIB_SYMBOLS = (
    "portable_sin",
    "portable_cos",
    "portable_tan",
    "portable_asin",
    "portable_atan",
    "portable_atan2",
    "portable_pow",
    "portable_sqrt",
)

REQUIRED_COMPILER_FLAGS = ("-ffp-contract=off", "-fno-fast-math")
UNSAFE_SWITCHES = (
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-freciprocal-math",
    "-ffp-contract=fast",
    "-ffp-contract=on",
)


class EnvironmentMismatch(RuntimeError):
    """Raised when the active library build or math environment is not the pinned one."""


def f64_to_hex(value: float) -> str:
    """Encode an IEEE-754 binary64 float as 16 lowercase hex digits (big-endian bit pattern)."""
    return f"{struct.unpack('<Q', struct.pack('<d', float(value)))[0]:016x}"


def hex_to_f64(word: str) -> float:
    """Decode 16 hex digits (optional 0x prefix) into the exact binary64 float."""
    cleaned = word[2:] if word.startswith(("0x", "0X")) else word
    if len(cleaned) != 16:
        raise ValueError(f"expected 16 hex digits for binary64, got {word!r}")
    return struct.unpack("<d", struct.pack("<Q", int(cleaned, 16)))[0]


def hex_to_u64(word: str) -> int:
    """Parse 16 hex digits (optional 0x prefix) as an unsigned 64-bit integer."""
    cleaned = word[2:] if word.startswith(("0x", "0X")) else word
    if len(cleaned) != 16:
        raise ValueError(f"expected 16 hex digits for binary64, got {word!r}")
    return int(cleaned, 16)


def ordered_bits(bits: int) -> int:
    """Map IEEE-754 binary64 bit pattern to a monotone signed-magnitude integer key."""
    if bits & (1 << 63):
        return ~(bits & ((1 << 63) - 1))
    return bits


def ulp_distance(hex_a: str, hex_b: str) -> int | None:
    """Exact ULP distance between two binary64 hex words, or None if either is non-finite.

    Distinguishes +0.0 and -0.0: same bits -> 0; opposite-sign zeros -> 1.
    """
    ua = hex_to_u64(hex_a)
    ub = hex_to_u64(hex_b)
    if ua == ub:
        return 0
    fa = hex_to_f64(hex_a)
    fb = hex_to_f64(hex_b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return None
    if fa == 0.0 and fb == 0.0:
        return 1
    return abs(ordered_bits(ua) - ordered_bits(ub))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def recorded_switches(path: Path) -> list[str]:
    """Strings of the ELF .GCC.command.line section written by -frecord-gcc-switches."""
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


def verify_elf_switches(path: Path, required: tuple[str, ...] = REQUIRED_COMPILER_FLAGS) -> list[str]:
    switches = recorded_switches(path)
    for line in switches:
        options = line.split()
        missing = [flag for flag in required if flag not in options]
        unsafe = [flag for flag in UNSAFE_SWITCHES if flag in options]
        if missing or unsafe:
            raise EnvironmentMismatch(
                f"{path.name} has an object compiled without {missing} or with {unsafe}: {line}"
            )
    return switches


def shim_libm_version(repo_root: Path) -> str:
    lock = (
        repo_root
        / "crates"
        / "sidereon-core"
        / "fixtures-generators"
        / "portable-math"
        / "Cargo.lock"
    ).read_text()
    match = re.search(r'name = "libm"\nversion = "([^"]+)"', lock)
    return match.group(1) if match else "unknown"


class PreloadedShim:
    """Verify the preloaded portable-math shim and read its intercepted call counts."""

    def __init__(self, repo_root: Path, shimmed_symbols: tuple[str, ...]) -> None:
        self.counts = os.environ.get("PORTABLE_MATH_COUNTS_FILE", "")
        if not self.counts:
            raise EnvironmentMismatch("PORTABLE_MATH_COUNTS_FILE must name the shim count file")
        process = ctypes.CDLL(None)
        try:
            self.flush = process.portable_math_flush_counts
        except AttributeError:
            raise EnvironmentMismatch("the portable-math shim is not preloaded") from None
        self.path = symbol_owner(self.flush)
        for name in shimmed_symbols:
            owner = symbol_owner(getattr(process, name))
            if owner != self.path:
                raise EnvironmentMismatch(f"{name} resolves to {owner}, not the shim {self.path}")
        version = shim_libm_version(repo_root)
        if version != LIBM_VERSION:
            raise EnvironmentMismatch(f"the shim uses libm {version}, expected {LIBM_VERSION}")

    def read(self) -> dict[str, int]:
        self.flush()
        path = Path(self.counts)
        if not path.exists():
            return {}
        counts = {}
        for line in path.read_text().splitlines():
            if line.strip():
                name, count = line.split()
                counts[name] = int(count)
        return counts


def _nm_symbols(path: Path, args: list[str]) -> set[str]:
    try:
        out = subprocess.check_output(["nm", *args, str(path)], text=True)
    except (OSError, subprocess.CalledProcessError) as err:
        raise EnvironmentMismatch(f"nm failed on {path}: {err}") from None
    symbols = set()
    for line in out.splitlines():
        parts = line.split()
        if parts:
            symbols.add(parts[-1].split("@")[0])
    return symbols


def verify_pinned_rtklib_binary(path: Path, repo_root: Path) -> dict:
    """Verify a pinned RTKLIB binary's switches, portable-math linkage, and absence of platform libm."""
    if not path.is_file():
        raise EnvironmentMismatch(f"missing pinned RTKLIB binary: {path}")
    version = shim_libm_version(repo_root)
    if version != LIBM_VERSION:
        raise EnvironmentMismatch(f"portable-math uses libm {version}, expected {LIBM_VERSION}")
    switches = verify_elf_switches(path)
    undefined = _nm_symbols(path, ["-u"])
    bad_imports = sorted(sym for sym in FORBIDDEN_PLATFORM_LIBM if sym in undefined)
    if bad_imports:
        raise EnvironmentMismatch(
            f"{path.name} imports platform libm symbols {bad_imports}; "
            "pinned RTKLIB must link portable-math with -DORACLE_MATH_TAN"
        )
    defined = _nm_symbols(path, ["--defined-only"])
    missing_portable = sorted(sym for sym in REQUIRED_PORTABLE_RTKLIB_SYMBOLS if sym not in defined)
    if missing_portable:
        raise EnvironmentMismatch(
            f"{path.name} is missing linked portable-math symbols {missing_portable}"
        )
    return {
        "binary_file": path.name,
        "binary_sha256": sha256_file(path),
        "libm_version": version,
        "recorded_switches_count": len(switches),
        "verified_portable_symbols": list(REQUIRED_PORTABLE_RTKLIB_SYMBOLS),
    }


def verify_orekit_classpath(orekit_cp: str) -> dict[str, str]:
    """Verify every pinned Orekit 13.1.10 / Hipparchus 4.0.3 jar on the classpath by SHA-256."""
    found: dict[str, Path] = {}
    for raw_entry in orekit_cp.split(os.pathsep):
        entry = raw_entry.strip()
        if not entry:
            continue
        if entry.endswith("/*") or entry.endswith("\\*"):
            parent = Path(entry[:-2])
            if parent.is_dir():
                for jar in sorted(parent.glob("*.jar")):
                    found[jar.name] = jar
        else:
            for match in glob.glob(entry):
                p = Path(match)
                if p.is_file() and p.suffix == ".jar":
                    found[p.name] = p

    verified: dict[str, str] = {}
    for name, expected in OREKIT_JAR_SHA256.items():
        jar = found.get(name)
        if jar is None or not jar.is_file():
            raise EnvironmentMismatch(f"missing pinned jar {name} on OREKIT_CP")
        actual = sha256_file(jar)
        if actual != expected:
            raise EnvironmentMismatch(
                f"{name} SHA-256 is {actual}, expected {expected}"
            )
        verified[name] = actual
    return verified
