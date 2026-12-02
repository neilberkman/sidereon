"""Lossless hexadecimal encoding and portable-math provenance helpers."""

import ctypes
import hashlib
import os
import platform
import struct
from pathlib import Path

SHIM_SOURCE = Path(__file__).resolve().parent / "portable-math" / "math.rs"


def bits(value):
    return struct.pack(">d", float(value)).hex()


def portable_math_provenance():
    """Flush and collect portable-math shim interception counts and libc info."""
    counts_path = os.environ.get("PORTABLE_MATH_COUNTS_FILE", "")
    if not counts_path:
        raise RuntimeError(
            "PORTABLE_MATH_COUNTS_FILE must be set when generating fixtures under LD_PRELOAD"
        )
    proc = ctypes.CDLL(None)
    flush = getattr(proc, "portable_math_flush_counts", None)
    if flush is None:
        raise RuntimeError(
            "portable-math LD_PRELOAD shim is not loaded (missing portable_math_flush_counts)"
        )
    flush()
    intercepted = {}
    for line in Path(counts_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            intercepted[parts[0]] = int(parts[1])
    if not intercepted:
        raise RuntimeError("portable-math shim recorded zero intercepted calls")
    return {
        "libc": " ".join(platform.libc_ver()),
        "portable_math_shim": {
            "crate": "geometry-oracle-math",
            "libm_version": "0.2.16",
            "source_sha256": hashlib.sha256(SHIM_SOURCE.read_bytes()).hexdigest(),
            "intercepted_functions": intercepted,
        },
    }
