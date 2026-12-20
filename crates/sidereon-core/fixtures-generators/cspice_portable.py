"""Verification helper for the pinned portable CSPICE N0067 shared library.

Every body-frame fixture generator calls ``verify_cspice_portable`` before
evaluating any kernel or writing any reference JSON. It refuses to stamp
``build_flags`` unless:

1. ``CSPICE_SHARED_LIB`` is set and points to the exact shared library loaded
   by the active CSPICE runtime.
2. ``tkvrsn("TOOLKIT")`` reports ``CSPICE_N0067``.
3. The loaded library exports the ``portable_*`` ``libm 0.2.16`` symbols and
   does not import undefined platform ``libm`` equivalents for them.
4. Disassembly of the library shows zero hardware FMA instructions inside
   CSPICE routines (verifying ``-ffp-contract=off``).
"""

import hashlib
import os
import pathlib
import re
import shutil
import subprocess

EXPECTED_TOOLKIT = "CSPICE_N0067"
PINNED_BUILD_FLAGS = (
    "-O2 -ffp-contract=off -fno-fast-math with portable libm 0.2.16 shim"
)

REQUIRED_PORTABLE_MATH = (
    "sin",
    "cos",
    "acos",
    "asin",
    "atan",
    "atan2",
    "sqrt",
    "pow",
    "exp",
)

FMA_MNEMONIC_RE = re.compile(
    r"(?:^|\s)(?:v?fn?m(?:add|sub)(?:132|213|231)?(?:sd|ss|pd|ps)?)\b"
)
DARWIN_SYM_RE = re.compile(r"^([A-Za-z0-9_$.]+):$")
ELF_SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:$")


def _is_non_cspice_runtime_symbol(sym: str) -> bool:
    """Allow runtime math symbols supplied by the portable math archive."""
    stripped = sym.lstrip("_")
    if stripped.startswith(("divdc3", "divsc3", "muldc3", "mulsc3")):
        return True
    if stripped in {"fma", "fmaf"} or "17compiler_builtins" in sym:
        return True
    if "4libm" in sym or "libm::" in sym:
        return True
    return False


def _verify_undefined_math_symbols(lib_path: pathlib.Path, names: tuple[str, ...]) -> None:
    nm_bin = shutil.which("nm")
    if not nm_bin:
        raise RuntimeError("`nm` is required to verify portable-math linkage")
    proc = subprocess.run(
        [nm_bin, "-u", str(lib_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    forbidden = set(names)
    leaked: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        sym = parts[-1].split("@")[0].lstrip("_")
        if sym in forbidden:
            leaked.add(sym)
    if leaked:
        raise RuntimeError(
            f"{lib_path.name} imports platform libm symbols instead of portable_*: "
            f"{sorted(leaked)}"
        )


def _verify_no_cspice_fma(lib_path: pathlib.Path) -> None:
    otool = shutil.which("otool")
    objdump = shutil.which("objdump") or shutil.which("llvm-objdump")
    if otool:
        cmd = [otool, "-tV", str(lib_path)]
        sym_re = DARWIN_SYM_RE
    elif objdump:
        cmd = [objdump, "-d", str(lib_path)]
        sym_re = ELF_SYM_RE
    else:
        raise RuntimeError(
            "`otool` or `objdump` is required to verify -ffp-contract=off (no FMA)"
        )

    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    current_sym = "<unknown>"
    offending: set[str] = set()
    for line in proc.stdout.splitlines():
        m = sym_re.match(line.strip())
        if m:
            current_sym = m.group(1)
            continue
        if "\t" not in line:
            continue
        # Inspect instruction text after the address/encoding column.
        inst = line.split("\t", 1)[1]
        if FMA_MNEMONIC_RE.search(inst):
            if not _is_non_cspice_runtime_symbol(current_sym):
                offending.add(current_sym)
                if len(offending) >= 10:
                    break
    if offending:
        raise RuntimeError(
            f"{lib_path.name} contains FMA instructions in CSPICE routines "
            f"(built without -ffp-contract=off?): {sorted(offending)}"
        )


def verify_cspice_portable(sp, extra_math: tuple[str, ...] = ()) -> dict[str, str]:
    """Verify the active CSPICE library is pinned N0067 with portable libm and no FMA."""
    env_lib = os.environ.get("CSPICE_SHARED_LIB", "").strip()
    if not env_lib:
        raise RuntimeError(
            "CSPICE_SHARED_LIB must be set to the pinned portable CSPICE N0067 "
            "shared library built by generate_body_frames_cspice.sh"
        )
    lib_path = pathlib.Path(env_lib).resolve(strict=True)
    if not lib_path.is_file():
        raise RuntimeError(f"CSPICE_SHARED_LIB is not a file: {lib_path}")

    toolkit = sp.tkvrsn("TOOLKIT")
    if toolkit != EXPECTED_TOOLKIT:
        raise RuntimeError(
            f"expected CSPICE toolkit {EXPECTED_TOOLKIT!r}, got {toolkit!r}"
        )

    lib = sp.utils.libspicehelper.libspice
    loaded_name = getattr(lib, "_name", None)
    if not loaded_name or pathlib.Path(loaded_name).resolve(strict=True) != lib_path:
        raise RuntimeError(
            f"active CSPICE library ({loaded_name!r}) does not match "
            f"CSPICE_SHARED_LIB ({str(lib_path)!r})"
        )

    names = REQUIRED_PORTABLE_MATH + extra_math
    missing_portable = [
        f"portable_{fn}"
        for fn in names
        if not hasattr(lib, f"portable_{fn}")
    ]
    if missing_portable:
        raise RuntimeError(
            f"{lib_path.name} is missing portable-math symbols: {missing_portable}"
        )

    _verify_undefined_math_symbols(lib_path, names)
    _verify_no_cspice_fma(lib_path)

    sha256 = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    return {
        "toolkit": toolkit,
        "build_flags": PINNED_BUILD_FLAGS,
        "cspice_shared_lib_sha256": sha256,
    }
