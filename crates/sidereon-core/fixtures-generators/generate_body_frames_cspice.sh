#!/usr/bin/env bash
# Build the pinned CSPICE N0067 shared library with -O2 -ffp-contract=off
# -fno-fast-math and portable-math (libm 0.2.16), verify its symbols and lack
# of FMA contraction, and optionally run a body-frame fixture generator.
#
# Usage:
#     fixtures-generators/generate_body_frames_cspice.sh \
#         --cspice-archive /path/to/cspice.tar.Z \
#         [iau|pck|moon|surface|spk] [generator args...]
#
# Environment variables:
#     CSPICE_PORTABLE_BUILD  Directory to keep and reuse the built shared library.
#     PYTHON                 Python interpreter to invoke (default: python3).
#     JOBS                   Parallel compile jobs (default: 4).
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_executable="${PYTHON:-python3}"
jobs="${JOBS:-4}"

cspice_archive=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cspice-archive)
            cspice_archive="${2:?--cspice-archive requires a path}"
            shift 2
            ;;
        --cspice-archive=*)
            cspice_archive="${1#--cspice-archive=}"
            shift
            ;;
        *)
            break
            ;;
    esac
done

if [[ -z "$cspice_archive" ]]; then
    echo "usage: $0 --cspice-archive <cspice.tar.Z> [iau|pck|moon|surface] [args...]" >&2
    exit 2
fi
if [[ ! -f "$cspice_archive" ]]; then
    echo "CSPICE archive not found: $cspice_archive" >&2
    exit 1
fi

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

# Pinned SHA-256 digest of the official NAIF CSPICE N0067 64-bit source archive
# (MacM1_OSX_clang_64bit/package/cspice.tar.Z).
actual_sha="$(sha256_file "$cspice_archive")"
case "$actual_sha" in
    0deae048443e11ca4d093cac651d9785d4f2594631a183d85a3d58949f4d0aa9) ;;
    *)
        echo "unexpected CSPICE N0067 archive SHA-256: $actual_sha" >&2
        exit 1
        ;;
esac

if [[ -n "${CSPICE_PORTABLE_BUILD:-}" ]]; then
    mkdir -p "$CSPICE_PORTABLE_BUILD"
    build="$(cd "$CSPICE_PORTABLE_BUILD" && pwd)"
else
    build="$(mktemp -d)"
    trap 'rm -rf "$build"' EXIT
fi

os_name="$(uname -s)"
if [[ "$os_name" == "Darwin" ]]; then
    shared_lib="$build/libcspice_portable.dylib"
else
    shared_lib="$build/libcspice_portable.so"
fi
compile_flags=()
if [[ "${1:-}" == "spk" ]]; then
    shared_lib="${shared_lib%.*}_spk.${shared_lib##*.}"
    compile_flags=(-DORACLE_MATH_LOG -DORACLE_MATH_SPK)
fi

if [[ ! -f "$shared_lib" ]]; then
    # 1. Build portable-math static archive (libm 0.2.16).
    cargo build --locked --release \
        --manifest-path "$here/portable-math/Cargo.toml" \
        --target-dir "$build/math"
    math_lib="$build/math/release/libgeometry_oracle_math.a"

    # 2. Extract CSPICE N0067 source tree.
    src_root="$build/src"
    rm -rf "$src_root"
    mkdir -p "$src_root"
    tar -xzf "$cspice_archive" -C "$src_root"

    cspice_inc="$src_root/cspice/include"
    cspice_src="$src_root/cspice/src/cspice"
    obj_dir="$build/obj"
    rm -rf "$obj_dir"
    mkdir -p "$obj_dir"

    # 3. Compile all CSPICE objects without FP contraction and with portable-math.
    compile_one() {
        local src="$1"
        local base
        base="$(basename "$src" .c)"
        cc -c -std=gnu89 -w -O2 -ffp-contract=off -fno-fast-math -fPIC -DNON_UNIX_STDIO \
            -I"$cspice_inc" \
            -include "$here/portable-math/math.h" \
            "$src" -o "$obj_dir/$base.o" "${@:2}"
    }
    export -f compile_one
    export cspice_inc here obj_dir

    find "$cspice_src" -maxdepth 1 -name '*.c' -print0 \
        | LC_ALL=C sort -z \
        | xargs -0 -n 1 -P "$jobs" bash -c 'src="${@: -1}"; compile_one "$src" "${@:1:$#-1}"' _ "${compile_flags[@]}"

    # 4. Archive CSPICE objects and link into a shared library with portable-math.
    rm -f "$build/libcspice_portable.a"
    find "$obj_dir" -maxdepth 1 -name '*.o' -print0 \
        | LC_ALL=C sort -z \
        | xargs -0 ar rcs "$build/libcspice_portable.a"

    if [[ "$os_name" == "Darwin" ]]; then
        cc -dynamiclib \
            -Wl,-all_load "$build/libcspice_portable.a" "$math_lib" \
            -lm -o "$shared_lib"
    else
        cc -shared \
            -Wl,--whole-archive "$build/libcspice_portable.a" "$math_lib" -Wl,--no-whole-archive \
            -lm -o "$shared_lib"
    fi
fi

# 5. Verify portable symbols and zero FMA in CSPICE routines before running any generator.
CSPICE_SHARED_LIB="$shared_lib" "$python_executable" -c '
import sys, pathlib
sys.path.insert(0, sys.argv[1])
import spiceypy as sp
from cspice_portable import verify_cspice_portable
meta = verify_cspice_portable(sp)
print("Verified:", meta["toolkit"], meta["build_flags"], file=sys.stderr)
' "$here"

if [[ $# -eq 0 ]]; then
    printf '%s\n' "$shared_lib"
    exit 0
fi

mode="$1"
shift
case "$mode" in
    iau) generator="$here/generate_body_frames_iau.py" ;;
    pck) generator="$here/generate_body_frames_pck.py" ;;
    moon) generator="$here/generate_body_frames_moon.py" ;;
    surface) generator="$here/generate_body_frames_surface.py" ;;
    spk) generator="$here/generate_spk_segments.py" ;;
    *)
        echo "expected generator mode iau, pck, moon, surface, or spk; got $mode" >&2
        exit 2
        ;;
esac

CSPICE_SHARED_LIB="$shared_lib" exec "$python_executable" "$generator" "$@"
