#!/usr/bin/env bash
# NumPy 2.5.5 and SciPy 1.18.0 on FlexiBLAS 3.5.0 and netlib 3.12.1.
# PYTHON uses the same environment as generate_spp_trf_solution.sh.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

archive="$build/flexiblas-3.5.0.tar.gz"
curl --fail --location --silent --show-error \
    https://codeload.github.com/mpimd-csc/flexiblas/tar.gz/refs/tags/v3.5.0 -o "$archive"
printf '%s  %s\n' 175bd4ad7b44348c5dc0531c7a0169ad451cbc9a3d018dd17f01d4a0d0244680 "$archive" \
    | sha256sum --check --status
tar -xf "$archive" -C "$build"
fp_flags='-ffp-contract=off -fno-fast-math'
cmake -S "$build/flexiblas-3.5.0" -B "$build/netlib" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$build/install" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_C_FLAGS="$fp_flags" -DCMAKE_Fortran_FLAGS="$fp_flags" \
    -DLAPACK_API_VERSION=3.12.1 -DLAPACKE=OFF -DBLAS_AUTO_DETECT=OFF \
    -DTESTS=OFF -DEXAMPLES=OFF -DLTO=OFF > "$build/configure.log" 2>&1 \
    || { tail -n 60 "$build/configure.log" >&2; exit 1; }
cmake --build "$build/netlib" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" \
    > "$build/netlib.log" 2>&1 || { tail -n 60 "$build/netlib.log" >&2; exit 1; }
cmake --install "$build/netlib" > "$build/install.log" 2>&1 \
    || { tail -n 60 "$build/install.log" >&2; exit 1; }

cargo build --release --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_LIBRARY_PATH="$build/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    SOURCE_NETLIB_LIBDIR="$build/install/lib" SOURCE_NETLIB_FP_FLAGS="$fp_flags" \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    "${PYTHON:-python3}" "$here/generate_source_localization.py"
