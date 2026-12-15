#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/static_reference_station_assembly.json: the
# carrier coordinate, geodetic position, baseline length, ENU covariance and
# per-epoch residual RMS the static reference station reports for fixed and
# float carrier baselines (see generate_static_reference_station.py).
#
# usage: RTKLIB_DEMO5_SRC=... PYTHON=... ./generate_static_reference_station.sh
#
# RTKLIB_DEMO5_SRC is the `src` directory of a clean RTKLIB demo5 checkout at
# 75a2e562, whose rtkcmn.c gives `covenu` with the scalar matrix routines (no
# LAPACK). PYTHON runs NumPy 2.5.5 and Skyfield 1.54. NumPy loads FlexiBLAS
# 3.5.0 with its NETLIB 3.12.1 backend, built here with -ffp-contract=off
# -fno-fast-math, and every C library elementary function comes from the
# portable libm 0.2.16 preload.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
demo5="$(cd "${RTKLIB_DEMO5_SRC:?set RTKLIB_DEMO5_SRC to RTKLIB demo5 src at 75a2e562}" && pwd -P)"
demo5_revision=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$demo5" == "$(git -C "$demo5/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$demo5/.." rev-parse HEAD)" == "$demo5_revision" ]]
[[ -z "$(git -C "$demo5/.." status --porcelain --untracked-files=all -- src)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

fp_flags='-ffp-contract=off -fno-fast-math'
archive="$build/flexiblas-3.5.0.tar.gz"
curl --fail --location --silent --show-error \
    https://codeload.github.com/mpimd-csc/flexiblas/tar.gz/refs/tags/v3.5.0 -o "$archive"
printf '%s  %s\n' 175bd4ad7b44348c5dc0531c7a0169ad451cbc9a3d018dd17f01d4a0d0244680 "$archive" \
    | sha256sum --check --status
tar -xf "$archive" -C "$build"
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
options=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -fPIC -w
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3)
cc "${options[@]}" "-I$demo5" -include "$here/portable-math/math.h" \
    -shared -o "$build/rtkcmn.so" "$demo5"/{rtkcmn,trace}.c \
    -L"$build/math/release" -Wl,-rpath,"$build/math/release" -lgeometry_oracle_math -lm

PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 FLEXIBLAS=netlib \
    LD_LIBRARY_PATH="$build/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    STATION_NETLIB_LIBDIR="$build/install/lib" STATION_NETLIB_FP_FLAGS="$fp_flags" \
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    STATION_RTKLIB="$build/rtkcmn.so" STATION_RTKLIB_REVISION="$demo5_revision" \
    STATION_RTKLIB_CFLAGS="${options[*]} -I\$RTKLIB_DEMO5_SRC -include portable-math/math.h" \
    "${PYTHON:-python3}" "$here/generate_static_reference_station.py"
