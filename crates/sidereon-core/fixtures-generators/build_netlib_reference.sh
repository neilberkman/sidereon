#!/usr/bin/env bash
# Reference LAPACK 3.12.1 (LAPACK, BLAS and CBLAS) as the FlexiBLAS backend for
# the NumPy references that statistics_reference.py verifies.
#
#     build_netlib_reference.sh <dest>
#
# C and Fortran compile with -ffp-contract=off -fno-fast-math, and the build
# fails if a library holds a fused multiply-add instruction. gfortran writes
# the absolute path of xerbla.f into the libraries for its WRITE statement, so
# the build always runs in the same directory, and no RPATH is written. The
# libraries' bytes then do not depend on <dest>. <dest>/lib holds the
# libraries. <dest>/libnetlib_reference.so, the backend to give as
# NETLIB_REFERENCE, is an empty library that needs LAPACK, CBLAS and BLAS from
# $ORIGIN/lib. LAPACK_ARCHIVE may name an already downloaded v3.12.1 tarball.
set -euo pipefail

[[ $# -eq 1 ]] || { printf 'usage: %s <dest>\n' "$0" >&2; exit 2; }
mkdir -p "$1"
dest="$(cd "$1" && pwd)"
build=/tmp/netlib-reference-3.12.1
mkdir "$build" || { printf '%s is in use\n' "$build" >&2; exit 1; }
trap 'rm -rf "$build"' EXIT

archive="${LAPACK_ARCHIVE:-$build/lapack-3.12.1.tar.gz}"
if [[ ! -f "$archive" ]]; then
    curl --fail --location --silent --show-error \
        https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.12.1.tar.gz -o "$archive"
fi
printf '%s  %s\n' 2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422 "$archive" \
    | sha256sum --check --status
mkdir "$build/src"
tar -xzf "$archive" -C "$build/src" --strip-components=1

fp_flags='-ffp-contract=off -fno-fast-math'
cmake -S "$build/src" -B "$build/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DCBLAS=ON -DLAPACKE=OFF -DBUILD_TESTING=OFF \
    -DCMAKE_C_FLAGS="$fp_flags" -DCMAKE_Fortran_FLAGS="$fp_flags" \
    -DCMAKE_SKIP_RPATH=ON -DCMAKE_INSTALL_PREFIX="$dest" -DCMAKE_INSTALL_LIBDIR=lib \
    > "$build/configure.log" 2>&1 || { tail -n 60 "$build/configure.log" >&2; exit 1; }
cmake --build "$build/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" \
    > "$build/build.log" 2>&1 || { tail -n 60 "$build/build.log" >&2; exit 1; }
cmake --install "$build/build" > "$build/install.log" 2>&1 \
    || { tail -n 60 "$build/install.log" >&2; exit 1; }

libs=("$dest/lib/liblapack.so.3.12.0" "$dest/lib/libblas.so.3.12.0" "$dest/lib/libcblas.so.3.12.0")
for lib in "${libs[@]}"; do
    # aarch64 FMADD, FMSUB, FNMADD, FNMSUB, FMLA, FMLS and the SVE forms;
    # x86-64 VFMADD, VFMSUB, VFNMADD and VFNMSUB in every operand order.
    fused="$(objdump -d "$lib" \
        | grep -c -w -E 'fn?m(add|sub|ad|sb)|fml[as]|vfn?m(add|sub)[0-9a-z]*' || true)"
    if [[ "$fused" != 0 ]]; then
        printf '%s holds %s fused multiply-add instructions\n' "$lib" "$fused" >&2
        exit 1
    fi
done

: > "$build/empty.c"
(cd "$build" && cc -shared -fPIC -o "$dest/libnetlib_reference.so" empty.c \
    -Wl,--no-as-needed -L"$dest/lib" -llapack -lcblas -lblas -Wl,-rpath,'$ORIGIN/lib')

uname -m
cc --version | head -n 1
gfortran --version | head -n 1
ld --version | head -n 1
(cd "$dest" && sha256sum libnetlib_reference.so lib/liblapack.so.3.12.0 \
    lib/libblas.so.3.12.0 lib/libcblas.so.3.12.0)
