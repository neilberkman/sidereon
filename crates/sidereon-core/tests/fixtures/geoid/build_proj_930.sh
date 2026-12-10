#!/usr/bin/env bash
# Build the PROJ 9.3.0 shared libraries whose SHA-256 digests the geoid
# generators check.
#
# usage: build_proj_930.sh PROJ_TARBALL SQLITE_TARBALL OUTPUT_DIR [FP_CONTRACT]
#
#   PROJ_TARBALL    https://download.osgeo.org/proj/proj-9.3.0.tar.gz
#   SQLITE_TARBALL  https://www.sqlite.org/2025/sqlite-autoconf-3490100.tar.gz
#   FP_CONTRACT     off (the default) or on
#
# PROJ is a CMake Release build with -ffp-contract=FP_CONTRACT for C and C++.
# With off, every multiplication and addition is rounded separately. With on,
# GCC contracts a multiplication and an addition only within one expression,
# so each `value += sample * weight` step of the vertical-grid interpolation
# is one fused multiply-add and the first product is rounded. SQLite
# is linked statically and no run path is recorded, so the library does not
# depend on the build directory. The pinned libraries were built on AArch64
# Linux with GCC 16.2.1 and CMake 4.3.0; another compiler can produce different
# bytes.
set -euo pipefail

proj_sha256=91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d
sqlite_sha256=106642d8ccb36c5f7323b64e4152e9b719f7c0215acf5bfeac3d5e7f97b59254

[[ $# -eq 3 || $# -eq 4 ]] || {
    echo "usage: $0 PROJ_TARBALL SQLITE_TARBALL OUTPUT_DIR [off|on]" >&2
    exit 2
}
fp_contract="${4:-off}"
[[ "$fp_contract" == off || "$fp_contract" == on ]] || {
    echo "FP_CONTRACT must be off or on, got $fp_contract" >&2
    exit 2
}
proj_tarball="$(realpath "$1")"
sqlite_tarball="$(realpath "$2")"
mkdir -p "$3"
output="$(realpath "$3")"
echo "$proj_sha256  $proj_tarball" | sha256sum --check --quiet
echo "$sqlite_sha256  $sqlite_tarball" | sha256sum --check --quiet

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
tar -xzf "$sqlite_tarball" -C "$work"
tar -xzf "$proj_tarball" -C "$work"

(
    cd "$work/sqlite-autoconf-3490100"
    CFLAGS="-O2 -fPIC" ./configure --prefix="$work/sqlite" --disable-shared --disable-readline
    make -j"$(nproc)" install
)

cmake -S "$work/proj-9.3.0" -B "$work/build" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-ffp-contract=$fp_contract" \
    -DCMAKE_CXX_FLAGS="-ffp-contract=$fp_contract" \
    -DCMAKE_SKIP_RPATH=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_APPS=OFF \
    -DBUILD_TESTING=OFF \
    -DENABLE_TIFF=OFF \
    -DENABLE_CURL=OFF \
    -DNLOHMANN_JSON_ORIGIN=internal \
    -DSQLITE3_INCLUDE_DIR="$work/sqlite/include" \
    -DSQLITE3_LIBRARY="$work/sqlite/lib/libsqlite3.a" \
    -DEXE_SQLITE3="$work/sqlite/bin/sqlite3"
cmake --build "$work/build" --target proj -j"$(nproc)"

cp "$work/build/lib/libproj.so.25.9.3.0" "$output/"
sha256sum "$output/libproj.so.25.9.3.0"
