#!/usr/bin/env bash
# Write tests/fixtures/frame_catalog/plate_motion_proj.json from pyproj 3.8.0
# on PROJ 9.8.1: ITRF2014:<PLATE>, ITRF2020:<PLATE>, and ITRF2020:<PLATE>_T.
#
# Usage, from crates/sidereon-core:
#     fixtures-generators/generate_plate_motion_proj.sh proj-9.8.1.tar.gz \
#         pyproj-3.8.0.tar.gz sqlite-autoconf-3550000.tar.gz
#
# The archives are the PROJ 9.8.1 release, pyproj 3.8.0's source distribution
# from PyPI, and the SQLite 3.55.0 amalgamation; their SHA-256 values are
# checked below. SQLite is linked statically into libproj.
#
# PROJ and SQLite are compiled with -ffp-contract=off -fno-fast-math and
# compiler switch recording (-frecord-gcc-switches on Linux,
# -frecord-command-line on macOS), so libproj records the switches of every
# compiled object. pyproj is built from the source distribution against that
# PROJ in a virtual environment holding only requirements-plate-motion-proj.txt.
# On Linux, the portable-math shim (libm 0.2.16) is also preloaded. Before it
# constructs a transformer or writes, the generator verifies the pyproj and PROJ
# versions, the runtime version and recorded compiler switches of the single
# loaded libproj, and that it is not a wheel-bundled library.
#
# PLATE_MOTION_PROJ_BUILD names a build directory to keep and reuse; otherwise
# a temporary one is removed on exit.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
proj_archive=${1:?PROJ 9.8.1 release archive (proj-9.8.1.tar.gz) required}
pyproj_archive=${2:?pyproj 3.8.0 source archive (pyproj-3.8.0.tar.gz) required}
sqlite_archive=${3:?SQLite 3.55.0 archive (sqlite-autoconf-3550000.tar.gz) required}
python_executable=${PYTHON:-python3}
requirements="$here/requirements-plate-motion-proj.txt"
host_os=$(uname -s)

if [[ $host_os == Darwin ]]; then
    flags=(-ffp-contract=off -fno-fast-math -frecord-command-line)
    ar_flags=rcs
    libproj_file=libproj.dylib
else
    flags=(-ffp-contract=off -fno-fast-math -frecord-gcc-switches)
    ar_flags=rcsD
    libproj_file=libproj.so
fi

check_sha256() {
    local actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$1" | cut -d ' ' -f 1)
    else
        actual=$(shasum -a 256 "$1" | cut -d ' ' -f 1)
    fi
    if [[ $actual != "$2" ]]; then
        echo "$(basename "$1") SHA-256 is $actual, expected $2" >&2
        exit 1
    fi
}
check_sha256 "$proj_archive" af5b731c145c1d13c4e3b4eeb7d167e94e845e440f71e3496b4ed8dae0291960
check_sha256 "$pyproj_archive" efa59725bba68bf97fa808b61302df32934acdceb6a5c92a8dd0e71dc266a876
check_sha256 "$sqlite_archive" 1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8

if [[ -n ${PLATE_MOTION_PROJ_BUILD:-} ]]; then
    mkdir -p "$PLATE_MOTION_PROJ_BUILD"
    build=$(cd "$PLATE_MOTION_PROJ_BUILD" && pwd)
else
    build=$(mktemp -d)
    trap 'rm -rf "$build"' EXIT
fi

cflags="${flags[*]} -ffile-prefix-map=$build=."
sqlite="$build/sqlite"
prefix="$build/stage/usr/local"
venv="$build/venv"

if [[ ! -e $sqlite/libsqlite3.a ]]; then
    rm -rf "$sqlite"
    mkdir -p "$sqlite"
    tar -xzf "$sqlite_archive" -C "$sqlite" --strip-components=1
    mkdir -p "$sqlite/include"
    cp "$sqlite/sqlite3.h" "$sqlite/sqlite3ext.h" "$sqlite/include/"
    (
        cd "$sqlite"
        cc -O2 $cflags -fPIC -c sqlite3.c -o sqlite3.o
        ar "$ar_flags" libsqlite3.a sqlite3.o
        cc -O2 $cflags shell.c sqlite3.o -o sqlite3 -lm
    )
fi

if [[ ! -e $prefix/lib/$libproj_file ]]; then
    [[ -d $build/proj-9.8.1 ]] || tar -xzf "$proj_archive" -C "$build"
    cmake_extra=()
    if [[ $host_os == Darwin ]]; then
        cmake_extra+=(-DCMAKE_INSTALL_NAME_DIR="$prefix/lib")
    else
        cmake_extra+=(-DCMAKE_SKIP_RPATH=ON)
    fi
    cmake -S "$build/proj-9.8.1" -B "$build/proj-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib \
        "${cmake_extra[@]}" \
        -DCMAKE_C_FLAGS="$cflags" -DCMAKE_CXX_FLAGS="$cflags" \
        -DBUILD_TESTING=OFF -DBUILD_APPS=OFF \
        -DENABLE_TIFF=OFF -DENABLE_CURL=OFF \
        -DSQLite3_INCLUDE_DIR="$sqlite/include" -DSQLite3_LIBRARY="$sqlite/libsqlite3.a" \
        -DEXE_SQLITE3="$sqlite/sqlite3"
    cmake --build "$build/proj-build" -j "${JOBS:-4}"
    DESTDIR="$build/stage" cmake --install "$build/proj-build"
fi

[[ -x $venv/bin/python ]] || "$python_executable" -m venv "$venv"
if ! "$venv/bin/python" -m pip show --quiet pyproj 2>/dev/null; then
    mkdir -p "$build/sdist"
    cp "$pyproj_archive" "$build/sdist/"
    grep -v -e '^#' -e '^pyproj==' "$requirements" > "$build/build-requirements.txt"
    "$venv/bin/python" -m pip install --no-deps --only-binary :all: \
        -r "$build/build-requirements.txt"
    PROJ_DIR="$prefix" PROJ_VERSION=9.8.1 CFLAGS="${flags[*]}" "$venv/bin/python" -m pip install \
        --no-deps --no-build-isolation --no-cache-dir --no-index --find-links "$build/sdist" \
        "$(grep '^pyproj==' "$requirements")"
fi

if [[ $host_os == Linux ]]; then
    cargo build --offline --release --features preload \
        --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
    LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
        PORTABLE_MATH_COUNTS_FILE="$build/counts" \
        PROJ_DATA="$prefix/share/proj" PROJ_NETWORK=OFF \
        "$venv/bin/python" -I "$here/generate_plate_motion_proj.py" "${@:4}"
else
    PROJ_DATA="$prefix/share/proj" PROJ_NETWORK=OFF \
        "$venv/bin/python" -I "$here/generate_plate_motion_proj.py" "${@:4}"
fi
