#!/usr/bin/env bash
# Write tests/fixtures/geodetic/geodetic_proj.json from pyproj 3.6.1 on
# PROJ 9.3.0: EPSG:4978 to EPSG:4979 with always_xy=True.
#
# Usage, from crates/sidereon-core:
#     fixtures-generators/generate_geodetic_proj.sh proj-9.3.0.tar.gz \
#         pyproj-3.6.1.tar.gz sqlite-autoconf-3550000.tar.gz
#
# The archives are the PROJ 9.3.0 release, pyproj 3.6.1's source distribution
# from PyPI and the SQLite 3.55.0 amalgamation; their SHA-256 values are
# checked below. SQLite is linked statically into libproj and only serves the
# EPSG database; the conversion does not use it.
#
# PROJ and SQLite are compiled with -ffp-contract=off -fno-fast-math and
# -frecord-gcc-switches, so the library records the switches of every object.
# pyproj is built from the source distribution against that PROJ, in a
# virtual environment holding only requirements-geodetic-proj.txt. The
# generator runs with the portable-math shim (libm 0.2.16) preloaded. Before
# it constructs a transformer or writes, it checks the pyproj and PROJ
# versions, the SHA-256, runtime version and recorded switches of the libproj
# the process loaded, and that hypot, atan and atan2 resolve to the shim.
#
# GEODETIC_PROJ_BUILD names a build directory to keep and reuse; otherwise a
# temporary one is removed on exit.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
proj_archive=${1:?PROJ 9.3.0 release archive (proj-9.3.0.tar.gz) required}
pyproj_archive=${2:?pyproj 3.6.1 source archive (pyproj-3.6.1.tar.gz) required}
sqlite_archive=${3:?SQLite 3.55.0 archive (sqlite-autoconf-3550000.tar.gz) required}
python_executable=${PYTHON:-python3}
requirements="$here/requirements-geodetic-proj.txt"
flags=(-ffp-contract=off -fno-fast-math -frecord-gcc-switches)

check_sha256() {
    local actual
    actual=$(sha256sum "$1" | cut -d ' ' -f 1)
    if [[ $actual != "$2" ]]; then
        echo "$(basename "$1") SHA-256 is $actual, expected $2" >&2
        exit 1
    fi
}
check_sha256 "$proj_archive" 91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d
check_sha256 "$pyproj_archive" 44aa7c704c2b7d8fb3d483bbf75af6cb2350d30a63b144279a09b75fead501bf
check_sha256 "$sqlite_archive" 1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8

if [[ -n ${GEODETIC_PROJ_BUILD:-} ]]; then
    mkdir -p "$GEODETIC_PROJ_BUILD"
    build=$(cd "$GEODETIC_PROJ_BUILD" && pwd)
else
    build=$(mktemp -d)
    trap 'rm -rf "$build"' EXIT
fi
# The build directory does not reach the objects, so the library digest
# does not depend on where it is built.
cflags="${flags[*]} -ffile-prefix-map=$build=."
sqlite="$build/sqlite"
# PROJ compiles its install prefix in; keeping the default and staging the
# install leaves the build directory out of the library.
prefix="$build/stage/usr/local"
venv="$build/venv"

if [[ ! -e $sqlite/libsqlite3.a ]]; then
    rm -rf "$sqlite"
    mkdir "$sqlite"
    tar -xzf "$sqlite_archive" -C "$sqlite" --strip-components=1
    (
        cd "$sqlite"
        cc -O2 $cflags -fPIC -c sqlite3.c -o sqlite3.o
        ar rcsD libsqlite3.a sqlite3.o
        cc -O2 $cflags shell.c sqlite3.o -o sqlite3 -lm
    )
fi

if [[ ! -e $prefix/lib/libproj.so ]]; then
    [[ -d $build/proj-9.3.0 ]] || tar -xzf "$proj_archive" -C "$build"
    # PROJ 9.3.0 declares minimum CMake versions below 3.5, which CMake 4
    # refuses without a policy floor. A build-tree RUNPATH would leave its
    # length in the installed library, so none is written.
    cmake -S "$build/proj-9.3.0" -B "$build/proj-build" \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_SKIP_RPATH=ON \
        -DCMAKE_C_FLAGS="$cflags" -DCMAKE_CXX_FLAGS="$cflags" \
        -DBUILD_TESTING=OFF -DBUILD_APPS=OFF \
        -DENABLE_TIFF=OFF -DENABLE_CURL=OFF \
        -DSQLITE3_INCLUDE_DIR="$sqlite" -DSQLITE3_LIBRARY="$sqlite/libsqlite3.a" \
        -DEXE_SQLITE3="$sqlite/sqlite3"
    cmake --build "$build/proj-build" -j "${JOBS:-4}"
    DESTDIR="$build/stage" cmake --install "$build/proj-build"
fi

cargo build --offline --release --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"

[[ -x $venv/bin/python ]] || "$python_executable" -m venv "$venv"
if ! "$venv/bin/python" -m pip show --quiet pyproj 2>/dev/null; then
    mkdir -p "$build/sdist"
    cp "$pyproj_archive" "$build/sdist/"
    grep -v -e '^#' -e '^pyproj==' "$requirements" > "$build/build-requirements.txt"
    "$venv/bin/python" -m pip install --no-deps --only-binary :all: \
        -r "$build/build-requirements.txt"
    # Without a proj executable, pyproj takes the version from PROJ_VERSION;
    # its compiled version string still comes from the installed proj.h.
    PROJ_DIR="$prefix" PROJ_VERSION=9.3.0 CFLAGS="${flags[*]}" "$venv/bin/python" -m pip install \
        --no-deps --no-build-isolation --no-cache-dir --no-index --find-links "$build/sdist" \
        "$(grep '^pyproj==' "$requirements")"
fi

LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    PROJ_DATA="$prefix/share/proj" PROJ_NETWORK=OFF \
    "$venv/bin/python" -I "$here/generate_geodetic_proj.py"
