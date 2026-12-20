#!/usr/bin/env bash
set -euo pipefail

# Build pinned GDAL 3.10.3 (with PROJ 9.3.0) and RTKLIB demo5 (75a2e562) with
# -ffp-contract=off and the portable libm 0.2.16 shim, then generate
# tests/fixtures/dted/terrain_horizon_gdal_rtklib.json.
#
# Required environment variables:
#   GDAL_ARCHIVE  path to gdal-3.10.3.tar.gz
#   RTKLIB_SRC    path to RTKLIB demo5 src/ at commit 75a2e56275485b21a67bd35bc94bbeb8936e1a74
# PROJ 9.3.0 input (supply either a prebuilt pinned install OR release archives):
#   PROJ_INCLUDE  path to PROJ 9.3.0 include directory (containing proj.h)
#   PROJ_LIB      path to PROJ 9.3.0 libproj.so (built with -ffp-contract=off -fno-fast-math -frecord-gcc-switches)
#   OR:
#   PROJ_ARCHIVE    path to proj-9.3.0.tar.gz
#   SQLITE_ARCHIVE  path to sqlite-autoconf-3550000.tar.gz
# Optional:
#   PROJ_DATA            path to PROJ 9.3.0 share/proj directory
#   HORIZON_ORACLE_WORK  reusable build directory (removed on exit if unset)

archive="${GDAL_ARCHIVE:?GDAL 3.10.3 release tarball required}"
rtklib_src="${RTKLIB_SRC:?RTKLIB demo5 src directory required}"

PIN="75a2e56275485b21a67bd35bc94bbeb8936e1a74"
[[ "$(git -C "$rtklib_src/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$rtklib_src/.." status --porcelain --untracked-files=all -- src)" ]]
sha256sum -c <<< "e4bf7f104acbcb3e2d16c97fd1af2b92b28d0ba59d17d976e3ef08b794f4153b  $archive"

here="$(cd "$(dirname "$0")" && pwd)"
gen_root="$(cd "$here/.." && pwd)"

if [[ -n "${HORIZON_ORACLE_WORK:-}" ]]; then
    mkdir -p "$HORIZON_ORACLE_WORK"
    work="$(cd "$HORIZON_ORACLE_WORK" && pwd)"
else
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
fi

if [[ -n "${PROJ_INCLUDE:-}" && -n "${PROJ_LIB:-}" ]]; then
    proj_inc="$PROJ_INCLUDE"
    proj_lib="$PROJ_LIB"
else
    proj_archive="${PROJ_ARCHIVE:?PROJ_INCLUDE/PROJ_LIB or PROJ_ARCHIVE required}"
    sqlite_archive="${SQLITE_ARCHIVE:?PROJ_INCLUDE/PROJ_LIB or SQLITE_ARCHIVE required}"
    sha256sum -c <<< "91a3695a004ea28db0448a34460bed4cc3b130e5c7d74339ec999efdab0e547d  $proj_archive"
    sha256sum -c <<< "1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e  $sqlite_archive"
    proj_cflags="-ffp-contract=off -fno-fast-math -frecord-gcc-switches -ffile-prefix-map=$work=."
    sqlite="$work/sqlite"
    proj_prefix="$work/stage/usr/local"
    if [[ ! -e "$sqlite/libsqlite3.a" ]]; then
        rm -rf "$sqlite"
        mkdir "$sqlite"
        tar -xzf "$sqlite_archive" -C "$sqlite" --strip-components=1
        (
            cd "$sqlite"
            cc -O2 $proj_cflags -fPIC -c sqlite3.c -o sqlite3.o
            ar rcsD libsqlite3.a sqlite3.o
            cc -O2 $proj_cflags shell.c sqlite3.o -o sqlite3 -lm
        )
    fi
    if [[ ! -e "$proj_prefix/lib/libproj.so" ]]; then
        [[ -d "$work/proj-9.3.0" ]] || tar -xzf "$proj_archive" -C "$work"
        cmake -S "$work/proj-9.3.0" -B "$work/proj-build" \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_SKIP_RPATH=ON \
            -DCMAKE_C_FLAGS="$proj_cflags" -DCMAKE_CXX_FLAGS="$proj_cflags" \
            -DBUILD_TESTING=OFF -DBUILD_APPS=OFF \
            -DENABLE_TIFF=OFF -DENABLE_CURL=OFF \
            -DSQLITE3_INCLUDE_DIR="$sqlite" -DSQLITE3_LIBRARY="$sqlite/libsqlite3.a" \
            -DEXE_SQLITE3="$sqlite/sqlite3"
        cmake --build "$work/proj-build" -j "${JOBS:-4}"
        DESTDIR="$work/stage" cmake --install "$work/proj-build"
    fi
    proj_inc="$proj_prefix/include"
    proj_lib="$proj_prefix/lib/libproj.so"
    export PROJ_DATA="${PROJ_DATA:-$proj_prefix/share/proj}"
fi

proj_lib_real="$(readlink -f "$proj_lib")"
proj_lib_dir="$(cd "$(dirname "$proj_lib_real")" && pwd)"
if [[ -z "${PROJ_DATA:-}" && -d "$proj_lib_dir/../share/proj" ]]; then
    export PROJ_DATA="$(cd "$proj_lib_dir/../share/proj" && pwd)"
fi
export PROJ_NETWORK=OFF

cargo +1.98.1 build --offline --locked --release --features preload \
    --manifest-path "$gen_root/portable-math/Cargo.toml" --target-dir "$work/math-preload"
cargo +1.98.1 build --offline --locked --release \
    --manifest-path "$gen_root/portable-math/Cargo.toml" --target-dir "$work/math-static"

src="$work/gdal-3.10.3"
build="$work/gdal-build"
gdal_flags="-ffp-contract=off -fno-fast-math"
if [[ ! -e "$build/libgdal.so" ]]; then
    [[ -d "$src" ]] || tar -xzf "$archive" -C "$work"
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$gdal_flags -I$proj_inc" \
        -DCMAKE_CXX_FLAGS="$gdal_flags -I$proj_inc" \
        -DPROJ_INCLUDE_DIR="$proj_inc" -DPROJ_LIBRARY="$proj_lib_real" \
        -DGDAL_USE_EXTERNAL_LIBS=OFF -DGDAL_BUILD_OPTIONAL_DRIVERS=OFF \
        -DOGR_BUILD_OPTIONAL_DRIVERS=OFF -DGDAL_ENABLE_DRIVER_DTED=ON \
        -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_TESTING=OFF
    cmake --build "$build" --target GDAL --parallel "${JOBS:-4}"
fi

gcc -std=c11 -O2 $gdal_flags -I"$src/gcore" -I"$build/gcore" -I"$src/port" \
    -I"$build/port" -I"$src/ogr" "$gen_root/dted_point.c" \
    -L"$build" -Wl,-rpath,"$build" -lgdal -o "$work/dted_point"

gcc -std=c11 -O2 $gdal_flags -frecord-gcc-switches -I"$proj_inc" "$here/proj_vgrid.c" \
    -L"$proj_lib_dir" -Wl,-rpath,"$proj_lib_dir" -lproj -ldl -o "$work/proj_vgrid"

rtklib_flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$rtklib_src"
    -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
    -ffunction-sections -fdata-sections -include "$gen_root/portable-math/math.h")
rtklib_flags_str='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -ffunction-sections -fdata-sections -include portable-math/math.h'

mkdir -p "$work/rtklib-obj"
for unit in rtkcmn trace; do
    gcc "${rtklib_flags[@]}" -c "$rtklib_src/$unit.c" -o "$work/rtklib-obj/$unit.o"
done
gcc "${rtklib_flags[@]}" -Wl,--gc-sections \
    "$here/rtklib_horizon_step.c" "$work/rtklib-obj/rtkcmn.o" "$work/rtklib-obj/trace.o" \
    "$work/math-static/release/libgeometry_oracle_math.a" -lm \
    -o "$work/rtklib_horizon_step"

python3 "$here/generate.py" \
    --dted-point "$work/dted_point" \
    --rtklib-step "$work/rtklib_horizon_step" \
    --proj-vgrid "$work/proj_vgrid" \
    --preload-so "$work/math-preload/release/libgeometry_oracle_math.so" \
    --rtklib-flags="$rtklib_flags_str" \
    --gdal-flags="$gdal_flags" \
    --proj-lib "$proj_lib_real"
