#!/usr/bin/env bash
set -euo pipefail

# GDAL 3.10.3 release tarball, PROJ 9.3.0 source tree with its build in build/.
# GCC and G++ 16.2.1 20261029 (Red Hat 16.2.1-3), CMake 4.3.0, libm 0.2.16.
archive="${GDAL_ARCHIVE:?GDAL 3.10.3 release tarball required}"
proj="${PROJ_ROOT:?PROJ 9.3.0 source and build required}"
here="$(cd "$(dirname "$0")" && pwd)"
work="${GDAL_WORK_DIR:-$(mktemp -d)}"
if [[ -z "${GDAL_WORK_DIR:-}" ]]; then trap 'rm -rf "$work"' EXIT; fi
mkdir -p "$work"
sha256sum -c <<< "e4bf7f104acbcb3e2d16c97fd1af2b92b28d0ba59d17d976e3ef08b794f4153b  $archive"
tar -xzf "$archive" -C "$work"
src="$work/gdal-3.10.3"
build="$work/build"
cargo +1.98.1 build --offline --locked --release --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$work/math"

export LD_PRELOAD="$work/math/release/libgeometry_oracle_math.so" FLEXIBLAS=netlib
flags="-ffp-contract=off -I$proj/build/src"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DPROJ_INCLUDE_DIR="$proj/src" -DPROJ_LIBRARY="$proj/build/lib/libproj.so" \
    -DGDAL_USE_EXTERNAL_LIBS=OFF -DGDAL_BUILD_OPTIONAL_DRIVERS=OFF \
    -DOGR_BUILD_OPTIONAL_DRIVERS=OFF -DGDAL_ENABLE_DRIVER_DTED=ON \
    -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_TESTING=OFF
cmake --build "$build" --target GDAL --parallel "${JOBS:-4}"
gcc -std=c11 -O2 -ffp-contract=off -I"$src/gcore" -I"$build/gcore" -I"$src/port" \
    -I"$build/port" -I"$src/ogr" "$here/dted_point.c" -L"$build" -Wl,-rpath,"$build" \
    -lgdal -o "$work/dted_point"
DTED_APPLY_PIXEL_IS_POINT=FALSE python3 "$here/generate_dted_points.py" "$work/dted_point"
