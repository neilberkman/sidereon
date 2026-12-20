#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
source_dir=$(cd "${1:?SGP4 2.22 source directory required}" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python_executable=${PYTHON:-python3}
shim_manifest="$here/portable-math/Cargo.toml"
case ${2:-events} in
    events) generator=generate_skyfield_events.py ;;
    exact_passes) generator=generate_skyfield_exact_passes.py ;;
    tca) generator=generate_skyfield_tca.py ;;
    catalog_tca) generator=generate_skyfield_catalog_tca.py ;;
    ut1_tables) generator=generate_skyfield_ut1_tables.py ;;
    itrs_rotation) generator=generate_skyfield_itrs_rotation.py ;;
    *) exit 2 ;;
esac

cargo build --release --features preload --manifest-path "$shim_manifest" --target-dir "$build/math"
include=$("$python_executable" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python_executable" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cp -R "$source_dir/sgp4" "$build/"
if [[ $(uname -s) == Darwin ]]; then
    shim="$build/math/release/libgeometry_oracle_math.dylib"
    bundle=(-bundle -undefined dynamic_lookup)
    preload=(DYLD_INSERT_LIBRARIES="$shim")
else
    shim="$build/math/release/libgeometry_oracle_math.so"
    bundle=(-shared -fPIC)
    preload=(LD_PRELOAD="$shim")
fi
flags=(-O2 -ffp-contract=off -fno-fast-math "${bundle[@]}")
"${CXX:-c++}" "${flags[@]}" \
    -I "$include" -include "$here/portable-math/math.h" \
    "$source_dir/extension/SGP4.cpp" "$source_dir/extension/wrapper.cpp" "$shim" \
    -o "$build/sgp4/vallado_cpp$suffix"
env "${preload[@]}" PYTHONPATH="$build" PORTABLE_MATH_LIBRARY="$shim" \
    PORTABLE_MATH_COUNTS_FILE="$build/calls" FLEXIBLAS=netlib \
    SGP4_CXXFLAGS="${flags[*]}" "$python_executable" "$here/$generator"
