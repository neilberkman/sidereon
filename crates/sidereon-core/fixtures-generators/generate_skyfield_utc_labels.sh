#!/usr/bin/env bash
# Prints tests/fixtures/skyfield_utc_labels.json. PYTHON names an interpreter
# with Skyfield 1.54 and NumPy 2.5.5 built against FlexiBLAS.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
python_executable=${PYTHON:-python3}
shim_manifest="$here/portable-math/Cargo.toml"

cargo build --release --features preload --manifest-path "$shim_manifest" --target-dir "$build/math"
if [[ $(uname -s) == Darwin ]]; then
    shim="$build/math/release/libgeometry_oracle_math.dylib"
    preload=(DYLD_INSERT_LIBRARIES="$shim")
else
    shim="$build/math/release/libgeometry_oracle_math.so"
    preload=(LD_PRELOAD="$shim")
fi
env "${preload[@]}" PYTHONPATH="$here" PORTABLE_MATH_LIBRARY="$shim" \
    PORTABLE_MATH_COUNTS_FILE="$build/calls" FLEXIBLAS=netlib \
    "$python_executable" "$here/generate_skyfield_utc_labels.py"
