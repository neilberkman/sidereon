#!/usr/bin/env bash
# Earth-fixed topocentric rows of tests/fixtures/integrity_quality_scipy_skyfield.json
# from Skyfield 1.55 (`generate [fixture]`, the default), or the generator's tests (`test`).
# PYTHON must provide Skyfield 1.55 and NumPy 2.5.5 built with -ffp-contract=off,
# without CPU baseline or dispatch kernels, and linked to FlexiBLAS 3.5.0, whose
# NETLIB backend is Reference BLAS/LAPACK 3.12.1. Linux only.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
fixtures=$(cd "$here/../tests/fixtures" && pwd)
mode=${1:-generate}
shift || true
case $mode in
    generate) arguments=("$fixtures/gen_skyfield_topocentric.py" "$@") ;;
    test) arguments=(-m unittest discover -s "$fixtures" -p test_gen_skyfield_topocentric.py -v) ;;
    *) printf 'expected generate or test\n' >&2; exit 2 ;;
esac
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

cargo build --release --offline --locked --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
env LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/math-counts" FLEXIBLAS=netlib \
    "${PYTHON:-python3}" "${arguments[@]}"
