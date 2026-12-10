#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
# TU Wien site-wise VMF1, revision 2011-07-21.
if [[ -n "${VMF1_SOURCE:-}" ]]; then
    cp "$VMF1_SOURCE" "$build/vmf1.f"
else
    curl -fsSL https://vmf.geo.tuwien.ac.at/codes/vmf1.f -o "$build/vmf1.f"
fi
(cd "$build" && sha256sum -c <<< '3583622f911178bf3d7c561c69935b9f2fef0f76c67091c56d273ca75d8a8196  vmf1.f')
# GNU Fortran 16.2.1 20261029 (Red Hat 16.2.1-3), portable libm 0.2.16.
gfortran -O2 -ffp-contract=off -fno-fast-math "$build/vmf1.f" "$here/vmf1_points.f90" -o "$build/vmf1"
cargo +1.98.1 build --offline --locked --release --features preload \
    --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
LD_PRELOAD="$build/math/release/libgeometry_oracle_math.so" PORTABLE_MATH_COUNTS_FILE="$build/counts" \
    FLEXIBLAS=netlib "$build/vmf1" > "$build/points"
awk '$1 == "cos" { c = $2 } $1 == "sin" { s = $2 } END { exit !(s == 30 && c == 60) }' "$build/counts"
cp "$build/points" "$here/../tests/fixtures/vmf1_points.txt"
