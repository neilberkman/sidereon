#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="${ERFA_SRC:?ERFA 2.0.1 source is required}"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

cargo build --offline --release --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
cargo build --offline --release --features preload --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math-preload"
files=()
for name in anp bpn2xy c2i06a c2ixys c2tcio cal2jd cp cr dat dtf2d era00 \
    erfadatextra fad03 fae03 faf03 faju03 fal03 falp03 fama03 fame03 faom03 \
    fapa03 fasa03 faur03 fave03 fw2m ir jd2cal nut00a nut06a obl06 pfw06 \
    pnm06a pom00 rx rxr ry rz sp00 s06 taitt taiut1 utctai utcut1; do
    files+=("$source_dir/$name.c")
done
cc -O2 -ffp-contract=off -fno-fast-math -include "$here/erfa_math.h" -I "$source_dir" \
    -o "$build/iau2006" "$here/erfa_iau2006.c" "${files[@]}" \
    "$build/math/release/libgeometry_oracle_math.a" -lm
LD_PRELOAD="$build/math-preload/release/libgeometry_oracle_math.so" \
    PORTABLE_MATH_COUNTS_FILE="$build/counts.txt" \
    FLEXIBLAS=netlib "${PYTHON:-python3}" "$here/generate_reduced_orbit.py" "$build/iau2006"
