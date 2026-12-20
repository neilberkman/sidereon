#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
revision=321c9a61359661fc2afa650dc888f5b1f5652443
source_dir="${GEOGRAPHICLIB_SRC:-$build}"
if [[ -z "${GEOGRAPHICLIB_SRC:-}" ]]; then
    source_url="https://raw.githubusercontent.com/geographiclib/geographiclib-c/$revision/src"
    for file in geodesic.c geodesic.h; do
        curl --fail --silent --show-error --location --retry 2 "$source_url/$file" -o "$build/$file"
    done
fi
(
    cd "$source_dir"
    shasum -a 256 -c - <<'SUMS'
87a91e0e30e7db839cbd1ef5aafea77487524958070565ff9155e50e9bead550  geodesic.c
a964a747bc4f388fb3a93cc9bc379aebe4cdd78b3ee909c071be711b82db4b10  geodesic.h
SUMS
) >&2

cargo build --locked --release --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
flags=(-std=c99 -O2 -ffp-contract=off -fno-fast-math -I"$source_dir"
       -DPORTABLE_MATH_GEODESIC -include "$here/portable-math/math.h")
cc "${flags[@]}" -c "$source_dir/geodesic.c" -o "$build/geodesic.o"
cc "${flags[@]}" "$here/geodesic_polygon_oracle.c" "$build/geodesic.o" \
   "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/geodesic_polygon"

printf '# GeographicLib 2.2 (%s), PolygonArea and general ellipsoids\n' "$revision"
printf '# binary64 double; FLT_EVAL_METHOD == 0\n'
printf '# -ffp-contract=off -fno-fast-math; libm 0.2.16: atan, atan2, atanh, cbrt, cos, hypot, remainder, remquo, sin, sqrt\n'
printf '# ED   ellps case lat1 lon1 azi1 s12 | lat2 lon2 azi2 s12 a12 m12 M12 M21\n'
printf '# EI   ellps case lat1 lon1 lat2 lon2 | s12 azi1 azi2 a12 m12 M12 M21\n'
printf '# POLY ellps case reverse sign num | perimeter area\n'
printf '# LINE ellps case num | perimeter\n'
printf '# INC  case reverse sign num | perimeter area [lat lon]\n'
printf '# INCLINE case num | perimeter [lat lon]\n'
"$build/geodesic_polygon"
