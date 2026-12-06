#!/usr/bin/env bash
# Regenerate tests/fixtures/rtklib_antimeridian_dops.json from RTKLIB demo5
# with portable Rust libm 0.2.16 and FMA contraction disabled, without
# modifying rtklib_integrity_geometry.json.
# usage: RTKLIB_SRC=<rtklib-source-directory> ./generate_rtklib_antimeridian_dops.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../tests/fixtures"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to RTKLIB demo5 src at revision 75a2e562}"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -ffunction-sections -fdata-sections -include "$HERE/portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -ffunction-sections -fdata-sections -include portable-math/math.h'
case "$(uname -s)" in
    Darwin) LINK_FLAGS=(-Wl,-dead_strip) ;;
    *) LINK_FLAGS=(-Wl,--gc-sections) ;;
esac
cargo build --release --offline --locked --manifest-path "$HERE/portable-math/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn tides trace sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" "${LINK_FLAGS[@]}" "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" -o "$BUILD/integrity_geometry" "$HERE/rtklib_integrity_geometry_oracle.c" \
    "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm
"$BUILD/integrity_geometry" antimeridian > "$BUILD/rtklib_antimeridian_dops.json"
mv "$BUILD/rtklib_antimeridian_dops.json" "$FIX"
