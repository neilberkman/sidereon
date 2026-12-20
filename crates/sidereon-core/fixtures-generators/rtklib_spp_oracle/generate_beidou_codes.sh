#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to RTKLIB demo5 src at revision 75a2e562}"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -ffunction-sections -fdata-sections -include "$HERE/../portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -ffunction-sections -fdata-sections -include portable-math/math.h'
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn trace rinex sbas preceph ephemeris ionex sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
SOURCE=beidou_codes.c
if [[ "${1:-}" == positions ]]; then
    SOURCE=dual_frequency_positions.c
fi
cc "${FLAGS[@]}" -Wl,--gc-sections "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" \
    -o "$BUILD/oracle" "$HERE/$SOURCE" "$BUILD"/*.o \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm
"$BUILD/oracle" "$FIX/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx" \
    "$FIX/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
