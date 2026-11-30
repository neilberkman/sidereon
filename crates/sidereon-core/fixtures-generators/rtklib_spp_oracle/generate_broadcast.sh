#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to an RTKLIB src directory}"
PIN=968da9a5791bed08767758409664a317cd90a302
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w "-I$SRC"
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -ffunction-sections -fdata-sections
       -include "$HERE/../portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -ffunction-sections -fdata-sections -include portable-math/math.h'
case "$(uname -s)" in
    Darwin) LINK_FLAGS=(-Wl,-dead_strip) ;;
    *) LINK_FLAGS=(-Wl,--gc-sections) ;;
esac
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn trace rinex sbas preceph ephemeris ionex sofa; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" "${LINK_FLAGS[@]}" "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" -o "$BUILD/oracle" "$HERE/broadcast_spp.c" \
    "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm
NAV="$FIX/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
# RTKLIB reads the RINEX 3.05 dtaun sentinel as a group delay. The 3.04 header
# makes it use zero for the unstated delay.
sed '1 s/^     3.05/     3.04/' "$FIX/nav/ESBC00DNK_R_20201770000_01D_RN.rnx" > "$BUILD/glo.rnx"
"$BUILD/oracle" "$FIX/obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx" "$NAV" "$BUILD/glo.rnx" \
    > "$BUILD/rtklib_ex_251_spp.json"
mv "$BUILD/rtklib_ex_251_spp.json" "$FIX"
