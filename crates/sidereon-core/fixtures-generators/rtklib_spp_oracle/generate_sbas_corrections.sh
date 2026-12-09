#!/usr/bin/env bash
# Regenerate tests/fixtures/rtk/rtklib_sbas_corrections.json: RTKLIB
# `sbsdecodemsg` and `sbsupdatecorr` over the SBAS message scenarios of
# sbas_corrections.c, then `sbsioncorr`, `sbssatcorr`, `sbslongcorr` and
# `sbsfastcorr` over receivers, look directions, satellites and times. Read by
# tests/sbas_rtklib_corrections.rs.
#
# usage: RTKLIB_SRC=/path/to/RTKLIB/src ./generate_sbas_corrections.sh
#
# RTKLIB_SRC is the `src` directory of RTKLIB demo5 at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74. sbas.c is compiled into the driver's
# translation unit so that the driver can call its static functions; the
# portable libm supplies every elementary function RTKLIB calls here,
# `tan` included.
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
       -DORACLE_MATH_TAN -ffunction-sections -fdata-sections
       -include "$HERE/../portable-math/math.h")
BUILD_FLAGS='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -DORACLE_MATH_TAN -ffunction-sections -fdata-sections -include portable-math/math.h'
case "$(uname -s)" in
    Darwin) LINK_FLAGS=(-Wl,-dead_strip) ;;
    *) LINK_FLAGS=(-Wl,--gc-sections) ;;
esac
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn trace; do
    cc "${FLAGS[@]}" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" "${LINK_FLAGS[@]}" "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" \
    "-DORACLE_RTKLIB_REVISION=\"$PIN\"" -o "$BUILD/oracle" "$HERE/sbas_corrections.c" \
    "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm
"$BUILD/oracle" > "$BUILD/rtklib_sbas_corrections.json"
python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$BUILD/rtklib_sbas_corrections.json"
mv "$BUILD/rtklib_sbas_corrections.json" "$FIX/rtk/"
