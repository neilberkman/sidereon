#!/usr/bin/env bash
# RTKLIB_SRC points at the src directory of RTKLIB demo5.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="$(cd "${RTKLIB_SRC:?set RTKLIB_SRC}" && pwd -P)"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$SRC" == "$(git -C "$SRC/.." rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
MATH="$HERE/../portable-math"
FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w
       -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3
       -D_DARWIN_C_SOURCE)
cargo +1.98.1 build --release --locked --manifest-path "$MATH/Cargo.toml" --target-dir "$BUILD/math"
for unit in rtkcmn trace rinex rtkpos postpos solution lambda geoid sbas preceph \
    ephemeris options ppp ppp_ar rtcm rtcm2 rtcm3 rtcm3e ionex tides sofa; do
    cc "${FLAGS[@]}" -I"$SRC" -include "$MATH/math.h" -c "$SRC/$unit.c" -o "$BUILD/$unit.o"
done
cc "${FLAGS[@]}" -I"$SRC" -include "$MATH/math.h" -o "$BUILD/estvel" "$HERE/estvel.c" \
    "$BUILD"/*.o "$BUILD/math/release/libgeometry_oracle_math.a" -lm

cd "$HERE/../.."
ESTVEL_INPUTS="$BUILD/inputs" cargo +1.98.1 test --test trial_gaps \
    estvel_reference_inputs -- --ignored --exact
OBS=obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx
NAV=nav/ESBC00DNK_R_20201770000_01D_MN.rnx
{
    printf '{"rtklib":"rtklibexplorer/RTKLIB demo5 %s",\n' "$PIN"
    printf '"generator":"generate_estvel.sh","libm":"0.2.16",\n'
    printf '"compiler":"%s","flags":"%s -I$RTKLIB_SRC -include portable-math/math.h -lm",\n' \
        "$(cc -dumpfullversion)" "${FLAGS[*]}"
    printf '"sha256":{"%s":"%s","%s":"%s"},\n' "$OBS" "$(sha256sum "$FIX/$OBS" | cut -d' ' -f1)" \
        "$NAV" "$(sha256sum "$FIX/$NAV" | cut -d' ' -f1)"
    printf '"epochs":'
    "$BUILD/estvel" "$FIX/$OBS" "$FIX/$NAV" < "$BUILD/inputs"
    printf '}\n'
} > "$BUILD/estvel.json"
mv "$BUILD/estvel.json" "$HERE/estvel.json"
