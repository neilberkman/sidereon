#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../../tests/fixtures"
SRC="${RTKLIB_SRC:?set RTKLIB_SRC to the RTKLIB demo5 src directory}"
PIN=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$(git -C "$SRC/.." rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SRC/.." status --porcelain --untracked-files=all -- src)" ]]
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

FLAGS=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -DENAGLO -ffunction-sections -fdata-sections)
case "$(uname -s)" in
    Darwin) LINK_FLAGS=(-Wl,-dead_strip) ;;
    *) LINK_FLAGS=(-Wl,--gc-sections) ;;
esac
BUILD_FLAGS="${FLAGS[*]} -include portable-math/math.h ${LINK_FLAGS[*]}"
cargo build --release --offline --locked \
    --manifest-path "$HERE/../portable-math/Cargo.toml" --target-dir "$BUILD/math"
cc "${FLAGS[@]}" "${LINK_FLAGS[@]}" -I"$SRC" -include "$HERE/../portable-math/math.h" \
    "-DORACLE_COMPILER_FLAGS=\"$BUILD_FLAGS\"" "-DORACLE_RTKLIB_REVISION=\"$PIN\"" \
    "$HERE/glonass_sentinel.c" "$SRC"/{rtkcmn,trace,rinex,ephemeris,preceph}.c \
    "$BUILD/math/release/libgeometry_oracle_math.a" -lm -o "$BUILD/oracle"
"$BUILD/oracle" "$FIX/nav/ESBC00DNK_R_20201770000_01D_RN.rnx" > "$BUILD/rtklib_glonass_sentinel.json"
mv "$BUILD/rtklib_glonass_sentinel.json" "$FIX"
