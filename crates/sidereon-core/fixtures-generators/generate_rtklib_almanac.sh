#!/usr/bin/env bash
# RTKLIB_SRC=<demo5 src directory> bash fixtures-generators/generate_rtklib_almanac.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${RTKLIB_SRC:?RTKLIB demo5 source is required}" && pwd -P)"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]

build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN)
case "$(uname -s)" in
    Darwin) link=-Wl,-dead_strip ;;
    *) link=-Wl,--gc-sections ;;
esac

math="$here/portable-math"
cargo build --offline --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"

cc "${flags[@]}" -I "$src" -I "$here" -include "$math/math.h" "$link" \
    "$here/rtklib_almanac_oracle.c" "$src/ephemeris.c" "$src/rtkcmn.c" "$src/trace.c" \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/alm_oracle"

fixtures="$here/../tests/fixtures/gnss_almanac"
"$build/alm_oracle" "$pin" "${flags[*]} -include portable-math/math.h $link" \
    "$fixtures/navcen_2026_w402.al3" \
    "$fixtures/navcen_2026_w402.alm" \
    "$fixtures/qzss_q2024155.alm" > "$build/out.json"

cp "$build/out.json" "$fixtures/rtklib_alm2pos_oracle.json"
