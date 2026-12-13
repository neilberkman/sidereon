#!/usr/bin/env bash
# RTKLIB_SRC=<demo5 src directory> bash fixtures-generators/generate_rtklib_pole_tide.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${RTKLIB_SRC:?RTKLIB demo5 source is required}" && pwd -P)"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

# Supply the mean pole in mas at the sole call site in tide_pole.
awk '
    $0 == "  iers_secular_pole(tutc, &xp_bar, &yp_bar);" {
        print "  xp_bar = mean_mas[0]; yp_bar = mean_mas[1];"
        count++
        next
    }
    { print }
    END { if (count != 1) exit 1 }
' "$src/tides.c" > "$build/tides_with_mean.c"

flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections)
case "$(uname -s)" in
    Darwin) link=-Wl,-dead_strip ;;
    *) link=-Wl,--gc-sections ;;
esac
math="$here/portable-math"
cargo build --offline --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"
cc "${flags[@]}" -I "$src" -I "$build" -include "$math/math.h" "$link" \
    "$here/rtklib_pole_tide_oracle.c" "$src/rtkcmn.c" "$src/trace.c" \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/pole"
"$build/pole" "$pin" "${flags[*]} -include portable-math/math.h $link" > "$build/pole.json"
cp "$build/pole.json" "$here/../tests/fixtures/tides/rtklib_pole_tide.json"
