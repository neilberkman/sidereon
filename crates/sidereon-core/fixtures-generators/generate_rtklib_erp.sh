#!/usr/bin/env bash
# RTKLIB_SRC=<demo5 src directory> bash fixtures-generators/generate_rtklib_erp.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$(cd "${RTKLIB_SRC:?RTKLIB demo5 source is required}" && pwd -P)"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$src" == "$(git -C "$src" rev-parse --show-toplevel)/src" ]]
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src/.." status --porcelain --untracked-files=all -- src)" ]]

build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections)
case "$(uname -s)" in
    Darwin) link=-Wl,-dead_strip ;;
    *) link=-Wl,--gc-sections ;;
esac

math="$here/portable-math"
cargo build --offline --release --locked --manifest-path "$math/Cargo.toml" --target-dir "$build/math"

cc "${flags[@]}" -I "$src" -I "$here" -include "$math/math.h" "$link" \
    "$here/rtklib_erp_oracle.c" "$src/rtkcmn.c" "$src/trace.c" \
    "$build/math/release/libgeometry_oracle_math.a" -lm -o "$build/erp_oracle"

fixtures="$here/../tests/fixtures/igs_erp"
"$build/erp_oracle" "$pin" "${flags[*]} -include portable-math/math.h $link" "$fixtures" > "$build/out.json"
cp "$build/out.json" "$fixtures/rtklib_erp_oracle.json"
