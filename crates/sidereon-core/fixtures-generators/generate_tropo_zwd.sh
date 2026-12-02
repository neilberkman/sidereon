#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="${RTKLIB_SRC:?RTKLIB demo5 75a2e562 source is required}"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

cargo build --offline --release --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -I "$source_dir")
cc "${flags[@]}" -c "$here/portable-math/rtkcmn.c" -o "$build/rtkcmn.o"
cc "${flags[@]}" -Wl,--gc-sections -o "$build/elevation" \
    "$here/rtklib_zwd_elevation.c" "$build/rtkcmn.o" \
    "$build/math/release/libgeometry_oracle_math.a" -lm
"${PYTHON:-python3}" "$here/generate_tropo_zwd.py" "$build/elevation"
