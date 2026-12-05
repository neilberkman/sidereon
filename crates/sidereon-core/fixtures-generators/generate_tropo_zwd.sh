#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="${RTKLIB_SRC:?RTKLIB demo5 source is required}"
pin=75a2e56275485b21a67bd35bc94bbeb8936e1a74
[[ "$(git -C "$source_dir/.." rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$source_dir/.." status --porcelain --untracked-files=all -- src)" ]]
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT

flags=(-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections
       -I "$source_dir" -include "$here/portable-math/math.h")
case "$(uname -s)" in
    Darwin) link=(-Wl,-dead_strip); preload=DYLD_INSERT_LIBRARIES; suffix=dylib ;;
    *) link=(-Wl,--gc-sections); preload=LD_PRELOAD; suffix=so ;;
esac
cargo build --offline --release --locked --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
cc "${flags[@]}" "${link[@]}" -o "$build/tropo" "$here/rtklib_zwd_elevation.c" \
    "$source_dir/rtkcmn.c" "$source_dir/trace.c" "$build/math/release/libgeometry_oracle_math.a" -lm
cargo build --offline --release --locked --features preload --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
env "$preload=$build/math/release/libgeometry_oracle_math.$suffix" \
    "PORTABLE_MATH_COUNTS_FILE=$build/counts" FLEXIBLAS=netlib \
    "${PYTHON:-python3}" "$here/generate_tropo_zwd.py" "$build/tropo" "$pin"
