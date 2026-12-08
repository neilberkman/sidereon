#!/usr/bin/env bash
# Regenerate tests/fixtures/rtklib_media.json: RTKLIB `ionmodel`, `tropmodel` and
# `tropmapf` (Niell, IERS_MODEL undefined) on the Klobuchar, troposphere and SPP
# geometry cases listed in generate_rtklib_media.py.
#
# usage: RTKLIB_SRC=<rtklib-src-directory> ./generate_rtklib_media.sh
#
# RTKLIB_SRC is the `src` directory of a clean RTKLIB demo5 checkout at commit
# 75a2e56275485b21a67bd35bc94bbeb8936e1a74.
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
recorded_flags='-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -include portable-math/math.h'
case "$(uname -s)" in
    Darwin) link=(-Wl,-dead_strip) ;;
    *) link=(-Wl,--gc-sections) ;;
esac
cargo build --offline --release --locked --manifest-path "$here/portable-math/Cargo.toml" --target-dir "$build/math"
cc "${flags[@]}" "${link[@]}" -o "$build/media" "$here/rtklib_media_oracle.c" \
    "$source_dir/rtkcmn.c" "$source_dir/trace.c" "$build/math/release/libgeometry_oracle_math.a" -lm
RTKLIB_MEDIA_FLAGS="$recorded_flags" "${PYTHON:-python3}" "$here/generate_rtklib_media.py" "$build/media" "$pin"
